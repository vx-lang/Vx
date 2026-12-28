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
use crate::hir::borrow_cx::BorrowedVar;
use crate::hir::env::RefProvenance;
use crate::hir::places;

/// What a view borrows: each tensor it may point into, with the path inside it, and where
/// those tensors live (`None` when the checker cannot tell). A view chosen by an `if` or a
/// `match` may point into any of several tensors. Each tensor is a variable with its ID, so a
/// view of the view borrows the same variable after a later `let` hides its name.
#[derive(Clone)]
pub(crate) struct View {
    pub(crate) owners: Vec<(BorrowedVar, Vec<String>)>,
    /// The tensors behind a reference among `owners`: `q` for `rq[1]` with `rq = &q`. The
    /// view keeps them borrowed too, but conflicts are checked on the reference, which
    /// already holds its own borrow of them.
    pub(crate) behind: Vec<(BorrowedVar, Vec<String>)>,
    pub(crate) provenance: Option<RefProvenance>,
    /// A broadcast, or a view made from one. It repeats elements, so they are not in one block.
    pub(crate) repeats: bool,
    /// The shared reference (`&`) that the view goes through, as the program names it: `t` for
    /// `t[2]` with `t : &Tensor<..>`. Such a view only allows reading.
    pub(crate) through_shared: Option<String>,
}

/// View borrows resolved from a `let` initializer before the new binding shadows an outer name.
pub(crate) enum PreparedView {
    /// A tensor view value (`q[i]`, `h.t`, `r.reshape(..)`).
    View(View),
    /// Views captured by a closure literal, each with whether the captured view is mutable.
    Closure(Vec<(View, bool)>),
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
    /// The view that the variable `local` holds.
    pub(crate) fn view_of_local(&self, local: LocalId) -> Option<&View> {
        self.borrow.views.get(&local)
    }

    /// The view that the variable of the use `id` holds.
    pub(crate) fn view_for_use(&self, id: &IdentifierExpr) -> Option<&View> {
        self.view_of_local(self.local_of_use(id)?)
    }

    /// The view that the variable of `name` here holds.
    pub(crate) fn view_for(&self, name: &str) -> Option<&View> {
        self.view_of_local(self.local_of(name)?)
    }

    /// The variable of the use `id` holds no view now: it got a new value.
    pub(crate) fn remove_view_of_use(&mut self, id: &IdentifierExpr) {
        if let Some(local) = self.local_of_use(id) {
            self.borrow.views.remove(&local);
        }
    }

    /// Removes a branch-local reference from `view.owners` before its scope closes, promoting any
    /// entry in `view.behind` that no surviving reference in `view.owners` aliases into
    /// `view.owners`. A branch-local tensor stays in `view.owners` so E4005 can still report it.
    fn close_branch_view(&self, mut view: View) -> View {
        let Some(closing) = self.scopes.last() else {
            return view;
        };
        let in_closing_scope = |owner: &BorrowedVar| {
            closing
                .get(&owner.name)
                .is_some_and(|v| owner.local.is_none_or(|l| v.of_local(l).is_some()))
        };
        let mut dropped_ref = false;
        view.owners.retain(|(owner, _)| {
            let is_closing_ref = in_closing_scope(owner)
                && self
                    .type_of_local(&owner.as_use())
                    .is_some_and(Self::is_ref_type);
            dropped_ref |= is_closing_ref;
            !is_closing_ref
        });
        if !dropped_ref {
            return view;
        }
        view.behind.retain(|(owner, _)| !in_closing_scope(owner));
        let still_behind: Vec<(BorrowedVar, Vec<String>)> = view
            .owners
            .iter()
            .filter(|(owner, _)| {
                self.type_of_local(&owner.as_use())
                    .is_some_and(Self::is_ref_type)
            })
            .flat_map(|(owner, view_path)| {
                let holder = crate::hir::env::Holder {
                    name: owner.name.to_string(),
                    local: owner.local,
                };
                self.borrow
                    .borrowed_by(&holder)
                    .into_iter()
                    .map(move |(target, path)| (target, places::join_paths(&path, view_path)))
            })
            .collect();
        let mut kept_behind = Vec::new();
        for entry in std::mem::take(&mut view.behind) {
            let covered = still_behind
                .iter()
                .any(|(target, path)| *target == entry.0 && self.places_may_alias(path, &entry.1));
            if covered {
                kept_behind.push(entry);
            } else if !view.owners.contains(&entry) {
                view.owners.push(entry);
            }
        }
        view.behind = kept_behind;
        view
    }

    pub(crate) fn capture_expr_tail(&self, expr: &Expr, ty: &Type, summary: &mut ExprTailSummary) {
        if self.speculating {
            return;
        }
        if let Some(v) = self.view_of(expr, ty).map(|v| self.close_branch_view(v)) {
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
            Expr::Identifier(id) => self.view_for_use(id).cloned(),
            Expr::MemberAccess(m) if self.closure_moves_field(m) => None,
            Expr::IndexAccess(_) | Expr::MemberAccess(_) => {
                let (_, path) = Self::extract_base_and_path(expr)?;
                let root = places::root_use(expr).expect("a place with a path has a root");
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
                    Expr::Identifier(id) => self.view_into(id, Vec::new()),
                    base => self.view_of(base, ty)?,
                };
                for (_, path) in view.owners.iter_mut().chain(&mut view.behind) {
                    places::push_whole(path);
                }
                view.repeats |= mc.method_name.as_ref() == "broadcast";
                Some(view)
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

    /// A view of `path` inside the variable of the use `root`. When that variable is itself a
    /// view, or a reference, the view borrows what it borrows.
    pub(crate) fn view_into(&self, root: &IdentifierExpr, path: Vec<String>) -> View {
        if let Some(outer) = self.view_for_use(root) {
            let extend = |list: &[(BorrowedVar, Vec<String>)]| {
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
        let owner = self.borrowed_var_of_use(root);
        let root = root.name.to_string();
        let root_ty = self.lookup(&root).map(|(t, _)| t.clone());
        if root_ty.as_ref().is_some_and(Self::is_ref_type) {
            let provenance = self.binding_ref_provenance(&root);
            // `rq[1]` with `rq = &q` points into `q`: the view keeps `q` borrowed after
            // `rq`'s last use.
            let repeats = self.refers_to_a_broadcast(&root);
            let behind = self
                .borrow
                .borrowed_by(&self.visible_holder(&root))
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
                owners: vec![(owner, owner_path)],
                behind,
                provenance,
                repeats,
                through_shared,
            };
        }
        let provenance = match root_ty {
            Some(_) => Some(RefProvenance::Local(self.scope_depth_of(&root))),
            // The owner was declared in a block that has ended: the block of an `if` arm
            // whose value is this view.
            None => Some(RefProvenance::Local(self.current_scope_depth() + 1)),
        };
        View {
            owners: vec![(owner, path)],
            behind: Vec::new(),
            provenance,
            repeats: false,
            through_shared: None,
        }
    }

    /// Resolve a view or closure's view captures and check owner permissions before the new `let`
    /// shadows any outer variable of the same name.
    pub(crate) fn prepare_view(
        &mut self,
        expr: &Expr,
        ty: &Type,
        is_mut: bool,
        span: &crate::syntax::Span,
    ) -> Option<PreparedView> {
        if self.speculating {
            return None;
        }
        if let Expr::StructInit(s) = expr {
            if s.name.starts_with("Closure_") {
                let mut closure_views = Vec::new();
                for (_, field) in &s.fields {
                    let captured = match field {
                        Expr::Borrow(b) => &*b.expr,
                        other => other,
                    };
                    let Expr::Identifier(id) = captured else {
                        continue;
                    };
                    if let Some(view) = self.view_for_use(id).cloned() {
                        let view_is_mut = self.is_mutable_use(id);
                        for (owner, path) in &view.owners {
                            self.check_borrow_conflicts_of(owner, path, view_is_mut, None, span);
                        }
                        closure_views.push((view, view_is_mut));
                    }
                }
                return Some(PreparedView::Closure(closure_views));
            }
        }
        let view = self.view_of(expr, ty)?;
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
                let owner_ty = self.type_of_local(&owner.as_use());
                let through_reference = owner_ty.is_some_and(Self::is_ref_type);
                let Some(local) = owner.local.filter(|_| owner_ty.is_some()) else {
                    continue;
                };
                if is_mut && !through_reference {
                    self.changed_vars.insert(local);
                    if !self.is_mutable_local(local) {
                        let what = "a view of it cannot be declared `mut`";
                        self.report_read_only(&owner.name, what, span);
                    }
                }
            }
        }
        for (owner, path) in &view.owners {
            self.check_borrow_conflicts_of(owner, path, is_mut, None, span);
        }
        Some(PreparedView::View(view))
    }

    /// `let name = expr`: when `expr` is a view, record that `name` borrows each tensor it
    /// may point into, mutably when `name` is declared `mut`. A closure that uses a view
    /// borrows what the view borrows, for as long as the closure is used.
    pub(crate) fn bind_view(
        &mut self,
        name: &str,
        is_mut: bool,
        expr: &Expr,
        prepared: Option<PreparedView>,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let declared = self
            .local_of(name)
            .expect("a `let` declares its variable first");
        self.borrow.views.remove(&declared);
        self.borrow.declared_views.remove(&declared);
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
                    // A captured reference or borrowed holder: the closure holds what it borrows.
                    let source = self.holder_of_use(id);
                    let to = self.holder_of(name);
                    self.copy_borrows_tracked(&source, &to, self.scopes.len());
                }
                if let Some(PreparedView::Closure(closure_views)) = prepared {
                    for (view, view_is_mut) in closure_views {
                        self.borrow_for_view(name, &view, view_is_mut);
                    }
                }
                return;
            }
        }
        let Some(PreparedView::View(view)) = prepared else {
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
                self.report_block_escape(name, depth, span);
            }
        }
        self.borrow_for_view(name, &view, is_mut);
        self.borrow
            .declared_views
            .insert(declared, view.owner().to_string());
        self.borrow.views.insert(declared, view);
    }

    /// Record that `borrower` borrows each tensor `view` may point into.
    fn borrow_for_view(&mut self, borrower: &str, view: &View, is_mut: bool) {
        let holder = self.holder_of(borrower);
        for (owner, path) in view.owners.iter().chain(&view.behind) {
            if owner.local.is_some() && owner.local == holder.local {
                continue;
            }
            self.borrow.record(
                owner,
                BorrowRecord {
                    carried_from: None,
                    through_reference: false,
                    is_mut,
                    scope_depth: self.scopes.len(),
                    borrower: Some(holder.clone()),
                    path: path.clone(),
                },
            );
            if is_mut {
                if let Some((local, _, scope)) = self.local_with_depth(&owner.as_use()) {
                    self.consteval.forget_value(scope, local);
                }
                // A write through the view changes `owner`, so its facts end here, as at
                // `&mut owner`. The borrow checker refuses a read that could start a new one.
                self.note_a_change_to_var(crate::hir::prover::Var {
                    name: owner.name.clone(),
                    local: owner.local,
                });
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
                let is_ref =
                    |o: &BorrowedVar| self.type_of_local(&o.as_use()).map(Self::is_ref_type);
                let message = if is_ref(&view.owners[0].0) == Some(true) {
                    let mut owned: Vec<&str> = (view.behind.iter())
                        .filter(|(o, _)| is_ref(o) == Some(false))
                        .map(|(o, _)| o.name.as_ref())
                        .collect();
                    owned.dedup();
                    match owned.as_slice() {
                        [target] => format!(
                            "this returns a view through `{owner}` into `{target}`, a tensor this \
                             function owns, which is gone once the function returns. Take \
                             `{target}` by reference (`&`) and return the view as a reference, or \
                             return `.clone()` to give the caller a copy"
                        ),
                        _ => format!(
                            "this returns a view through `{owner}` into a tensor this function \
                             owns, which is gone once the function returns. Take that tensor by \
                             reference (`&`) and return the view as a reference, or return \
                             `.clone()` to give the caller a copy"
                        ),
                    }
                } else {
                    format!(
                        "this returns a view of `{owner}`, a tensor this function owns, which is \
                         gone once the function returns. Take `{owner}` by reference (`&`), and \
                         return the view as a reference, so it points into the caller's tensor"
                    )
                };
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E4005,
                    message,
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

    /// `tensor_view_1d(..)` or `tensor_view_2d(..)`, or a variable bound to one.
    fn is_foreign_view(&self, expr: &Expr) -> bool {
        match crate::syntax::expr::bare_unsafe_value(expr) {
            Expr::Identifier(id) => self.is_foreign_view_var(&id.name),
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

    /// [`Self::is_broadcast_root`] for the variable of the use `id`.
    pub(crate) fn is_broadcast_root_use(&self, id: &IdentifierExpr) -> bool {
        self.local_of_use(id).is_some_and(|local| {
            self.view_of_local(local).is_some_and(|v| v.repeats)
                || self.borrow.refs_to_broadcasts.contains(&local)
        })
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
            || (places::base_and_path(place).is_some()
                && places::root_use(place)
                    .and_then(|root| self.view_for_use(root))
                    .is_some_and(|v| v.through_shared.is_some()))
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
