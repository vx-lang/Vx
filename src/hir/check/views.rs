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
use crate::hir::env::RefProvenance;
use std::collections::HashMap;

/// What a view borrows: each tensor it may point into (with its 1-based scope depth and path
/// inside it), and where those tensors live (`None` when the checker cannot tell). A view chosen
/// by an `if` or a `match` may point into any of several tensors.
#[derive(Clone)]
pub(crate) struct View {
    pub(crate) owners: Vec<(String, usize, Vec<String>)>,
    /// The tensors behind a reference among `owners`: `q` for `rq[1]` with `rq = &q`. The
    /// view keeps them borrowed too, but conflicts are checked on the reference, which
    /// already holds its own borrow of them.
    pub(crate) behind: Vec<(String, usize, Vec<String>)>,
    pub(crate) provenance: Option<RefProvenance>,
}

impl View {
    /// The tensor to name in a message.
    pub(crate) fn owner(&self) -> &str {
        &self.owners[0].0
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
        }
        Some(joined)
    }
}

/// `outer` followed by `inner`, where a range at the end of `outer` takes the first index of
/// `inner` into itself (see `places::RANGE_INDEX`).
fn joined_path(outer: &[String], inner: &[String]) -> Vec<String> {
    let mut path = outer.to_vec();
    for element in inner {
        crate::hir::places::push_path_element(&mut path, element.clone());
    }
    path
}

impl<'a> TypeChecker<'a> {
    /// The view `expr` makes, when it makes one, and its value is a tensor: a field or index
    /// chain, `t.reshape(..)` without `PadMode::Pad`, a view variable, or an `if` or `match` whose value is one of
    /// these. A view of a view, or of a tensor reached through a reference, borrows the
    /// tensor itself.
    pub(crate) fn view_of(&self, expr: &Expr, ty: &Type) -> Option<View> {
        if !matches!(ty, Type::Tensor(..)) {
            return None;
        }
        match expr {
            Expr::Identifier(id) => {
                let depth = self.holder_scope_depth(id.name.as_ref());
                self.borrow.views.get(&(id.name.clone(), depth)).cloned()
            }
            Expr::IndexAccess(_) | Expr::MemberAccess(_) => {
                let (root, path) = Self::extract_base_and_path(expr)?;
                Some(self.view_into(root, path))
            }
            Expr::MethodCall(mc)
                if mc.method_name.as_ref() == "reshape" && !mc.is_padding_reshape() =>
            {
                match &*mc.base {
                    Expr::Identifier(id) => Some(self.view_into(id.name.to_string(), Vec::new())),
                    base => self.view_of(base, ty),
                }
            }
            Expr::If(i) => {
                let mut views = self.tail_views(&i.then_block, ty);
                views.extend(self.tail_views(i.else_block.as_deref().unwrap_or(&[]), ty));
                View::join(views)
            }
            Expr::Match(m) => View::join(
                m.arms
                    .iter()
                    .flat_map(|a| self.tail_views(&a.body, ty))
                    .collect(),
            ),
            _ => None,
        }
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
    fn view_into(&self, root: String, path: Vec<String>) -> View {
        let root_depth = self.holder_scope_depth(&root);
        if let Some(outer) = self.borrow.views.get(&(root.as_str().into(), root_depth)) {
            let extend = |list: &[(String, usize, Vec<String>)]| {
                list.iter()
                    .map(|(o, d, p)| (o.clone(), *d, joined_path(p, &path)))
                    .collect()
            };
            return View {
                owners: extend(&outer.owners),
                behind: extend(&outer.behind),
                provenance: outer.provenance,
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
            let behind = self
                .borrow
                .borrowed_by(&root, root_depth)
                .into_iter()
                .map(|(o, d, p)| (o, d, joined_path(&p, &path)))
                .collect();
            return View {
                owners: vec![(root, root_depth, path)],
                behind,
                provenance,
            };
        }
        let provenance = match root_ty {
            Some(_) => Some(RefProvenance::Local(self.scope_depth_of(&root))),
            // The owner was declared in a block that has ended: the block of an `if` arm
            // whose value is this view.
            None => Some(RefProvenance::Local(self.current_scope_depth() + 1)),
        };
        View {
            owners: vec![(root, root_depth, path)],
            behind: Vec::new(),
            provenance,
        }
    }

    /// Returns the 1-based scope depth of each variable captured by a closure struct initializer
    /// before a same-name `let` shadows it.
    pub(crate) fn closure_capture_depths(
        &self,
        expr: &Expr,
    ) -> HashMap<crate::symbol::Symbol, usize> {
        let mut depths = HashMap::new();
        let Expr::StructInit(s) = expr else {
            return depths;
        };
        if !s.name.starts_with("Closure_") {
            return depths;
        }
        for (_, field) in &s.fields {
            let id = match field {
                Expr::Identifier(id) => id,
                Expr::Borrow(b) => match &*b.expr {
                    Expr::Identifier(id) => id,
                    _ => continue,
                },
                _ => continue,
            };
            depths.insert(id.name.clone(), self.holder_scope_depth(id.name.as_ref()));
        }
        depths
    }

    /// `let name = expr`: when `expr` is a view, record that `name` borrows each tensor it
    /// may point into, mutably when `name` is declared `mut`. A closure that uses a view
    /// borrows what the view borrows, for as long as the closure is used. `pre_view` and
    /// `capture_depths` are computed before `self.insert` so same-name bindings resolve their
    /// source to the outer variable.
    pub(crate) fn bind_view(
        &mut self,
        name: &str,
        is_mut: bool,
        expr: &Expr,
        pre_view: Option<View>,
        capture_depths: &HashMap<crate::symbol::Symbol, usize>,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let current_depth = self.scopes.len();
        let prev_view = self.borrow.views.remove(&(name.into(), current_depth));
        if let Expr::StructInit(s) = expr {
            if s.name.starts_with("Closure_") {
                for (_, field) in &s.fields {
                    let (id, by_value) = match field {
                        Expr::Identifier(id) => (id, true),
                        Expr::Borrow(b) => match &*b.expr {
                            Expr::Identifier(id) => (id, false),
                            _ => continue,
                        },
                        _ => continue,
                    };
                    let from_depth = capture_depths
                        .get(&id.name)
                        .copied()
                        .unwrap_or_else(|| self.holder_scope_depth(id.name.as_ref()));
                    // A captured reference: the closure holds what it borrows.
                    self.copy_borrows_tracked(id.name.as_ref(), from_depth, name, current_depth);
                    if !by_value {
                        continue;
                    }
                    let view = if id.name.as_ref() == name && from_depth == current_depth {
                        prev_view.clone()
                    } else {
                        self.borrow
                            .views
                            .get(&(id.name.clone(), from_depth))
                            .cloned()
                    };
                    let Some(view) = view else {
                        continue;
                    };
                    let view_is_mut = self
                        .borrow
                        .mutable_vars
                        .get(from_depth.saturating_sub(1))
                        .is_some_and(|m| m.contains(id.name.as_ref()));
                    self.borrow_for_view(name, &view, view_is_mut, span);
                }
                return;
            }
        }
        let Some(view) = pre_view else {
            self.borrow.view_owners_by_let.remove(span);
            return;
        };
        let owners = view
            .owners
            .iter()
            .map(|(owner, _, _)| owner.clone())
            .collect();
        self.borrow.view_owners_by_let.insert(*span, owners);
        if let Some(RefProvenance::Local(depth)) = view.provenance {
            if depth > self.current_scope_depth() {
                self.report_block_escape(name, depth, span);
            }
        }
        for (owner, owner_depth, _) in &view.owners {
            let owner_ty = self
                .scopes
                .get(owner_depth.saturating_sub(1))
                .and_then(|s| s.get(owner.as_str()))
                .map(|(t, _)| t);
            let through_reference = owner_ty.is_some_and(Self::is_ref_type);
            let owner_is_mut = self
                .borrow
                .mutable_vars
                .get(owner_depth.saturating_sub(1))
                .is_some_and(|m| m.contains(owner.as_str()));
            if is_mut && !through_reference && owner_ty.is_some() {
                self.changed_vars.insert(owner.to_string());
                if !owner_is_mut {
                    self.report_read_only(owner, "a view of it cannot be declared `mut`", span);
                }
            }
        }
        self.borrow_for_view(name, &view, is_mut, span);
        self.borrow.views.insert((name.into(), current_depth), view);
    }

    /// Record that `borrower` borrows each tensor `view` may point into.
    fn borrow_for_view(
        &mut self,
        borrower: &str,
        view: &View,
        is_mut: bool,
        span: &crate::syntax::Span,
    ) {
        for (owner, owner_depth, path) in &view.owners {
            self.check_borrow_conflicts_at(owner, *owner_depth, path, is_mut, span);
        }
        for (owner, owner_depth, path) in view.owners.iter().chain(&view.behind) {
            self.borrow.record(
                owner,
                *owner_depth,
                BorrowRecord {
                    carried_from: None,
                    is_mut,
                    scope_depth: self.scopes.len(),
                    borrower_name: Some(borrower.to_string()),
                    path: path.clone(),
                },
            );
            if is_mut {
                self.consteval_forget(owner);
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

    /// `tensor_view_1d(..)` or `tensor_view_2d(..)`, or a variable bound to one.
    fn is_foreign_view(&self, expr: &Expr) -> bool {
        match crate::syntax::expr::bare_unsafe_value(expr) {
            Expr::Identifier(id) => self.borrow.foreign_views.contains_key(&id.name),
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
}
