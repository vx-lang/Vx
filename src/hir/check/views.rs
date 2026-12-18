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
use crate::hir::places;

/// What a view borrows: each tensor it may point into, with the path inside it, and where
/// those tensors live (`None` when the checker cannot tell). A view chosen by an `if` or a
/// `match` may point into any of several tensors.
#[derive(Clone)]
pub(crate) struct View {
    pub(crate) owners: Vec<(String, Vec<String>)>,
    /// The tensors behind a reference among `owners`: `q` for `rq[1]` with `rq = &q`. The
    /// view keeps them borrowed too, but conflicts are checked on the reference, which
    /// already holds its own borrow of them.
    pub(crate) behind: Vec<(String, Vec<String>)>,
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
            joined.repeats |= v.repeats;
            joined.through_shared = joined.through_shared.or(v.through_shared);
        }
        Some(joined)
    }
}

/// View and broadcast facts captured from the tail of an `if`, `match`, or `unsafe` block while
/// its branch scopes are still open.
#[derive(Clone, Default)]
pub(crate) struct ExprTailSummary {
    pub(crate) view: Option<View>,
    pub(crate) broadcasts: Vec<Vec<String>>,
    pub(crate) repeats: bool,
}

impl<'a> TypeChecker<'a> {
    pub(crate) fn view_for(&self, name: &str) -> Option<&View> {
        let scope = self.scope_of(name)?;
        self.borrow.views[scope].get(name)
    }

    pub(crate) fn set_view(&mut self, name: &str, view: View) {
        if let Some(scope) = self.scope_of(name) {
            self.borrow.views[scope].insert(name.into(), view);
        }
    }

    pub(crate) fn remove_view(&mut self, name: &str) {
        if let Some(scope) = self.scope_of(name) {
            self.borrow.views[scope].remove(name);
        }
    }

    pub(crate) fn capture_expr_tail(&self, expr: &Expr, ty: &Type, summary: &mut ExprTailSummary) {
        if self.speculating {
            return;
        }
        if let Some(v) = self.view_of(expr, ty) {
            summary.view = match summary.view.take() {
                Some(prev) => View::join(vec![prev, v]),
                None => Some(v),
            };
        }
        for field in self.expr_broadcast_fields(expr) {
            if field.is_empty() {
                summary.repeats = true;
            }
            if !summary.broadcasts.contains(&field) {
                summary.broadcasts.push(field);
            }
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
            let extend = |list: &[(String, Vec<String>)]| {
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
            let repeats = self.is_broadcast_place(&root, &path);
            let behind = self
                .borrow
                .borrowed_by(&root)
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
                owners: vec![(root, owner_path)],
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
        let repeats = self.is_broadcast_place(&root, &path);
        let mut owner_path = path;
        if repeats {
            places::collapse_indices(&mut owner_path);
        }
        View {
            owners: vec![(root, owner_path)],
            behind: Vec::new(),
            provenance,
            repeats,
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
                    if let Some(view) = self.view_for(id.name.as_ref()).cloned() {
                        let view_is_mut = self.is_mutable(id.name.as_ref());
                        for (owner, path) in &view.owners {
                            self.check_borrow_conflicts(owner, path, view_is_mut, span);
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
                let through_reference = matches!(
                    self.lookup(owner).map(|(t, _)| t),
                    Some(t) if Self::is_ref_type(t)
                );
                if is_mut && !through_reference && self.lookup(owner).is_some() {
                    self.changed_vars.insert(owner.to_string());
                    if !self.is_mutable(owner) {
                        self.report_read_only(owner, "a view of it cannot be declared `mut`", span);
                    }
                }
            }
        }
        for (owner, path) in &view.owners {
            self.check_borrow_conflicts(owner, path, is_mut, span);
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
        self.remove_view(name);
        let declared = (name.to_string(), self.scope_depth_of(name));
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
                    self.copy_borrows_tracked(id.name.as_ref(), name, self.scopes.len());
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
        let owners = view.owners.iter().map(|(owner, _)| owner.clone()).collect();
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
        self.set_view(name, view);
    }

    /// Record that `borrower` borrows each tensor `view` may point into.
    fn borrow_for_view(&mut self, borrower: &str, view: &View, is_mut: bool) {
        for (owner, path) in view.owners.iter().chain(&view.behind) {
            if owner == borrower {
                continue;
            }
            self.borrow.record(
                owner,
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

    /// Does `root` at `path` reach a broadcast view or broadcast reference in its current scope?
    /// A broadcast repeats elements, so different indices on that place can alias.
    pub(crate) fn is_broadcast_place(&self, root: &str, path: &[String]) -> bool {
        let Some(scope) = self.scope_of(root) else {
            return false;
        };
        self.borrow.broadcast_places[scope]
            .iter()
            .any(|(name, prefix)| name == root && path.starts_with(prefix))
    }

    /// Collect field paths inside `expr` that produce or hold a broadcast view or reference.
    pub(crate) fn expr_broadcast_fields(&self, expr: &Expr) -> Vec<Vec<String>> {
        fn tail(stmts: &[Statement]) -> Option<&Expr> {
            match stmts.last() {
                Some(Statement::ExprStmt(e)) if !e.has_semi => Some(&e.expr),
                _ => None,
            }
        }
        fn walk(
            checker: &TypeChecker<'_>,
            expr: &Expr,
            prefix: &mut Vec<String>,
            out: &mut Vec<Vec<String>>,
        ) {
            match expr {
                Expr::MethodCall(mc) if mc.method_name.as_ref() == "broadcast" => {
                    out.push(prefix.clone());
                }
                Expr::MethodCall(mc)
                    if mc.method_name.as_ref() == "reshape" && !mc.is_padding_reshape() =>
                {
                    walk(checker, &mc.base, prefix, out);
                }
                Expr::Borrow(b) => walk(checker, &b.expr, prefix, out),
                Expr::Dereference(d) => walk(checker, &d.expr, prefix, out),
                Expr::Identifier(_) | Expr::IndexAccess(_) | Expr::MemberAccess(_) => {
                    let Some((root, path)) = TypeChecker::extract_base_and_path(expr) else {
                        match expr {
                            Expr::IndexAccess(ix) => walk(checker, &ix.base, prefix, out),
                            Expr::MemberAccess(m) => walk(checker, &m.base, prefix, out),
                            _ => {}
                        }
                        return;
                    };
                    let Some(scope) = checker.scope_of(&root) else {
                        return;
                    };
                    for (name, field_path) in &checker.borrow.broadcast_places[scope] {
                        if name != &root {
                            continue;
                        }
                        if path.starts_with(field_path) {
                            out.push(prefix.clone());
                        } else if field_path.starts_with(&path) {
                            let mut combined = prefix.clone();
                            combined.extend(field_path[path.len()..].iter().cloned());
                            out.push(combined);
                        }
                    }
                }
                Expr::StructInit(s) => {
                    for (field, val) in &s.fields {
                        prefix.push(field.to_string());
                        walk(checker, val, prefix, out);
                        prefix.pop();
                    }
                }
                Expr::If(i) => {
                    if let Some(summary) = checker.borrow.expr_tails.get(&i.span) {
                        for f in &summary.broadcasts {
                            let mut combined = prefix.clone();
                            combined.extend(f.iter().cloned());
                            out.push(combined);
                        }
                        return;
                    }
                    if let Some(e) = tail(&i.then_block) {
                        walk(checker, e, prefix, out);
                    }
                    if let Some(e) = i.else_block.as_deref().and_then(tail) {
                        walk(checker, e, prefix, out);
                    }
                }
                Expr::Match(m) => {
                    if let Some(summary) = checker.borrow.expr_tails.get(&m.span) {
                        for f in &summary.broadcasts {
                            let mut combined = prefix.clone();
                            combined.extend(f.iter().cloned());
                            out.push(combined);
                        }
                        return;
                    }
                    for arm in &m.arms {
                        if let Some(e) = tail(&arm.body) {
                            walk(checker, e, prefix, out);
                        }
                    }
                }
                Expr::UnsafeBlock(u) => {
                    if let Some(summary) = checker.borrow.expr_tails.get(&u.span) {
                        for f in &summary.broadcasts {
                            let mut combined = prefix.clone();
                            combined.extend(f.iter().cloned());
                            out.push(combined);
                        }
                        return;
                    }
                    if let Some(e) = u.ret.as_deref().or_else(|| tail(&u.stmts)) {
                        walk(checker, e, prefix, out);
                    }
                }
                _ => {}
            }
        }
        let mut prefix = Vec::new();
        let mut out = Vec::new();
        walk(self, expr, &mut prefix, &mut out);
        out
    }

    pub(crate) fn record_broadcast_places(&mut self, name: &str, fields: Vec<Vec<String>>) {
        if self.speculating {
            return;
        }
        if let Some(scope) = self.scope_of(name) {
            self.borrow.broadcast_places[scope].retain(|(var, _)| var != name);
        }
        self.add_broadcast_places(name, &[], fields);
    }

    pub(crate) fn add_broadcast_places(
        &mut self,
        root: &str,
        prefix: &[String],
        fields: Vec<Vec<String>>,
    ) {
        if self.speculating {
            return;
        }
        if let Some(scope) = self.scope_of(root) {
            for field_path in fields {
                let mut combined = prefix.to_vec();
                combined.extend(field_path);
                self.borrow.broadcast_places[scope].insert((root.to_string(), combined));
            }
        }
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
            Expr::Identifier(id) => self.view_for(id.name.as_ref()).is_some_and(|v| v.repeats),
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
            let repeats = self.view_for(name.as_ref()).is_some_and(|v| v.repeats);
            if !repeats || !matches!(ty, Type::Tensor(..)) {
                continue;
            }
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
                    "this closure captures `{name}`, which is a broadcast or a view made from \
                     one. A closure needs the elements of a tensor that it captures in one \
                     block of memory. A broadcast repeats its elements and does not copy them. \
                     Capture a copy, made with `.clone()`"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
            );
        }
    }

    /// E4019 when `place`, which `what` changes, is a broadcast or a view made from one. An
    /// element of a broadcast shows at many indexes, so a write would change all of them.
    pub(crate) fn check_broadcast_not_written(
        &mut self,
        place: &Expr,
        what: &str,
        span: &crate::syntax::Span,
    ) {
        if self.speculating || !self.repeats(place) {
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
