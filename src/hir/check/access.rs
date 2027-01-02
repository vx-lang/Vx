//===- check submodule - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// One expression family's type checks, split out of the former 5000-line `hir/expr.rs` along the
// `check_expr_type_flag` dispatch seam. An additional
// `impl TypeChecker` block; moves only, zero logic change. Reaches the shared types and helpers via
// `use super::super::*`, exactly as `expr.rs` uses `use super::*`.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::hir::env::Use;
use std::collections::{HashMap, HashSet};

/// The most passes of one loop that the compiler unrolls for a register tensor.
const MAX_UNROLLED_PASSES: i64 = 1024;

pub(crate) const MAX_TYPE_RECURSION_DEPTH: usize = 32;

impl<'a> TypeChecker<'a> {
    /// The lane that `v[i]` reads, when `i` is a whole number written in the program.
    fn lane_index(idx: &Expr) -> Option<usize> {
        match idx {
            Expr::Number(n) => n.value.as_ref().parse::<usize>().ok(),
            _ => None,
        }
    }

    /// Whether a type opts out of being moved by implementing `Copy`.
    ///
    /// `Copy` is an ordinary marker trait -- a trait with no methods -- rather than
    /// anything the compiler knows by name beyond this lookup, so `impl Copy for Ordering {}`
    /// is the whole declaration. That it is opt-in is what keeps it away from placement: a
    /// tensor, a `Pinned<T, Topology>` and a device buffer are linear because moving them is
    /// the discipline, and none of them can declare itself `Copy`, so they stay linear with
    /// no special case. Duplicating placed data is still an explicit `transfer`.
    pub(crate) fn is_copy(&mut self, ty: &Type) -> bool {
        // The built-in kinds that are `Copy` whatever impls exist, as in Rust: numbers and
        // `bool`, vectors of them, shared references, raw pointers and functions.
        match ty {
            Type::Scalar(e) | Type::Simd(e, _) if !matches!(e, ElementType::Generic(_)) => {
                return true
            }
            Type::Borrow { is_mut: false, .. } | Type::Pointer(..) | Type::Function(..) => {
                return true;
            }
            _ => {}
        }
        let Some(impls) = self.env.impls.get("Copy") else {
            return false;
        };
        let impls: Vec<&crate::syntax::decl::ImplBlock> = impls.clone();
        let targets: Vec<Type> = impls.iter().map(|ib| ib.target_type.clone()).collect();
        // Compared by nominal name rather than by unifying the two types. `impl Copy for
        // Ordering` records its target as a *struct*, because when the impl header is parsed
        // there is nothing yet to say whether `Ordering` names a struct or an enum, and
        // unification keeps those apart. Every other way of reaching a declaration has the
        // same shape, so the name is the part that is reliable here.
        let nominal = |t: &Type| match t {
            Type::Struct(name, _) | Type::Enum(name, _) => Some(name.clone()),
            _ => None,
        };
        if let Some(name) = nominal(ty) {
            return targets
                .iter()
                .any(|target| nominal(target).is_some_and(|t| t == name));
        }
        // `impl<T : Copy> Copy for Option<T>`: `Option<i32>` is copyable, `Option<Noisy>` is
        // not, since the bound on `T` has to hold too.
        impls.iter().any(|ib| {
            let mut mapping = HashMap::new();
            if !self.unify_types(&ib.target_type, ty, &mut mapping) {
                return false;
            }
            ib.generics.iter().all(|g| match g {
                crate::syntax::decl::GenericParam::Type { name, bounds }
                    if bounds.iter().any(|b| b.trait_name.as_ref() == "Copy") =>
                {
                    mapping.get(name).cloned().is_none_or(|t| self.is_copy(&t))
                }
                _ => true,
            })
        })
    }

    /// The value of the `const` `decl` as a literal of its declared type, placed at `span`.
    /// A literal initializer is used as written, so a `u64` past `i64` and a float's digits
    /// survive. Anything else is evaluated while compiling, in `i64` or `f64`, with the other
    /// `const`s' values in scope. When `report` is set, answers `None` with E3044 for a value
    /// that does not fit or cannot be worked out. The whole-program pass reports once per
    /// `const`; a use substitutes the value without reporting again.
    pub(crate) fn const_literal(
        &mut self,
        decl: &crate::syntax::ConstDecl,
        span: &Span,
        report: bool,
    ) -> Option<Expr> {
        let report = |checker: &mut Self, why: &str| {
            if report && !checker.speculating {
                checker.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3044,
                    format!("const '{}' {}", decl.name, why),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&decl.span)),
                );
            }
            None
        };
        let elem = match &decl.ty {
            Type::Scalar(elem) => elem.clone(),
            _ => return report(self, "must have a number or bool type"),
        };
        let is_float = matches!(
            elem,
            ElementType::F16 | ElementType::BF16 | ElementType::F32 | ElementType::F64
        );
        // A bare literal, or a unary minus on a literal (`-129`), is returned as written.
        // Without a range check here, a value that does not fit crashed later in the flat
        // emitter instead of getting one E3044 at the declaration. `-129` is a negation of
        // `129`, not an `Expr::Number`, so both forms are checked.
        let literal = match &decl.expr {
            Expr::Number(n) => Some((false, n)),
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => match &*u.expr {
                Expr::Number(n) => Some((true, n)),
                _ => None,
            },
            _ => None,
        };
        if let Some((negative, n)) = literal {
            let float_literal = crate::parser::expr::is_float_literal_spelling(&n.value);
            if (n.ty.is_some() && n.ty.as_ref() != Some(&elem)) || (float_literal && !is_float) {
                return report(self, "has a value whose type differs from the declared one");
            }
            if !float_literal && !is_float {
                let value = if negative {
                    format!("-{}", n.value)
                } else {
                    n.value.to_string()
                };
                if elem.accepts_integer_literal(&value) == Some(false) {
                    return report(self, "has a value that does not fit its declared type");
                }
            }
            let value = if negative {
                format!("-{}", n.value).into()
            } else {
                n.value.clone()
            };
            return Some(Expr::Number(NumberExpr {
                written: None,
                value,
                ty: Some(elem),
                span: *span,
            }));
        }
        let mut visiting = vec![decl.name.clone()];
        let value = match self.const_value(&Self::typed_const_expr(decl), &mut visiting) {
            Some(value) => value,
            // Worked out in 64 bits, a value that its own type cannot hold.
            None if self
                .const_value(&decl.expr, &mut vec![decl.name.clone()])
                .is_some() =>
            {
                return report(self, "has a value that does not fit its declared type");
            }
            None => {
                return report(
                    self,
                    "has no value known while compiling: write a literal, or arithmetic on \
                     literals and other consts",
                );
            }
        };
        match (value, elem == ElementType::Bool) {
            (Value::Bool(b), true) => Some(Expr::Identifier(IdentifierExpr {
                local: None,
                name: if b { "true".into() } else { "false".into() },
                span: *span,
            })),
            (Value::Int(i), false) => Some(Expr::Number(NumberExpr {
                written: None,
                value: i.to_string().into(),
                ty: Some(elem),
                span: *span,
            })),
            (Value::Number(f), false) if is_float && f.is_finite() => {
                Some(Expr::Number(NumberExpr {
                    written: None,
                    value: f.to_string().into(),
                    ty: Some(elem),
                    span: *span,
                }))
            }
            _ => report(self, "has a value that does not fit its declared type"),
        }
    }

    /// The expression of `decl`, with its declared type on each number and arithmetic operation
    /// that has none, so that the arithmetic is done at that type.
    fn typed_const_expr(decl: &crate::syntax::ConstDecl) -> Expr {
        fn give(expr: &mut Expr, elem: &ElementType) {
            match expr {
                Expr::BinaryOp(op) => {
                    op.operand_ty.get_or_insert_with(|| elem.clone());
                    give(&mut op.lhs, elem);
                    give(&mut op.rhs, elem);
                }
                Expr::UnaryOp(op) => give(&mut op.expr, elem),
                Expr::Number(n) => {
                    n.ty.get_or_insert_with(|| elem.clone());
                }
                _ => {}
            }
        }
        let mut expr = decl.expr.clone();
        if let Type::Scalar(elem) = &decl.ty {
            if *elem != ElementType::Bool {
                give(&mut expr, elem);
            }
        }
        expr
    }

    /// `expr` evaluated while compiling, with the values of the `const`s it names. `visiting`
    /// holds the `const`s being evaluated, so one defined through itself has no value.
    fn const_value(&self, expr: &Expr, visiting: &mut Vec<crate::symbol::Symbol>) -> Option<Value> {
        let mut env = HashMap::new();
        let mut names = Vec::new();
        Self::collect_identifiers(expr, &mut names);
        for name in names {
            if visiting.contains(&name) {
                return None;
            }
            if let Some(decl) = self.env.consts.get(&name).copied() {
                visiting.push(name.clone());
                let value = self.const_value(&Self::typed_const_expr(decl), visiting);
                visiting.pop();
                env.insert(name, value?);
            }
        }
        self.eval_expr(expr, &env)
    }

    /// The value of the module `const` `name` where a type uses it: an integer `const` that no
    /// local of the same name hides.
    pub(crate) fn const_int(&self, name: &crate::symbol::Symbol) -> Option<i64> {
        if self.has_a_variable_named(name.as_ref()) {
            return None;
        }
        let decl = self.env.consts.get(name).copied()?;
        if !matches!(&decl.ty, Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool)
            || !matches!(crate::registry::ConstTable::from_decl(decl), Ok(None))
        {
            return None;
        }
        match self.const_value(&Self::typed_const_expr(decl), &mut vec![name.clone()])? {
            Value::Int(i) => Some(i),
            _ => None,
        }
    }

    /// The element `index` of the module `const` table `name` of whole numbers, as a literal of
    /// its type. `None` for a table of floats and for an index past its end.
    pub(crate) fn module_const_element(
        &self,
        name: &crate::symbol::Symbol,
        index: i128,
    ) -> Option<Expr> {
        let decl = self.env.consts.get(name).copied()?;
        let table = crate::registry::ConstTable::from_decl(decl).ok()??;
        let bits = table.elem.int_bits()?;
        let text = table.values.get(usize::try_from(index).ok()?)?;
        let mut value = text.parse::<i128>().ok()?;
        // The table writes an unsigned value past the signed range as the negative number with
        // the same bits.
        if value < 0 && !table.elem.is_signed_int() {
            value += 1i128 << bits;
        }
        Some(Expr::Number(NumberExpr {
            value: value.to_string().into(),
            ty: Some(table.elem.clone()),
            span: Span::default(),
            written: None,
        }))
    }

    /// The value of the module `const` `name`, an integer or a `bool`, as a literal of its type.
    /// Unlike in `const_int`, a local variable with the name does not hide the `const`.
    pub(crate) fn module_const_literal(&self, name: &crate::symbol::Symbol) -> Option<Expr> {
        let decl = self.env.consts.get(name).copied()?;
        let Type::Scalar(elem) = &decl.ty else {
            return None;
        };
        if !matches!(crate::registry::ConstTable::from_decl(decl), Ok(None)) {
            return None;
        }
        match self.const_value(&Self::typed_const_expr(decl), &mut vec![name.clone()])? {
            Value::Int(i) if elem.int_bits().is_some() && *elem != ElementType::Bool => {
                Some(Expr::Number(NumberExpr {
                    value: i.to_string().into(),
                    ty: Some(elem.clone()),
                    span: Span::default(),
                    written: None,
                }))
            }
            Value::Bool(b) if *elem == ElementType::Bool => Some(Expr::Identifier(
                IdentifierExpr::new(b.to_string().into(), Span::default()),
            )),
            _ => None,
        }
    }

    /// Add to `env` the module `const`s `expr` names that `env` does not already hold.
    pub(crate) fn add_const_ints(
        &self,
        expr: &Expr,
        env: &mut HashMap<crate::symbol::Symbol, Value>,
    ) {
        let mut names = Vec::new();
        Self::collect_identifiers(expr, &mut names);
        for name in names {
            if let std::collections::hash_map::Entry::Vacant(slot) = env.entry(name) {
                if let Some(v) = self.const_int(slot.key()) {
                    slot.insert(Value::Int(v));
                }
            }
        }
    }

    /// Write each extent of `ty` that is a module `const`, or arithmetic on numbers and such
    /// `const`s, as its value. `fold_const_extents` does this for signatures before checking; a
    /// type written in a function body is folded here, where the local names are known, and
    /// so is `[R * C]` once a generic instance has put numbers in place of `R` and `C`.
    pub(crate) fn fold_extents(&self, ty: &mut Type) {
        match ty {
            Type::Tensor(_, dims, _) => {
                for dim in dims {
                    if let Dim::Static(e) = dim {
                        if let Some(v) = self.extent_value(e) {
                            *e = extent_literal(v, e.span());
                        }
                    }
                }
            }
            Type::Pointer(inner, ..)
            | Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => self.fold_extents(inner),
            Type::GenericInstance(base, args) => {
                self.fold_extents(base);
                for arg in args {
                    self.fold_extents(arg);
                }
            }
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                for p in params {
                    self.fold_extents(p);
                }
                self.fold_extents(ret);
            }
            _ => {}
        }
    }

    /// The value of an extent that is not yet a number, when it is a whole number of at least
    /// zero worked out from numbers and module `const`s alone. A local stays a name.
    pub(crate) fn extent_value(&self, e: &Expr) -> Option<i64> {
        if matches!(e, Expr::Number(_)) {
            return None;
        }
        let mut env = HashMap::new();
        self.add_const_ints(e, &mut env);
        match self.eval_expr(e, &env)? {
            Value::Int(i) if i >= 0 => Some(i),
            _ => None,
        }
    }

    /// Every identifier `expr` mentions, for `const_value`.
    fn collect_identifiers(expr: &Expr, out: &mut Vec<crate::symbol::Symbol>) {
        match expr {
            Expr::Identifier(id) => out.push(id.name.clone()),
            Expr::BinaryOp(b) => {
                Self::collect_identifiers(&b.lhs, out);
                Self::collect_identifiers(&b.rhs, out);
            }
            Expr::UnaryOp(u) => Self::collect_identifiers(&u.expr, out),
            Expr::AsCast(c) => Self::collect_identifiers(&c.expr, out),
            _ => {}
        }
    }

    /// E6003: `what`, of type `ty` on `top`, lives where the active topology cannot see it, and
    /// a transfer of `cost` would bring it here. The message names the memory, what the active
    /// topology sees, and the transfer to write.
    fn report_needs_transfer(
        &mut self,
        what: &str,
        ty: &Type,
        top: &Topology,
        cost: u32,
        span: &crate::syntax::Span,
    ) {
        let src = self.value_memory_space(ty, top);
        let dst = self
            .transfer_cost_graph
            .default_memory_for(&self.active_topology);
        let visible = self
            .transfer_cost_graph
            .descriptor(&self.active_topology.kind())
            .map(|d| {
                d.visibility
                    .iter()
                    .map(|s| s.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E6003,
            format!(
                "'{}' lives in {} but {} sees only [{}]; insert an explicit transfer to {} \
                 (cost {} on the declared path)",
                what,
                src.name(),
                self.active_topology.display_name(),
                visible,
                dst.name(),
                cost
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Run `check` on an expression whose whole value is moved. When it is a name, the name
    /// is marked, so a placed tensor there is allowed where its memory is not visible.
    pub(crate) fn check_whole_value<R>(
        &mut self,
        expr: &mut Expr,
        check: impl FnOnce(&mut Self, &mut Expr) -> R,
    ) -> R {
        let name = matches!(expr, Expr::Identifier(_)).then(|| expr.span());
        let old = std::mem::replace(&mut self.whole_value_name, name);
        let result = check(self, expr);
        self.whole_value_name = old;
        result
    }

    /// The pass that numbered the locals found that `name` at `span` is the local `local`. The
    /// scopes here must find the same variable. Only the read of an extent can name its parameter
    /// while a later `let` hides the name: the parameter must still be in an open scope.
    fn assert_same_local(&self, name: &str, local: crate::syntax::LocalId, span: Span) {
        let found = self.scopes.iter().rev().find_map(|s| s.get(name));
        let extent_read = (self.extent_homes.values())
            .any(|home| home.tensor.local == Some(local) && home.tensor.name.as_ref() == name);
        let in_scope = || {
            (self.scopes.iter()).any(|s| s.get(name).is_some_and(|v| v.of_local(local).is_some()))
        };
        if extent_read && in_scope() {
            return;
        }
        match found.map(|v| v.local) {
            Some(have) => assert_eq!(
                have, local,
                "`{name}` at {span:?} is local {local:?}, but the checker's scopes find {have:?}"
            ),
            None => panic!("`{name}` at {span:?} is local {local:?}, but no scope declares it"),
        }
    }

    pub(crate) fn check_identifier_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        match expr {
            Expr::Identifier(id) => {
                let name = id.name.clone();
                let span = id.span;
                // Only the identifier a field access starts from is its base.
                let field_base = std::mem::take(&mut self.checking_field_base);

                if name.as_ref() == "true" || name.as_ref() == "false" {
                    return Type::Scalar(ElementType::Bool);
                }
                if let Some(ty) = self.check_extent_name_read(id) {
                    return ty;
                }
                // A probe that drops its errors can type a name outside the scope that declares it.
                if self.kept_from_probe.is_none() {
                    match id.local {
                        Some(local) => self.assert_same_local(&name, local, span),
                        // A use with no ID is a function or a constant. Each pass that adds a
                        // use of a variable gives it the variable's ID.
                        None => crate::hir::env::assert_names_no_variable(&self.scopes, id),
                    }
                }

                // Track variable usage for W1001/W1009 diagnostics
                if let Some(local) = id.local {
                    self.used_vars.insert(local);
                }
                self.note_task_use(id, &span);

                if !self.borrow.skip_borrow_check && !self.speculating {
                    // `m = &mut y` does not change what `&mut *m` borrowed.
                    let writes_whole_variable =
                        self.checking_assign_lhs && self.whole_value_name == Some(span);
                    // NLL: a borrow whose borrower is dead past this access no longer conflicts, so a
                    // semantically dead `&mut x` does not spuriously block reading `x` (#276). `live_borrows`
                    // sweeps first; the `!self.speculating` gate keeps speculative checks from mutating borrow state.
                    let base = self.borrowed_var_of_use(id);
                    for b in &self.borrow.live_borrows(&base).to_vec() {
                        // Atomic operations of two tasks do not conflict.
                        if self.tasks.atomic_operand && crate::hir::check::tasks::is_atomic_hold(b)
                        {
                            continue;
                        }
                        if writes_whole_variable && b.through_reference {
                            continue;
                        }
                        // A part of the value of a `let`, or an argument after a raw-pointer
                        // argument, may read what an earlier part borrows, but not write it.
                        let read_of_a_reserved_place = !self.checking_assign_lhs
                            && (self.borrow.held_by_pending_let(b)
                                || self.borrow.is_pointer_argument(&base, b));
                        if b.is_mut && !read_of_a_reserved_place {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E4002,
                                format!(
                                    "Cannot access '{}' because it is mutably borrowed.{}",
                                    name,
                                    self.held_by_note(b, &base)
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                            );
                            break;
                        }
                    }
                    if self.tasks.atomic_operand {
                        self.check_atomic_change_through(id);
                    }
                }
                let lookup_res = (self.local_with_depth(id))
                    .and_then(|_| self.lookup_local(id))
                    .cloned();

                let found = (self.local_with_depth(id)).map(|(l, ty, d)| (l, ty.clone(), d));
                if let Some((local, ty, depth)) = found {
                    // If we are inside a closure and the variable is defined outside of it,
                    // we must capture it in all closures between the definition and usage.
                    for (i, closure_depth) in self.mono.closure_depths.iter().enumerate() {
                        if depth < *closure_depth {
                            self.mono.closure_captures_stack[i]
                                .insert(local, (name.clone(), ty.clone()));
                        }
                    }
                    // The use is in the body of the innermost closure.
                    if self.mono.closure_depths.last().is_some_and(|&d| depth < d) {
                        if let Some(uses) = self.mono.closure_capture_uses.last_mut() {
                            uses.push((name.clone(), span));
                        }
                    }
                }
                // The moved check comes first now. A moved variable keeps its binding, so
                // the lookup succeeds and testing that first would let the use through.
                // A field moved out leaves the rest of the variable usable, but not the whole.
                let moved_field = (!field_base).then(|| self.moved_field(id, &[])).flatten();
                if let Some(field) = moved_field {
                    let field = crate::hir::places::display_dotted(&field);
                    if !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4001,
                            format!(
                                "`{name}` is used whole, but `{field}` was moved out of it; use \
                                 its other fields, or give `{field}` a value again first"
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                        );
                    }
                    return Type::Unknown;
                }
                // A closure that runs once is only called, and a call does not come here.
                if let (Some((Type::Struct(closure, _), _)), false) =
                    (&lookup_res, self.speculating)
                {
                    if let Some(moved) = self.mono.closures_that_run_once.get(closure).cloned() {
                        if !self.is_moved_use(id) {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E4017,
                                format!(
                                    "`{name}` moves `{moved}`, a value that it captures, so it \
                                     can run only once. Call `{name}`, and do not copy, return \
                                     or pass it"
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                            );
                        }
                    }
                }
                if self.is_moved_use(id) {
                    if !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4001,
                            format!("Use of moved or consumed linear variable: {}", name),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                        );
                    }
                    // Poison the result rather than lying that it's an f32 tensor: the
                    // diagnostic above already fails compilation, and `Unknown` unifies with
                    // anything so it does not spawn cascade errors downstream.
                    return Type::Unknown;
                } else if lookup_res.is_none() {
                    // A top-level `const`: the name is replaced by its value, a literal of the
                    // declared type, which is then checked like any other literal.
                    if let Some(decl) = self.env.consts.get(name.as_ref()).copied() {
                        // A table stays a name, read one element at a time from its global.
                        match crate::registry::ConstTable::from_decl(decl) {
                            Ok(None) => {}
                            Ok(Some(_)) if self.indexed_name.as_ref() == Some(&name) => {
                                return decl.ty.clone();
                            }
                            Ok(Some(_)) => {
                                if !self.speculating {
                                    self.errors.error_with_code(
                                        crate::diagnostic::DiagnosticCode::E3044,
                                        format!(
                                            "const '{name}' is a table: read it one number at a \
                                             time, as `{name}[i]`"
                                        ),
                                        Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                                    );
                                }
                                return decl.ty.clone();
                            }
                            Err(why) => {
                                if !self.speculating {
                                    self.errors.error_with_code(
                                        crate::diagnostic::DiagnosticCode::E3044,
                                        format!("const '{name}' {why}"),
                                        Some(crate::diagnostic::SourceSpan::from_ast_span(
                                            &decl.span,
                                        )),
                                    );
                                }
                                return decl.ty.clone();
                            }
                        }
                        return match self.const_literal(decl, &span, false) {
                            Some(literal) => {
                                *expr = literal;
                                self.check_expr_type_flag(expr, consume)
                            }
                            None => decl.ty.clone(),
                        };
                    }
                    // A `const` of a library that the program links through its `.vxlib`. The
                    // interface holds the value of a `pub` one. A local of the same name comes
                    // first, so the level is checked here.
                    if let Some(c) = self.worker.global.registry.consts.get(name.as_ref()) {
                        if c.level.visibility != crate::gid::Visibility::Public {
                            if !self.speculating {
                                let message = crate::hir::decl_check::linked_item_message(
                                    name.as_ref(),
                                    "const",
                                    c.level.visibility,
                                    c.level.file.as_ref(),
                                );
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E5005,
                                    message,
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                                );
                            }
                            return Type::Scalar(c.ty.clone());
                        }
                        if let Ok(value) = &c.value {
                            *expr = match c.ty {
                                ElementType::Bool => Expr::Identifier(IdentifierExpr {
                                    local: None,
                                    name: value.clone(),
                                    span,
                                }),
                                _ => Expr::Number(NumberExpr {
                                    written: None,
                                    value: value.clone(),
                                    ty: Some(c.ty.clone()),
                                    span,
                                }),
                            };
                            return self.check_expr_type_flag(expr, consume);
                        }
                    }
                    if name.as_ref() == "main" {
                        self.refuse_a_use_of_main(&span);
                        return Type::Unknown;
                    }
                    if let Some(place) = self.place_of_function(name.as_ref(), &span) {
                        let shown = name.to_string();
                        self.refuse_a_private_function(&shown, &shown, &place, &span);
                    }
                    self.check_function_value(name.as_ref(), span);
                    self.refuse_a_c_function_with_a_struct_as_a_value(name.as_ref(), span);
                    if let Some((ret_ty, is_unsafe, params, _, _, _)) =
                        self.env.functions.get(name.as_ref())
                    {
                        return Type::Function(
                            params.clone(),
                            Box::new(ret_ty.clone()),
                            *is_unsafe,
                        );
                    }
                    for (func, _) in &self.mono.functions {
                        if func.name.as_ref() == name.as_ref() {
                            let params = func.params.iter().map(|(_, t)| t.clone()).collect();
                            return Type::Function(
                                params,
                                Box::new(func.return_type.clone()),
                                func.is_unsafe,
                            );
                        }
                    }

                    if !self.speculating {
                        // Collect all visible variable names for "did you mean?" suggestion
                        let mut candidate_names: Vec<String> = Vec::new();
                        for scope in &self.scopes {
                            for key in scope.keys() {
                                candidate_names.push(key.to_string());
                            }
                        }
                        for func_name in self.env.functions.keys() {
                            candidate_names.push(func_name.to_string());
                        }
                        let candidates: Vec<&str> =
                            candidate_names.iter().map(|s| s.as_str()).collect();
                        let suggestion = crate::suggest::suggest_name(name.as_ref(), &candidates);

                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E2001,
                            format!("Undefined variable '{}'", name),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                        );
                        if let Some(suggested) = suggestion {
                            if let Some(last_diag) = self.errors.inner.last_mut() {
                                last_diag.notes.push(crate::diagnostic::Note {
                                    message: format!("Did you mean '{}'?", suggested).into(),
                                    span: None,
                                });
                            }
                        }
                    }
                    // An undefined variable has already been reported, so this only needs to
                    // avoid a panic. `Unknown` is the poison type for exactly that (#294) and
                    // suppresses downstream mismatches; claiming f32 instead invents a type the
                    // program never had and turns one root-cause error into a cascade of
                    // mismatches against it.
                    return Type::Unknown;
                }

                match lookup_res {
                    Some((ty, top)) => {
                        // Enforce Topology Boundaries! A reference to a placed tensor is only a
                        // pointer, so naming it reads nothing; indexing and `print` check the
                        // tensor's placement where the data is read.
                        // A scalar that nothing can write goes to a device region by value, as
                        // a launch parameter, so where it lives does not matter. A reference to
                        // it would still point into the memory where it lives.
                        let by_value = matches!(ty, Type::Scalar(_))
                            && !self.is_mutable_use(id)
                            && self.borrowed_name != Some(span);
                        // A move of a placed tensor copies its pointer and its shape, and a
                        // host drop frees it through the runtime. Neither reads an element.
                        let handle_only =
                            ty.placement().is_some() && self.whole_value_name == Some(span);
                        let is_valid = matches!(&ty, Type::Borrow { inner, .. } if inner.placement().is_some())
                            || by_value
                            || handle_only
                            || self.report_host_only_on_a_device(name.as_ref(), &ty, &span)
                            || self.transfer_cost_graph.is_type_accessible(
                                &self.active_topology,
                                &top,
                                &ty,
                            );

                        if !is_valid {
                            let is_pinned_on_host = matches!(ty, Type::Pinned(_, _))
                                && matches!(self.active_topology, Topology::CPU);
                            if !is_pinned_on_host && !self.speculating && !self.allow_cross_topology
                            {
                                let mut implements_transfer = false;
                                if let Some(impl_blocks) = self.env.impls.get("Relocatable") {
                                    for ib in impl_blocks {
                                        if self.unify_types(
                                            &ib.target_type,
                                            &ty,
                                            &mut std::collections::HashMap::new(),
                                        ) {
                                            implements_transfer = true;
                                            break;
                                        }
                                    }
                                }

                                if implements_transfer {
                                    // The type opted into implicit movement (it `impl`s
                                    // `Relocatable`), so we insert the `.relocate()` call for the
                                    // programmer. Surface it: a real data movement happens
                                    // silently at this use site, and the opt-in lives far away at
                                    // the type definition. Report the cost so it isn't a hidden
                                    // performance surprise (explicit-seam policy, "implicit but
                                    // visible"). Write `{name}.relocate()` explicitly to silence.
                                    //
                                    // This trait says a value MAY move implicitly. It does not say
                                    // how bytes move across a hardware edge -- that is
                                    // `impl Transfer<Memory::A, Memory::B> for Topology::X`, which
                                    // is a different question with a different key and a real
                                    // contract behind it (docs/custom_transfer_contract.md). Both
                                    // were spelled `Transfer` until Vx#353; the two names differed
                                    // only by a capital letter, and this one is the unchecked one.
                                    let cost_note = match self.transfer_cost_graph.reachable(
                                        &self.active_topology,
                                        &top,
                                        &ty,
                                    ) {
                                        crate::arch::Reachability::NeedsSeam { cost } => {
                                            format!(" (cost {cost})")
                                        }
                                        _ => String::new(),
                                    };
                                    self.errors.warn(
                                        crate::diagnostic::DiagnosticCode::W1024,
                                        format!(
                                            "implicit transfer of '{}' to {:?} inserted here via its \
                                             `Relocatable` impl{}; write `{}.relocate()` explicitly to silence",
                                            name, self.active_topology, cost_note, name
                                        ),
                                        Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                                    );

                                    let _active_mem = self
                                        .transfer_cost_graph
                                        .default_memory_for(&self.active_topology);
                                    let method_name = crate::symbol::Symbol::from("relocate");
                                    let method_call =
                                        Expr::MethodCall(crate::syntax::expr::MethodCallExpr {
                                            base: Box::new(expr.clone()),
                                            method_name,
                                            type_args: None,
                                            args: vec![],
                                            span,
                                        });
                                    *expr = method_call;

                                    let old_allow = self.allow_cross_topology;
                                    self.allow_cross_topology = true;
                                    let ret_ty = self
                                        .check_a_call_that_can_change_facts(expr, |c, e| {
                                            c.check_methodcall_expr(e, consume)
                                        });
                                    self.allow_cross_topology = old_allow;
                                    return ret_ty;
                                } else {
                                    // USE-NEEDS-SEAM (explicit-seam policy): the value is not
                                    // visible from the active topology and has no `Transfer` impl,
                                    // so point at the fix. Distinguish "a transfer path exists,
                                    // write one" from "no path at all". See the hardware-monad doc.
                                    use crate::arch::Reachability;
                                    let reach = self.transfer_cost_graph.reachable(
                                        &self.active_topology,
                                        &top,
                                        &ty,
                                    );
                                    // An implicit cross-space use is allowed when the value's
                                    // memory space is declared `managed: cached` (hardware-coherent)
                                    // and a path exists (`NeedsSeam`). `explicit`/undeclared spaces
                                    // and truly `Unreachable` ones still require an explicit transfer.
                                    // A topology that can run on another node does not share
                                    // this node's memory, so it gets no such use.
                                    let allowed = matches!(reach, Reachability::NeedsSeam { .. })
                                        && self
                                            .space_is_cached(&self.value_memory_space(&ty, &top))
                                        && !self.topology_offloads(&self.active_topology);
                                    if !allowed {
                                        self.unreadable_reported.insert(span);
                                        match reach {
                                        Reachability::NeedsSeam { cost } => {
                                            // E6003, naming the value's space, the topology's
                                            // visible set, and the costed fix — so a misplaced
                                            // handoff (e.g. an un-transferred KV cache in a
                                            // disaggregated prefill/decode split) is a compile
                                            // error carrying its own remedy (#253).
                                            self.report_needs_transfer(
                                                name.as_ref(),
                                                &ty,
                                                &top,
                                                cost,
                                                &span,
                                            );
                                        }
                                        Reachability::Unreachable => self.errors.push(format!(
                                            "Cross-topology access error: '{}' (type: {}) is \
                                             unreachable from {}: no transfer path exists",
                                            name, ty, self.active_topology.display_name()
                                        )),
                                        // Not visible here by construction; fall back to the plain message.
                                        Reachability::Visible => self.errors.push(format!(
                                            "Cross-topology access error: Variable '{}' belongs to {} \
                                             (type: {}), but accessed from {}",
                                            name, top.display_name(), ty,
                                            self.active_topology.display_name()
                                        )),
                                        }
                                    }
                                }
                            }
                        }
                        if consume
                            && ty.is_linear()
                            && !self.is_copy(&ty)
                            && !self.speculating
                            && !self.refuse_move_behind_ref(id, name.as_ref(), &span)
                        {
                            // `refuse_a_move_of_the_receiver` reports a move of a receiver.
                            let base = self.borrowed_var_of_use(id);
                            let borrowed = self
                                .borrow
                                .live_borrows(&base)
                                .to_vec()
                                .iter()
                                .any(|b| self.borrow.receiver_hold(&base, b).is_none());
                            if !self.borrow.skip_borrow_check && borrowed {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E4007,
                                    format!(
                                        "`{name}` is moved while it is borrowed, and the borrow \
                                         is used after the move"
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                                );
                            }
                            self.consume_use(id);
                        }
                        ty.clone()
                    }
                    None => {
                        if !self.speculating {
                            let msg = format!("Undefined variable '{}'", name);
                            self.errors.push(msg);
                        }
                        Type::Unknown // Poison, not a silent f32 tensor (see `Undefined variable`)
                    }
                }
            }
            _ => panic!("Expected Identifier, got {:?}", expr),
        }
    }

    /// `*p` or `p[i]` read by value through a raw pointer: the value stays with its owner, so
    /// moving it out would drop it twice. An `unsafe fn` such as `core::ptr::read` may, for its
    /// caller.
    pub(crate) fn refuse_move_through_raw_pointer(
        &mut self,
        inner: &Type,
        consume: bool,
        span: &Span,
    ) {
        if !consume
            || self.checking_assign_lhs
            || self.speculating
            || self.in_unsafe_fn
            || self.drops_glue(inner).is_empty()
        {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4008,
            format!(
                "this moves a value of type `{inner}` out from behind a raw pointer, and its \
                 owner still drops it; clone it, or use `core::ptr::read` and make sure only one \
                 of the two is dropped"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// A `void` pointer has no element type, so `*p` and `p[i]` on it have nothing to read.
    fn refuse_void_pointer_access(&mut self, inner: &Type, what: &str, span: &Span) {
        if !matches!(inner, Type::Struct(n, None) if n.as_ref() == "void") {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3067,
            format!("{what} needs an element type, and a `void` pointer has none"),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// A raw-pointer access needs an unsafe context: nothing here knows the address is valid,
    /// or that anything lives at it. `*p`, `p[i]` and `p.field` are one operation with three
    /// spellings, so they answer to one rule.
    pub(crate) fn require_unsafe_raw_access(&mut self, what: &str, span: &Span) {
        if !self.unsafe_is_missing() {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5002,
            format!("{what} requires an unsafe block"),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Through a `&` borrow, a `*mut T` field reads as `*const T`, so the borrow also keeps the
    /// memory that the field points to unchanged. A `T` that is all in a `SharedCell` stays `*mut`,
    /// and so does a field of a struct that is all in one, such as the value of a `SharedCell`.
    fn a_field_read_through_a_borrow(&self, obj: &Expr, obj_ty: &Type, field: Type) -> Type {
        let holder = match obj_ty {
            Type::Borrow { inner, .. } => inner.as_ref(),
            ty => ty,
        };
        match field {
            Type::Pointer(to, space, true)
                if !self.all_in_a_shared_cell(&to, 0)
                    && !self.all_in_a_shared_cell(holder, 0)
                    && self.behind_a_shared_borrow(obj, obj_ty) =>
            {
                Type::Pointer(to, space, false)
            }
            field => field,
        }
    }

    /// Whether all of a value of type `ty` is in a `SharedCell`, as for `SharedCell<i64>` and the
    /// atomic integers of `core::sync`. A `&` borrow already lets code change that memory, so the
    /// pointer stays `*mut`.
    fn all_in_a_shared_cell(&self, ty: &Type, depth: usize) -> bool {
        assert!(depth < 64, "all_in_a_shared_cell: {ty:?} nests too deep");
        let (base, args): (&Type, &[Type]) = match ty {
            Type::GenericInstance(base, args) => (base, args),
            _ => (ty, &[]),
        };
        if matches!(base, Type::Struct(name, _) if name.rsplit("::").next() == Some("SharedCell")) {
            return true;
        }
        let Some((generics, fields)) = self.struct_fields_of(ty) else {
            return false;
        };
        let mapping: std::collections::HashMap<crate::symbol::Symbol, Type> =
            generics.into_iter().zip(args.iter().cloned()).collect();
        !fields.is_empty()
            && fields
                .iter()
                .all(|(_, f)| self.all_in_a_shared_cell(&f.substitute(&mapping), depth + 1))
    }

    /// Whether the place `e`, of type `ty`, is reached through a `&` borrow, as `w`, `w.inner`,
    /// `(*w).inner` and `w[i]` are for `w : &T`.
    fn behind_a_shared_borrow(&self, e: &Expr, ty: &Type) -> bool {
        if matches!(ty, Type::Borrow { is_mut: false, .. }) {
            return true;
        }
        let base = match e {
            Expr::MemberAccess(m) => &m.base,
            Expr::IndexAccess(i) => &i.base,
            Expr::Dereference(d) => &d.expr,
            _ => return false,
        };
        self.behind_a_shared_borrow(base, &self.check_expr_type_probe(base))
    }

    /// `p.a` read by value: when its value has something to drop, it is moved out of `p`, as in
    /// Rust, so it is not dropped twice. `p.b` stays usable; `p.a`, and `p` as a whole, do
    /// not. Moving a field out through a reference, or out of a value whose type has its own
    /// `Drop`, is refused. A value with nothing to drop is copied, as before.
    /// [`Self::move_field_out`] for a field whose owner has no name: one reached through `*r`
    /// is a move out of a reference (E4008), and any other is a temporary's (E4013).
    fn refuse_move_from_unnamed(
        &mut self,
        access: &crate::syntax::MemberAccessExpr,
        span: Option<crate::diagnostic::SourceSpan>,
    ) {
        let mut base = &*access.base;
        while let Expr::MemberAccess(inner) = base {
            base = &inner.base;
        }
        if matches!(base, Expr::Dereference(_)) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4008,
                "this field cannot be moved out through a reference, which does not own it; \
                 borrow it or clone it"
                    .to_string(),
                span,
            );
        } else {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4013,
                "this field cannot be moved out of a value with no name, which drops all of its \
                 fields at the end of the statement; bind the value to a variable first, or \
                 clone the field"
                    .to_string(),
                span,
            );
        }
    }

    pub(crate) fn move_field_out(&mut self, expr: &Expr, ty: &Type) {
        if self.speculating || matches!(ty, Type::Tensor(..)) {
            return;
        }
        let Expr::MemberAccess(access) = expr else {
            return;
        };
        let span = Some(crate::diagnostic::SourceSpan::from_ast_span(&access.span));
        let Some((root, path)) = Self::extract_base_and_path(expr) else {
            // A field of a value with no name, such as a call's result. Nothing can record
            // the move, and the value drops every field at the end of the statement.
            if !self.drops_glue(ty).is_empty() {
                self.refuse_move_from_unnamed(access, span);
            }
            return;
        };
        // A field with nothing to drop is copied, unless it is a struct or an enum that holds
        // a `&mut`: a copy of it would give two `&mut` to one place. A `match` that binds no
        // name only reads it.
        let has_drop_glue = !self.drops_glue(ty).is_empty();
        let moves = has_drop_glue
            || !self.borrow.scrutinee_binds_nothing
                && ty.is_linear()
                && self.type_holds_a_mut_reference(ty);
        if path.iter().any(|p| p.starts_with('[')) || !moves {
            return;
        }
        let place = Self::field_place(&root, &path);
        let root_use = crate::hir::places::root_use(expr).expect("a place with a name has a root");
        if self.refuse_move_behind_ref(root_use, &place, &access.span) {
            return;
        }
        if matches!(
            self.lookup_local(root_use).map(|(t, _)| t),
            Some(Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..))
        ) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4008,
                format!(
                    "`{place}` cannot be moved out: `{root}` is a reference and does not own it; \
                     borrow it (`&{place}`) or clone it"
                ),
                span,
            );
            return;
        }
        let mut base = &*access.base;
        loop {
            let base_ty = match self.check_expr_type_probe(base) {
                Type::Borrow { inner, .. } => *inner,
                other => other,
            };
            if self.drops_impl_call(&base_ty).is_some() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E4013,
                    format!(
                        "`{place}` cannot be moved out: `{base_ty}` implements `Drop`, whose \
                         `drop` needs every field; borrow it (`&{place}`) or clone it"
                    ),
                    span,
                );
                return;
            }
            match base {
                Expr::MemberAccess(inner) => base = &inner.base,
                _ => break,
            }
        }
        self.refuse_a_move_of_a_borrowed_field(root_use, &path, &place, &access.span);
        self.check_field_move(expr);
        self.consume_field(root_use, &path, has_drop_glue);
    }

    /// E4007 when a field moves while a borrow of it, or of a value that holds it, is still
    /// used: `let pb = &a;`, then `let ax = a.x;`, then a use of `pb`. A move of the place that
    /// a call runs on is left to `refuse_a_move_of_the_receiver`, which names the call, when
    /// that check reports it.
    fn refuse_a_move_of_a_borrowed_field(
        &mut self,
        root_use: &IdentifierExpr,
        path: &[String],
        place: &str,
        at: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let root = root_use.name.as_ref();
        let local = self.local_of_use(root_use);
        // The receiver check does not run while `skip_borrow_check` is set, and it finds the
        // receiver with `a_move_takes_the_receiver`, so this check uses the same test.
        let moved = Self::field_place(root, path);
        let moves_a_receiver = !self.borrow.skip_borrow_check
            && self.borrow.held_by_calls.iter().any(|call| {
                call.receiver.as_ref().is_some_and(|(name, s, p)| {
                    name == root
                        && Some(*s) == local
                        && Self::a_move_takes_the_receiver(&moved, &Self::field_place(name, p))
                })
            });
        let base = self.borrowed_var_of_use(root_use);
        let live = self.borrow.live_borrows(&base).to_vec();
        let borrowed = live.iter().any(|b| self.places_may_alias(path, &b.path));
        if moves_a_receiver || !borrowed {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4007,
            format!(
                "`{place}` is moved while it is borrowed, and the borrow is used after the move"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    pub(crate) fn check_memberaccess_expr(&mut self, expr: &mut Expr) -> Type {
        match expr {
            Expr::MemberAccess(MemberAccessExpr {
                base: obj,
                member,
                struct_ty: struct_ty_field,
                span: ma_span,
            }) => {
                let ma_span = *ma_span;
                let old_skip = self.borrow.skip_borrow_check;
                self.borrow.skip_borrow_check = true;
                let old_field_base = self.checking_field_base;
                self.checking_field_base = Self::extract_base_and_path(obj).is_some();
                let obj_ty = self.check_expr_type_flag(obj, false);
                self.checking_field_base = old_field_base;
                self.borrow.skip_borrow_check = old_skip;
                self.note_a_field_of_a_secret(&obj_ty, member.as_ref(), ma_span);
                // Reading a field that was moved out, or one inside it. Writing it gives it a
                // value again, which the assignment handles.
                if !self.checking_assign_lhs && !self.speculating {
                    if let Some((root, mut path)) = Self::extract_base_and_path(obj) {
                        let root_use = crate::hir::places::root_use(obj)
                            .expect("a place with a name has a root");
                        // `p.b.id` after `p.b` moved: reported once, at `p.b`.
                        let base_moved =
                            !path.is_empty() && self.moved_field(root_use, &path).is_some();
                        path.push(member.to_string());
                        if let Some(field) =
                            self.moved_field(root_use, &path).filter(|_| !base_moved)
                        {
                            let field = crate::hir::places::display_dotted(&field);
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E4001,
                                format!("`{field}` was moved out of `{root}` and has no value"),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&ma_span)),
                            );
                        }
                    }
                }

                if !self.borrow.skip_borrow_check && !self.speculating {
                    if let Some((name, mut path)) = Self::extract_base_and_path(obj) {
                        path.push(member.to_string());
                        // NLL: `live_borrows` sweeps dead borrows of the base before testing path overlap,
                        // so reading a field after its `&mut p.x` borrow is dead is accepted — Example B's
                        // `return p.x` after `*r = 42` (#276). Gated on `!self.speculating` like the identifier arm.
                        let root = crate::hir::places::root_use(obj).expect("a place has a root");
                        assert_eq!(root.name.as_ref(), name.as_str());
                        let base = self.borrowed_var_of_use(root);
                        for b in &self.borrow.live_borrows(&base).to_vec() {
                            // As for a variable.
                            let read_of_a_reserved_place = !self.checking_assign_lhs
                                && (self.borrow.held_by_pending_let(b)
                                    || self.borrow.is_pointer_argument(&base, b));
                            if b.is_mut
                                && !read_of_a_reserved_place
                                && self.places_may_alias(&path, &b.path)
                            {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E4002,
                                    format!(
                                        "Cannot access '{}' because it is mutably borrowed.{}",
                                        name,
                                        self.held_by_note(b, &base)
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&ma_span)),
                                );
                                break;
                            }
                        }
                    }
                }
                let mut base_ty = obj_ty.clone();
                if matches!(base_ty, Type::Pointer(..)) {
                    let verb = if self.checking_assign_lhs {
                        "Writing a field through a raw pointer"
                    } else {
                        "Reading a field through a raw pointer"
                    };
                    self.require_unsafe_raw_access(verb, &ma_span);
                    self.check_pointer_target_is_visible(&base_ty, verb, &ma_span);
                }
                if let Type::Borrow { inner: t, .. } | Type::Pointer(t, _, _) = base_ty {
                    base_ty = *t;
                }

                let mut actual_struct_name = String::new();
                let mut struct_decl_opt = None;
                let mut mapping = HashMap::new();

                if let Type::Struct(struct_name, _) = &base_ty {
                    actual_struct_name = struct_name.to_string();
                    struct_decl_opt = self
                        .env
                        .structs
                        .get(struct_name.as_ref())
                        .map(|s| (*s).clone())
                        .or_else(|| {
                            self.mono
                                .generated_structs
                                .iter()
                                .find(|s| s.name == *struct_name)
                                .cloned()
                        });
                } else if let Type::GenericInstance(inner, args) = &base_ty {
                    if let Type::Struct(struct_name, _) = &**inner {
                        actual_struct_name = struct_name.to_string();
                        struct_decl_opt = self
                            .env
                            .structs
                            .get(struct_name.as_ref())
                            .map(|s| (*s).clone())
                            .or_else(|| {
                                self.mono
                                    .generated_structs
                                    .iter()
                                    .find(|s| s.name == *struct_name)
                                    .cloned()
                            });
                        if let Some(decl) = &struct_decl_opt {
                            for (i, param) in decl.generics.iter().enumerate() {
                                if i < args.len() {
                                    mapping.insert(param.name().into(), args[i].clone());
                                }
                            }
                        }
                    }
                }

                // An *imported* struct resolved from a `.vxlib` (no AST in this compile) is absent from
                // `env.structs`; its declared field types live in the frozen registry's `structs`
                // table (#219). Fall back to it so member access on an imported struct types the same
                // way a local one does. Checked only when the AST env misses, so a local definition
                // always shadows a same-named import.
                if struct_decl_opt.is_none() {
                    let imported_name = match &base_ty {
                        Type::Struct(n, _) => Some(n.clone()),
                        Type::GenericInstance(inner, _) => match &**inner {
                            Type::Struct(n, _) => Some(n.clone()),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(name) = imported_name {
                        // Resolved through the GID the type carries (else the unambiguous bare
                        // name), so two artifacts' same-named structs can't cross wires (#291).
                        // Clone out so the registry borrow ends before `self.errors` is touched.
                        let imported = self
                            .worker
                            .global
                            .registry
                            .struct_fields_of(&base_ty)
                            .map(|sf| (sf.generics.clone(), sf.fields.clone()));
                        if let Some((generics, fields)) = imported {
                            if let Type::GenericInstance(_, args) = &base_ty {
                                for (i, param) in generics.iter().enumerate() {
                                    if i < args.len() {
                                        mapping.insert(param.as_ref().into(), args[i].clone());
                                    }
                                }
                            }
                            *struct_ty_field = Some(base_ty.clone());
                            for (f_name, f_type) in &fields {
                                if f_name == member {
                                    if let Some(field) = self.linked_field(&base_ty, member) {
                                        self.check_linked_field_read(&field, &ma_span);
                                    }
                                    let field = f_type.substitute(&mapping);
                                    return self.a_field_read_through_a_borrow(obj, &obj_ty, field);
                                }
                            }
                            self.errors
                                .push(format!("Struct '{}' has no field '{}'", name, member));
                            return Type::Unknown;
                        }
                    }
                }

                if let Some(decl) = struct_decl_opt {
                    *struct_ty_field = Some(base_ty.clone());
                    for (f_name, f_type) in &decl.fields {
                        if f_name == member {
                            self.check_field_read(&decl, member, &ma_span);
                            let field = f_type.substitute(&mapping);
                            return self.a_field_read_through_a_borrow(obj, &obj_ty, field);
                        }
                    }
                    self.errors.push(format!(
                        "Struct '{}' has no field '{}'",
                        actual_struct_name, member
                    ));
                } else if let Type::Struct(struct_name, _) = &base_ty {
                    self.errors.push(unknown_struct_message(
                        &self.worker.global.registry,
                        struct_name,
                        "expr.rs:1481",
                    ));
                } else if let Type::GenericInstance(inner, _) = &base_ty {
                    if let Type::Struct(struct_name, _) = &**inner {
                        self.errors.push(unknown_struct_message(
                            &self.worker.global.registry,
                            struct_name,
                            "expr.rs:1485",
                        ));
                    }
                } else if let Type::Module(ref path, ref exports) = base_ty {
                    if let Some(exported_ty) = exports.get(member) {
                        return exported_ty.clone();
                    } else {
                        self.errors
                            .push(format!("Module '{}' does not export '{}'", path, member));
                    }
                } else if member.as_ref() == "$extent" {
                    // The form `t.extent(i)` is rewritten to; no source spells this member. It
                    // is the list of the tensor's extents, indexed by axis.
                    return Type::Tensor(
                        ElementType::I32,
                        vec![crate::syntax::Dim::Dyn(None)],
                        None,
                    );
                } else if member.as_ref() == "shape" && Self::tensor_operand_elem(&obj_ty).is_some()
                {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3024,
                        "`.shape` is gone; write `extent(i)` for the run-time extent of dimension i"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&ma_span)),
                    );
                } else if base_ty != Type::Unknown {
                    // `Unknown` is what an error already reported leaves behind, such as a
                    // use of a moved value; a second message about it only adds noise.
                    self.errors
                        .push("Member access on non-struct type".to_string());
                }
                Type::Unknown
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// `v[i] = x` on a user container such as `Vec<T>` is `v.set(i, x)`, as a read `v[i]` is
    /// `v.get(i)`. `set` drops the element it replaces. `v[i] += x` is
    /// `v.set(i, v.get(i) + x)`, when `v` and `i` call nothing, so naming them twice is safe.
    /// `None` when the type has no `set`. A write to a field, `v[i].n = x`, goes through
    /// `IndexMut`, as in Rust.
    pub(crate) fn container_store(
        &mut self,
        lhs: &Expr,
        op: Option<&crate::syntax::BinaryOp>,
        rhs: &Expr,
        span: crate::syntax::Span,
    ) -> Option<Expr> {
        let Expr::IndexAccess(ix) = lhs else {
            return None;
        };
        if self.speculating {
            return None;
        }
        let mut ty = self.operand_type(&ix.base);
        if let Type::Borrow { inner, .. } = ty {
            ty = *inner;
        }
        let elem = self.container_element_type(&ty)?;
        let mut mapping = HashMap::new();
        let has = |s: &mut Self, m: &str, mapping: &mut HashMap<_, _>| {
            s.resolve_method_in_impls(&ty, &m.into(), mapping).is_some()
        };
        if !has(self, "set", &mut mapping) {
            return None;
        }
        let call = |name: &str, args: Vec<Expr>| {
            Expr::MethodCall(crate::syntax::MethodCallExpr {
                base: ix.base.clone(),
                method_name: name.into(),
                type_args: None,
                args,
                span,
            })
        };
        let value = match op {
            None => rhs.clone(),
            Some(op) => {
                let pure = crate::hir::check::across_lanes::may_write(&ix.base).is_none()
                    && crate::hir::check::across_lanes::may_write(&ix.index).is_none();
                if !pure || !(elem.has_generic_params() || self.is_copy(&elem)) {
                    return None;
                }
                Expr::BinaryOp(crate::syntax::BinaryOpExpr {
                    lhs: Box::new(call("get", vec![(*ix.index).clone()])),
                    op: op.clone(),
                    rhs: Box::new(rhs.clone()),
                    span,
                    operand_ty: None,
                })
            }
        };
        Some(call("set", vec![(*ix.index).clone(), value]))
    }

    /// The element type produced by indexing a user container such as `Vec<T>`: resolved from the
    /// container struct's backing `data : *mut T` field, with the struct's generic parameters
    /// substituted by the instance's type arguments. So `v[i]` on a `Vec<i32>` is `i32` — not the
    /// `f32` an unresolved index used to fall back to, a default that permissive coercion hid
    /// (#240). Returns `None` for anything that isn't such a container.
    pub(crate) fn container_element_type(&self, base_ty: &Type) -> Option<Type> {
        let (struct_name, args): (&str, &[Type]) = match base_ty {
            Type::Struct(n, _) => (n.as_ref(), &[]),
            Type::GenericInstance(inner, args) => match &**inner {
                Type::Struct(n, _) => (n.as_ref(), args.as_slice()),
                _ => return None,
            },
            _ => return None,
        };
        let decl = self
            .env
            .structs
            .get(struct_name)
            .map(|s| (*s).clone())
            .or_else(|| {
                self.mono
                    .generated_structs
                    .iter()
                    .find(|s| s.name.as_ref() == struct_name)
                    .cloned()
            })?;
        let mut mapping = HashMap::new();
        for (i, param) in decl.generics.iter().enumerate() {
            if let Some(a) = args.get(i) {
                mapping.insert(param.name().into(), a.clone());
            }
        }
        for (f_name, f_type) in &decl.fields {
            if f_name.as_ref() == "data" {
                if let Type::Pointer(inner, _, _) | Type::Borrow { inner, .. } =
                    f_type.substitute(&mapping)
                {
                    return Some(*inner);
                }
            }
        }
        None
    }

    /// `(*t)[i]` and `(*t).reshape(..)`, with `t` a tensor reference, are `t[i]` and
    /// `t.reshape(..)`: both code generators hold a `&Tensor` as the tensor's own buffer, so the
    /// `*` names the same memory. Rewritten before the base is checked.
    pub(crate) fn strip_tensor_deref(&self, base: &mut Expr) {
        if let Expr::Dereference(d) = base {
            if matches!(
                self.check_expr_type_probe(&d.expr),
                Type::Borrow { ref inner, .. } if matches!(**inner, Type::Tensor(..))
            ) {
                *base = (*d.expr).clone();
            }
        }
    }

    /// The same at the root of a place: `(*t)[i][j] = x` writes `t[i][j]`, and the place is
    /// rooted at `t` for the borrow checks. A bare `*t = x` keeps its `*`: it replaces the
    /// tensor `t` refers to, not `t`.
    pub(crate) fn strip_tensor_deref_at_root(&self, place: &mut Expr) {
        match place {
            Expr::IndexAccess(ix) => self.strip_tensor_deref_under(&mut ix.base),
            Expr::MemberAccess(m) => self.strip_tensor_deref_under(&mut m.base),
            _ => {}
        }
    }

    fn strip_tensor_deref_under(&self, base: &mut Expr) {
        match base {
            Expr::IndexAccess(ix) => self.strip_tensor_deref_under(&mut ix.base),
            Expr::MemberAccess(m) => self.strip_tensor_deref_under(&mut m.base),
            other => self.strip_tensor_deref(other),
        }
    }

    /// The dimensions of the tensor that `ty` is, looking through the wrappers that indexing
    /// strips before it reaches the tensor.
    fn tensor_dims_for_index(ty: &Type) -> Option<&[crate::syntax::types::Dim]> {
        match ty {
            Type::Tensor(_, dims, _) => Some(dims),
            Type::Borrow { inner, .. }
            | Type::Pinned(inner, _)
            | Type::Ref(inner, _)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => Self::tensor_dims_for_index(inner),
            _ => None,
        }
    }

    /// Whether the prover can show that `range`, indexing a tensor whose first dimension is
    /// `dims`, satisfies `0 <= start <= end <= extent`. This runs before the range check adds
    /// the facts that the check assumes hold, so it sees only facts proved earlier.
    fn prove_tensor_range_in_bounds(
        &mut self,
        dims: &[crate::syntax::types::Dim],
        idx: &Expr,
    ) -> bool {
        let Expr::Range(range) = idx else {
            return false;
        };
        let extent_expr = dims.first().and_then(|d| d.as_static());
        let read: Vec<&Expr> = extent_expr
            .into_iter()
            .chain([&*range.start, &*range.end])
            .collect();
        let env = self.consteval_values_for_all(&read);
        let Some(Value::Int(extent)) = extent_expr.and_then(|e| self.eval_expr(e, &env)) else {
            return false;
        };
        let compare = |lhs: Expr, op: RelationalOp, rhs: Expr| {
            Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(lhs),
                op,
                rhs: Box::new(rhs),
                span: Span::default(),
                operand_ty: None,
            })
        };
        let starts_in = compare(
            (*range.start).clone(),
            RelationalOp::Ge,
            Self::number_expr(0),
        );
        let ends_after_start = compare(
            (*range.start).clone(),
            RelationalOp::Le,
            (*range.end).clone(),
        );
        let ends_in_extent = compare(
            (*range.end).clone(),
            RelationalOp::Le,
            Self::number_expr(extent),
        );
        let obligation = Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(Expr::LogicalOp(LogicalOpExpr {
                lhs: Box::new(starts_in),
                op: LogicalOp::And,
                rhs: Box::new(ends_after_start),
                span: Span::default(),
            })),
            op: LogicalOp::And,
            rhs: Box::new(ends_in_extent),
            span: Span::default(),
        });
        self.prove_quietly(&obligation)
    }

    /// `t[i]` where the compiler knows both the extent of `t`'s first axis and the largest
    /// value `i` can take: an index past the end is an error. This holds for a row too, so
    /// `t[0][j]` cannot reach into the next row. When the facts show `i` is nonnegative and
    /// below the extent, or `i` has an unsigned type, set `proved_in_range` so CPU lowering
    /// skips the run-time check.
    ///
    /// Returns whether this call reported an E8003. Callers that also have a value-based
    /// array range check should run that check only when this returns false, so an index
    /// that neither path covers (for example inside a closure, where this returns early)
    /// still gets an error, and an index that both could cover gets only one.
    fn check_tensor_index_in_range(
        &mut self,
        dims: &[crate::syntax::types::Dim],
        idx: &Expr,
        ix_span: &crate::syntax::Span,
        proved_in_range: &mut bool,
    ) -> bool {
        if self.speculating || !self.mono.closure_captures_stack.is_empty() {
            return false;
        }
        if matches!(idx, Expr::Range(_)) {
            return false;
        }
        let extent_expr = dims.first().and_then(|d| d.as_static());
        // `index_bounds` also reads the right side of each fact `idx < bound`.
        let mut read: Vec<&Expr> = extent_expr.into_iter().chain([idx]).collect();
        read.extend(self.facts_on_index(idx).map(|r| &*r.rhs));
        let env = self.consteval_values_for_all(&read);
        let Some(Value::Int(extent)) = extent_expr.and_then(|e| self.eval_expr(e, &env)) else {
            return false;
        };

        if let Some((lower, Some(largest))) = self.index_bounds(idx, &env) {
            if largest >= extent || largest < 0 {
                let constant = matches!(self.eval_expr(idx, &env), Some(Value::Int(_)));
                let message = match idx {
                    Expr::Identifier(id) if !constant => format!(
                        "index `{}` can be {largest}, which is out of range: this dimension has \
                         {extent} elements",
                        id.name
                    ),
                    _ => {
                        format!(
                            "index {largest} is out of range: this dimension has {extent} elements"
                        )
                    }
                };
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E8003,
                    message,
                    Some(crate::diagnostic::SourceSpan::from_ast_span(ix_span)),
                );
                return true;
            }

            let unsigned = matches!(
                self.operand_type_without_diagnostics(idx),
                Type::Scalar(elem) if elem.is_unsigned_int()
            );
            if (lower.is_some_and(|smallest| smallest >= 0) || unsigned)
                && self.active_topology == Topology::CPU
            {
                *proved_in_range = true;
                return false;
            }
        }

        let obligation = Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(idx.clone()),
                op: RelationalOp::Ge,
                rhs: Box::new(Self::number_expr(0)),
                span: Span::default(),
                operand_ty: None,
            })),
            op: LogicalOp::And,
            rhs: Box::new(Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(idx.clone()),
                op: RelationalOp::Lt,
                rhs: Box::new(Self::number_expr(extent)),
                span: Span::default(),
                operand_ty: None,
            })),
            span: Span::default(),
        });

        if self.worker.global.bounds_checks
            && self.active_topology == Topology::CPU
            && self.prove_quietly(&obligation)
        {
            *proved_in_range = true;
        }

        false
    }

    /// Whether a tensor placed in `placement` must stay in registers: its space is declared
    /// `scope: thread`.
    pub(crate) fn is_register_space(&self, placement: Option<&crate::syntax::Placement>) -> bool {
        let Some(p) = placement else {
            return false;
        };
        let crate::syntax::MemorySpace::Custom(name) = &p.space else {
            return false;
        };
        self.env
            .memories
            .values()
            .any(|m| m.name == *name && m.scope == Some(crate::syntax::Scope::Thread))
    }

    /// Whether a tensor placed in `placement` is in the shared memory of a block: its space is
    /// declared `scope: sm` or `scope: cta`.
    fn is_shared_space(&self, placement: Option<&crate::syntax::Placement>) -> bool {
        let Some(p) = placement else {
            return false;
        };
        let crate::syntax::MemorySpace::Custom(name) = &p.space else {
            return false;
        };
        self.env.memories.values().any(|m| {
            m.name == *name
                && matches!(
                    m.scope,
                    Some(crate::syntax::Scope::Sm | crate::syntax::Scope::Cta)
                )
        })
    }

    /// docs/lane_reductions.md: `obj[idx]`, an element of a tensor in shared memory whose last
    /// index `idx` is the variable of an `across` loop, may belong to that lane alone. The GPU
    /// kernel keeps such an element in a register when the other indices are known when
    /// compiling. So the code generator unrolls the `for` loops of their variables, as for a
    /// register tensor. Nothing is reported when it cannot.
    fn unroll_for_lane_element(&mut self, obj: &Expr, idx: &Expr) {
        if self.speculating {
            return;
        }
        let Expr::Identifier(lane) = idx else {
            return;
        };
        let across = |c: &crate::hir::env::UnrollCandidate| c.across;
        if !self
            .unroll_candidates
            .iter()
            .rev()
            .find(|c| c.var == lane.name)
            .is_some_and(across)
        {
            return;
        }
        let mut e = obj;
        while let Expr::IndexAccess(r) = e {
            let mut names = Vec::new();
            if Self::index_names(&r.index, &mut names) {
                for name in names {
                    let candidate = self
                        .unroll_candidates
                        .iter_mut()
                        .rev()
                        .find(|c| c.var == name);
                    if let Some(c) = candidate {
                        if !c.across
                            && matches!(c.bounds, Some((lo, hi)) if hi - lo <= MAX_UNROLLED_PASSES)
                        {
                            c.used = true;
                        }
                    }
                }
            }
            e = &r.base;
        }
    }

    /// A tensor in a `scope: thread` space stays in registers, and a register has no address.
    /// So each index must be a constant, or made of constants and the variables of `for` loops
    /// with constant bounds. Such a loop is marked, and the code generator unrolls it.
    fn check_register_index(&mut self, base: &Expr, idx: &Expr, ix_span: &crate::syntax::Span) {
        if self.speculating {
            return;
        }
        // Each name read below is a name in `idx`.
        let env = self.consteval_values_for(idx);
        if matches!(self.eval_expr(idx, &env), Some(Value::Int(_))) {
            return;
        }
        let mut names = Vec::new();
        let unknown = !Self::index_names(idx, &mut names);
        let mut why = None;
        for name in &names {
            let constant = matches!(
                self.eval_expr(
                    &Expr::Identifier(crate::syntax::expr::IdentifierExpr {
                        local: None,
                        name: name.clone(),
                        span: *ix_span,
                    }),
                    &env
                ),
                Some(Value::Int(_))
            );
            if constant {
                continue;
            }
            let candidate = self
                .unroll_candidates
                .iter_mut()
                .rev()
                .find(|c| c.var == *name);
            match candidate {
                // The row of a subgroup in a tile of sums in registers, `acc[w]`. Only such a
                // tile may take the variable of an `across` loop, which is never unrolled. The
                // end of the function decides (check/subgroup_registers.rs).
                Some(c) if c.across => {
                    if let Some((root, _)) = crate::hir::places::base_and_path(base) {
                        self.across_register_indices.push((
                            root.to_string(),
                            name.to_string(),
                            *ix_span,
                        ));
                    }
                }
                Some(c) => match c.bounds {
                    Some((lo, hi)) if hi - lo <= MAX_UNROLLED_PASSES => c.used = true,
                    Some((lo, hi)) => {
                        why = Some(format!(
                            "the loop of '{name}' has {} passes, and the compiler unrolls at \
                             most {MAX_UNROLLED_PASSES}",
                            hi - lo
                        ));
                    }
                    None => {
                        why = Some(format!(
                            "the bounds of the loop of '{name}' are not constants, so the \
                             compiler cannot unroll it"
                        ));
                    }
                },
                None => {
                    why = Some(format!(
                        "'{name}' is not a constant or the variable of a `for` loop"
                    ));
                }
            }
        }
        if why.is_none() && unknown {
            why = Some(
                "the index uses a value that is not a constant or a loop variable".to_string(),
            );
        }
        if let Some(why) = why {
            let tensor = match crate::hir::places::base_and_path(base) {
                Some((root, _)) => format!("the register tensor '{root}'"),
                None => "a register tensor".to_string(),
            };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E6033,
                format!(
                    "{tensor} needs an index that is known when compiling: {why}. A tensor in a \
                     `scope: thread` space stays in registers, which have no address"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(ix_span)),
            );
        }
    }

    /// Collects the variables of an index made of numbers, variables and arithmetic. False when
    /// the index has anything else in it, such as a call or another index.
    fn index_names(idx: &Expr, names: &mut Vec<crate::symbol::Symbol>) -> bool {
        match idx {
            Expr::Number(_) => true,
            Expr::Identifier(id) => {
                names.push(id.name.clone());
                true
            }
            Expr::BinaryOp(b) => {
                Self::index_names(&b.lhs, names) && Self::index_names(&b.rhs, names)
            }
            Expr::AsCast(c) => Self::index_names(&c.expr, names),
            _ => false,
        }
    }

    /// The bounds an index can take, when the compiler knows them: a constant, or a variable
    /// with a known lower or upper limit, such as the variable of `for j in 0..6`. `None` for
    /// a variable that can take no value at all, such as that of `for j in 0..0`, since the
    /// code that indexes with it never runs.
    fn index_bounds(
        &self,
        idx: &Expr,
        env: &HashMap<crate::symbol::Symbol, Value>,
    ) -> Option<(Option<i64>, Option<i64>)> {
        if let Some(Value::Int(i)) = self.eval_expr(idx, env) {
            return Some((Some(i), Some(i)));
        }
        let (mut lo, mut hi) = (None::<i64>, None::<i64>);
        for r in self.facts_on_index(idx) {
            let Some(Value::Int(v)) = self.eval_expr(&r.rhs, env) else {
                continue;
            };
            let (low, high) = match r.op {
                RelationalOp::Lt => (None, Some(v - 1)),
                RelationalOp::Le => (None, Some(v)),
                RelationalOp::Eq => (Some(v), Some(v)),
                RelationalOp::Ge => (Some(v), None),
                RelationalOp::Gt => (Some(v + 1), None),
                _ => (None, None),
            };
            lo = lo.max(low);
            hi = match (hi, high) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
        match (lo, hi) {
            (Some(lo), Some(hi)) if lo > hi => None,
            bounds => Some(bounds),
        }
    }

    /// The known facts `idx < bound`, `idx == bound` and so on, with the variable `idx` on
    /// the left. `index_bounds` reads the right side of each, so the copy of values
    /// in `check_tensor_index_in_range` must find the same facts.
    fn facts_on_index<'s>(
        &'s self,
        idx: &'s Expr,
    ) -> impl Iterator<Item = &'s RelationalOpExpr> + 's {
        // A fact about a variable that `idx` hides says nothing about `idx`.
        let var = match idx {
            Expr::Identifier(id) => {
                if id.local.is_none() {
                    crate::hir::env::assert_names_no_variable(&self.scopes, id);
                }
                Some(crate::hir::prover::Var {
                    name: id.name.clone(),
                    local: id.local,
                })
            }
            _ => None,
        };
        fn conjuncts<'e>(fact: &'e Expr, out: &mut Vec<&'e Expr>) {
            if let Expr::LogicalOp(l) = fact {
                if l.op == LogicalOp::And {
                    conjuncts(&l.lhs, out);
                    conjuncts(&l.rhs, out);
                    return;
                }
            }
            out.push(fact);
        }
        let mut leaves = Vec::new();
        for fact in self.consteval.constraints.iter() {
            conjuncts(fact, &mut leaves);
        }
        leaves
            .into_iter()
            .filter_map(move |fact| match fact {
                Expr::RelationalOp(r)
                    if matches!(&*r.lhs, Expr::Identifier(l) if var.as_ref().is_some_and(|v| v.names(l))) =>
                {
                    Some(r)
                }
                _ => None,
            })
    }

    /// The type of `q[a..b]`: rows `a` to `b - 1`, so `q`'s dimensions with the first one
    /// replaced by `b - a`. With literal ends, the rows must exist. With other ends, `ends` is
    /// the type of the ends, and the number of rows is `?`, a value that the program computes.
    fn range_index_type(
        &mut self,
        el_ty: ElementType,
        dims: &[Dim],
        top: Option<Placement>,
        range: &RangeExpr,
        ends: &Type,
        span: &crate::syntax::Span,
    ) -> Type {
        use crate::diagnostic::DiagnosticCode;
        let at = Some(crate::diagnostic::SourceSpan::from_ast_span(span));
        let rows = match dims.first() {
            Some(Dim::Static(Expr::Number(n))) => n.value.parse::<u64>().ok(),
            _ => None,
        };
        let integers =
            matches!(ends, Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool);
        let problem = match range.literal_ends() {
            None if !integers => Some((
                DiagnosticCode::E3065,
                format!("the ends of a range index must be integers, and these are {ends}"),
            )),
            None => {
                let mut new_dims = dims.to_vec();
                if let Some(first) = new_dims.first_mut() {
                    *first = Dim::Dyn(None);
                }
                return Type::Tensor(el_ty, new_dims, top);
            }
            Some((a, b)) if b <= a => Some((
                DiagnosticCode::E3065,
                format!("the range `{a}..{b}` is empty: its end must be greater than its start"),
            )),
            Some((a, b)) => rows.filter(|rows| b > *rows).map(|rows| {
                (
                    DiagnosticCode::E8003,
                    format!("the range `{a}..{b}` goes past the end: this dimension has {rows} elements"),
                )
            }),
        };
        if let Some((code, message)) = problem {
            if !self.speculating {
                self.errors.error_with_code(code, message, at);
            }
            // Keep the tensor's own type, so one wrong range gives one error.
            return Type::Tensor(el_ty, dims.to_vec(), top);
        }
        let (a, b) = range
            .literal_ends()
            .expect("a range with other ends returned above");
        let mut new_dims = dims.to_vec();
        if let Some(first) = new_dims.first_mut() {
            *first = Dim::Static(Expr::Number(NumberExpr::new(
                (b - a).to_string(),
                None,
                *span,
            )));
        }
        Type::Tensor(el_ty, new_dims, top)
    }

    pub(crate) fn check_indexaccess_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        // `a[i]` on a struct or an enum whose type implements `Index` reads `*a.index(i)`, and
        // a write, `a[i] = x`, goes through `*a.index_mut(i)`, as in Rust.
        if let Expr::IndexAccess(IndexAccessExpr {
            base, index, span, ..
        }) = expr
        {
            self.strip_tensor_deref(base);
            let method = if self.checking_assign_lhs {
                "index_mut"
            } else {
                "index"
            };
            // On a reference `p`, `p[i]` uses the impls of the type it refers to, as a method
            // call does.
            let ty = match self.operand_type(base) {
                Type::Borrow { inner, .. } => *inner,
                ty => ty,
            };
            if Self::is_user_type(&ty)
                && self
                    .resolve_method_in_impls(&ty, &method.into(), &mut HashMap::new())
                    .is_some()
            {
                let span = *span;
                let mut read = Expr::Dereference(crate::syntax::expr::DereferenceExpr {
                    expr: Box::new(Expr::MethodCall(crate::syntax::MethodCallExpr {
                        base: base.clone(),
                        method_name: method.into(),
                        type_args: None,
                        args: vec![(**index).clone()],
                        span,
                    })),
                    ty: None,
                    span,
                });
                let t = self.check_expr_type_flag(&mut read, consume);
                *expr = read;
                return t;
            }
        }
        match expr {
            Expr::IndexAccess(IndexAccessExpr {
                base: obj,
                index: idx,
                span: ix_span,
                proved_in_range,
            }) => {
                let ix_span = *ix_span;
                self.indexed_name = match &**obj {
                    Expr::Identifier(id) => Some(id.name.clone()),
                    _ => None,
                };
                // `q[1]` reads only row 1, so a live mutable borrow of row 0 does not stop it.
                // When the base is a place, the whole-variable borrow rule is suspended while
                // it is checked, and the indexed place is tested against live borrows below,
                // as a field access does.
                let place = Self::extract_base_and_path(obj);
                // Found before the check too, which can rewrite `v[i]` into a call.
                let place_root = place.as_ref().map(|_| {
                    crate::hir::places::root_use(obj)
                        .expect("a place has a root")
                        .clone()
                });
                let used_place = Self::place_used_after_arguments(obj);
                let old_skip = self.borrow.skip_borrow_check;
                if place.is_some() {
                    self.borrow.skip_borrow_check = true;
                }
                let obj_ty = self.check_expr_type_flag(obj, false);
                self.borrow.skip_borrow_check = old_skip;
                self.indexed_name = None;
                // Before the check of the borrows below, which compares this range with others.
                // Prove the range before its check adds the facts that the check is assumed to
                // show; otherwise the obligation would prove itself. Without bounds checks there
                // is no run-time check to skip.
                if self.worker.global.bounds_checks && self.active_topology == Topology::CPU {
                    if let (Some(dims), Expr::Range(_)) =
                        (Self::tensor_dims_for_index(&obj_ty), idx.as_ref())
                    {
                        *proved_in_range = self.prove_tensor_range_in_bounds(dims, idx);
                    }
                }
                self.add_facts_of_a_range_check(&obj_ty, idx);
                if let Some((name, mut path)) = place {
                    if !self.borrow.skip_borrow_check && !self.speculating {
                        crate::hir::places::push_index(&mut path, idx);
                        let root = place_root.as_ref().expect("found with the place");
                        assert_eq!(root.name.as_ref(), name.as_str());
                        let base = self.borrowed_var_of_use(root);
                        let live = self.borrow.live_borrows(&base).to_vec();
                        // As for a variable.
                        let conflict = live.iter().find(|b| {
                            b.is_mut
                                && (self.checking_assign_lhs
                                    || !(self.borrow.held_by_pending_let(b)
                                        || self.borrow.is_pointer_argument(&base, b)))
                                && self.places_may_alias(&path, &b.path)
                        });
                        let conflict = conflict.map(|b| self.held_by_note(b, &base));
                        if let Some(note) = conflict {
                            // Point at the variable, as the whole-variable rule does.
                            let mut root = &**obj;
                            while let Expr::IndexAccess(IndexAccessExpr { base, .. })
                            | Expr::MemberAccess(MemberAccessExpr { base, .. }) = root
                            {
                                root = base;
                            }
                            let at = match root {
                                Expr::Identifier(id) => id.span,
                                _ => ix_span,
                            };
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E4002,
                                format!(
                                    "Cannot access '{}' because it is mutably borrowed.{note}",
                                    name
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                            );
                        }
                    }
                }

                // Enforce the topology boundary, reading where the value lives from
                // either spelling: a placement carried on the tensor itself, or the
                // older `Pinned` wrapper. Matching only `Pinned` meant a transferred
                // tensor stopped being checked the moment `transfer` started returning
                // a placed tensor -- and the failure was silent, since an unchecked
                // read simply compiles.
                // The check on a reference lets it through, so its index checks what it refers to.
                let read_ty = match &obj_ty {
                    Type::Borrow { inner, .. } => inner.as_ref(),
                    other => other,
                };
                let read_ty = match read_ty {
                    Type::Distinct(inner) | Type::DisjointRanges(inner) => inner.as_ref(),
                    other => other,
                };
                let located_on = match read_ty {
                    Type::Pinned(_, top) => Some(top.clone()),
                    _ => read_ty.placement().map(|p| p.topology.clone()),
                };
                if let Some(value_top) = located_on {
                    if !self.transfer_cost_graph.is_type_accessible(
                        &self.active_topology,
                        &value_top,
                        read_ty,
                    ) && !self.speculating
                    {
                        // A place whose root variable is not placed itself, such as the field
                        // `h.t` of a struct or the reference `r`, was not named by the check on
                        // the variable, so name it here with the transfer that fixes it.
                        let through_ref = !std::ptr::eq(read_ty, &obj_ty);
                        let root_ty = crate::hir::places::root_use(obj)
                            .and_then(|root| self.lookup_local(root))
                            .map(|(t, _)| t);
                        let unnamed_place =
                            crate::hir::places::base_and_path(obj).filter(|(_, path)| {
                                (through_ref || !path.is_empty())
                                    && root_ty.is_some_and(|t| {
                                        t.placement().is_none() && !matches!(t, Type::Pinned(..))
                                    })
                            });
                        let reach = self.transfer_cost_graph.reachable(
                            &self.active_topology,
                            &value_top,
                            read_ty,
                        );
                        // In `o[0][0]`, the index `o[0]` already reported the read.
                        let reported = index_root_span(obj)
                            .is_some_and(|at| self.unreadable_reported.contains(&at));
                        match (unnamed_place, reach) {
                            _ if reported => {}
                            (Some((root, path)), crate::arch::Reachability::NeedsSeam { cost }) => {
                                let mut what =
                                    crate::hir::places::display_place(root.as_ref(), &path);
                                let mut at = ix_span;
                                if through_ref {
                                    what.insert(0, '*');
                                    at = index_root_span(obj).unwrap_or(ix_span);
                                    self.unreadable_reported.insert(at);
                                }
                                self.report_needs_transfer(&what, read_ty, &value_top, cost, &at);
                            }
                            // A memory with no path to it, such as one that no topology holds,
                            // was reported where the type names it.
                            _ if through_ref => {}
                            _ => self.errors.push(format!(
                                "Cross-topology access error: a value on {} cannot be read from {}",
                                value_top.display_name(),
                                self.active_topology.display_name()
                            )),
                        }
                    }
                }

                // The index of a write is a read: `idx[b]` in `y[idx[b]] = v` writes only `y`.
                let lhs = std::mem::replace(&mut self.checking_assign_lhs, false);
                let errors_before_index = self.errors.inner.len();
                let moved_before_index = self.moved_marks_before_arguments(used_place.as_ref());
                let held = self.hold_for_the_arguments(used_place.as_ref(), true, None);
                let idx_ty = self.where_a_range_can_be(idx, |s, e| s.check_expr_type(e));
                self.release_the_arguments(held);
                self.refuse_a_move_of_the_receiver(
                    used_place.as_ref(),
                    moved_before_index,
                    errors_before_index,
                    true,
                );
                self.checking_assign_lhs = lhs;

                // A reference to a number points to one number, so `r[1]` for `r : &f32` gets E3004.
                let reference_to_a_number = match &obj_ty {
                    Type::Borrow { inner, .. } if matches!(**inner, Type::Scalar(_)) => {
                        Some(obj_ty.clone())
                    }
                    _ => None,
                };
                // Look through a Pinned/Ref device wrapper to the underlying tensor so that
                // indexing a transferred tensor follows the same rule as a local one.
                let base = match obj_ty {
                    Type::Pinned(inner, _) | Type::Ref(inner, _) => *inner,
                    // A borrow indexes like what it borrows: `t[i]` on `&Tensor<f32, [N, D]>` is
                    // the row. Answering with the inner type applied the index to nothing, so
                    // `t[0][0]` was the row rather than the element (Vx#417).
                    Type::Borrow { inner, .. } => *inner,
                    other => other,
                };
                // A `Distinct` reads as its tensor. A write could make two elements equal.
                let base = match base {
                    Type::Distinct(inner) => {
                        if self.checking_assign_lhs && !self.speculating {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E4006,
                                "a `Distinct` tensor is read only: a write could make two of its \
                                 elements equal"
                                    .to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&ix_span)),
                            );
                        }
                        *inner
                    }
                    Type::DisjointRanges(inner) => {
                        if self.checking_assign_lhs && !self.speculating {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E4006,
                                "a `DisjointRanges` table is read only: a write could make two of \
                                 its ranges overlap"
                                    .to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&ix_span)),
                            );
                        }
                        *inner
                    }
                    other => other,
                };

                // When the array and the index are both known at compile time, the range
                // can be checked now instead of being left to a read at run time.
                // Run the type-based tensor check first; it returns whether it reported.
                // The value-based array check runs only when the type check did not report,
                // so a Tensor with a static shape gets one E8003, and an index the type
                // check skips (for example inside a closure) still gets the value check.
                let mut type_reported = false;
                if let Type::Tensor(_, dims, placement) = &base {
                    type_reported =
                        self.check_tensor_index_in_range(dims, idx, &ix_span, proved_in_range);
                    if self.is_register_space(placement.as_ref()) {
                        self.check_register_index(obj, idx, &ix_span);
                    }
                    if dims.len() == 1 && self.is_shared_space(placement.as_ref()) {
                        self.unroll_for_lane_element(obj, idx);
                    }
                }
                if !self.speculating && !type_reported {
                    let tmp_env = self.consteval_values_for_all(&[&**obj, &**idx]);
                    if let (Some(Value::Array(items)), Some(index_val)) =
                        (self.eval_expr(obj, &tmp_env), self.eval_expr(idx, &tmp_env))
                    {
                        if Self::array_index(&index_val, items.len()).is_none() {
                            let shown = match &index_val {
                                Value::Int(i) => i.to_string(),
                                Value::Number(n) => n.to_string(),
                                other => format!("{:?}", other),
                            };
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E8003,
                                format!(
                                    "index {} is out of range: this array has {} elements",
                                    shown,
                                    items.len()
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&ix_span)),
                            );
                        }
                    }
                }
                if let Type::Pointer(inner, _, _) = &base {
                    self.require_unsafe_raw_access("Indexing a raw pointer", &ix_span);
                    self.refuse_void_pointer_access(inner, "Indexing a raw pointer", &ix_span);
                    self.check_pointer_target_is_visible(&base, "Indexing a raw pointer", &ix_span);
                    self.refuse_move_through_raw_pointer(inner, consume, &ix_span);
                }
                if let Type::Pointer(inner, _, _) = base {
                    *inner
                } else if let (Type::Tensor(el_ty, dims, top), Expr::Range(range)) = (&base, &**idx)
                {
                    self.range_index_type(
                        el_ty.clone(),
                        dims,
                        top.clone(),
                        range,
                        &idx_ty,
                        &ix_span,
                    )
                } else if let Type::Tensor(el_ty, dims, top) = base {
                    if dims.is_empty() {
                        // A rank-0 tensor, `Tensor<f32, []>`, holds one number and has no index.
                        if !self.speculating {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3004,
                                format!(
                                    "Cannot index a value of type {}",
                                    Type::Tensor(el_ty, dims, top)
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&ix_span)),
                            );
                        }
                        Type::Unknown
                    } else if dims.len() > 1 {
                        // Partial index (S1): a rank-reduced slice of the remaining dimensions,
                        // e.g. `q[i]` on Tensor<f32,[N,D]> is a Tensor<f32,[D]> row view.
                        Type::Tensor(el_ty, dims[1..].to_vec(), top)
                    } else {
                        Type::Scalar(el_ty)
                    }
                } else if let Type::Simd(el_ty, lanes) = &base {
                    // A lane of a vector, `v[2]`. The index is a constant below the lane count,
                    // so each read is a `vector.extract` with no check at run time.
                    match Self::lane_index(idx) {
                        Some(i) if i < *lanes => Type::Scalar(el_ty.clone()),
                        _ => {
                            if !self.speculating {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3004,
                                    format!(
                                        "the index of a lane of {base} must be a number from 0 \
                                         to {}, written in the program",
                                        lanes - 1
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&ix_span)),
                                );
                            }
                            Type::Unknown
                        }
                    }
                } else if let Some(elem) = self.container_element_type(&base) {
                    // A user container (`Vec<T>`): its element type, resolved from the backing
                    // `data` pointer. `v[i]` on a `Vec<i32>` is `i32`, not the `f32` this used to
                    // default to (a bug coercion hid, #240).
                    //
                    // In read position the sugar rewrites to the container's own `get`, so both
                    // backends lower one construct -- the AST index lowering emitted a
                    // `memref.load` on the struct value here (Vx#398). A store place
                    // (`v[i] = x`) and a speculative probe keep the typed-only answer: the
                    // first is not a read, the second must not mutate the AST.
                    //
                    // `get` hands out a copy, so it exists only for a `Copy` element. Any other
                    // element is read through a reference, `*v.get_ref(i)`, which moving out of
                    // is E4008, as in Rust.
                    if !self.speculating && !self.checking_assign_lhs {
                        let by_copy = elem.has_generic_params() || self.is_copy(&elem);
                        let call = Expr::MethodCall(crate::syntax::MethodCallExpr {
                            base: obj.clone(),
                            method_name: if by_copy { "get" } else { "get_ref" }.into(),
                            type_args: None,
                            args: vec![(**idx).clone()],
                            span: ix_span,
                        });
                        let mut read = if by_copy {
                            call
                        } else {
                            Expr::Dereference(crate::syntax::expr::DereferenceExpr {
                                expr: Box::new(call),
                                ty: None,
                                span: ix_span,
                            })
                        };
                        let t = self.check_expr_type_flag(&mut read, consume);
                        *expr = read;
                        return t;
                    }
                    elem
                } else if base == Type::Unknown {
                    // Already-reported failure upstream; stay quiet (#294).
                    Type::Unknown
                } else {
                    // Never guess an element type. Defaulting to f32 here is what let #324
                    // hide: indexing produced f32 for every tensor whose element was not
                    // f32, and because f32 is the common case the wrong answer usually
                    // matched the right one. A wrong type that is right often enough is
                    // worse than an error, because it is discovered by the numbers being
                    // wrong somewhere else entirely.
                    if !self.speculating {
                        let message = match reference_to_a_number {
                            Some(r) => format!(
                                "Cannot index a value of type {r}: a reference to a number points \
                                 to one number only. To read a buffer, use a Vec, a tensor or a \
                                 raw pointer in unsafe code"
                            ),
                            None => format!("Cannot index a value of type {}", base),
                        };
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3004,
                            message,
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&ix_span)),
                        );
                    }
                    Type::Unknown
                }
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// `holder` gets a copy of the `&mut` in `from`, as in `let b = a` or `H { r : a }`. That
    /// reborrows `*from`, so `from` cannot be used while `holder` is. `holder_ty` is the type of
    /// the place that gets the copy, when the caller knows it.
    pub(crate) fn reborrow_mut_variable(
        &mut self,
        from: &IdentifierExpr,
        holder: &crate::hir::env::Holder,
        holder_ty: Option<&Type>,
    ) {
        self.reborrow_mut_variable_to(from, Some(holder), holder_ty);
    }

    pub(crate) fn reborrow_mut_variable_to(
        &mut self,
        from: &IdentifierExpr,
        holder: Option<&crate::hir::env::Holder>,
        holder_ty: Option<&Type>,
    ) {
        if self.speculating
            || holder == Some(&self.holder_of_use(from))
            || !matches!(
                self.type_of_local(from),
                Some(Type::Borrow { is_mut: true, .. })
            )
        {
            return;
        }
        // Inside the value of `let holder = ..`, as for a branch's value, the `let` checks the
        // reborrow when the value is done.
        let in_a_let = holder.is_some_and(|h| self.borrow.is_pending_let(h));
        if !in_a_let {
            self.refuse_a_mut_copy_while_shared(from, holder_ty);
        }
        self.borrow.record(
            &self.borrowed_var_of_use(from),
            BorrowRecord {
                carried_from: None,
                through_reference: false,
                is_mut: true,
                scope_depth: self.target_borrow_depth(holder),
                borrower: holder.cloned(),
                path: Vec::new(),
            },
        );
        // A write through the holder changes what `from` points at, as after `&mut *from`.
        self.note_a_change_behind(from);
    }

    /// E4003 when the `&mut` in `from` goes to a place of type `to` while a shared borrow of
    /// `*from` is in use. That place can write what `from` points at, as `&mut *from` can. A
    /// place of type `&T` gets a shared reborrow, which a shared borrow allows. A `&mut` borrow
    /// already makes the read of `from` an error (E4002).
    pub(crate) fn refuse_a_mut_copy_while_shared(
        &mut self,
        from: &IdentifierExpr,
        to: Option<&Type>,
    ) {
        if self.speculating
            || matches!(to, Some(Type::Borrow { is_mut: false, .. }))
            || !matches!(
                self.type_of_local(from),
                Some(Type::Borrow { is_mut: true, .. })
            )
        {
            return;
        }
        let base = self.borrowed_var_of_use(from);
        let Some(b) = self
            .borrow
            .live_borrows(&base)
            .iter()
            .find(|b| !b.is_mut)
            .cloned()
        else {
            return;
        };
        let at = self.errors.at;
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4003,
            format!(
                "Cannot borrow '{}' as mutable because it is also borrowed as immutable.{}",
                from.name,
                self.held_by_note(&b, &base)
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
        );
    }

    /// In `let h = H { r : a }`, the `let` checks only the variables that its whole value can be.
    /// So a field of a literal, or a payload of a variant, checks the copy of a `&mut` itself.
    pub(crate) fn refuse_a_mut_copy_into_a_pending_let(
        &mut self,
        holder: Option<&crate::hir::env::Holder>,
        value: &Expr,
        part_ty: &Type,
    ) {
        if holder.is_some_and(|h| self.borrow.is_pending_let(h)) {
            for from in Self::value_variables(value) {
                self.refuse_a_mut_copy_while_shared(&from, Some(part_ty));
            }
        }
    }

    /// The type of what a literal stores in a part of type `part_ty` from a value of type
    /// `value_ty`. A `&mut` value in a `&T` part is a shared reborrow.
    pub(crate) fn stored_part_type<'t>(part_ty: &'t Type, value_ty: &'t Type) -> &'t Type {
        match (part_ty, value_ty) {
            (_, Type::Unknown) | (Type::Borrow { is_mut: false, .. }, Type::Borrow { .. }) => {
                part_ty
            }
            _ => value_ty,
        }
    }

    fn record_result_borrow(
        &mut self,
        base: &crate::hir::borrow_cx::BorrowedVar,
        path: Vec<String>,
        is_mut: bool,
        through_reference: bool,
    ) {
        let borrower = self.current_assignment_target.holder();
        let depth = self.target_borrow_depth(borrower.as_ref());
        self.borrow.record(
            base,
            BorrowRecord {
                carried_from: None,
                through_reference,
                is_mut,
                scope_depth: depth,
                borrower,
                path,
            },
        );
    }

    pub(crate) fn check_borrow_expr(&mut self, expr: &mut Expr) -> Type {
        match expr {
            Expr::Borrow(BorrowExpr {
                expr: inner,
                is_mut,
                span,
            }) => {
                // Taken first, so that a borrow inside this one does not see it.
                let operand_of = self.borrow.direct_operand_of.take();
                // Taking a reference to a placed tensor reads nothing. The reference keeps the
                // placement in its type, so each read through it is checked where it happens.
                let borrows_placed = Self::extract_base_and_path(inner).is_some()
                    && self.check_expr_type_probe(inner).placement().is_some();
                if *is_mut && !self.speculating {
                    self.index_through_index_mut(inner);
                    if let Expr::Identifier(v) = &**inner {
                        let key = self.local_of_use(v);
                        let target = key.and_then(|k| self.borrow.store_target_vars.get_mut(&k));
                        if let Some(target) = target {
                            target.field_holders = None;
                        }
                    }
                }
                if *is_mut {
                    self.record_change(inner);
                    // A borrow of a field, or of the memory behind a field, can change only that
                    // field or that memory.
                    if !self.end_the_facts_of_a_field(inner) {
                        self.note_a_change_to(inner);
                    }
                }
                let old_allow = self.allow_cross_topology;
                self.allow_cross_topology |= borrows_placed;
                let old_borrowed = self.borrowed_name.take();
                if let Expr::Identifier(id) = &**inner {
                    self.borrowed_name = Some(id.span);
                }
                // `&r.unwrap()` borrows the value that the call gives, and the call moves `r`.
                let inner_is_a_call = matches!(&**inner, Expr::MethodCall(_));
                // A block gives its value away, as in Rust: `&if c { a } else { b }` moves `a`
                // or `b`. When that value has something to drop, the statement drops it at its
                // end, as it drops the value of `&make()`. A tensor keeps the rules it has.
                let takes_a_block_value = Self::is_a_block_value(inner)
                    && !matches!(self.check_expr_type_probe(inner), Type::Tensor(..));
                let inner_ty =
                    self.check_expr_type_flag(inner, inner_is_a_call || takes_a_block_value);
                self.drops_note_borrowed_value(inner, &inner_ty);
                self.borrowed_name = old_borrowed;
                self.allow_cross_topology = old_allow;
                // Quiet when a reference to a reference is what was asked for, as in
                // `let q : &&i64 = &&a;`.
                let asked_for = matches!(
                    &self.expected_type,
                    Some(Type::Borrow { inner, .. }) if matches!(**inner, Type::Borrow { .. })
                );
                if matches!(**inner, Expr::Borrow(_)) && !asked_for && !self.speculating {
                    self.errors.warn(
                        crate::diagnostic::DiagnosticCode::W1006,
                        "this borrows a borrow: `&&x` is a reference to a reference, where `&x` \
                         was probably meant",
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
                if *is_mut {
                    // `&mut *r`, `&mut r[2]` or `&mut r.f` through a shared `r` would make a
                    // `&mut` out of a `&`. A `mut` variable would not help then.
                    if self.shared_reference_in_place(inner).is_some() {
                        if !self.speculating {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E4006,
                                "this borrows `&mut` through a shared reference (`&`), which only \
                                 allows reading"
                                    .to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                            );
                        }
                    } else if let Some(root) = self.read_only_root(inner).cloned() {
                        self.report_read_only(&root, "it cannot be borrowed `&mut`", span);
                    }
                    self.check_broadcast_not_written(inner, "this makes a `&mut` borrow of", span);
                    self.check_const_pointer_change(inner, "this makes a `&mut` borrow of");
                    self.check_field_change(inner, "this `&mut` can change");
                }

                let direct = Self::extract_base_and_path(inner);
                // The variable at the root of the place, as `v` in `&v[1]` and `rq` in `&*rq`.
                let root = crate::hir::places::root_use(inner);
                let is_a_reference = |c: &Self| {
                    let ty = root.and_then(|root| c.lookup_local(root));
                    matches!(ty, Some((Type::Borrow { .. }, _)))
                };
                // `&t.v` with `t : &S` borrows through `t`, as `&*rq` does.
                let through_ref = direct
                    .as_ref()
                    .is_some_and(|(_, path)| !path.is_empty() && is_a_reference(self));
                let is_reborrow = direct.is_none() || through_ref;
                let place =
                    (direct.or_else(|| self.reborrow_base_and_path(inner))).map(|(name, path)| {
                        let root = root.expect("a place with a name has a root variable");
                        assert_eq!(root.name.as_ref(), name.as_str());
                        (root, path)
                    });
                // `&p.b` is valid as long as `p`, so it gets the block of `p`, not the block where
                // it is written. Through a reference `p`, what `p` points at outlives `p`.
                let region = place.as_ref().map_or(self.scopes.len(), |(root, _)| {
                    (self.scope_depth_of_use(root) + 1).min(self.scopes.len())
                });
                if let Some((root, mut path)) = place {
                    if self.is_broadcast_root_use(root) {
                        crate::hir::places::collapse_indices(&mut path);
                    }
                    if *is_mut {
                        self.check_two_mut_element_borrows(root, &path, span);
                    }
                    let base = self.borrowed_var_of_use(root);
                    self.check_borrow_conflicts_of(&base, &path, *is_mut, operand_of, span);
                    if !self.speculating {
                        // `&*rq` points at what `rq` points at, and keeps it borrowed after
                        // `rq`'s last use. Conflicts are checked on `rq`, which already holds
                        // its own borrow of it.
                        if is_reborrow {
                            // What `rq` only borrows shared, `&mut *rq` cannot change either.
                            for (owner, mut owner_path, owner_mut) in self
                                .borrow
                                .borrowed_by_with_mutability(&self.holder_of_use(root))
                            {
                                if !path.is_empty() {
                                    crate::hir::places::push_whole(&mut owner_path);
                                }
                                self.record_result_borrow(
                                    &owner,
                                    owner_path,
                                    *is_mut && owner_mut,
                                    false,
                                );
                            }
                        }
                        // `&v[1]` with `v` a view points into what `v` views, and keeps it
                        // borrowed after the last use of `v`. Conflicts are checked on `v`,
                        // which holds its own borrow of it.
                        if self.view_for_use(root).is_some() {
                            let view = self.view_into(root, path.clone());
                            for (owner, owner_path) in view.owners.iter().chain(&view.behind) {
                                self.record_result_borrow(
                                    owner,
                                    owner_path.clone(),
                                    *is_mut,
                                    false,
                                );
                            }
                        }
                        let through_reference = is_reborrow && is_a_reference(self);
                        self.record_result_borrow(&base, path, *is_mut, through_reference);
                        // Whoever holds a mutable borrow can write through it, and the
                        // evaluator does not follow that. The variable stops having a
                        // compile-time value rather than keeping the one it had.
                        if *is_mut {
                            self.consteval_forget(root);
                        }
                    }
                }

                Type::Borrow {
                    inner: Box::new(inner_ty),
                    mem_space: None,
                    is_mut: *is_mut,
                    region_id: region,
                }
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// In the place of a `&mut`, `a[i]` on a type with `IndexMut` becomes `*a.index_mut(i)`, as in
    /// Rust, also inside `a[i][j]` and `a[i].f`. A read `a[i]` of a `Copy` element is a copy, so
    /// a `&mut` of it pointed at the copy, and a write through it was lost.
    pub(crate) fn index_through_index_mut(&mut self, place: &mut Expr) {
        match place {
            Expr::MemberAccess(m) => self.index_through_index_mut(&mut m.base),
            Expr::IndexAccess(ix) => {
                self.index_through_index_mut(&mut ix.base);
                let ty = match self.operand_type(&ix.base) {
                    Type::Borrow { inner, .. } => *inner,
                    ty => ty,
                };
                let has_index_mut = Self::is_user_type(&ty)
                    && self
                        .resolve_method_in_impls(&ty, &"index_mut".into(), &mut HashMap::new())
                        .is_some();
                if has_index_mut {
                    let span = ix.span;
                    let call = Expr::MethodCall(crate::syntax::MethodCallExpr {
                        base: ix.base.clone(),
                        method_name: "index_mut".into(),
                        type_args: None,
                        args: vec![(*ix.index).clone()],
                        span,
                    });
                    *place = Expr::Dereference(crate::syntax::expr::DereferenceExpr {
                        expr: Box::new(call),
                        ty: None,
                        span,
                    });
                }
            }
            _ => {}
        }
    }

    /// Two `&mut` borrows of different elements of one variable, `&mut a[0]` and `&mut a[1]`,
    /// are refused even though they do not overlap: the code generators cannot hold both yet.
    /// Borrows of different fields, `&mut p.x` and `&mut p.y`, are fine.
    fn check_two_mut_element_borrows(
        &mut self,
        root: &IdentifierExpr,
        path: &[String],
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let name = &root.name;
        // A token of a lane copy holds its borrow with no reference that the code generators
        // keep.
        let copy_tokens: Vec<crate::hir::env::Holder> = (self.tokens.iter())
            .filter(|(t, _)| {
                self.type_of_local(t)
                    .is_some_and(crate::syntax::types::is_copy_token)
            })
            .map(|(t, _)| crate::hir::env::Holder {
                name: t.name.to_string(),
                local: t.local,
            })
            .collect();
        let base = self.borrowed_var_of_use(root);
        let live = self.borrow.live_borrows(&base).to_vec();
        let other_element = live.iter().any(|b| {
            // Overlapping borrows are refused by `check_borrow_conflicts_of` already.
            b.is_mut
                && !self.borrow.held_by_pending_let(b)
                && !copy_tokens.iter().any(|t| b.is_held_by(t))
                && !self.places_may_alias(path, &b.path)
                && path
                    .iter()
                    .zip(&b.path)
                    .find(|(x, y)| x != y)
                    .is_some_and(|(x, y)| x.starts_with('[') && y.starts_with('['))
        });
        if other_element {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4004,
                format!(
                    "Cannot borrow an element of '{name}' as mutable while another element of \
                     it is borrowed as mutable. Two `&mut` borrows into one value are not \
                     supported yet; finish with the first before taking the second."
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
    }

    /// An atomic operation through the reference of the use `id` changes what it points at. Code
    /// that runs at the same time must not read that with a plain read (E4003): a task that holds
    /// it, or, for an operation in a task, the code around the task.
    fn check_atomic_change_through(&mut self, id: &IdentifierExpr) {
        let (name, span) = (&id.name, &id.span);
        let outside = self
            .local_with_depth(id)
            .is_some_and(|(_, _, d)| self.tasks.outside_the_task(d));
        let holder = self.holder_of_use(id);
        for (base, path) in self.borrow.borrowed_by(&holder) {
            for b in &self.borrow.live_borrows(&base).to_vec() {
                let plain_read =
                    !b.is_mut && !b.is_held_by(&holder) && self.places_may_alias(&path, &b.path);
                if plain_read && (outside || crate::hir::check::tasks::is_task_hold(b)) {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4003,
                        format!(
                            "Cannot change '{base}' through '{name}' with an atomic operation, \
                             because it is also borrowed as immutable.{}",
                            self.held_by_note(b, &base)
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                    return;
                }
            }
        }
    }

    /// A new borrow of the `path` of `var` must not overlap a live one unless both are shared:
    /// E4004 under a mutable borrow, E4003 for a mutable borrow under a shared one.
    /// `operand_of` is the call or literal of which the borrow is an operand, as
    /// [`crate::hir::borrow_cx::BorrowCx::direct_operand_of`] gives it.
    pub(crate) fn check_borrow_conflicts_of(
        &mut self,
        var: &crate::hir::borrow_cx::BorrowedVar,
        path: &[String],
        is_mut: bool,
        operand_of: Option<usize>,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let name = var.name.as_ref();
        // NLL: `live_borrows` sweeps dead borrows first, so a borrow whose borrower is no longer
        // used does not block a new one (#276).
        // One error: E4004 over E4003, and of the borrows it conflicts with, the one with the
        // longest note says the most.
        let mut report: Option<(crate::diagnostic::DiagnosticCode, String)> = None;
        // An atomic operation changes the tensor. For code that runs at the same time it is a
        // write: a task that holds the tensor, or the code around the task when the operation is
        // in the task. Atomic operations of two tasks do not conflict.
        let atomic = self.tasks.atomic_operand;
        let outside = atomic
            && self
                .local_with_depth(&var.as_use())
                .is_some_and(|(_, _, d)| self.tasks.outside_the_task(d));
        let base = var.clone();
        for b in &self.borrow.live_borrows(&base).to_vec() {
            // Split borrows: skip a record whose path is disjoint from this borrow's.
            if !self.places_may_alias(path, &b.path) {
                continue;
            }
            if atomic && crate::hir::check::tasks::is_atomic_hold(b) {
                continue;
            }
            // The call reports a conflict with an earlier operand of its own: a borrow that the
            // value of a `let` holds, or the call's receiver. Outside a `let`, it is reported here.
            if self.borrow.made_by_an_operand_of(operand_of, &base, b)
                && (self.borrow.held_by_pending_let(b)
                    || self.borrow.receiver_hold(&base, b).is_some())
            {
                continue;
            }
            // A later part of the value of a `let` may share what an earlier part borrows, but
            // not borrow it `&mut` (A2 in borrow_check_sequence_points_for_calls.md). A `&mut`
            // that an earlier call returned is in use already, so a read conflicts with it.
            if !is_mut
                && self.borrow.held_by_pending_let(b)
                && (!b.is_mut || self.borrow.made_by_an_open_operand(&base, b))
                || self.borrow.is_pointer_argument(&base, b)
            {
                continue;
            }
            let atomic_write =
                !is_mut && atomic && (outside || crate::hir::check::tasks::is_task_hold(b));
            // A call of a `&mut self` method reserves its receiver: a read may share it, but a
            // second `&mut` may not.
            let reserved = is_mut && self.borrow.receiver_hold(&base, b).is_some_and(|(_, m)| m);
            let found = if b.is_mut || reserved {
                (
                    crate::diagnostic::DiagnosticCode::E4004,
                    format!(
                        "Cannot borrow '{}' because it is already borrowed as mutable.{}",
                        name,
                        self.held_by_note(b, &base)
                    ),
                )
            } else if is_mut || atomic_write {
                let what = if atomic_write {
                    format!("change '{name}' with an atomic operation")
                } else {
                    format!("borrow '{name}' as mutable")
                };
                (
                    crate::diagnostic::DiagnosticCode::E4003,
                    format!(
                        "Cannot {what} because it is also borrowed as immutable.{}",
                        self.held_by_note(b, &base)
                    ),
                )
            } else {
                continue;
            };
            Self::keep_the_better_report(&mut report, found);
        }
        if let Some((code, message)) = report {
            self.errors.error_with_code(
                code,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            self.drop_access_error_for(name, span);
        }
    }

    /// Keep the better of `kept` and `found`: E4004 over E4003, and then the longer message.
    fn keep_the_better_report(
        kept: &mut Option<(crate::diagnostic::DiagnosticCode, String)>,
        found: (crate::diagnostic::DiagnosticCode, String),
    ) {
        use crate::diagnostic::DiagnosticCode::E4004;
        let rank = |(code, message): &(crate::diagnostic::DiagnosticCode, String)| {
            (*code == E4004, message.len())
        };
        if kept.as_ref().is_none_or(|k| rank(k) < rank(&found)) {
            *kept = Some(found);
        }
    }

    /// A place reached through a reference variable, `*m`, `(*m).f` or `(*m)[i]`, rooted at that
    /// variable: `&mut *m` borrows `m`, so `m` cannot be used while the reborrow is. A raw
    /// pointer has no borrows to track.
    pub(crate) fn reborrow_base_and_path(&self, e: &Expr) -> Option<(String, Vec<String>)> {
        match e {
            Expr::Dereference(d)
                if matches!(self.check_expr_type_probe(&d.expr), Type::Borrow { .. }) =>
            {
                Self::extract_base_and_path(&d.expr)
                    .or_else(|| self.reborrow_base_and_path(&d.expr))
            }
            Expr::MemberAccess(m) => {
                let (root, mut path) = self.reborrow_base_and_path(&m.base)?;
                path.push(m.member.to_string());
                Some((root, path))
            }
            Expr::IndexAccess(i) => {
                let (root, mut path) = self.reborrow_base_and_path(&i.base)?;
                crate::hir::places::push_index(&mut path, &i.index);
                Some((root, path))
            }
            _ => None,
        }
    }

    /// Base variable and field path of an lvalue, in the checker's `String` representation (its
    /// `BorrowRecord.path` is `Vec<String>`). A thin adapter over the shared `places::base_and_path` —
    /// one derivation for both the checker and the flat lowerer (#275 §16.2).
    pub(crate) fn extract_base_and_path(expr: &Expr) -> Option<(String, Vec<String>)> {
        crate::hir::places::base_and_path(expr).map(|(root, path)| {
            (
                root.to_string(),
                path.iter().map(|s| s.to_string()).collect(),
            )
        })
    }

    /// Base variable and field path a reference *argument* reborrows, seeing through a leading `&`
    /// and an `as` cast. `foo(m)`, `foo(&m.slot)` and `foo((&mut m) as *mut T)` all reborrow
    /// storage rooted at `m`; the summary-driven persist decision (#243) keys on that base.
    /// Returns `None` for arguments with no nameable base (`foo(&5)`, `foo(g())`).
    pub(crate) fn arg_reborrow_base(arg: &Expr) -> Option<(String, Vec<String>)> {
        match arg {
            Expr::AsCast(cast) => Self::arg_reborrow_base(&cast.expr),
            Expr::Borrow(b) => Self::extract_base_and_path(&b.expr),
            other => Self::extract_base_and_path(other),
        }
    }

    /// Whether `arg` is a borrow written at the call, also under a cast: `&mut b`, or
    /// `(&mut b) as *mut u8`.
    pub(crate) fn is_written_borrow(arg: &Expr) -> bool {
        match arg {
            Expr::AsCast(cast) => Self::is_written_borrow(&cast.expr),
            e => matches!(e, Expr::Borrow(_)),
        }
    }

    /// True for the reference-shaped types (`&T`, `&mut T`, raw pointers, `Ref<T>`). These are
    /// the types the return-escape and reborrow analyses (#243) reason about.
    pub(crate) fn is_ref_type(ty: &Type) -> bool {
        matches!(ty, Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..))
    }

    /// True for a *mutable* reference type (`&mut T` / `*mut T`).
    pub(crate) fn is_mut_ref(ty: &Type) -> bool {
        matches!(
            ty,
            Type::Borrow { is_mut: true, .. } | Type::Pointer(_, _, true)
        )
    }

    /// Return-escape provenance (#243): where does the reference produced by `expr` root?
    /// `None` when `expr` is not a reference (nothing to check). `External` when it roots in a
    /// caller-owned reference parameter (safe to return); `Local` when it roots in a
    /// function-local slot, a by-value binding, or a temporary (returning it would dangle).
    pub(crate) fn ref_provenance_of(
        &mut self,
        expr: &Expr,
    ) -> Option<crate::hir::env::RefProvenance> {
        use crate::hir::env::RefProvenance;
        // The value of a block: the check of the block found it while the block's variables
        // were in scope.
        if let Some(found) = self.kept_block_value(expr) {
            return found;
        }
        match expr {
            // `&base` / `&base.field`: a fresh borrow. It is safe to return only when it reborrows
            // *through* a caller-owned reference parameter (e.g. `&m.slot` for `m: &Map`).
            // Borrowing a by-value parameter, a local, or a temporary all yield stack-local refs.
            Expr::Borrow(b) => {
                // `&mut *p` borrows whatever `p` points at, not a temporary: it points
                // wherever `p` does. Through a raw pointer that is nowhere the checker
                // tracks, which is the pointer's design.
                // The same for a place reached through one, `&(*p).data[i]`.
                let mut place = &*b.expr;
                loop {
                    match place {
                        Expr::Dereference(d) => return self.ref_provenance_of(&d.expr),
                        Expr::MemberAccess(m)
                            if Self::is_ref_type(&self.check_expr_type_probe(&m.base)) =>
                        {
                            return self.ref_provenance_of(&m.base);
                        }
                        Expr::MemberAccess(m) => place = &m.base,
                        Expr::IndexAccess(i) => place = &i.base,
                        _ => break,
                    }
                }
                // `&mut tensor_view_2d(p, ..)` names the memory `p` points at, as `&mut *p` does.
                // So does a borrow of a variable that holds such a view, or of a part of it.
                if let Some(p) = Self::foreign_view_pointer(place) {
                    return self.ref_provenance_of(p);
                }
                if let Some((_, path)) = Self::extract_base_and_path(&b.expr) {
                    let base = crate::hir::places::root_use(&b.expr).expect("a place has a root");
                    if let Some(provenance) = self.foreign_view_provenance_of_use(base) {
                        return provenance;
                    }
                    // `&m.slot` reaches the caller's memory through `m`. `&m` is the address
                    // of the parameter itself, in this function's frame.
                    let through_the_parameter = if path.is_empty() {
                        None
                    } else {
                        self.ref_param_provenance(base)
                    };
                    Some(
                        through_the_parameter
                            .unwrap_or_else(|| RefProvenance::Local(self.frame_depth_of(base))),
                    )
                } else if self.drops_frees_borrowed_temporary(place) {
                    // `&make()` of a struct that is dropped at the end of the statement.
                    Some(RefProvenance::Local(RefProvenance::STATEMENT_END))
                } else {
                    // `&5`, `&(a + b)`, `&f()` — borrows an unnamed temporary.
                    self.unnamed_value()
                }
            }
            // A bare reference variable: a reference parameter is external; a local binding carries
            // whatever provenance we recorded at its `let`. An untracked reference identifier is
            // left unresolved (`None`) rather than guessed, to avoid false escapes.
            Expr::Identifier(id) => self.binding_ref_provenance_of_use(id),
            // A call yielding a reference reborrows from its reference arguments: local iff any
            // reference argument is local (e.g. `identity(&x)` for a local `x`).
            Expr::FunctionCall(fc) => {
                // A closure invocation is rewritten to `Closure_N_call(<env>, real_args..)`, where
                // the env (slot 0) carries the captures and is a local. Whether to count it toward
                // the result's provenance depends on what the closure body actually returns (#269):
                // a reference derived from a real *parameter* (`|q| &q.slot`) is safe — skip the env
                // and join the real arguments; a reference derived from the *env* (a captured local,
                // `|| &x`) or a body local is an escape — keep the env so its `Local` provenance is
                // seen. The closure's own return summary tells them apart.
                let name = fc.name.as_ref();
                let is_closure_call =
                    name.starts_with("Closure_") && name.ends_with("_call") && !fc.args.is_empty();
                let skip_env = is_closure_call
                    && self
                        .mono
                        .functions
                        .iter()
                        .find(|f| f.0.name.as_ref() == name)
                        .map(|f| crate::hir::provenance::compute_return_provenance(&f.0))
                        .is_some_and(|rp| {
                            // Skip the env only when the return derives from real parameters
                            // (slots >= 1), never the env (slot 0). Local / AnyParam / unknown keep
                            // the env, conservatively.
                            matches!(
                                rp,
                                crate::hir::provenance::ReturnProvenance::FromParams { into, held }
                                    if (into | held) & 1 == 0
                            )
                        });
                if skip_env {
                    return self.join_arg_provenance(&fc.args[1..]);
                }
                // The callee's summary says which arguments the result can point through.
                use crate::hir::provenance::{ArgFlow, ReturnProvenance};
                let summary = self.call_summary(fc);
                if !matches!(summary, ReturnProvenance::FromParams { .. }) {
                    return self.join_arg_provenance(&fc.args);
                }
                let mut joined = RefProvenance::External;
                let not_kept = self.not_kept_by(fc.name.as_ref());
                for (i, arg) in fc.args.iter().enumerate() {
                    let part = match Self::call_arg_flow(summary, not_kept, i) {
                        ArgFlow::Into => self.ref_provenance_of(arg),
                        ArgFlow::HeldOnly => self.held_provenance_of(arg),
                        ArgFlow::NotInResult => None,
                    };
                    if let Some(part) = part {
                        joined = RefProvenance::join(joined, part);
                    }
                }
                Some(joined)
            }
            Expr::MethodCall(mc) => {
                let mut provs: Vec<&Expr> = vec![mc.base.as_ref()];
                provs.extend(mc.args.iter());
                self.join_arg_provenance_exprs(&provs)
            }
            // A value that holds references points wherever they point. A struct literal
            // is local if any field value is; the same for an enum payload. Without this a
            // `&local` returned inside a `View { r : &local }` was never looked at (#860).
            Expr::StructInit(s) => {
                // A closure literal has become a struct of the variables it uses. Turning it
                // into a `ClosureK` keeps a pointer to a copy in this frame, so one that uses
                // anything points here, and also where the values it uses point. One that uses
                // nothing points nowhere.
                if s.name.starts_with("Closure_") {
                    if s.fields.is_empty() {
                        return None;
                    }
                    let copy = self.unnamed_value();
                    let uses = self.join_value_provenance(s.fields.iter().map(|(_, e)| e));
                    return Self::join_provenances(vec![copy, uses]);
                }
                self.join_value_provenance(s.fields.iter().map(|(_, e)| e))
            }
            Expr::EnumVariant(v) => self.join_value_provenance(v.payload.iter().flatten()),
            // Reading a field or an element gives a piece of the value read from.
            Expr::MemberAccess(m) => self.ref_provenance_of(&m.base),
            Expr::IndexAccess(i) => self.ref_provenance_of(&i.base),
            Expr::AsCast(c) => self.ref_provenance_of(&c.expr),
            // `*p` copies out what `p` points at, so it points wherever that does.
            Expr::Dereference(d) => self.ref_provenance_of(&d.expr),
            // A branch used as a value, which no check kept: the join of what each branch can
            // produce.
            Expr::If(i) => {
                let blocks = std::iter::once(&i.then_block[..]).chain(i.else_block.as_deref());
                let parts = blocks
                    .map(|b| self.block_value_provenance(b, None, true))
                    .collect();
                Self::join_provenances(parts)
            }
            Expr::Match(m) => {
                let parts = m
                    .arms
                    .iter()
                    .map(|a| self.block_value_provenance(&a.body, None, true))
                    .collect();
                Self::join_provenances(parts)
            }
            Expr::UnsafeBlock(UnsafeBlockExpr { stmts, ret, .. })
            | Expr::TaskBlock(TaskBlockExpr { stmts, ret, .. }) => {
                self.block_value_provenance(stmts, ret.as_deref(), true)
            }
            _ => None,
        }
    }

    /// Where the references that `arg` holds point. For `&v` that is what `v` holds, when the
    /// checker knows it. Otherwise it is where `arg` itself points, which is never less.
    fn held_provenance_of(&mut self, arg: &Expr) -> Option<crate::hir::env::RefProvenance> {
        if let Expr::Borrow(b) = arg {
            if let Some(p) = self.ref_provenance_of(&b.expr) {
                return Some(p);
            }
        }
        self.ref_provenance_of(arg)
    }

    /// Join the provenance of the parts of one value: local if any part is local, external
    /// if any part is known and none is local, nothing if nothing is known. Unlike a call's
    /// arguments, a value with no known part is not assumed to point anywhere.
    fn join_value_provenance<'e>(
        &mut self,
        parts: impl Iterator<Item = &'e Expr>,
    ) -> Option<crate::hir::env::RefProvenance> {
        Self::join_provenances(parts.map(|e| self.ref_provenance_of(e)).collect())
    }

    /// [`Self::scope_depth_of_use`], except that in a closure body a variable from outside the
    /// closure is at the closure's depth: each call copies it into the call's own frame.
    fn frame_depth_of(&self, id: &IdentifierExpr) -> usize {
        let depth = self.scope_depth_of_use(id);
        match self.mono.closure_depths.last() {
            Some(&closure) if depth < closure => closure,
            _ => depth,
        }
    }

    /// Where a value with no name, such as `&5`, points: into the block open now. While the value
    /// of a block is found, the code that uses that value decides it. See `BlockValue`.
    fn unnamed_value(&mut self) -> Option<crate::hir::env::RefProvenance> {
        match &mut self.borrow.finding_block_value {
            Some(found) => {
                *found = true;
                None
            }
            None => Some(crate::hir::env::RefProvenance::Local(
                self.current_scope_depth(),
            )),
        }
    }

    /// The provenance of the value of the block `expr`, when its check kept it.
    fn kept_block_value(&mut self, expr: &Expr) -> Option<Option<crate::hir::env::RefProvenance>> {
        let key = Self::block_value_key(expr)?;
        let value = *self.borrow.block_value_provenances.get(&key)?;
        let unnamed = if value.unnamed {
            self.unnamed_value()
        } else {
            None
        };
        Some(Self::join_provenances(vec![value.provenance, unnamed]))
    }

    /// The depth of the innermost scope open now; the function's parameters are at 0 or 1.
    pub(crate) fn current_scope_depth(&self) -> usize {
        self.scopes.len().saturating_sub(1)
    }

    /// Whether no variable named `name` hides another one. The borrow table names variables, so
    /// two variables of one name share their records.
    pub(crate) fn declared_once(&self, name: &str) -> bool {
        self.scopes.iter().filter(|s| s.contains_key(name)).count() == 1
    }

    /// The depth of the scope that declares the variable of the use `id`. Vx has no globals, so
    /// a variable that is not open any more was declared in a block that has already ended,
    /// deeper than here.
    pub(crate) fn scope_depth_of_use(&self, id: &IdentifierExpr) -> usize {
        self.local_with_depth(id)
            .map_or(self.current_scope_depth() + 1, |(_, _, depth)| depth)
    }

    fn join_provenances(
        parts: Vec<Option<crate::hir::env::RefProvenance>>,
    ) -> Option<crate::hir::env::RefProvenance> {
        parts
            .into_iter()
            .flatten()
            .reduce(crate::hir::env::RefProvenance::join)
    }

    /// The key of the value of an `if`, a `match` or an `unsafe` block in
    /// `block_value_provenances`. A `tasks` or `spawn` block is an `unsafe` block once it is
    /// checked.
    pub(crate) fn block_value_key(expr: &Expr) -> Option<crate::syntax::Span> {
        match expr {
            Expr::If(i) => Self::if_value_key(i),
            Expr::Match(m) => Self::match_value_key(m.span, &m.arms),
            Expr::UnsafeBlock(u) => Self::body_value_key(u.span, &u.stmts),
            _ => None,
        }
    }

    /// [`Self::block_value_key`] of an `unsafe`, `tasks` or `spawn` block at `span`.
    pub(crate) fn body_value_key(
        span: crate::syntax::Span,
        stmts: &[Statement],
    ) -> Option<crate::syntax::Span> {
        Self::block_value_key_of(span, [stmts])
    }

    /// [`Self::block_value_key`] of an `if`.
    pub(crate) fn if_value_key(i: &IfExpr) -> Option<crate::syntax::Span> {
        let blocks = std::iter::once(&i.then_block[..]).chain(i.else_block.as_deref());
        Self::block_value_key_of(i.span, blocks)
    }

    /// [`Self::block_value_key`] of a `match` at `span`.
    pub(crate) fn match_value_key(
        span: crate::syntax::Span,
        arms: &[crate::syntax::expr::MatchArm],
    ) -> Option<crate::syntax::Span> {
        Self::block_value_key_of(span, arms.iter().map(|a| &a.body[..]))
    }

    /// The key of a block at `span` with the blocks `blocks` in it: its position. A block that
    /// the parser wrote, such as an `if` that a `match` on a tuple becomes, has no position. It
    /// takes the first position of a statement in it, or of a block in such a statement.
    fn block_value_key_of<'s>(
        span: crate::syntax::Span,
        blocks: impl IntoIterator<Item = &'s [Statement]>,
    ) -> Option<crate::syntax::Span> {
        let none = crate::syntax::Span::default();
        if span != none {
            return Some(span);
        }
        blocks.into_iter().flatten().find_map(|s| match s {
            _ if s.span() != none => Some(s.span()),
            Statement::ExprStmt(e) => Self::block_value_key(&e.expr),
            _ => None,
        })
    }

    /// [`Self::block_value_provenance`] of a block whose scope is still open. The check of an
    /// `if`, a `match` or another block calls this before the end of the block's scope.
    pub(crate) fn open_block_value_provenance(
        &mut self,
        stmts: &[Statement],
        value: Option<&Expr>,
        value_holds_ref: bool,
    ) -> crate::hir::borrow_cx::BlockValue {
        let outer = self.borrow.finding_block_value.replace(false);
        let provenance = self.block_value_provenance(stmts, value, value_holds_ref);
        let unnamed = std::mem::replace(&mut self.borrow.finding_block_value, outer);
        crate::hir::borrow_cx::BlockValue {
            provenance,
            unnamed: unnamed.expect("set above"),
        }
    }

    /// The provenance of the value of a block: of each `return` in it, and of each last value,
    /// an expression with no `;` or `value`. `value_holds_ref` is false when the block's value
    /// is unused or its type cannot hold a reference. Then only the blocks in those last values
    /// can give a provenance, through a `return`, and only what their checks kept is read. A
    /// `return` counts only when the function's return type can hold a reference.
    fn block_value_provenance(
        &mut self,
        stmts: &[Statement],
        value: Option<&Expr>,
        value_holds_ref: bool,
    ) -> Option<crate::hir::env::RefProvenance> {
        let returns_ref = self
            .current_return_type
            .as_ref()
            .is_none_or(|ty| self.type_can_hold_reference(ty));
        let mut parts = Vec::new();
        for s in stmts {
            match s {
                Statement::Return(r) if returns_ref => {
                    parts.extend(r.expr.as_ref().map(|e| self.ref_provenance_of(e)));
                }
                Statement::ExprStmt(e) if !e.has_semi => {
                    parts.push(self.last_value_provenance(&e.expr, value_holds_ref));
                }
                _ => {}
            }
        }
        if let Some(v) = value {
            parts.push(self.last_value_provenance(v, value_holds_ref));
        }
        Self::join_provenances(parts)
    }

    /// The provenance of `expr`, a last value of a block. See [`Self::block_value_provenance`].
    fn last_value_provenance(
        &mut self,
        expr: &Expr,
        value_holds_ref: bool,
    ) -> Option<crate::hir::env::RefProvenance> {
        if value_holds_ref {
            return self.ref_provenance_of(expr);
        }
        self.kept_block_value(expr).flatten()
    }

    /// Keeps `parts`, joined, as the value of the block at `key`, for a later `ref_provenance_of`
    /// of that block.
    pub(crate) fn keep_block_value_provenance(
        &mut self,
        key: Option<crate::syntax::Span>,
        parts: Vec<crate::hir::borrow_cx::BlockValue>,
    ) {
        if self.speculating {
            return;
        }
        let Some(key) = key else { return };
        let value = crate::hir::borrow_cx::BlockValue {
            provenance: Self::join_provenances(parts.iter().map(|p| p.provenance).collect()),
            unnamed: parts.iter().any(|p| p.unnamed),
        };
        self.borrow.block_value_provenances.insert(key, value);
    }

    /// True when the checker can see into `ty` well enough to decide whether it
    /// holds a reference. A name it cannot find, such as an alias or `Self`, is
    /// not visible; the escape gate should treat those as `Unknown`.
    pub(crate) fn type_is_visible_for_escape(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(name, _) | Type::Enum(name, _) => {
                let base = name.split('<').next().unwrap_or(name);
                name.starts_with("Closure")
                    || self.env.structs.contains_key(base)
                    || self
                        .mono
                        .generated_structs
                        .iter()
                        .any(|s| s.name.as_ref() == base)
                    || self.env.enums.contains_key(base)
            }
            Type::GenericInstance(base, args) => {
                self.type_is_visible_for_escape(base)
                    && args.iter().all(|a| self.type_is_visible_for_escape(a))
            }
            Type::Pointer(inner, ..)
            | Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Ref(inner, _)
            | Type::Borrow { inner, .. } => self.type_is_visible_for_escape(inner),
            _ => true,
        }
    }

    /// Could a value of type `ty` hold a reference into a stack frame? This is the gate for
    /// the escape checks: a returned `View { r : &i32 }` needs looking at, a returned `i32`
    /// does not.
    ///
    /// A raw pointer is left out on purpose -- it has no lifetime, by design -- except the
    /// one inside a `ClosureK`, which points at the frame that made the closure. A type this
    /// cannot see into, such as a type parameter, is assumed to.
    pub(crate) fn type_can_hold_reference(&self, ty: &Type) -> bool {
        self.type_can_hold_reference_in(ty, &mut std::collections::HashSet::new(), 0)
    }

    fn type_can_hold_reference_in(
        &self,
        ty: &Type,
        seen: &mut std::collections::HashSet<String>,
        depth: usize,
    ) -> bool {
        let is_closure_k = |name: &str| {
            name.strip_prefix("Closure")
                .and_then(|rest| rest.chars().next())
                .is_some_and(|c| c.is_ascii_digit())
        };
        match ty {
            Type::Borrow { .. } | Type::Ref(..) | Type::Closure(..) => true,
            Type::Generic(..) | Type::Unknown => true,
            Type::Struct(name, _) | Type::Enum(name, _) if is_closure_k(name) => true,
            // The struct a closure literal became. Its fields are the variables it uses, by
            // value, so it holds no reference yet -- but it is one pointer away from being a
            // `ClosureK` that points at this frame, and is tracked as if it were.
            Type::Struct(name, _) if name.starts_with("Closure_") => self
                .mono
                .generated_structs
                .iter()
                .any(|s| s.name == *name && !s.fields.is_empty()),
            Type::Struct(name, _) | Type::Enum(name, _) => {
                if !seen.insert(name.to_string()) {
                    return false;
                }
                self.declared_part_types(name, &[])
                    .iter()
                    .any(|t| self.type_can_hold_reference_in(t, seen, depth))
            }
            // `PhantomData<&T>` stores nothing, and says the struct holding it borrows a `T`, as
            // in Rust: how a struct over a raw pointer borrows what it points into.
            Type::GenericInstance(base, args) if matches!(&**base, Type::Struct(name, _) if name.as_ref() == "PhantomData") => {
                args.iter()
                    .any(|a| self.type_can_hold_reference_in(a, seen, depth))
            }
            // `Option<Ordering>` is asked about `Ordering`, not about the declared `T`,
            // which as a bare parameter would count as "could hold one".
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) if !is_closure_k(name) => {
                    if depth > MAX_TYPE_RECURSION_DEPTH {
                        return true;
                    }
                    if !seen.insert(ty.to_string()) {
                        return false;
                    }
                    self.declared_part_types(name, args)
                        .iter()
                        .any(|t| self.type_can_hold_reference_in(t, seen, depth + 1))
                }
                _ => {
                    self.type_can_hold_reference_in(base, seen, depth)
                        || args
                            .iter()
                            .any(|a| self.type_can_hold_reference_in(a, seen, depth))
                }
            },
            // A raw pointer has no lifetime of its own, but what it points at may hold
            // references: `Vec<&i32>` keeps them behind its `*mut T`.
            Type::Pointer(inner, ..)
            | Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => self.type_can_hold_reference_in(inner, seen, depth),
            _ => false,
        }
    }

    /// The field types of a struct, or the payload types of an enum, by base name, with the
    /// declaration's type parameters replaced by `args` when given.
    pub(crate) fn declared_part_types(
        &self,
        name: &crate::symbol::Symbol,
        args: &[Type],
    ) -> Vec<Type> {
        let base = name.split('<').next().unwrap_or(name);
        let (generics, parts): (Vec<String>, Vec<Type>) =
            if let Some(s) = self.env.structs.get(base) {
                (
                    s.generics.iter().map(|g| g.name().to_string()).collect(),
                    s.fields.iter().map(|(_, t)| t.clone()).collect(),
                )
            } else if let Some(s) = self
                .mono
                .generated_structs
                .iter()
                .find(|s| s.name.as_ref() == base)
            {
                (
                    s.generics.iter().map(|g| g.name().to_string()).collect(),
                    s.fields.iter().map(|(_, t)| t.clone()).collect(),
                )
            } else if let Some(e) = self.env.enums.get(base) {
                (
                    e.generics.iter().map(|g| g.name().to_string()).collect(),
                    e.variants
                        .iter()
                        .flat_map(|(_, p)| p.clone().unwrap_or_default())
                        .collect(),
                )
            } else {
                return Vec::new();
            };
        if args.is_empty() {
            return parts;
        }
        let mapping: std::collections::HashMap<crate::symbol::Symbol, Type> = generics
            .iter()
            .zip(args.iter())
            .map(|(g, a)| (g.as_str().into(), a.clone()))
            .collect();
        parts.iter().map(|t| t.substitute(&mapping)).collect()
    }

    pub(crate) fn join_arg_provenance(
        &mut self,
        args: &[Expr],
    ) -> Option<crate::hir::env::RefProvenance> {
        let refs: Vec<&Expr> = args.iter().collect();
        self.join_arg_provenance_exprs(&refs)
    }

    /// Join provenance across a call's reference operands: `Local` if any is `Local`, otherwise
    /// `External` (a correct callee returns a reference derived from its reference inputs; a
    /// callee that fabricates one from a local is caught when *it* is checked).
    pub(crate) fn join_arg_provenance_exprs(
        &mut self,
        args: &[&Expr],
    ) -> Option<crate::hir::env::RefProvenance> {
        use crate::hir::env::RefProvenance;
        let joined = args
            .iter()
            .filter_map(|a| self.ref_provenance_of(a))
            .fold(RefProvenance::External, RefProvenance::join);
        Some(joined)
    }

    /// Track a reborrow created by passing an existing reference *by name* to a reference
    /// parameter (#243, bc9). Mirrors `check_borrow_expr`'s NLL dead-borrow cleanup and
    /// shared-XOR-mutable conflict check, keyed on the underlying variable.
    ///
    /// Two distinct mutabilities (#268): `access_is_mut` is what the *call* does to the argument
    /// (the parameter's mutability — `insert(&mut Map)` mutates through it) and drives the conflict
    /// check; `record_is_mut` is what the persisted alias is (the *result* reference's mutability —
    /// `probe(m: &mut Map) -> &i32` yields a shared alias) and is the mutability of the record left
    /// behind. Persist only when the reborrow outlives the call (the callee returns a reference);
    /// a value/void call borrows only for its own duration.
    #[allow(clippy::too_many_arguments)]
    /// The variable that changing `place` would change: `x` for `x`, `x.f` or `x[i]`. A place
    /// reached through a reference variable, `r.f` or `r[i]`, changes what `r` points at rather
    /// than `r`; `None` then.
    pub(crate) fn changed_root<'e>(&self, place: &'e Expr) -> Option<&'e IdentifierExpr> {
        Self::extract_base_and_path(place)?;
        let root = crate::hir::places::root_use(place).expect("a place with a name has a root");
        let through_reference = !matches!(place, Expr::Identifier(_))
            && matches!(
                self.lookup_local(root).map(|(t, _)| t),
                Some(Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..))
            );
        (!through_reference).then_some(root)
    }

    /// The place that a call on `place` or an index into it uses after its arguments run: the
    /// use of its variable, and the path. Find it before the check rewrites `v[i]` into a call.
    pub(crate) fn place_used_after_arguments(
        place: &Expr,
    ) -> Option<(IdentifierExpr, Vec<String>)> {
        let (_, path) = Self::extract_base_and_path(place)?;
        let root = crate::hir::places::root_use(place).expect("a place with a name has a root");
        Some((root.clone(), path))
    }

    /// The variable of `receiver`, and the moved marks before the arguments run.
    pub(crate) fn moved_marks_before_arguments(
        &self,
        receiver: Option<&(IdentifierExpr, Vec<String>)>,
    ) -> Option<(LocalId, crate::hir::borrow_cx::MovedMarks)> {
        let (root, _) = receiver?;
        if self.speculating {
            return None;
        }
        let (local, ..) = self.local_with_depth(root)?;
        Some((local, std::rc::Rc::clone(&self.borrow.moved_vars)))
    }

    /// Whether a move of the place `moved` takes the place `receiver` that a call runs on: the
    /// same place, a value that holds it, or a part of it. Both are written by `field_place`.
    fn a_move_takes_the_receiver(moved: &str, receiver: &str) -> bool {
        moved == receiver
            || receiver.starts_with(&format!("{moved}."))
            || moved.starts_with(&format!("{receiver}."))
    }

    /// E4007 when an argument moved the place that a call runs on: `v.push(take(v))`, or
    /// `&mut v[take(v)]`. The call uses the place after its arguments run, so it would use a
    /// value that is gone. `before` comes from [`Self::moved_marks_before_arguments`].
    /// `is_index` is true for the index of a tensor, which is not a call.
    pub(crate) fn refuse_a_move_of_the_receiver(
        &mut self,
        receiver: Option<&(IdentifierExpr, Vec<String>)>,
        before: Option<(LocalId, crate::hir::borrow_cx::MovedMarks)>,
        errors_before: usize,
        is_index: bool,
    ) {
        let (Some((root_use, path)), Some((local, was))) = (receiver, before) else {
            return;
        };
        if self.speculating || self.borrow.skip_borrow_check {
            return;
        }
        let (root, at) = (root_use.name.as_ref(), &root_use.span);
        let whole = Self::field_place(root, path);
        let now = &self.borrow.moved_vars;
        // The same set: the arguments moved nothing.
        if std::rc::Rc::ptr_eq(now, &was) {
            return;
        }
        let Some(moved) = now
            .iter()
            .find(|m| {
                m.0 == local && !was.contains(*m) && Self::a_move_takes_the_receiver(&m.1, &whole)
            })
            .map(|m| m.1.clone())
        else {
            return;
        };
        // The move may have its own E4001 or E4007 already, from a borrow it broke.
        let named = [format!("`{moved}`"), format!(": {moved}")];
        let reported = self.errors.inner[errors_before..].iter().any(|d| {
            matches!(
                d.code,
                Some(
                    crate::diagnostic::DiagnosticCode::E4001
                        | crate::diagnostic::DiagnosticCode::E4007
                )
            ) && named.iter().any(|n| d.message.contains(n.as_str()))
        });
        if reported {
            return;
        }
        let what = crate::hir::places::display_place(root, path);
        let message = if is_index {
            format!(
                "`{moved}` is moved by the index into `{what}`, and the index uses `{what}` \
                 after the move"
            )
        } else {
            format!(
                "`{moved}` is moved by an argument of a call on `{what}`, and the call uses \
                 `{what}` after the move"
            )
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4007,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// The borrow table before the receiver and the arguments of a call run, for
    /// [`Self::hold_for_the_arguments`]. `None` when speculating.
    pub(crate) fn borrows_before_the_operands(&self) -> Option<crate::hir::borrow_cx::BorrowTable> {
        (!self.speculating).then(|| self.borrow.snapshot())
    }

    /// Start to check the arguments of a call, or the index of a tensor. Until
    /// [`Self::release_the_arguments`], an assignment to `receiver`, or to a value that the
    /// receiver borrows, is an error. `before` comes from [`Self::borrows_before_the_operands`].
    /// Gives whether it started, which the release needs.
    pub(crate) fn hold_for_the_arguments(
        &mut self,
        receiver: Option<&(IdentifierExpr, Vec<String>)>,
        is_index: bool,
        before: Option<&crate::hir::borrow_cx::BorrowTable>,
    ) -> bool {
        if self.speculating {
            return false;
        }
        let receiver = receiver.and_then(|(root, path)| {
            let (local, ..) = self.local_with_depth(root)?;
            Some((root.name.to_string(), local, path.clone()))
        });
        self.borrow
            .held_by_calls
            .push(crate::hir::borrow_cx::HeldByCall {
                receiver,
                is_index,
                borrows: Vec::new(),
            });
        self.hold_the_borrows_of_the_operands(true, before);
        true
    }

    /// Add what the operands checked so far borrow for the call, with no variable to hold the
    /// borrow. Call it before each argument after the first.
    pub(crate) fn hold_the_borrows_of_the_operands(
        &mut self,
        held: bool,
        before: Option<&crate::hir::borrow_cx::BorrowTable>,
    ) {
        let (true, Some(before)) = (held, before) else {
            return;
        };
        let borrows = self
            .borrow
            .temporaries_since(before)
            .into_iter()
            .filter_map(|(base, path)| Some((base.name.to_string(), base.local?, path)))
            .collect();
        if let Some(call) = self.borrow.held_by_calls.last_mut() {
            call.borrows = borrows;
        }
    }

    /// Whether a value of type `ty` can hold a borrow: a reference, a closure, or a struct or
    /// enum with a part that can. A closure that captures a variable is a `Closure_` struct. A
    /// struct with no such part, such as one from `v.get_ref(0).clone()`, can have a borrow on
    /// record that it does not hold.
    pub(crate) fn can_hold_a_borrow(&self, ty: &Type) -> bool {
        match ty {
            Type::Function(..) => true,
            Type::Struct(n, _) if n.starts_with("Closure_") => true,
            ty => self.env.decls.can_hold_a_borrow(ty, &mut Vec::new()),
        }
    }

    /// The uses of variables in each of `operands`, of the variables that can hold a borrow.
    pub(crate) fn holders_in_each(&self, operands: &[Expr]) -> Vec<HashSet<Use>> {
        operands
            .iter()
            .map(|e| {
                let mut uses = HashSet::new();
                Self::extract_uses_expr(e, &mut uses);
                // A use with no ID is a function, which holds no borrow.
                uses.retain(|u| {
                    let Some(local) = u.local else {
                        return false;
                    };
                    let id = IdentifierExpr {
                        local: Some(local),
                        name: u.name.clone(),
                        span: crate::syntax::Span::default(),
                    };
                    self.type_of_local(&id)
                        .is_some_and(|ty| self.can_hold_a_borrow(ty))
                });
                uses
            })
            .collect()
    }

    /// The call holds the value of an argument until it runs. When the value of `arg`, of type
    /// `ty`, can hold a borrow, add the uses in the argument, `uses`, to `held`. Then they stay
    /// in use while the later arguments run. A use only in parts that the value cannot hold,
    /// such as `*m == 5`, is left out.
    pub(crate) fn hold_the_value(
        &self,
        arg: &Expr,
        ty: &Type,
        uses: Option<&HashSet<Use>>,
        held: &mut HashSet<Use>,
    ) {
        let Some(uses) = uses.filter(|_| self.can_hold_a_borrow(ty)) else {
            return;
        };
        let mut kept = HashSet::new();
        let mut cut = HashSet::new();
        self.visit_value_parts(
            arg,
            &mut |e, _| {
                match e {
                    Expr::Identifier(id) => {
                        kept.insert(Use::of(id));
                    }
                    Expr::MacroCall(_) => Self::extract_uses_expr(e, &mut kept),
                    _ => {}
                }
                true
            },
            &mut |e| Self::extract_uses_expr(e, &mut cut),
        );
        held.extend(
            (uses.iter())
                .filter(|u| kept.contains(*u) || !cut.contains(*u))
                .cloned(),
        );
    }

    /// Start to check the operands of a call. Until [`Self::end_the_operands`], a borrow that a
    /// variable in `later` holds is still used. Gives whether it started, which the end needs.
    pub(crate) fn start_the_operands(&mut self, later: HashSet<Use>) -> bool {
        if self.speculating {
            return false;
        }
        self.borrow.used_later_by_calls.push(later);
        true
    }

    /// What a call uses after its argument `i`: `held`, and the uses in the arguments after
    /// `i`. `held` is the function or the receiver, and the earlier arguments that
    /// [`Self::hold_the_value`] added. `arguments` comes from [`Self::holders_in_each`].
    pub(crate) fn used_after_operand(
        held: &HashSet<Use>,
        arguments: &[HashSet<Use>],
        i: usize,
    ) -> HashSet<Use> {
        let mut uses = held.clone();
        for later in arguments.iter().skip(i + 1) {
            uses.extend(later.iter().cloned());
        }
        uses
    }

    /// The next operand of the call: the call uses the variables of `later` after it.
    pub(crate) fn next_operand(&mut self, started: bool, later: HashSet<Use>) {
        if let (true, Some(top)) = (started, self.borrow.used_later_by_calls.last_mut()) {
            *top = later;
        }
    }

    /// The checker checked the operands of the call. `started` comes from
    /// [`Self::start_the_operands`].
    pub(crate) fn end_the_operands(&mut self, started: bool) {
        if started {
            self.borrow.used_later_by_calls.pop();
        }
    }

    /// The checker checked the arguments of the call. `held` comes from
    /// [`Self::hold_for_the_arguments`].
    pub(crate) fn release_the_arguments(&mut self, held: bool) {
        if held {
            self.borrow.held_by_calls.pop();
        }
    }

    /// A method that takes `&self` or `&mut self` borrows its receiver before its arguments
    /// run, and uses the borrow after them (E1, A2 and A4 in
    /// borrow_check_sequence_points_for_calls.md). So while the arguments run, the receiver
    /// is borrowed as a read: an argument may read it, but not borrow it `&mut`. Gives whether
    /// it started, which [`Self::end_the_receiver_borrow`] needs.
    pub(crate) fn borrow_the_receiver_for_the_arguments(
        &mut self,
        receiver: Option<&(IdentifierExpr, Vec<String>)>,
        receiver_ty: &Type,
        method: &str,
    ) -> bool {
        let Some((root, path)) = receiver else {
            return false;
        };
        if self.speculating || matches!(receiver_ty, Type::Pointer(..)) {
            return false;
        }
        let Some(takes_mut_self) = self.method_borrows_its_receiver(receiver_ty, method) else {
            return false;
        };
        let record = crate::hir::env::BorrowRecord {
            is_mut: false,
            scope_depth: self.scopes.len(),
            borrower: None,
            path: path.clone(),
            carried_from: None,
            through_reference: false,
        };
        let base = self.borrowed_var_of_use(root);
        self.borrow.record_again(&base, record.clone());
        if let Some(made) = self.borrow.operand_borrows.last_mut() {
            made.push((base.clone(), record.clone()));
        }
        self.borrow
            .receiver_holds
            .push((base, record, method.to_string(), takes_mut_self));
        true
    }

    /// The arguments ran, so the call's own check of its receiver takes over. `started` comes
    /// from [`Self::borrow_the_receiver_for_the_arguments`].
    pub(crate) fn end_the_receiver_borrow(&mut self, started: bool) {
        if !started {
            return;
        }
        let (root, record, ..) = self.borrow.receiver_holds.pop().expect("a receiver hold");
        self.borrow.forget_one_copy_if_present(&root, &record);
    }

    /// Start to check the operands of a call or a literal that compares the borrows of its
    /// operands itself. Gives whether it started, which [`Self::end_operand_borrows`] and
    /// [`Self::check_operand`] need.
    pub(crate) fn start_operand_borrows(&mut self) -> bool {
        if self.speculating {
            return false;
        }
        self.borrow.operand_borrows.push(Vec::new());
        true
    }

    pub(crate) fn end_operand_borrows(&mut self, started: bool) {
        if started {
            self.borrow.operand_borrows.pop();
        }
    }

    /// Check `operand` of the innermost call or literal with `check`, between
    /// [`Self::start_operand`] and [`Self::end_operand`].
    pub(crate) fn check_operand<T>(
        &mut self,
        started: bool,
        operand: &mut Expr,
        check: impl FnOnce(&mut Self, &mut Expr) -> T,
    ) -> T {
        let start = self.start_operand(started, operand);
        let out = check(self, operand);
        self.end_operand(start);
        out
    }

    /// The call or the literal compares the borrows of an operand that names a place, `&x`,
    /// `&mut x` or `x`, with those of its other operands. So a later operand `&x` or `&mut x`
    /// does not compare them again, and the message stays the call's. Call it before the
    /// checker checks `operand`. `started` comes from [`Self::start_operand_borrows`].
    pub(crate) fn start_operand(
        &mut self,
        started: bool,
        operand: &Expr,
    ) -> Option<(
        Vec<(
            crate::hir::borrow_cx::BorrowedVar,
            crate::hir::env::BorrowRecord,
        )>,
        usize,
    )> {
        if !started || Self::arg_reborrow_base(operand).is_none() {
            return None;
        }
        let call = self.borrow.operand_borrows.len() - 1;
        if Self::is_written_borrow(operand) {
            self.borrow.direct_operand_of = Some(call);
        }
        // Only a borrow that the value of a `let` holds is left to the call.
        Some((self.borrow.held_by_pending_lets(), call))
    }

    /// The checker checked the operand, and holds what it borrows: the borrows that it made
    /// are the call's to compare.
    pub(crate) fn end_operand(
        &mut self,
        start: Option<(
            Vec<(
                crate::hir::borrow_cx::BorrowedVar,
                crate::hir::env::BorrowRecord,
            )>,
            usize,
        )>,
    ) {
        self.borrow.direct_operand_of = None;
        if let Some((before, call)) = start {
            let made: Vec<_> = self
                .borrow
                .held_by_pending_lets()
                .into_iter()
                .filter(|held| !before.contains(held))
                .collect();
            self.borrow.operand_borrows[call].extend(made);
        }
    }

    /// Whether `method` of a value of type `ty` takes `&mut self` (`Some(true)`) or `&self`
    /// (`Some(false)`).
    fn method_borrows_its_receiver(&mut self, ty: &Type, method: &str) -> Option<bool> {
        let mut ty = ty;
        while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = ty {
            ty = inner;
        }
        let blocks: Vec<_> = self
            .env
            .impls
            .values()
            .flatten()
            .copied()
            .filter(|ib| ib.methods.iter().any(|m| m.name.as_ref() == method))
            .collect();
        blocks.into_iter().find_map(|ib| {
            if !self.impl_applies(ib, ty, &mut HashMap::new()) {
                return None;
            }
            ib.methods.iter().find_map(|m| match m.params.first() {
                Some((_, Type::Borrow { is_mut, .. })) if m.name.as_ref() == method => {
                    Some(*is_mut)
                }
                _ => None,
            })
        })
    }

    /// E4009 when an argument of a call assigns what the call uses after its arguments run: the
    /// place that the call runs on, a value that holds it, or a value that an earlier argument
    /// borrows. In `g[0].push(if c { g = h; 1 } else { 0 })`, `push` would write into the
    /// vector that the assignment freed. The index of a tensor is the same. Gives whether it
    /// reported. `root_use` is the use of the variable of the place.
    pub(crate) fn refuse_assigning_what_a_call_holds(
        &mut self,
        root_use: &IdentifierExpr,
        path: &[String],
        place: &str,
        at: &crate::syntax::Span,
    ) -> bool {
        if self.speculating || self.borrow.skip_borrow_check || self.borrow.held_by_calls.is_empty()
        {
            return false;
        }
        let Some((local, ..)) = self.local_with_depth(root_use) else {
            return false;
        };
        let overlaps = |(_, l, p): &(String, crate::syntax::LocalId, Vec<String>)| {
            *l == local && self.places_may_alias(path, p)
        };
        let mut message = None;
        for call in self.borrow.held_by_calls.iter().rev() {
            if let Some((name, _, p)) = call.receiver.as_ref().filter(|r| overlaps(r)) {
                let what = crate::hir::places::display_place(name, p);
                message = Some(if call.is_index {
                    format!(
                        "`{place}` is assigned by the index into `{what}`, and the index uses \
                         `{what}` after the assignment"
                    )
                } else {
                    format!(
                        "`{place}` is assigned by an argument of a call on `{what}`, and the \
                         call uses `{what}` after the assignment"
                    )
                });
                break;
            }
            if call.borrows.iter().any(overlaps) {
                message = Some(format!(
                    "`{place}` is assigned while an earlier argument of the call borrows it, \
                     and the call uses the borrow after the assignment"
                ));
                break;
            }
        }
        let Some(message) = message else {
            return false;
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4009,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
        true
    }

    /// Record that `place` changes, so its variable's `mut` is needed. Call it before `place`
    /// is checked: checking can rewrite `v[i]` into a call, which has no variable to record.
    pub(crate) fn record_change(&mut self, place: &Expr) {
        if let Some(root) = self.changed_root(place) {
            self.warn_write_to_closure_copy(root, &place.span());
            self.note_changed(root);
        }
    }

    /// The read-only variable that changing `place` would change, as [`Self::changed_root`]
    /// finds it; `None` for a variable declared `mut`.
    pub(crate) fn read_only_root<'e>(&self, place: &'e Expr) -> Option<&'e IdentifierExpr> {
        let root = self.changed_root(place)?;
        let is_const = self.is_a_const(root);
        (is_const || !self.is_mutable_use(root)).then_some(root)
    }

    /// Whether the use `id` names a `const` and no variable.
    fn is_a_const(&self, id: &IdentifierExpr) -> bool {
        self.lookup_local(id).is_none() && self.env.consts.contains_key(id.name.as_ref())
    }

    /// E4010: the variable of `root` was declared without `mut` and `what` would change it.
    pub(crate) fn report_read_only(
        &mut self,
        root: &IdentifierExpr,
        what: &str,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let name = root.name.as_ref();
        if self.extent_homes.contains_key(name) {
            return self.refuse_an_assignment_to_an_extent_name(name, span);
        }
        if self.is_a_const(root) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4010,
                format!("`{name}` is a `const`, so {what}"),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            return;
        }
        // `let mut` does not help a view through a shared reference: it only allows reading.
        if let Some(shared) = self
            .view_for_use(root)
            .and_then(|v| v.through_shared.clone())
        {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4006,
                format!(
                    "`{name}` is a view through `{shared}`, a shared reference (`&`), so {what}. \
                     Write to a copy made with `.clone()`, or use a `&mut` reference"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            return;
        }
        let fix = if self.current_param_use(root).is_some() {
            format!("write the parameter as `mut {name}`")
        } else {
            format!("declare it `let mut {name}`")
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4010,
            format!("`{name}` is not declared `mut`, so {what}; {fix}"),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Drop the E4002 already reported for reading `name` on this line. A borrow conflict on
    /// the same variable, E4003 or E4004, says the same thing more precisely.
    fn drop_access_error_for(&mut self, name: &str, at: &crate::syntax::Span) {
        let quoted = format!("'{name}'");
        self.errors.inner.retain(|d| {
            !(d.code == Some(crate::diagnostic::DiagnosticCode::E4002)
                && d.message.contains(&quoted)
                && d.source_span.as_ref().is_some_and(|s| s.line == at.line))
        });
    }

    pub(crate) fn track_reference_arg_borrow(
        &mut self,
        var: &crate::hir::borrow_cx::BorrowedVar,
        path: Vec<String>,
        access_is_mut: bool,
        record_is_mut: bool,
        persist: bool,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        // NLL: `live_borrows` drops records whose borrower is no longer used past this point (the same
        // sweep the access checks run, #276) before the shared-XOR-mutable conflict check.
        // One error, as in `check_borrow_conflicts_of`.
        let mut report: Option<(crate::diagnostic::DiagnosticCode, String)> = None;
        let base = &var.name;
        for b in &self.borrow.live_borrows(var).to_vec() {
            // Overlapping-path conflict, shared with `check_borrow_expr` (#275 §16.2).
            if !self.places_may_alias(&path, &b.path) {
                continue;
            }
            // Atomic operations of two tasks do not conflict.
            if self.tasks.atomic_operand && crate::hir::check::tasks::is_atomic_hold(b) {
                continue;
            }
            // As in `check_borrow_conflicts_of`.
            if !access_is_mut
                && self.borrow.held_by_pending_let(b)
                && (!b.is_mut || self.borrow.made_by_an_open_operand(var, b))
                || self.borrow.is_pointer_argument(var, b)
            {
                continue;
            }
            let reserved =
                access_is_mut && self.borrow.receiver_hold(var, b).is_some_and(|(_, m)| m);
            let found = if b.is_mut || reserved {
                (
                    crate::diagnostic::DiagnosticCode::E4004,
                    format!(
                        "Cannot borrow '{}' because it is already borrowed as mutable.{}",
                        base,
                        self.held_by_note(b, var)
                    ),
                )
            } else if access_is_mut {
                (
                    crate::diagnostic::DiagnosticCode::E4003,
                    format!(
                        "Cannot borrow '{}' as mutable because it is also borrowed as immutable.{}",
                        base,
                        self.held_by_note(b, var)
                    ),
                )
            } else {
                continue;
            };
            Self::keep_the_better_report(&mut report, found);
        }
        if let Some((code, message)) = report {
            let mutable_conflict = code == crate::diagnostic::DiagnosticCode::E4004;
            self.errors.error_with_code(
                code,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            if mutable_conflict {
                self.drop_access_error_for(base, span);
            }
        }
        if persist {
            let mut path = path;
            crate::hir::places::push_whole(&mut path);
            self.record_result_borrow(var, path, record_is_mut, false);
        }
    }

    /// A read or write through a pointer happens where the program is running, so a pointer into
    /// memory the active topology cannot see is refused here: host code cannot load from
    /// `*mut f32 in Memory::GPU_HBM`. `unsafe` does not lift this. It takes responsibility for
    /// memory safety, not for a load the processor has no way to make. The pointer itself is a
    /// host value and may still be passed on, to a C function or into a block running where the
    /// memory is visible.
    pub(crate) fn check_pointer_target_is_visible(
        &mut self,
        pointer_ty: &Type,
        what: &str,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let Type::Pointer(_, Some(place), _) = pointer_ty else {
            return;
        };
        let owner = self.transfer_cost_graph.placement_topology(place);
        let space = self.transfer_cost_graph.placement_space(place);
        // The same question the identifier rule asks of a placed value, asked of the pointee.
        let pointee = Type::Ref(Box::new(Type::Scalar(ElementType::F32)), space.clone());
        if self
            .transfer_cost_graph
            .is_type_accessible(&self.active_topology, &owner, &pointee)
        {
            return;
        }
        let visible = self
            .transfer_cost_graph
            .descriptor(&self.active_topology.kind())
            .map(|d| {
                d.visibility
                    .iter()
                    .map(|s| s.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E6003,
            format!(
                "{what} into {space} is not possible here: {active} sees only [{visible}]. The \
                 pointer can be passed on, but what it points at can only be read or written \
                 where {space} is visible",
                space = space.name(),
                active = self.active_topology.display_name(),
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// `*value` copies a reference out of each place that `value` borrows, as `*v.get_ref(0)`
    /// copies an element of `v`. The holder of the copy then holds what the place holds, and
    /// not the place. Ends the borrow of each such place that `value` made since `before`.
    fn read_out_of_borrowed_places(
        &mut self,
        value: &Expr,
        before: &crate::hir::borrow_cx::BorrowTable,
    ) {
        use crate::hir::check::escape::ValuePart;
        use crate::hir::provenance::ReturnProvenance;
        let Some(holder) = self.current_assignment_target.holder() else {
            return;
        };
        let mut places = Vec::new();
        self.visit_value_parts(
            value,
            &mut |e, part| match e {
                Expr::FunctionCall(fc) => {
                    matches!(self.call_summary(fc), ReturnProvenance::FromParams { .. })
                }
                Expr::MethodCall(_) => false,
                Expr::Borrow(b) => {
                    if part == ValuePart::Into {
                        if let Some((_, path)) = Self::extract_base_and_path(&b.expr) {
                            let root = crate::hir::places::root_use(&b.expr)
                                .expect("a place with a name has a root");
                            let var = self.borrowed_var_of_use(root);
                            if path.is_empty() || !self.is_reference_var(&var) {
                                places.push((root.clone(), var, path));
                            }
                        }
                    }
                    false
                }
                _ => true,
            },
            &mut |_| {},
        );
        let mut added = self.borrow.added_copies_since(before);
        let mut ended = Vec::new();
        for (root, var, path) in places {
            // A call that returns a reference coarsens the borrow path with `[*]`.
            let mut coarsened = path.clone();
            crate::hir::places::push_whole(&mut coarsened);
            let Some(at) = added.iter().position(|(base, r)| {
                *base == var
                    && r.is_held_by(&holder)
                    && (r.path == path || r.path == coarsened)
                    && r.carried_from.is_none()
                    && !r.through_reference
            }) else {
                continue;
            };
            let was_coarsened = added[at].1.path == coarsened && path != coarsened;
            ended.push(added.swap_remove(at));
            let depth = self.target_borrow_depth(Some(&holder));
            let source = self.holder_of_use(&root);
            if was_coarsened {
                self.copy_borrows_through_to_coarsened_tracked(&source, Some(&holder), depth);
            } else {
                self.copy_borrows_through_to_tracked(&source, Some(&holder), depth);
            }
        }
        self.borrow.forget_one_copy_each(ended);
    }

    /// `*t = v` copies the elements of `v` into the tensor that `t` refers to. The copy runs
    /// where the program is running, so that memory must be visible here.
    pub(crate) fn check_tensor_written_through_reference_is_visible(
        &mut self,
        tensor: &Type,
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        let Some(place) = tensor.placement() else {
            return;
        };
        let owner = self.transfer_cost_graph.placement_topology(place);
        let space = self.transfer_cost_graph.placement_space(place);
        let reach = self
            .transfer_cost_graph
            .reachable(&self.active_topology, &owner, tensor);
        if matches!(reach, crate::arch::Reachability::Visible)
            || (matches!(reach, crate::arch::Reachability::NeedsSeam { .. })
                && self.space_is_cached(&space)
                && !self.topology_offloads(&self.active_topology))
        {
            return;
        }
        let active = self.active_topology.display_name();
        let space = space.name();
        let cpu_sees = self
            .transfer_cost_graph
            .is_type_accessible(&Topology::CPU, &owner, tensor);
        let on_cpu = matches!(
            self.active_topology,
            Topology::CPU | Topology::CpuAvx512 | Topology::CpuNeon
        );
        let remedy = if cpu_sees {
            format!("Do the assignment on CPU, where {space} is visible")
        } else if on_cpu {
            format!(
                "Do the assignment in a `spawn` where {space} is visible. You can also return \
                 the new tensor"
            )
        } else {
            format!("Do the assignment in a `spawn` where {space} is visible")
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E6003,
            format!(
                "assigning through a reference copies the new values into the tensor it refers \
                 to, and {active} cannot write to {space}. {remedy}"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    pub(crate) fn check_dereference_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        match expr {
            Expr::Dereference(e) => {
                // `*f(&x)` copies the value out, so the borrows that `f(&x)` made for the
                // value end here, unless the copy holds them.
                let value_read = consume
                    && !self.checking_assign_lhs
                    && !self.speculating
                    && !matches!(
                        self.current_assignment_target,
                        AssignmentTarget::Scrutinee(_)
                    )
                    && Self::extract_base_and_path(&e.expr).is_none();
                let before = value_read.then(|| (self.borrow.snapshot(), self.loop_log_mark()));
                let inner_ty = self.check_expr_type_flag(&mut e.expr, false);
                let is_borrow = matches!(inner_ty, Type::Borrow { .. });
                let before = before.filter(|_| is_borrow);
                if matches!(*e.expr, Expr::Borrow(_)) && !self.speculating {
                    self.errors.warn(
                        crate::diagnostic::DiagnosticCode::W1020,
                        "this dereferences a borrow made in the same place: `*&x` is just `x`",
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&e.span)),
                    );
                }
                // Taking the value out of `*r` moves it, and a reference cannot give away
                // what it points at.
                if let Type::Borrow { inner, .. } = &inner_ty {
                    if consume
                        && inner.is_linear()
                        && !self.is_copy(inner)
                        && !self.checking_assign_lhs
                        && !self.speculating
                    {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4008,
                            format!(
                                "this moves a value of type `{inner}` out from behind a \
                                 reference, which does not own it; copy or clone it instead"
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&e.span)),
                        );
                    }
                }
                if let Type::Pointer(inner, _, _) = &inner_ty {
                    self.refuse_move_through_raw_pointer(inner, consume, &e.span);
                }
                let resolved_ty = match inner_ty.clone() {
                    Type::Pointer(t, _, _) => {
                        let verb = if self.checking_assign_lhs {
                            "Writing through a raw pointer"
                        } else {
                            "Dereferencing a raw pointer"
                        };
                        self.require_unsafe_raw_access(verb, &e.span);
                        self.refuse_void_pointer_access(&t, verb, &e.span);
                        self.check_pointer_target_is_visible(&inner_ty, verb, &e.span);
                        *t
                    }
                    Type::Borrow { inner: t, .. } => *t,
                    // An `Unknown` value already has its error.
                    Type::Unknown => Type::Unknown,
                    _ => {
                        self.errors
                            .push("Cannot dereference non-pointer type".to_string());
                        inner_ty
                    }
                };
                if let Some((before, mark)) = &before {
                    if !self.type_can_hold_reference(&resolved_ty)
                        && !matches!(resolved_ty, Type::Pointer(..))
                    {
                        if let Some(target) = self.current_assignment_target.holder() {
                            self.forget_new_borrows_of_tracked(&target, before, mark);
                        }
                        self.end_unheld_borrows_since(before);
                    } else if self.is_copy(&resolved_ty) {
                        self.read_out_of_borrowed_places(&e.expr, before);
                    }
                }
                e.ty = Some(resolved_ty.clone());
                self.last_deref_is_borrow = is_borrow;
                resolved_ty
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }
}

/// An extent of `value`, typed as the parser types a number written in a tensor's shape.
pub(crate) fn extent_literal(value: i64, span: Span) -> Expr {
    let value = value.to_string();
    Expr::Number(NumberExpr {
        written: None,
        ty: Some(crate::parser::expr::default_number_elem(&value)),
        value: value.into(),
        span,
    })
}

/// The member-access "unknown struct" message, upgraded when the name is *ambiguous* rather than
/// absent: two imported modules both defining it used to resolve by merge order before the bare
/// name learned to decline, and "unknown" would send the user hunting the wrong bug (#291).
fn unknown_struct_message(
    registry: &crate::registry::ImmutableGlobalRegistry,
    struct_name: &crate::symbol::Symbol,
    site: &str,
) -> String {
    if registry.is_ambiguous_nominal(struct_name) {
        crate::registry::ambiguous_import_message("Struct", struct_name)
    } else {
        format!("Unknown struct '{}' ({})", struct_name, site)
    }
}

/// The span of the variable at the root of `v[i].f[j]`, if the root is a variable.
fn index_root_span(e: &Expr) -> Option<crate::syntax::Span> {
    match e {
        Expr::Identifier(id) => Some(id.span),
        Expr::IndexAccess(IndexAccessExpr { base, .. })
        | Expr::MemberAccess(MemberAccessExpr { base, .. }) => index_root_span(base),
        _ => None,
    }
}
