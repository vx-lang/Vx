//===- expr.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Semantic analysis for expressions. Enforces type checking, const generics, and memory topology rules.
//
//===----------------------------------------------------------------------===//

use super::*;

/// Build an `i32` numeric dimension expression (used to synthesize a tensor shape from an
/// initializer list's nesting).
pub(crate) fn int_dim_expr(n: usize) -> Expr {
    Expr::Number(NumberExpr {
        written: None,
        value: n.to_string().into(),
        ty: Some(ElementType::I32),
        span: Span::default(),
    })
}

/// The scalar element an untyped numeric literal adopts from its expected type, when compatible:
/// an integer literal takes an integer expected type, a float literal a float expected type. A
/// `bool`, generic, or non-scalar expected type — or a literal/expected-kind mismatch such as
/// `let x: f64 = 5` — yields `None`, leaving the literal to its spelling default (#240).
/// A rank-0 tensor holds one value, so a literal for it takes its element type.
pub(crate) fn expected_numeric_elem(expected: &Type, value: &str) -> Option<ElementType> {
    let el = match expected {
        Type::Scalar(el) => el,
        Type::Tensor(el, dims, _) if dims.is_empty() => el,
        _ => return None,
    };
    if matches!(el, ElementType::Bool | ElementType::Generic(_)) {
        return None;
    }
    let is_float_lit = crate::parser::expr::is_float_literal_spelling(value);
    (el.is_float() == is_float_lit).then(|| el.clone())
}

/// The numeric literal an expression *is*, seen through a unary minus.
///
/// `-1` is a negation applied to the literal `1`, so a position that types a literal from its
/// context has to look one level in to find the literal that adopts the type. Without this a
/// negative number is typed by its spelling alone, and every context that accepts `1` refuses
/// `-1`.
pub(crate) fn numeric_literal_mut(e: &mut Expr) -> Option<&mut NumberExpr> {
    match e {
        Expr::Number(n) => Some(n),
        Expr::UnaryOp(UnaryOpExpr {
            op: UnaryOp::Neg,
            expr: inner,
            ..
        }) => numeric_literal_mut(inner),
        _ => None,
    }
}

/// Whether an expression is a numeric literal that has no type of its own yet -- the one that
/// takes its type from the other operand of a binary op, or from the position it sits in.
/// Arithmetic on such literals, `2 * 3`, counts as one.
pub(crate) fn is_untyped_numeric_literal(e: &Expr) -> bool {
    match e {
        Expr::Number(n) => n.ty.is_none(),
        Expr::UnaryOp(UnaryOpExpr {
            op: UnaryOp::Neg,
            expr: inner,
            ..
        }) => is_untyped_numeric_literal(inner),
        Expr::BinaryOp(BinaryOpExpr { lhs, op, rhs, .. }) => {
            *op != BinaryOp::MatMul
                && is_untyped_numeric_literal(lhs)
                && is_untyped_numeric_literal(rhs)
        }
        _ => false,
    }
}

/// Forget the type an untyped numeric literal was given when it was checked, so it can be
/// checked again against another expected type.
pub(crate) fn clear_literal_type(e: &mut Expr) {
    match e {
        Expr::Number(n) => n.ty = None,
        Expr::UnaryOp(UnaryOpExpr {
            op: UnaryOp::Neg,
            expr: inner,
            ..
        }) => clear_literal_type(inner),
        Expr::BinaryOp(BinaryOpExpr { lhs, rhs, .. }) => {
            clear_literal_type(lhs);
            clear_literal_type(rhs);
        }
        _ => {}
    }
}

impl<'a> TypeChecker<'a> {
    pub fn check_expr_type(&mut self, expr: &mut Expr) -> Type {
        // A "fresh", non-speculative check. Force `speculating` off for the duration so a probe
        // higher on the stack (the methodcall return-type probe in `check_methodcall_expr`) can't
        // leak into this independent subtree — reproducing the old hard-coded `silent = false`
        // argument this call used to pass (#279 R3).
        let saved = self.speculating;
        self.speculating = false;
        let ty = self.check_expr_type_flag(expr, true);
        self.speculating = saved;
        ty
    }

    /// As [`Self::check_expr_type`], with `expected` as the type an untyped numeric literal in
    /// `expr` takes.
    pub(crate) fn check_expr_type_expecting(&mut self, expr: &mut Expr, expected: Type) -> Type {
        let saved = self.speculating;
        self.speculating = false;
        let ty = self.check_expr_expecting(expr, Some(expected), true);
        self.speculating = saved;
        ty
    }

    /// Checks the statements of an `if` or `match` arm, or of an `unsafe`, `comptime` or `spawn`
    /// block. `tail` is the value such a block ends with after its statements, which the caller
    /// checks; it is passed here so a borrow it uses lasts until it.
    pub(crate) fn check_expr_block(
        &mut self,
        stmts: &mut Vec<Statement>,
        tail: Option<&Expr>,
        consume: bool,
    ) -> Type {
        self.check_block_and_value(stmts, tail, None, consume)
    }

    /// A block with a separate value, `v` in `unsafe { ..; v }`. The value is checked inside
    /// the block, so what it uses or moves is seen before the block's drops are placed.
    /// `unused`: nothing reads the block's value.
    pub(crate) fn check_expr_block_with_value(
        &mut self,
        stmts: &mut Vec<Statement>,
        value: &mut Expr,
        unused: bool,
        consume: bool,
    ) -> Type {
        self.check_block_and_value(stmts, None, Some((value, unused)), consume)
    }

    /// `tail` is a separate value checked after the block closes, and `value` one checked
    /// inside it. A block has at most one of the two.
    fn check_block_and_value(
        &mut self,
        stmts: &mut Vec<Statement>,
        tail: Option<&Expr>,
        value: Option<(&mut Expr, bool)>,
        consume: bool,
    ) -> Type {
        let has_value = value.is_some();
        // Taken here, so that a block inside this one does not see it.
        let closure_body = std::mem::take(&mut self.closure_body_next);
        let keeps_last_type = std::mem::take(&mut self.last_statement_type_next);
        let tail = tail.or(value.as_ref().map(|(v, _)| &**v));
        self.name_loop_literals(stmts);
        self.hoist_spawn_allocations(stmts);
        let block_unused = std::mem::replace(&mut self.value_unused, false);
        let receiver_of = self.receiver_of.take();
        let mut ret_ty = Type::Struct("void".into(), None);
        let mut terminated = false;
        let mut terminated_at = None;
        let mut type_at_end = None;
        let mut state_at_end = None;
        let mut never_statement = false;
        let stmt_count = stmts.len();
        let last = stmt_count.saturating_sub(1);
        // An `if` or `match` arm is a block of its own: what it declares is dropped inside it,
        // and a borrow made in it ends at its last use there.
        self.drops_enter_block(stmts, tail);
        self.borrow.enter_block(Self::block_uses(stmts, tail));

        let mut declared = std::collections::HashMap::new();
        for (i, s) in stmts.iter_mut().enumerate() {
            self.borrow.set_stmt(i);
            self.drops_set_stmt(i);
            // Code that never runs is still checked, as rustc checks it, but it does not give
            // the block its type.
            if terminated && terminated_at == Some(i - 1) && !self.speculating {
                let stmt_span = s.span();
                self.errors.warn(
                    crate::diagnostic::DiagnosticCode::W1003,
                    "Unreachable code after return, break, or continue",
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&stmt_span)),
                );
            }
            self.warn_if_declared_twice(s, &mut declared);

            // Only a last expression with no `;` gives the block its value.
            ret_ty = Type::Struct("void".into(), None);
            // A variable that takes the block's value holds the borrows of that value only. The
            // borrows of a statement, as in `v.push(1);`, end with the statement.
            let is_value = matches!(s, Statement::ExprStmt(e) if !e.has_semi)
                && i == last
                && tail.is_none()
                && !block_unused;
            let target = std::mem::take(&mut self.current_assignment_target);
            if is_value {
                self.current_assignment_target = target.clone();
            }
            if let Statement::ExprStmt(ExprStmtStmt {
                ref mut expr,
                has_semi,
                span: stmt_span,
            }) = s
            {
                // See the same call in `check_statement`: the values a mutable borrow is
                // about to drop have to be read before the arguments are checked.
                let before = self.values_before_a_call(expr);
                let saved_borrows = self.borrows_before_statement();
                // With a `tail`, the last statement is not the block's value either.
                self.value_unused = *has_semi || i != last || tail.is_some() || block_unused;
                // `v;` reads `v`: it does not move it.
                let consume =
                    consume && !(self.value_unused && matches!(expr, Expr::Identifier(_)));
                self.allow_spawn_statement(expr);
                self.receiver_of = receiver_of.clone().filter(|_| is_value);
                let prev_statement_span = self.errors.enter_statement(*stmt_span);
                let ty = self.check_expr_type_flag(expr, consume);
                if keeps_last_type && i == last {
                    self.last_statement_type = Some(ty.clone());
                }
                if is_value && target.collects_borrows() {
                    self.hold_borrows_of_stored_value_to(target.holder().as_ref(), expr, &ty);
                }
                self.errors.at = prev_statement_span;
                never_statement |= crate::syntax::is_never_ty(&ty);
                if !*has_semi {
                    // A last expression that never finishes, `todo()`, gives the block the type
                    // `!` but no value: it is a statement, after which nothing runs.
                    if crate::syntax::is_never_ty(&ty) {
                        *has_semi = true;
                    }
                    ret_ty = ty;
                }
                // The value of the block can be a variable of an inner branch that is out of
                // scope now, as `q` in `if d { let q = &v; q } else { .. }`. Its borrows stay
                // for the variable that takes the value.
                let given = if !*has_semi && i == last && tail.is_none() {
                    let holders: Vec<_> = Self::value_variables(expr)
                        .iter()
                        .map(|id| self.holder_of_use(id))
                        .collect();
                    self.borrows_held_by(&holders)
                } else {
                    Vec::new()
                };
                self.restore_borrows_keeping_held(saved_borrows);
                self.borrow.add_back(given);
                self.settle_mut_borrow_call(expr, before);
                // `check_statement` asks this of every other statement.
                let value_ty = (!*has_semi).then(|| ret_ty.clone());
                self.check_frame_escape(s, value_ty.as_ref());
            } else {
                let expected_ret = self.current_return_type.clone().unwrap_or(Type::Tensor(
                    ElementType::F32,
                    vec![],
                    None,
                ));
                self.check_statement(s, &expected_ret, consume);
            }
            self.current_assignment_target = target;

            match s {
                Statement::Return(_) | Statement::Break(_) | Statement::Continue(_)
                    if !terminated =>
                {
                    terminated = true;
                    terminated_at = Some(i);
                    type_at_end = Some(ret_ty.clone());
                    if Self::exit_leaves_code_after(i, stmt_count, has_value) {
                        state_at_end = Some(self.save_flow_state());
                    }
                }
                _ => {}
            }
        }
        let mut value_expr = None;
        let value_ty = value.map(|(value, unused)| {
            self.borrow.set_stmt(stmts.len());
            self.drops_set_stmt(stmts.len());
            self.value_unused = unused;
            let outer = self.expected_type.clone();
            let returned = self.current_return_type.clone();
            if let Some(t) = returned.filter(|t| closure_body && *t != Type::Unknown) {
                self.expected_type = Some(t);
            }
            self.receiver_of = receiver_of;
            let ty = self.check_expr_type_flag(value, consume);
            if !unused && self.current_assignment_target.collects_borrows() {
                let holder = self.current_assignment_target.holder();
                self.hold_borrows_of_stored_value_to(holder.as_ref(), value, &ty);
            }
            self.expected_type = outer;
            self.check_frame_escape_of_a_block_value(value, &ty);
            value_expr = Some((value, ty.clone()));
            ty
        });
        if let Some(ty) = type_at_end {
            ret_ty = ty;
        }
        if let Some(ty) = value_ty {
            ret_ty = ty;
        }
        if let Some(state) = state_at_end {
            self.restore_flow_state(state);
        }
        self.drops_exit_block(
            stmts,
            value_expr,
            terminated_at,
            !block_unused && !has_value,
        );
        self.borrow.exit_block();
        self.last_block_has_a_never_statement = never_statement;
        ret_ty
    }

    pub fn check_expr_type_flag(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let span = expr.span();
        // An untyped literal takes whatever type its context gives it, and `Tensor<..>::fill`
        // looks at one twice. Skipping it here avoids reporting a type it was only briefly
        // given. The expression or binding that settles its type is checked instead.
        let untyped_literal = is_untyped_numeric_literal(expr);
        let value_unused = std::mem::replace(&mut self.value_unused, false);
        let receiver_of = self.receiver_of.take();
        let gives_its_last_value =
            matches!(expr, Expr::If(_) | Expr::Match(_) | Expr::UnsafeBlock(_));
        let consume = consume
            || (!gives_its_last_value
                && receiver_of
                    .as_ref()
                    .is_some_and(|m| self.method_takes_self_by_value(expr, m)));
        let mut is_enum_variant = false;
        if let Expr::FunctionCall(fc) = expr {
            if let Some((enum_name, variant)) = fc.name.rsplit_once("::") {
                let actual_enum_name = if let Some(idx) = enum_name.find('<') {
                    &enum_name[0..idx]
                } else {
                    enum_name
                };
                // Only a name the enum declares is a variant. `Option<i32>::default()` names a
                // trait's static method on the enum, which has to reach the static call path
                // rather than be reported as a variant the enum does not have.
                if let Some(decl) = self.env.enums.get(actual_enum_name) {
                    if decl.variants.iter().any(|(v, _)| v.as_ref() == variant) {
                        is_enum_variant = true;
                    }
                }
            }
        }

        if is_enum_variant {
            if let Expr::FunctionCall(fc) = expr {
                if let Some((enum_name, variant)) = fc.name.rsplit_once("::") {
                    // The name of the call prints the type arguments, as in
                    // `Option<i32>::Some`. They are in `owner_type_args` too, so the variant
                    // takes them from there and keeps only the name of the enum.
                    let enum_name = match enum_name.split_once('<') {
                        Some((base, _)) => {
                            assert!(
                                fc.owner_type_args.is_some(),
                                "the call `{}` has its type arguments only in its name",
                                fc.name
                            );
                            base
                        }
                        None => enum_name,
                    };
                    let mut payload = None;
                    if !fc.args.is_empty() {
                        let mut args = Vec::new();
                        std::mem::swap(&mut args, &mut fc.args);
                        payload = Some(args);
                    }
                    *expr = Expr::EnumVariant(EnumVariantExpr {
                        enum_name: enum_name.into(),
                        type_args: fc.owner_type_args.clone(),
                        variant_name: variant.to_string().into(),
                        payload,
                        span: fc.span,
                    });
                }
            }
        }

        // The arguments of a call move their values when the call runs, after every argument.
        // With one operand, no later operand can leave before the call runs, so the moves
        // happen at once. A join of a task has only its handle, and the join that fails leaves
        // after it takes the handle.
        let operands = match &*expr {
            Expr::FunctionCall(c) => Some(c.args.len()),
            Expr::MethodCall(c) => Some(c.args.len() + 1),
            Expr::IndirectCall(c) => Some(c.args.len() + 1),
            Expr::StructInit(s) => Some(s.fields.len()),
            Expr::EnumVariant(v) => Some(v.payload.as_ref().map_or(0, Vec::len)),
            _ => None,
        };
        let call = operands.is_some();
        if let Some(n) = operands {
            self.drops_enter_call(n >= 2);
        }
        let ty = match expr {
            Expr::Identifier(..) => self.check_identifier_expr(expr, consume),
            Expr::EnumVariant(..) => {
                let ty = self.check_enumvariant_expr(expr, consume);
                self.prove_invariants_of_parts(expr);
                ty
            }
            Expr::Number(n) => self.check_number_literal(n),
            Expr::StringLiteral(StringLiteralExpr { .. }) => Type::Pointer(
                Box::new(Type::Scalar(ElementType::I8)),
                None,
                false, // const
            ),
            Expr::Transfer(t) if t.is_async => {
                let placed = self.check_transfer_expr(expr, consume);
                crate::hir::check::transfer::token_of(placed)
            }
            Expr::Transfer(..) => self.check_transfer_expr(expr, consume),
            // `Reachable<A, B>` is a comptime boolean.
            Expr::TransferPredicate(..) => Type::Scalar(ElementType::Bool),
            Expr::ComptimeBlock(..) => {
                self.value_unused = value_unused;
                self.check_comptimeblock_expr(expr, consume)
            }
            Expr::SpawnOn(..) => {
                self.value_unused = value_unused;
                self.check_spawnon_expr(expr, consume)
            }
            Expr::If(..) => {
                self.value_unused = value_unused;
                self.receiver_of = receiver_of;
                let ty = self.check_if_expr(expr, consume);
                self.note_a_value_into_its_own_blocks(expr, &ty);
                ty
            }
            Expr::SizeOf(..) => Type::Scalar(ElementType::I64),
            // A join that the check already wrote: a read of the handle.
            Expr::FunctionCall(fc) if fc.name.as_ref() == crate::syntax::TASK_JOIN => {
                self.check_expr_type_flag(&mut fc.args[0], consume)
            }
            Expr::FunctionCall(..) => {
                // The check can replace a lambda call with a call that has no place.
                let span = expr.span();
                let ty = self
                    .check_a_call_that_can_change_facts(expr, |c, e| c.check_functioncall_expr(e));
                self.check_from_literal_arg(expr, &ty);
                // A comptime lambda runs while compiling, so its calls fold here. With every
                // call folded the lambda is unused, and the `let` that bound it is dropped.
                self.fold_comptime_lambda_call(expr, &span, &ty);
                ty
            }
            Expr::IndirectCall(..) => self.check_a_call_that_can_change_facts(expr, |c, e| {
                c.check_indirectcall_expr(e, consume)
            }),
            Expr::Array(..) => self.check_array_expr(expr),
            Expr::MemberAccess(..) => {
                let ty = self.check_memberaccess_expr(expr);
                if consume {
                    self.move_field_out(expr, &ty);
                }
                ty
            }
            Expr::IndexAccess(..) => {
                // The type that the context expects is the element's. The base and the index
                // have types of their own: in `let b : i8 = t[200]`, `200` is not an `i8`.
                let expected = self.expected_type.take();
                let ty = self.check_indexaccess_expr(expr, consume);
                self.expected_type = expected;
                ty
            }
            Expr::MethodCall(..) => self.check_a_call_that_can_change_facts(expr, |c, e| {
                if let Some(ty) = c.check_token_wait(e) {
                    return ty;
                }
                if let Some(ty) = c.check_token_copy_end(e) {
                    return ty;
                }
                match c.check_task_join(e, consume && !value_unused) {
                    Some(ty) => ty,
                    None => c.check_methodcall_expr(e, consume),
                }
            }),
            Expr::BinaryOp(..) => self.check_binaryop_expr(expr, consume),
            Expr::RelationalOp(..) => self.check_relationalop_expr(expr),
            Expr::LogicalOp(..) => self.check_logicalop_expr(expr),
            // A memory space is not a value: `transfer(a, Memory::X)` destructures it at the
            // call site, and every other use carries it in a type. Answering with a dims-less
            // tensor let `let t : Tensor<f32, [2, 2]> = Memory::GPU_HBM` type-check, because a
            // source with no dims skips the comparison against the annotation.
            Expr::MemorySpace(MemorySpaceExpr { space, .. }) => {
                self.errors.push(format!(
                    "`Memory::{}` names a memory space, which is not a value; it belongs in a \
                     type or as the destination of a `transfer`",
                    space.name()
                ));
                Type::Unknown
            }
            Expr::Topology(TopologyExpr { top, span: _ }) => {
                if matches!(top, Topology::Current) {
                    *top = self.active_topology.clone();
                }
                // A topology used as a *value* (assigned, pushed into a `Vec<Topology>`,
                // compared) is its runtime dispatch id: an i32 discriminant. Placement
                // uses (`Pinned<T, Topology::X>`, `spawn on`) carry the topology in the
                // type/statement, not through this expression's value type.
                Type::Scalar(ElementType::I32)
            }
            Expr::UnaryOp(..) => self.check_unaryop_expr(expr),
            Expr::Borrow(..) => self.check_borrow_expr(expr),
            Expr::Dereference(..) => self.check_dereference_expr(expr, consume),
            Expr::UnsafeBlock(..) => {
                self.value_unused = value_unused;
                self.receiver_of = receiver_of;
                let ty = self.check_unsafeblock_expr(expr, consume);
                self.note_a_value_into_its_own_blocks(expr, &ty);
                ty
            }
            Expr::TaskBlock(..) => {
                self.value_unused = value_unused;
                self.check_task_block_expr(expr, consume)
            }
            Expr::StructInit(..) => {
                let ty = self.check_structinit_expr(expr, consume);
                self.prove_invariant_of_a_struct_literal(expr, &ty);
                self.prove_invariants_of_parts(expr);
                ty
            }
            Expr::Grad(..) => self.check_grad_expr(expr),
            Expr::Vjp(..) => self.check_vjp_expr(expr),
            Expr::Jvp(..) => self.check_jvp_expr(expr),
            Expr::Range(..) => self.check_range_expr(expr),
            Expr::Match(..) => {
                self.value_unused = value_unused;
                self.receiver_of = receiver_of;
                let ty = self.check_match_expr(expr, consume);
                self.note_a_value_into_its_own_blocks(expr, &ty);
                ty
            }
            Expr::VecMacro(..) => self.check_vecmacro_expr(expr),
            Expr::Closure(..) => {
                let loops = std::mem::take(&mut self.cancel_loops);
                let ty = self.check_closure_expr(expr, consume);
                self.cancel_loops = loops;
                ty
            }
            Expr::AsCast(e) => self.check_ascast_expr(e, consume),
            // A printed place (a variable, a field, `*r` or `v[i]`) is only read, so it can be
            // printed again. Any other argument is checked as before, so `b.take()` still moves `b`.
            Expr::Print(p) => {
                let precisions = p.precisions.clone();
                for (i, arg) in p.args.iter_mut().enumerate() {
                    let read = matches!(
                        arg,
                        Expr::Identifier(_)
                            | Expr::MemberAccess(_)
                            | Expr::Dereference(_)
                            | Expr::IndexAccess(_)
                    );
                    let ty = self.check_expr_type_flag(arg, consume && !read);
                    if precisions.get(i).copied().flatten().is_some() {
                        self.check_print_precision_operand(arg, &ty);
                    }
                    Self::prepare_print_operand(arg, &ty, false);
                }
                Type::Scalar(ElementType::I32) // Assuming print returns 0 as i32 for C compatibility
            }
            Expr::Println(p) => {
                let precisions = p.precisions.clone();
                for (i, arg) in p.args.iter_mut().enumerate() {
                    let read = matches!(
                        arg,
                        Expr::Identifier(_)
                            | Expr::MemberAccess(_)
                            | Expr::Dereference(_)
                            | Expr::IndexAccess(_)
                    );
                    let ty = self.check_expr_type_flag(arg, consume && !read);
                    if precisions.get(i).copied().flatten().is_some() {
                        self.check_print_precision_operand(arg, &ty);
                    }
                    Self::prepare_print_operand(arg, &ty, false);
                }
                Type::Scalar(ElementType::I32)
            }
            Expr::InlineMlir(e) => {
                // Typecheck inputs
                for (_, arg_expr, _) in &mut e.inputs {
                    let ty = self.check_expr_type_flag(arg_expr, consume);
                    self.check_not_a_broadcast(arg_expr, &ty, "an `mlir!` block");
                }
                // The indices of `writes_only(t[i][j])`, so the race proof knows their types.
                for clause in &mut e.ensures {
                    let Expr::FunctionCall(fc) = clause else {
                        continue;
                    };
                    if fc.name.as_ref() != "writes_only" {
                        continue;
                    }
                    let mut at = fc.args.first_mut();
                    while let Some(Expr::IndexAccess(ix)) = at {
                        match ix.index.as_mut() {
                            Expr::Range(r) => {
                                self.check_expr_type_flag(&mut r.start, false);
                                self.check_expr_type_flag(&mut r.end, false);
                            }
                            index => {
                                self.check_expr_type_flag(index, false);
                            }
                        }
                        at = Some(ix.base.as_mut());
                    }
                }
                self.check_atomic_block(e);
                self.check_block_dialects(e);
                self.check_block_names_no_struct_alias(e);
                self.check_mlir_is_verified(e);
                // The block can free memory through a pointer that it gets.
                let frees = !e.clobbers.is_empty()
                    || e.inputs.iter().any(|(_, arg, _)| {
                        let ty = self.check_expr_type_probe(arg);
                        self.type_can_free(&ty, 0)
                    });
                if frees {
                    self.pointer_facts_event(e.span, |_| {
                        "the `mlir!` block, which can free memory".to_string()
                    });
                }
                // Typecheck clobbers. The block writes to each of them, so each one changes.
                for clobber in &mut e.clobbers {
                    self.record_change(clobber);
                    self.note_a_change_to(clobber);
                    self.check_expr_type_flag(clobber, consume);
                }

                if let Some(returns) = &e.returns {
                    self.check_mlir_block_module(returns, &e.span);
                }
                // Return the specified type or Unknown if void
                e.returns.clone().unwrap_or(Type::Unknown)
            }
            Expr::MacroCall(_) => {
                self.errors.push("Macro failed to expand".to_string());
                crate::syntax::Type::Scalar(crate::syntax::types::ElementType::I32)
                // Fallback type
            }
        };
        if call {
            self.drops_exit_call();
        }

        // A raw pointer can point into a struct on the stack. A string literal points at a global.
        if Self::is_raw_pointer(&ty) && !matches!(expr, Expr::StringLiteral(_)) {
            self.borrow.drops.note_raw_pointer();
        }

        // A value built inside a device region has no placement, so no placement check sees
        // it. The region's device has to be able to represent it. Silent outside a region,
        // because the host declares no `dtypes:`.
        if !untyped_literal && !self.speculating && self.active_device_declares_dtypes {
            // Most expression nodes carry no span of their own, so point at the statement
            // that contains them instead.
            let statement = self.errors.at;
            let (span, context) = if span.line != 0 {
                (span, "this expression")
            } else {
                (statement, "a value in this statement")
            };
            if span.line != 0 {
                self.check_type_element_types_in_active_region(&ty, context, &span, &statement);
            }
        }
        ty
    }

    /// Lowers an AST `Type` to a globally resolved `TypeId` structure.
    /// This integrates the AST semantic boundary with the hardware-level
    /// 256-bit FastPath borrow checking rules.
    pub fn lower_to_type_id(&self, ty: &Type) -> crate::gid::TypeId {
        // We use a dummy symbol_hash for local types, as we are only concerned
        // with the Lifetime Signature (Word 2) for borrow checking right now.
        let mut id = crate::gid::TypeId::new(0, 0, 0, 0);

        match ty {
            Type::Borrow {
                region_id: region, ..
            } => {
                // The lifetime of the borrow itself is Covariant (even for mutable borrows,
                // which allows reborrowing for shorter lifetimes during function calls).
                // (The inner type T would be invariant for mutable borrows, but we are
                // only hashing the outer lifetime here).
                let variance: u8 = 0x1;

                // Pack the region and variance directly into Param 0 (the return slot) of the
                // FastPath hash! Slot 0 reserves its top 3 region bits for the return-provenance code
                // (#265), so its region is 9 bits: `region_for_depth_slot0` preserves the "unset"
                // sentinel, clamps a real depth below it, and keeps the value inside the 9-bit field
                // so it can neither collide with the sentinel (#267) nor spill into the code bits.
                let region = crate::borrow::region_for_depth_slot0(*region as u64) as u16;
                let _ = id.try_set_fast_param(0, region, variance);
            }
            Type::Pointer(_inner, _mem, is_mut) => {
                let variance: u8 = if *is_mut { 0x0 } else { 0x1 };
                // Pointers don't have safe lifetimes, so we assign 'static (0)
                // which represents the unconstrained lifetime.
                let _ = id.try_set_fast_param(0, 0, variance);
            }
            // For other types, we just return the raw un-initialized hash
            _ => {}
        }
        id
    }

    /// A located tensor split into what it holds and where it is, for either
    /// spelling. `None` for a type that says nothing about where it lives.
    fn located_parts(t: &Type) -> Option<(Type, crate::syntax::Placement)> {
        match t {
            Type::Pinned(inner, top) => {
                Some(((**inner).clone(), crate::syntax::Placement::on(top.clone())))
            }
            Type::Tensor(e, d, Some(p)) => {
                Some((Type::Tensor(e.clone(), d.clone(), None), p.clone()))
            }
            _ => None,
        }
    }

    pub(crate) fn is_assignable(&self, target: &Type, source: &Type) -> bool {
        // A value of type `!` never exists, since the expression never finishes, so it fits
        // wherever a value is expected.
        if target == source || crate::syntax::is_never_ty(source) {
            return true;
        }

        // `Pinned<T, D>` and a `T` carrying a placement on `D` are two spellings of
        // one fact: this value is on that device. Both are real -- a signature can
        // write `Pinned<Tensor<bf16, [4, 4]>, Topology::NPU[0]>`, and the checker
        // wraps a topology-bound return the same way, while `transfer` and a
        // `Memory::` annotation produce the placed tensor. Comparing them by
        // constructor made a transferred tensor unassignable to a parameter that
        // named the same device.
        if let (Some((t_inner, t_place)), Some((s_inner, s_place))) =
            (Self::located_parts(target), Self::located_parts(source))
        {
            // A tensor fits where a smaller alignment is asked, not a larger one.
            if let (Type::Tensor(_, _, Some(t)), Type::Tensor(_, _, Some(s))) = (target, source) {
                if self.alignment_of(s) < self.alignment_of(t) {
                    return false;
                }
            }
            return self.transfer_cost_graph.is_same_place(&t_place, &s_place)
                && self.is_assignable(&t_inner, &s_inner);
        }

        if let Type::Struct(n_target, id_target) = target {
            if let Type::Struct(n_source, id_source) = source {
                if n_target == n_source {
                    if id_target.is_some() && id_source.is_some() {
                        return id_target == id_source;
                    }
                    return true;
                }
            }
        }

        if let Type::Enum(n_target, id_target) = target {
            if let Type::Enum(n_source, id_source) = source {
                if n_target == n_source {
                    if id_target.is_some() && id_source.is_some() {
                        return id_target == id_source;
                    }
                    return true;
                }
            }
        }

        if let Type::Struct(n_target, id_target) = target {
            if let Type::Enum(n_source, id_source) = source {
                if n_target == n_source {
                    if id_target.is_some() && id_source.is_some() {
                        return id_target == id_source;
                    }
                    return true;
                }
            }
        }

        if let Type::Enum(n_target, id_target) = target {
            if let Type::Struct(n_source, id_source) = source {
                if n_target == n_source {
                    if id_target.is_some() && id_source.is_some() {
                        return id_target == id_source;
                    }
                    return true;
                }
            }
        }

        if let Type::GenericInstance(inner_target, args_target) = target {
            if let Type::GenericInstance(inner_source, args_source) = source {
                if self.is_assignable(inner_target, inner_source)
                    && args_target.len() == args_source.len()
                {
                    let mut all_match = true;
                    for (at, asrc) in args_target.iter().zip(args_source.iter()) {
                        // A const argument is held as written (`Grid<4>`) or as a struct
                        // literal's argument was worked out (`Grid { .. }`); both are the `4`.
                        let same_extent = matches!(
                            (Self::extent_of(at), Self::extent_of(asrc)),
                            (Some(a), Some(b)) if a == b
                        );
                        if !same_extent && !self.is_assignable(at, asrc) {
                            all_match = false;
                            break;
                        }
                    }
                    if all_match {
                        return true;
                    }
                }
            }
        }

        // Explicit Memory transfer enforcement:
        // We no longer allow implicit unwrapping of Ref<T> or Pinned<T> to T.
        // Users must use `transfer(expr, Memory::Space)` or `.to_host()` / `.to_device()`
        // to move data across memory boundaries.

        // Allow numeric coercions for scalar literals (mock behavior for now)
        if let Type::Tensor(t_target, dims_target, top_target) = target {
            if let Type::Tensor(t_source, dims_source, top_source) = &source {
                let mut el_match = false;
                if *t_target == *t_source {
                    el_match = true;
                }

                if !el_match {
                    return false;
                }

                if top_target.is_some() && top_target != top_source {
                    return false;
                }

                // An annotation that names no place asks for host data, so a value
                // sitting on a device does not satisfy it -- passing one to
                // `fn f(t : Tensor<f32, [4]>)` is exactly the mistake `transfer`
                // exists to make visible. A value placed in CPU_DRAM does satisfy
                // it: that is where an unplaced tensor lives.
                if top_target.is_none() {
                    if let Some(p) = top_source {
                        if self.transfer_cost_graph.placement_space(p) != MemorySpace::CPUDRAM {
                            return false;
                        }
                    }
                }

                // Rank is static and no cast changes it. Per dimension, a `?` in the target
                // accepts any extent and a static extent accepts only itself: `[512, 8]` widens
                // to `[?, 8]`, and `[?, 8]` does not narrow to `[512, 8]` without saying so.
                if dims_target.len() != dims_source.len() {
                    return false;
                }
                let empty_env = std::collections::HashMap::new();
                for (dt, ds) in dims_target.iter().zip(dims_source.iter()) {
                    let Some(et) = dt.as_static() else { continue };
                    let Some(es) = ds.as_static() else {
                        return false;
                    };
                    // A variable that keeps its value gives that value.
                    let vt = self
                        .eval_expr(et, &empty_env)
                        .or_else(|| self.fixed_extent_value(et));
                    let vs = self
                        .eval_expr(es, &empty_env)
                        .or_else(|| self.fixed_extent_value(es));
                    if vt.is_some() && vs.is_some() {
                        if vt != vs {
                            return false;
                        }
                    } else if dt != ds {
                        return false;
                    }
                }
                return true;
            }
        }

        if let Type::Function(p_target, r_target, target_unsafe) = target {
            if let Type::Function(p_source, r_source, source_unsafe) = source {
                // A safe function honours an unsafe function's contract vacuously, so it fits
                // where one is expected. An unsafe function does not fit where a safe one is:
                // that is how the obligation would be lost.
                if *source_unsafe && !*target_unsafe {
                    return false;
                }
                if p_target.len() == p_source.len() && self.is_assignable(r_target, r_source) {
                    let mut all_match = true;
                    for (pt, ps) in p_target.iter().zip(p_source.iter()) {
                        if !self.is_assignable(pt, ps) {
                            all_match = false;
                        }
                    }
                    if all_match {
                        return true;
                    }
                }
            }
        }

        if let Type::Closure(p_target, r_target) = target {
            if let Type::Closure(p_source, r_source) = source {
                if p_target.len() == p_source.len() && self.is_assignable(r_target, r_source) {
                    let mut all_match = true;
                    for (pt, ps) in p_target.iter().zip(p_source.iter()) {
                        if !self.is_assignable(pt, ps) {
                            all_match = false;
                        }
                    }
                    if all_match {
                        return true;
                    }
                }
            }
        }

        // A closure literal checks to `Closure_N`, a struct with no call signature in its
        // type. The signature is recorded when the literal is checked, so compare that
        // against `ClosureK<Args.., Ret>`, as inference already does. Without this a
        // literal was accepted as a call argument but refused as a struct field's value.
        if let (Type::GenericInstance(inner, args), Type::Struct(cn, _)) = (target, source) {
            if cn.starts_with("Closure_")
                && matches!(&**inner, Type::Struct(n, _) if n.starts_with("Closure"))
            {
                if let Some((params, ret)) = self.mono.closure_signatures.get(cn) {
                    return args.len() == params.len() + 1
                        && args
                            .iter()
                            .zip(params.iter())
                            .all(|(a, p)| self.is_assignable(a, p))
                        && self.is_assignable(&args[args.len() - 1], ret);
                }
            }
        }

        // Allow Closure to map to ClosureN struct (if tests use it)
        if let Type::GenericInstance(inner, args) = target {
            if let Type::Struct(name, _) = &**inner {
                if name.starts_with("Closure") {
                    if let Type::Closure(p_source, r_source) = source {
                        if args.len() == p_source.len() + 1 {
                            let mut all_match = true;
                            for (i, ps) in p_source.iter().enumerate() {
                                if !self.is_assignable(&args[i], ps) {
                                    all_match = false;
                                }
                            }
                            if !self.is_assignable(&args[args.len() - 1], r_source) {
                                all_match = false;
                            }
                            if all_match {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        if let Type::Scalar(t_target) = target {
            if let Type::Scalar(t_source) = &source {
                // Scalars are assignable only when identical (#240): Vx has no implicit numeric
                // conversion. An untyped literal has already adopted its context's type in the
                // checking positions (`let`/`return`/assignment/operands/call args), so what reaches
                // here mismatched is a genuine typed-value conversion — the programmer writes `as`.
                return *t_target == *t_source;
            }
        }

        // A scalar is assignable to a RANK-0 tensor of the identical element, which wraps it.
        // A shaped tensor is not: that spelling was a splat, and it allocated and filled a whole
        // buffer from something that reads as an assignment. The two codegen paths did not even
        // agree on it -- one emitted the allocation and the fill, the other kept the bare
        // constant. `Tensor<T, [..]>::fill(v)` says it instead. The any-to-any arm went with the
        // rest of implicit numeric conversion (#240, Vx#396).
        if let Type::Tensor(t_target, dims_target, _) = target {
            if let Type::Scalar(t_source) = &source {
                return dims_target.is_empty() && *t_target == *t_source;
            }
        }

        // Semantic coercion rule: Verified<T> can only be assigned from another Verified<U> where is_assignable(T, U)
        if let Type::Verified(inner_target) = target {
            if let Type::Verified(inner_source) = source {
                if self.is_assignable(inner_target, inner_source) {
                    return true;
                }
            }
        }
        if let (Type::Distinct(inner_target), Type::Distinct(inner_source))
        | (Type::DisjointRanges(inner_target), Type::DisjointRanges(inner_source)) =
            (target, source)
        {
            if self.is_assignable(inner_target, inner_source) {
                return true;
            }
        }

        // Note: Verified<T> should NOT implicitly coerce to T if the user strictly expected T in tests,
        // or perhaps we shouldn't strip it here. Let's revert this coercion so type_mismatch fails again.

        // Allow coercing Borrow to Pointer (e.g. &mut T to *mut T)
        if let Type::Pointer(target_inner, target_mem, target_mut) = target {
            if let Type::Borrow {
                inner: source_inner,
                mem_space: source_mem,
                is_mut: source_mut,
                ..
            } = source
            {
                if target_mem.as_ref().map(|p| &p.space) == source_mem.as_ref()
                    && (!*target_mut || *source_mut)
                    && self.is_assignable(target_inner, source_inner)
                {
                    return true;
                }
            }
        }

        if let Type::Borrow {
            inner: target_inner,
            mem_space: target_mem,
            is_mut: target_mut,
            ..
        } = target
        {
            if let Type::Borrow {
                inner: source_inner,
                mem_space: source_mem,
                is_mut: source_mut,
                ..
            } = source
            {
                // A reference inside `&mut` is invariant: a write through the outer reference
                // stores it, so the two inner references must fit each other both ways,
                // lifetimes included. `&mut Tensor<f32, [4]>` still passes as `[?]`.
                let inner_is_reference = matches!(**target_inner, Type::Borrow { .. });
                let inner_fits = self.is_assignable(target_inner, source_inner)
                    && (!*target_mut
                        || !inner_is_reference
                        || self.is_assignable(source_inner, target_inner));
                if target_mem == source_mem && (!*target_mut || *source_mut) && inner_fits {
                    // Hook up 256-bit FastPath Borrow Checker algorithm from src/borrow.rs
                    let id_target = self.lower_to_type_id(target);
                    let id_source = self.lower_to_type_id(source);
                    if crate::borrow::verify_subtyping_bounds(&id_source, &id_target, self.worker) {
                        return true;
                    }
                }
            }
        }

        if let Type::Pointer(target_inner, target_mem, target_mut) = target {
            if let Type::Pointer(source_inner, source_mem, source_mut) = source {
                if self
                    .transfer_cost_graph
                    .is_same_pointer_place(target_mem, source_mem)
                    && (!*target_mut || *source_mut)
                {
                    if let Type::Scalar(ElementType::I8) = &**source_inner {
                        return true; // allow casting *mut i8 (void*) to any pointer
                    }
                    if let Type::Scalar(ElementType::I8) = &**target_inner {
                        return true; // allow casting any pointer to *mut i8 (void*)
                    }
                    if self.is_assignable(target_inner, source_inner) {
                        return true;
                    }
                }
            }
        }

        false
    }
    /// The `(element, dims)` of the tensor at the core of a (possibly wrapped) type, if any.
    pub(crate) fn tensor_of(ty: &Type) -> Option<(&ElementType, &[Dim])> {
        match ty {
            Type::Tensor(e, d, _) => Some((e, d.as_slice())),
            Type::Ref(inner, _)
            | Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => Self::tensor_of(inner),
            _ => None,
        }
    }
}
