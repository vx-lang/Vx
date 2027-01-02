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

/// How an operator is written, for a diagnostic that has to name it.
pub(crate) fn binary_op_symbol(op: &BinaryOp) -> &'static str {
    op.symbol()
}

/// Whether `e` is arithmetic on fp8 or fp4 values that the checker moved to f32: a narrow value
/// converted with `as f32`, or an operator on such values and f32 literals.
pub(crate) fn is_widened_narrow_arithmetic(e: &Expr) -> bool {
    match e {
        Expr::AsCast(c) => {
            c.target_ty == Type::Scalar(ElementType::F32)
                && matches!(&c.source_ty, Some(Type::Scalar(s)) if s.is_narrow_float())
        }
        Expr::BinaryOp(b) => {
            matches!(
                b.op,
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem
            ) && (is_widened_narrow_arithmetic(&b.lhs) || is_widened_narrow_arithmetic(&b.rhs))
                && [&b.lhs, &b.rhs]
                    .iter()
                    .all(|o| is_widened_narrow_arithmetic(o) || is_f32_literal(o))
        }
        Expr::UnaryOp(u) => u.op == UnaryOp::Neg && is_widened_narrow_arithmetic(&u.expr),
        _ => false,
    }
}

fn is_f32_literal(e: &Expr) -> bool {
    matches!(e, Expr::Number(n) if n.ty == Some(ElementType::F32))
}

/// `e` as f32: an fp8 or fp4 value becomes `e as f32`, and a literal becomes an f32 literal.
fn widen_to_f32(e: &mut Expr, ty: &Type) {
    if let Expr::Number(n) = e {
        n.ty = Some(ElementType::F32);
        return;
    }
    let span = e.span();
    let inner = std::mem::replace(
        e,
        Expr::Number(NumberExpr::new("0".to_string(), None, span)),
    );
    *e = Expr::AsCast(AsCastExpr {
        expr: Box::new(inner),
        target_ty: Type::Scalar(ElementType::F32),
        source_ty: Some(ty.clone()),
        span,
    });
}

/// The right side of `let c : f8e4m3 = a * b`, which the checker moved to f32: it rounds once,
/// here, to the written type. Any other expression keeps its type.
pub(crate) fn round_narrow_arithmetic(e: &mut Expr, ty: Type, written: Option<&Type>) -> Type {
    let Some(Type::Scalar(t)) = written else {
        return ty;
    };
    if ty != Type::Scalar(ElementType::F32)
        || !t.is_float()
        || *t == ElementType::F32
        || !is_widened_narrow_arithmetic(e)
    {
        return ty;
    }
    let span = e.span();
    let inner = std::mem::replace(
        e,
        Expr::Number(NumberExpr::new("0".to_string(), None, span)),
    );
    *e = Expr::AsCast(AsCastExpr {
        expr: Box::new(inner),
        target_ty: Type::Scalar(t.clone()),
        source_ty: Some(Type::Scalar(ElementType::F32)),
        span,
    });
    Type::Scalar(t.clone())
}

/// `x.topology()`, with no arguments: the placement query.
fn is_placement_query(e: &Expr) -> bool {
    matches!(e, Expr::MethodCall(mc) if mc.method_name.as_ref() == "topology" && mc.args.is_empty())
}

impl<'a> TypeChecker<'a> {
    /// The answer to `x.topology() == Some(Topology::T)` (or `!= None`) when one side is a
    /// placement query on a placed or placeable receiver. The receiver's type decides it, so
    /// the other side must name a topology or `None`, and the operator must be `==` or `!=`.
    fn fold_placement_query(
        &mut self,
        lhs: &mut Expr,
        rhs: &mut Expr,
        op: &RelationalOp,
        span: Span,
    ) -> Option<bool> {
        let (query, other) = if is_placement_query(lhs) {
            (lhs, rhs)
        } else if is_placement_query(rhs) {
            (rhs, lhs)
        } else {
            return None;
        };
        let Expr::MethodCall(mc) = query else {
            return None;
        };
        let placed = match self.check_expr_type_flag(&mut mc.base, false) {
            Type::Pinned(_, top) => Some(top),
            Type::Tensor(_, _, Some(p)) => Some(self.transfer_cost_graph.placement_topology(&p)),
            Type::Tensor(_, _, None) => None,
            _ => return None, // a user method that happens to be called `topology`
        };
        let expected = match other {
            Expr::Identifier(id) if id.name.as_ref() == "None" => Some(None),
            Expr::FunctionCall(fc)
                if (fc.name.as_ref() == "Some" || fc.name.as_ref() == "Option::Some")
                    && fc.args.len() == 1 =>
            {
                match &fc.args[0] {
                    Expr::Topology(t) => Some(Some(t.top.clone())),
                    _ => None,
                }
            }
            _ => None,
        };
        let Some(expected) = expected else {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3026,
                "a placement query is decided at compile time: compare `.topology()` with \
                 `Some(Topology::..)` or `None`"
                    .to_string(),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
            );
            return Some(false);
        };
        let same = match (&placed, &expected) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                crate::arch::topology_dispatch_id(a) == crate::arch::topology_dispatch_id(b)
            }
            _ => false,
        };
        match op {
            RelationalOp::Eq => Some(same),
            RelationalOp::NotEq => Some(!same),
            _ => {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3026,
                    "a placement is compared with `==` or `!=`".to_string(),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                );
                Some(false)
            }
        }
    }

    /// Whether every `src` value is exactly a `dst` value. These are the conversions
    /// `core::convert` has a `From` for, so `dst::from(..)` always works where this holds.
    fn widens_without_loss(src: &ElementType, dst: &ElementType) -> bool {
        use ElementType::*;
        matches!(
            (src, dst),
            (I8, I16 | I32 | I64 | F32 | F64)
                | (I16, I32 | I64 | F32 | F64)
                | (I32, I64 | F64)
                | (U8, U16 | U32 | U64 | I16 | I32 | I64 | USize | F32 | F64)
                | (U16, U32 | U64 | I32 | I64 | USize | F32 | F64)
                | (U32, U64 | I64 | USize | F64)
                | (USize, U64 | I64)
                | (F32, F64)
        )
    }

    pub(crate) fn check_ascast_expr(&mut self, expr: &mut AsCastExpr, consume: bool) -> Type {
        // The type that the context expects is the cast's, not the operand's. An integer
        // literal keeps its own type: `255 as i8` casts the `i32` 255, and is -1. A float
        // literal takes the float type the cast names: `0.1 as f64` is the `f64` 0.1.
        let operand_expected = match &expr.target_ty {
            Type::Scalar(e) if e.is_float() => Some(expr.target_ty.clone()),
            _ => None,
        };
        let expected = std::mem::replace(&mut self.expected_type, operand_expected);
        // A cast to a number only reads its operand: a tensor cast makes a new tensor, and the
        // operand stays usable.
        let consume = consume && !matches!(expr.target_ty, Type::Scalar(_));
        let source_ty = self.check_expr_type_flag(&mut expr.expr, consume);
        self.expected_type = expected;
        let target_ty = expr.target_ty.clone();
        expr.source_ty = Some(source_ty.clone());

        match (&source_ty, &target_ty) {
            (Type::Struct(name, _), Type::Closure(target_args, target_ret))
                if name.starts_with("Closure_") =>
            {
                let call_method_name = format!("{}_call", name);

                // The call method lives in `env.functions` when the generated function is
                // already merged into the module (the GID-annotation recheck), and only in
                // `mono.functions` while the first check is still collecting it. Either way
                // the signature is params + return type; `env.functions` stores them as
                // tuple fields (.2 / .0), not as a `Type::Function`.
                let mut found_func = None;
                if let Some(entry) = self.env.functions.get(&*call_method_name) {
                    found_func = Some((entry.2.clone(), entry.0.clone()));
                } else {
                    for (func, _) in &self.mono.functions {
                        if func.name.as_ref() == call_method_name {
                            let params = func.params.iter().map(|(_, t)| t.clone()).collect();
                            found_func = Some((params, func.return_type.clone()));
                            break;
                        }
                    }
                }

                if let Some((func_args, func_ret)) = found_func {
                    let mut args_match = func_args.len() == target_args.len() + 1;
                    if args_match {
                        for (i, target_arg) in target_args.iter().enumerate() {
                            if target_arg != &func_args[i + 1] {
                                args_match = false;
                                break;
                            }
                        }
                    }

                    if !args_match || target_ret.as_ref() != &func_ret {
                        self.errors.push(format!(
                                "Closure cast signature mismatch. Expected {:?} but found a function with args {:?} and ret {:?}",
                                target_ty, func_args, func_ret
                            ));
                        return Type::Unknown;
                    }

                    return target_ty;
                } else {
                    self.errors.push(format!(
                        "Closure call method '{}' not found for cast.",
                        call_method_name
                    ));
                    return Type::Unknown;
                }
            }
            // `t as f32` and `v as f32`: a cast of each element of a tensor, or of each lane of a
            // vector, with the rule for one number. The shape stays. On a slice, it narrows a
            // widened slice back into half storage, which the assignment rules require.
            (src, Type::Scalar(dst_el)) if Self::shaped_elements(src).is_some() => {
                let src_el = Self::shaped_elements(src).expect("a vector or a tensor");
                if let Some(why) = Self::element_cast_refused(&src_el, dst_el) {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3011,
                        why,
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span)),
                    );
                    return Type::Unknown;
                }
                return match src {
                    Type::Simd(_, n) => Type::Simd(dst_el.clone(), *n),
                    Type::Tensor(_, dims, top) => {
                        Type::Tensor(dst_el.clone(), dims.clone(), top.clone())
                    }
                    Type::Borrow { inner, .. } => match &**inner {
                        Type::Tensor(_, dims, top) => {
                            Type::Tensor(dst_el.clone(), dims.clone(), top.clone())
                        }
                        _ => unreachable!("shaped_elements accepts a borrow of a tensor only"),
                    },
                    _ => unreachable!("shaped_elements accepts a vector or a tensor only"),
                };
            }
            // A cast names the new element type, not the vector type: `v as f32`.
            (Type::Simd(_, n), Type::Simd(dst_el, m)) if n == m => {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3011,
                    format!(
                        "a cast of a vector names the type of its lanes: write `as {dst_el}`, \
                         not `as {target_ty}`"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span)),
                );
                return Type::Unknown;
            }
            (Type::Scalar(src), Type::Scalar(dst)) => {
                // Rust's rule: only a `bool` casts to a `bool`. From an integer the cast kept
                // the lowest bit, so `2 as bool` was `false`.
                if *dst == ElementType::Bool && *src != ElementType::Bool {
                    let zero = if src.is_float() { "0.0" } else { "0" };
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3011,
                        format!(
                            "cannot cast `{src}` to `bool`: compare it with zero instead, as in \
                             `x != {zero}`"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span)),
                    );
                    return Type::Unknown;
                }
                // A literal is left alone, since a cast is one way to give a number its type.
                // So is a generic instance: there `x as T` converts for every other `T`.
                let literal = match &*expr.expr {
                    Expr::Number(_) => true,
                    Expr::UnaryOp(u) => u.op == UnaryOp::Neg && matches!(*u.expr, Expr::Number(_)),
                    _ => false,
                };
                let quiet = literal || !self.mono.being_checked.is_empty() || self.speculating;
                if !quiet && src == dst {
                    self.errors.warn(
                        crate::diagnostic::DiagnosticCode::W1013,
                        format!("this value is already {dst}, so the cast does nothing"),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span)),
                    );
                } else if !quiet && Self::widens_without_loss(src, dst) {
                    self.errors.warn(
                        crate::diagnostic::DiagnosticCode::W1007,
                        format!(
                            "this cast only widens, so it cannot lose a value; \
                             `{dst}::from(..)` from `core::convert` says so"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span)),
                    );
                }
                // Only a number known while compiling: a narrowing of a variable is what `as`
                // is for, and warning on every one would bury the casts that lose a value.
                if let Some(crate::hir::env::Value::Int(v)) =
                    self.eval_expr(&expr.expr, &std::collections::HashMap::new())
                {
                    if dst.accepts_integer_literal(&v.to_string()) == Some(false)
                        && !self.speculating
                    {
                        self.errors.warn(
                            crate::diagnostic::DiagnosticCode::W1014,
                            if *dst == ElementType::USize {
                                format!(
                                    "{v} does not fit in usize, so this cast will stop the program"
                                )
                            } else {
                                format!("{v} does not fit in {dst}, so `as` changes its value")
                            },
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span)),
                        );
                    }
                }
                return target_ty;
            }
            // `&mut x as *mut T`: the same conversion `let p : *mut T = &mut x` makes, spelled as
            // a cast. Making the pointer is safe; using it is what needs `unsafe`.
            (Type::Borrow { .. }, Type::Pointer(..))
                if self.is_assignable(&target_ty, &source_ty) =>
            {
                return target_ty;
            }
            // `*const T` to `*mut T` and back: the same address, only the promise changes. A
            // cast may also change the element type where an assignment would, as in
            // `let p : *mut R = raw` for a `raw : *mut i8`. Making the pointer is safe, and a
            // read or a write through it needs `unsafe`. A cast between two other element
            // types would reinterpret memory, which stays refused.
            (Type::Pointer(from, from_space, _), Type::Pointer(_, _, to_mut))
                if self.is_assignable(
                    &target_ty,
                    &Type::Pointer(from.clone(), from_space.clone(), *to_mut),
                ) =>
            {
                self.require_unsafe_for_a_cast_to_mut(&source_ty, &target_ty, &expr.span);
                return target_ty;
            }
            // A pointer to an integer to a pointer to an integer of the same width, as
            // `"text" as *const u8`: the same bytes, read with the other sign.
            (Type::Pointer(from, from_space, _), Type::Pointer(to, to_space, _))
                if from_space == to_space
                    && matches!(
                        (from.as_ref(), to.as_ref()),
                        (Type::Scalar(a), Type::Scalar(b)) if a.is_int_of_the_same_width(b)
                    ) =>
            {
                self.require_unsafe_for_a_cast_to_mut(&source_ty, &target_ty, &expr.span);
                return target_ty;
            }
            // Any pointer to `*const void` in the same memory: an address that no program can
            // read through, as C's `void *`.
            (Type::Pointer(_, from_space, _), Type::Pointer(to, to_space, _))
                if matches!(to.as_ref(), Type::Struct(n, None) if n.as_ref() == "void")
                    && from_space == to_space =>
            {
                self.require_unsafe_for_a_cast_to_mut(&source_ty, &target_ty, &expr.span);
                return target_ty;
            }
            (Type::Scalar(_), Type::Pointer(_, _, _)) => {
                // Allow casting integers to pointers (e.g. 0 as *mut T)
                if self.unsafe_is_missing() {
                    self.errors.push(
                        "Casting an integer to a raw pointer requires an unsafe block".to_string(),
                    );
                }
                return target_ty;
            }
            _ => {}
        }

        let reason = match (&source_ty, &target_ty) {
            (Type::Pointer(_, from_space, _), Type::Pointer(_, to_space, _))
                if from_space != to_space =>
            {
                ". A pointer cast cannot change the memory that a pointer points into"
            }
            (Type::Pointer(..), Type::Pointer(..)) => {
                ". A pointer cast can change the element type only to `i8` or `void`, from `i8`, \
                 or to an integer of the same width"
            }
            _ => "",
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3011,
            format!("Unsupported cast: cannot cast from `{source_ty}` to `{target_ty}`{reason}"),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span)),
        );
        // The rest of the function uses the pointer type that the cast names, so no other
        // error about the same value follows.
        if matches!(target_ty, Type::Pointer(..)) {
            return target_ty;
        }
        Type::Unknown
    }

    /// A `*const T` can point to memory that a `&` borrow keeps unchanged, and a write to that
    /// memory is undefined behavior. So a cast from a `*const` to a `*mut` pointer needs `unsafe`.
    fn require_unsafe_for_a_cast_to_mut(
        &mut self,
        source: &Type,
        target: &Type,
        span: &crate::syntax::Span,
    ) {
        if matches!(
            (source, target),
            (Type::Pointer(_, _, false), Type::Pointer(_, _, true))
        ) {
            self.require_unsafe_raw_access(&format!("a cast from `{source}` to `{target}`"), span);
        }
    }

    /// The element type of a vector, or of a tensor that may be borrowed. `None` for any other
    /// type.
    fn shaped_elements(ty: &Type) -> Option<ElementType> {
        match ty {
            Type::Simd(e, _) | Type::Tensor(e, ..) => Some(e.clone()),
            Type::Borrow { inner, .. } => match &**inner {
                Type::Tensor(e, ..) => Some(e.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    /// Why a cast of each element from `src` to `dst` is refused, or `None` when it is allowed.
    /// Each element takes the rule for one number, except that a cast to `usize` has no check
    /// that each value fits yet.
    fn element_cast_refused(src: &ElementType, dst: &ElementType) -> Option<String> {
        if *dst == ElementType::Bool && *src != ElementType::Bool {
            let zero = if src.is_float() { "0.0" } else { "0" };
            return Some(format!(
                "cannot cast `{src}` to `bool`: compare each element with zero instead, as in \
                 `x != {zero}`"
            ));
        }
        if *dst == ElementType::USize && *src != ElementType::USize {
            return Some(format!(
                "a cast of each element to `usize` has no check that each value fits yet: cast \
                 `{src}` to `u64` or `i64` instead"
            ));
        }
        None
    }

    /// Type-check the two operands of a binary / relational / logical op, letting an untyped
    /// numeric literal on one side adopt the other side's concrete type — the reconciliation an
    /// implicit conversion used to paper over (`i + 1` with `i: i64`, `x < 1.0` with `x: f64`),
    /// now that a literal is untyped until typed by context (#240). If both operands are untyped
    /// literals, or neither is, they are checked in order under the ambient expected type (so
    /// `let x: i64 = 1 + 2` still infers both to `i64`). Returns `(lhs_ty, rhs_ty)`.
    pub(crate) fn check_operand_pair(
        &mut self,
        lhs: &mut Expr,
        rhs: &mut Expr,
        consume: bool,
    ) -> (Type, Type) {
        // A `splat(x)` takes its vector type from the other operand, as a number with no
        // written type does: `w - splat(2)`.
        let is_splat = |e: &Expr| matches!(e, Expr::FunctionCall(fc) if fc.name.as_ref() == "splat" && fc.type_args.is_none());
        let lhs_untyped_lit = crate::hir::expr::is_untyped_numeric_literal(lhs) || is_splat(lhs);
        let rhs_untyped_lit = crate::hir::expr::is_untyped_numeric_literal(rhs) || is_splat(rhs);
        if rhs_untyped_lit && !lhs_untyped_lit {
            let lt = self.check_left_operand(lhs, rhs, consume);
            let rt = self.check_expr_expecting(rhs, Some(lt.clone()), consume);
            (lt, rt)
        } else if lhs_untyped_lit && !rhs_untyped_lit {
            let rt = self.check_expr_type_flag(rhs, consume);
            let lt = self.check_expr_expecting(lhs, Some(rt.clone()), consume);
            (lt, rt)
        } else {
            let lt = self.check_left_operand(lhs, rhs, consume);
            let rt = self.check_expr_type_flag(rhs, consume);
            (lt, rt)
        }
    }

    /// Checks `lhs`, the left operand. The right operand `rhs` runs after it (E1 in
    /// `borrow_check_sequence_points_for_calls.md`), so each variable that `rhs` uses keeps its
    /// borrows while `lhs` runs.
    fn check_left_operand(&mut self, lhs: &mut Expr, rhs: &Expr, consume: bool) -> Type {
        let mut later = std::collections::HashSet::new();
        Self::extract_uses_expr(rhs, &mut later);
        let started = self.start_the_operands(later);
        let ty = self.check_expr_type_flag(lhs, consume);
        self.end_the_operands(started);
        ty
    }

    /// A number beside a vector applies to each lane: `v * 2.0` is `v * splat(2.0)`. When
    /// `operand` has the lane type of `other_ty`, rewrite it to that `splat` and return the
    /// vector type. Both code generators already compile a `splat`.
    pub(crate) fn splat_beside_vector(
        operand: &mut Expr,
        operand_ty: &Type,
        other_ty: &Type,
    ) -> Option<Type> {
        let Type::Simd(lane, _) = other_ty else {
            return None;
        };
        if *operand_ty != Type::Scalar(lane.clone()) {
            return None;
        }
        let span = operand.span();
        let mut call = crate::syntax::FunctionCallExpr::by_the_compiler(
            "splat".into(),
            vec![operand.clone()],
            span,
        );
        call.type_args = Some(vec![other_ty.clone()]);
        *operand = Expr::FunctionCall(call);
        Some(other_ty.clone())
    }

    /// When `expr` is a reference to a number, rewrite it to `*expr` and return the number's
    /// type. Both code generators already read through a `*`.
    pub(crate) fn deref_number_operand(expr: &mut Expr, ty: &Type) -> Option<Type> {
        let Type::Borrow { inner, .. } = ty else {
            return None;
        };
        if !matches!(**inner, Type::Scalar(_)) {
            return None;
        }
        let span = expr.span();
        *expr = Expr::Dereference(DereferenceExpr {
            expr: Box::new(expr.clone()),
            ty: Some((**inner).clone()),
            span,
        });
        Some((**inner).clone())
    }

    /// The value that the reference `e` points at: `x` for `&x`, and `*e` for another reference.
    fn through_reference(e: &Expr, inner: &Type) -> Expr {
        if let Expr::Borrow(b) = e {
            return (*b.expr).clone();
        }
        Expr::Dereference(DereferenceExpr {
            expr: Box::new(e.clone()),
            ty: Some(inner.clone()),
            span: e.span(),
        })
    }

    /// `a + b` on a struct or an enum whose type has the operator's trait method: the call
    /// `a.add(b)`, which `expr` becomes. `None` leaves the operator as it is.
    fn operator_method_call(
        &mut self,
        lhs: &Expr,
        method: &str,
        rhs: Option<&Expr>,
        span: crate::syntax::Span,
    ) -> Option<Expr> {
        let ty = self.operand_type(lhs);
        if !Self::is_user_type(&ty)
            || self
                .resolve_method_in_impls(&ty, &method.into(), &mut std::collections::HashMap::new())
                .is_none()
        {
            return None;
        }
        Some(Expr::MethodCall(crate::syntax::MethodCallExpr {
            base: Box::new(lhs.clone()),
            method_name: method.into(),
            type_args: None,
            args: rhs.into_iter().cloned().collect(),
            span,
        }))
    }

    /// A struct, or an instance of a generic struct. An enum without a payload compares with
    /// `==` without an impl, so it is not one of these. A type is often written as a struct
    /// before anything knows it names an enum, so the declarations decide.
    fn is_struct_type(&self, ty: &Type) -> bool {
        let name = match ty {
            Type::Struct(name, _) => name,
            Type::GenericInstance(base, _) => match &**base {
                Type::Struct(name, _) => name,
                _ => return false,
            },
            _ => return false,
        };
        let base = name.split('<').next().unwrap_or(name);
        name.as_ref() != "void"
            && !name.starts_with("Closure_")
            && !self.env.enums.contains_key(base)
    }

    /// E3004 for an operator on a struct whose type has no impl of the operator's trait.
    fn report_missing_operator(&mut self, op: &str, ty: &Type, span: &crate::syntax::Span) {
        let (sign, trait_name) = match op {
            "Add" => ("+", "Add"),
            "Sub" => ("-", "Sub"),
            "Mul" => ("*", "Mul"),
            "Div" => ("/", "Div"),
            "Rem" => ("%", "Rem"),
            "BitAnd" => ("&", "BitAnd"),
            "BitOr" => ("|", "BitOr"),
            "BitXor" => ("^", "BitXor"),
            "Shl" => ("<<", "Shl"),
            "Shr" => (">>", "Shr"),
            "Eq" => ("==", "core::cmp::PartialEq"),
            "NotEq" => ("!=", "core::cmp::PartialEq"),
            "Lt" => ("<", "core::cmp::PartialOrd"),
            "Le" => ("<=", "core::cmp::PartialOrd"),
            "Gt" => (">", "core::cmp::PartialOrd"),
            _ => (">=", "core::cmp::PartialOrd"),
        };
        let trait_path = if trait_name.contains("::") {
            trait_name.to_string()
        } else {
            format!("core::ops::{trait_name}")
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3004,
            format!("`{sign}` is not defined for {ty}: it needs an impl of `{trait_path}`"),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    pub(crate) fn is_user_type(ty: &Type) -> bool {
        match ty {
            Type::Struct(name, _) => name.as_ref() != "void" && !name.starts_with("Closure_"),
            Type::Enum(..) => true,
            Type::GenericInstance(base, _) => matches!(**base, Type::Struct(..) | Type::Enum(..)),
            _ => false,
        }
    }

    /// `operand_type` of `e`, with the diagnostics of the probe dropped. A function body that
    /// the probe checks for the first time keeps its diagnostics, because no later check
    /// repeats that body.
    pub(crate) fn operand_type_without_diagnostics(&mut self, e: &Expr) -> Type {
        let start = self.errors.len();
        let outer = self.kept_from_probe.replace(Vec::new());
        let ty = self.operand_type(e);
        self.errors.inner.truncate(start);
        let kept = std::mem::replace(&mut self.kept_from_probe, outer).expect("set above");
        match &mut self.kept_from_probe {
            Some(outer) => outer.extend(kept),
            None => self.errors.inner.extend(kept),
        }
        ty
    }

    /// The type of an operator's left operand, worked out without checking it: the quick
    /// probe, then the left side of a nested operator, then a call's declared return type.
    /// Only what is left is checked, as a copy, so a long chain of operators on numbers is
    /// not checked again at every level.
    pub(crate) fn operand_type(&mut self, e: &Expr) -> Type {
        let ty = self.check_expr_type_probe(e);
        if ty != Type::Unknown {
            return ty;
        }
        match e {
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::RelationalOp(_)
            | Expr::LogicalOp(_)
            | Expr::AsCast(_) => return Type::Unknown,
            Expr::BinaryOp(b) if !Self::is_user_type(&self.operand_type(&b.lhs)) => {
                return Type::Unknown;
            }
            Expr::UnaryOp(u) if !Self::is_user_type(&self.operand_type(&u.expr)) => {
                return Type::Unknown;
            }
            Expr::FunctionCall(fc) => {
                if let Some(f) = self.env.functions.get(&fc.name) {
                    return f.0.clone();
                }
            }
            _ => {}
        }
        let saved = self.speculating;
        let moved = self.moved_snapshot();
        let borrows = self.borrow.snapshot();
        self.speculating = true;
        let mut copy = e.clone();
        let ty = self.check_expr_type_flag(&mut copy, false);
        self.speculating = saved;
        self.restore_moved(moved);
        self.borrow.restore(borrows);
        ty
    }

    pub(crate) fn check_binaryop_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        if let Expr::BinaryOp(BinaryOpExpr {
            lhs, op, rhs, span, ..
        }) = expr
        {
            let method = match op {
                BinaryOp::Add => Some("add"),
                BinaryOp::Sub => Some("sub"),
                BinaryOp::Mul => Some("mul"),
                BinaryOp::Div => Some("div"),
                BinaryOp::Rem => Some("rem"),
                BinaryOp::BitAnd => Some("bitand"),
                BinaryOp::BitOr => Some("bitor"),
                BinaryOp::BitXor => Some("bitxor"),
                BinaryOp::Shl => Some("shl"),
                BinaryOp::Shr => Some("shr"),
                BinaryOp::MatMul => None,
            };
            let span = *span;
            if let Some(mut call) =
                method.and_then(|m| self.operator_method_call(lhs, m, Some(rhs), span))
            {
                let ty = self.check_expr_type_flag(&mut call, consume);
                *expr = call;
                return ty;
            }
        }
        match expr {
            Expr::BinaryOp(BinaryOpExpr {
                lhs,
                op,
                rhs,
                span,
                operand_ty,
            }) => {
                let lhs_untyped_lit = crate::hir::expr::is_untyped_numeric_literal(lhs);
                let rhs_untyped_lit = crate::hir::expr::is_untyped_numeric_literal(rhs);
                let (mut lhs_ty, mut rhs_ty) = self.check_operand_pair(lhs, rhs, consume);
                self.drops_note_operands(&[(lhs, &lhs_ty), (rhs, &rhs_ty)]);
                // `r + 1` with `r : &i64` adds the number `r` points at, as Rust's operator
                // impls for references do. An untyped literal on the other side was typed
                // against the reference, so it is typed again against the number.
                if let Some(t) = Self::deref_number_operand(lhs, &lhs_ty) {
                    lhs_ty = t;
                    if rhs_untyped_lit {
                        crate::hir::expr::clear_literal_type(rhs);
                        rhs_ty = self.check_expr_expecting(rhs, Some(lhs_ty.clone()), consume);
                    }
                }
                if let Some(t) = Self::deref_number_operand(rhs, &rhs_ty) {
                    rhs_ty = t;
                    if lhs_untyped_lit {
                        crate::hir::expr::clear_literal_type(lhs);
                        lhs_ty = self.check_expr_expecting(lhs, Some(rhs_ty.clone()), consume);
                    }
                }
                if let Some(t) = Self::splat_beside_vector(rhs, &rhs_ty, &lhs_ty) {
                    rhs_ty = t;
                } else if let Some(t) = Self::splat_beside_vector(lhs, &lhs_ty, &rhs_ty) {
                    lhs_ty = t;
                }
                // Recorded for code generation: `/`, `%` and `>>` need the sign, and an
                // MLIR integer does not carry one. For two vectors it is the lane type.
                if let Type::Scalar(e) | Type::Simd(e, _) = &lhs_ty {
                    *operand_ty = Some(e.clone());
                }
                let narrow_scalar = [&lhs_ty, &rhs_ty]
                    .iter()
                    .any(|t| matches!(t, Type::Scalar(e) if e.is_narrow_float()));
                let arithmetic = matches!(
                    op,
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem
                );
                if narrow_scalar && arithmetic && self.has_written_float_result() {
                    if Self::widen_narrow_operands(&mut [
                        (&mut **lhs, &lhs_ty),
                        (&mut **rhs, &rhs_ty),
                    ]) {
                        *operand_ty = Some(ElementType::F32);
                        return Type::Scalar(ElementType::F32);
                    }
                    // An operand of another type, such as an f32 value: the type mismatch
                    // below reports it.
                } else if !self.check_no_narrow_float_operand(
                    binary_op_symbol(op),
                    &[&lhs_ty, &rhs_ty],
                    span,
                ) {
                    return lhs_ty;
                }

                // Tensor operator overloading (A * B) -> Matmul.
                //
                // A borrowed operand is the non-consuming spelling: `a @ b`
                // moves both tensors, `&a @ &b` reads them. Both are matmuls,
                // so the wrappers are peeled here and the operand's element
                // type, shape and placement are read through them (#335).
                //
                // A tensor could otherwise be an operand of `@` exactly once in
                // a program, and there was no way to say otherwise -- `&a @ &b`
                // did not typecheck, and the stdlib `copy` is a copy-*into*
                // rather than a duplication. That is enough for a test and never
                // enough for a model, whose weights are read once per token.
                if let (Some((el_ty_l, dims_l, top_l)), Some((el_ty_r, dims_r, top_r))) = (
                    Self::as_tensor_operand(&lhs_ty),
                    Self::as_tensor_operand(&rhs_ty),
                ) {
                    if *op == BinaryOp::MatMul {
                        if el_ty_l != el_ty_r {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E7002,
                                format!("Tensor multiplication requires matching element types, got {} and {}", el_ty_l, el_ty_r),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                            );
                        }
                        let l_len = dims_l.len();
                        let r_len = dims_r.len();
                        if l_len != 2 || r_len != 2 {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E7001,
                                format!("Tensor multiplication (matmul) requires 2D tensors, got {}D and {}D", l_len, r_len),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                            );
                            return Type::Unknown;
                        }
                        // `[m, k] @ [k, n]` is `[m, n]`, and the two `k`s must agree. Computing
                        // the shape here is what lets a declaration be checked at all.
                        {
                            let empty_env = std::collections::HashMap::new();
                            let dim_of =
                                |v: Option<crate::hir::env::Value>| v.and_then(|v| v.as_f64());
                            let kl = dim_of(
                                dims_l[1]
                                    .as_static()
                                    .and_then(|e| self.eval_expr(e, &empty_env)),
                            );
                            let kr = dim_of(
                                dims_r[0]
                                    .as_static()
                                    .and_then(|e| self.eval_expr(e, &empty_env)),
                            );
                            if let (Some(kl), Some(kr)) = (kl, kr) {
                                if kl != kr {
                                    self.errors.error_with_code(
                                        crate::diagnostic::DiagnosticCode::E7001,
                                        format!(
                                            "Tensor multiplication requires the inner dimensions \
                                             to agree, got {kl} and {kr}"
                                        ),
                                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                                    );
                                    return Type::Unknown;
                                }
                            }
                            // In a device region, the product goes to the memory that its
                            // target names, such as registers for sums in `Memory::REG`. Tiles in
                            // two memories, such as weights in HBM and activations in shared
                            // memory, need such a target: a default would hide a copy.
                            let target = self
                                .expected_type
                                .as_ref()
                                .and_then(Self::as_tensor_operand)
                                .and_then(|(_, _, t)| t.clone())
                                .filter(|_| self.device_spawn.is_some());
                            let top = match (top_l, top_r) {
                                _ if target.is_some() => target,
                                (Some(l), Some(r))
                                    if l.space != r.space && self.device_spawn.is_some() =>
                                {
                                    self.errors.error_with_code(
                                        crate::diagnostic::DiagnosticCode::E3004,
                                        format!(
                                            "the tiles of this `@` are in {} and in {}, so the \
                                             product needs a target that names its memory; \
                                             assign it to a tensor whose type names one",
                                            l.as_written(),
                                            r.as_written()
                                        ),
                                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                                    );
                                    return Type::Unknown;
                                }
                                _ => top_l.clone(),
                            };
                            return Type::Tensor(
                                el_ty_l.clone(),
                                vec![dims_l[0].clone(), dims_r[1].clone()],
                                top,
                            );
                        }
                    }
                }
                // `@` takes only tensors. An `Unknown` side already has its error.
                if *op == BinaryOp::MatMul {
                    if lhs_ty != Type::Unknown && rhs_ty != Type::Unknown {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E7001,
                            format!(
                                "`@` multiplies two tensors of rank 2, got {lhs_ty} and {rhs_ty}. \
                                 Use `*` to multiply numbers, or vectors lane by lane"
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    return Type::Unknown;
                }

                // Slice elementwise (S3): arithmetic where at least one operand is a rank-1
                // float slice. `slice OP slice`, `slice OP scalar`, `scalar OP slice` -> the
                // slice's shape (here `*` is elementwise; matmul is `@`/MatMul, handled above).
                // These lower to vector ops (load/broadcast + arith.{mulf,addf,subf,divf}).
                //
                // Two operands of one element type give that type, as scalars and tensors of
                // rank 2 do: f16 + f16 is f16. Operands of two float types, such as an f16
                // slice and an f32 scalar, need an `as`, as two numbers do.
                if matches!(
                    op,
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
                ) {
                    let l_slice = Self::is_f32_slice(&lhs_ty) || Self::is_half_slice(&lhs_ty);
                    let r_slice = Self::is_f32_slice(&rhs_ty) || Self::is_half_slice(&rhs_ty);
                    // A half scalar is admitted alongside f32 for the same reason a half slice
                    // is. Refusing it here left `slice * f16_scalar` to fall through to the
                    // splat rule, which crashed the emitter.
                    let float_scalar = |t: &Type| {
                        matches!(
                            t,
                            Type::Scalar(ElementType::F32)
                                | Type::Scalar(ElementType::F16)
                                | Type::Scalar(ElementType::BF16)
                        )
                    };
                    let l_scalar = float_scalar(&lhs_ty);
                    let r_scalar = float_scalar(&rhs_ty);
                    // At least one slice operand; the other must be a slice or an f32 scalar.
                    let slice_op = match (l_slice, r_slice) {
                        (true, true) => true,      // slice OP slice
                        (true, false) => r_scalar, // slice OP scalar
                        (false, true) => l_scalar, // scalar OP slice
                        (false, false) => false,
                    };
                    if slice_op {
                        let shape_side = if l_slice { &lhs_ty } else { &rhs_ty };
                        let elem = |t: &Type| match t {
                            Type::Scalar(e) => Some(e.clone()),
                            other => Self::as_tensor_operand(other).map(|(e, _, _)| e.clone()),
                        };
                        if let (Some(l), Some(r)) = (elem(&lhs_ty), elem(&rhs_ty)) {
                            if l != r {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3004,
                                    format!(
                                        "Type mismatch in binary operation: {lhs_ty} vs {rhs_ty}. \
                                         Convert one side with `as`, as in `(t as f32) + x`"
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                                );
                                return Type::Unknown;
                            }
                        }
                        return Self::owned_tensor_result(shape_side);
                    }
                }

                // A struct with no impl for the operator's trait has no `+` to fall back on.
                if self.is_struct_type(&lhs_ty) {
                    let at = if *span == crate::syntax::Span::default() {
                        lhs.span()
                    } else {
                        *span
                    };
                    self.report_missing_operator(&format!("{op:?}"), &lhs_ty, &at);
                    return Type::Unknown;
                }

                // `%`, the bitwise operators and the shifts do not take every element type, and a
                // vector or a tensor takes the rule of its element type.
                if !self.check_restricted_operands(op, &lhs_ty, &rhs_ty, span) {
                    return lhs_ty;
                }

                // A number of the element type, on either side of an operator on a tensor of any
                // rank, applies to each element: `m * 2`. A number with no written type takes the
                // element type: `m * 0.5` on a tensor of `f64`.
                if *op != BinaryOp::MatMul {
                    if let Some(e) = Self::shaped_element(&lhs_ty).filter(|_| rhs_untyped_lit) {
                        crate::hir::expr::clear_literal_type(rhs);
                        rhs_ty = self.check_expr_expecting(rhs, Some(Type::Scalar(e)), consume);
                    } else if let Some(e) =
                        Self::shaped_element(&rhs_ty).filter(|_| lhs_untyped_lit)
                    {
                        crate::hir::expr::clear_literal_type(lhs);
                        lhs_ty = self.check_expr_expecting(lhs, Some(Type::Scalar(e)), consume);
                    }
                    let tensor = if Self::number_beside_tensor(&lhs_ty, &rhs_ty) {
                        Some(&lhs_ty)
                    } else if Self::number_beside_tensor(&rhs_ty, &lhs_ty) {
                        Some(&rhs_ty)
                    } else {
                        None
                    };
                    if let Some(tensor) = tensor {
                        if let Some((e, _, _)) = Self::as_tensor_operand(tensor) {
                            *operand_ty = Some(e.clone());
                        }
                        return Self::owned_tensor_result(tensor);
                    }
                }

                // An `Unknown` side already has its error, a use of a moved value say.
                if !self.is_assignable(&lhs_ty, &rhs_ty)
                    && lhs_ty != Type::Unknown
                    && rhs_ty != Type::Unknown
                {
                    let note = self
                        .literal_default_note(lhs, &lhs_ty, &rhs_ty)
                        .or_else(|| self.literal_default_note(rhs, &rhs_ty, &lhs_ty))
                        .map(|n| format!("; {n}"))
                        .unwrap_or_default();
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3004,
                        format!(
                            "Type mismatch in binary operation: {} vs {}{note}",
                            lhs_ty, rhs_ty
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
                // Recorded for a tensor too: `/` on its elements needs their sign.
                if let Some((e, _, _)) = Self::as_tensor_operand(&lhs_ty) {
                    *operand_ty = Some(e.clone());
                }
                Self::owned_tensor_result(&lhs_ty)
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// The element type of a shaped tensor, which may be borrowed. `None` for any other type.
    pub(crate) fn shaped_element(ty: &Type) -> Option<ElementType> {
        match Self::as_tensor_operand(ty) {
            Some((e, dims, _)) if !dims.is_empty() => Some(e.clone()),
            _ => None,
        }
    }

    /// Whether `tensor` is a shaped tensor, which may be borrowed, and `number` is one number of its
    /// element type.
    pub(crate) fn number_beside_tensor(tensor: &Type, number: &Type) -> bool {
        matches!(
            (Self::as_tensor_operand(tensor), number),
            (Some((e, dims, _)), Type::Scalar(n)) if !dims.is_empty() && e == n
        )
    }

    /// The type of the result of an elementwise operation whose operand has type `operand`. The
    /// result is a new tensor, also when the operand is a borrow of one, as in `&a + &a`.
    fn owned_tensor_result(operand: &Type) -> Type {
        match operand {
            Type::Borrow { inner, .. } if matches!(**inner, Type::Tensor(..)) => (**inner).clone(),
            other => other.clone(),
        }
    }

    /// Element type seen through value-carrying wrappers (Pinned/Ref/Borrow/Tensor).
    /// Used so a relational comparison can match element values regardless of wrapper.
    pub(crate) fn scalar_elem(ty: &Type) -> Option<ElementType> {
        match ty {
            Type::Scalar(e) => Some(e.clone()),
            // Comparing element to element does not read the shape, so both tensor spellings
            // answer here (Vx#399).
            Type::Tensor(e, _, _) => Some(e.clone()),
            Type::Pinned(inner, _) => Self::scalar_elem(inner),
            Type::Ref(inner, _) => Self::scalar_elem(inner),
            Type::Borrow { inner, .. } => Self::scalar_elem(inner),
            _ => None,
        }
    }

    /// Reports E3052 when an operand of `op` is an fp8 or fp4 value, or a tensor of them, and
    /// returns false. A scalar operand is an error here only when no result type is written.
    pub(crate) fn check_no_narrow_float_operand(
        &mut self,
        op: &str,
        operands: &[&Type],
        span: &Span,
    ) -> bool {
        let Some(elem) = operands
            .iter()
            .find_map(|t| Self::scalar_elem(t).filter(|e| e.is_narrow_float()))
        else {
            return true;
        };
        let tensor = operands
            .iter()
            .any(|t| matches!(t, Type::Tensor(e, ..) if e.is_narrow_float()));
        let message = if tensor {
            format!(
                "The compiler cannot compute `{op}` on tensors of `{elem}` yet. Convert the \
                 elements with `as f32`"
            )
        } else if let Some(Type::Scalar(written)) = &self.expected_type {
            format!(
                "`{op}` on `{elem}` values gives a float, and the written result type is \
                 `{written}`. Write a float type, and convert the result with `as {written}`"
            )
        } else {
            format!(
                "`{op}` on `{elem}` values needs a written result type, such as \
                 `let c : f32 = ...`. The compiler computes in f32, and rounds once to that type"
            )
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3052,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
        false
    }

    /// Whether the expression being checked has a written float result type, as in
    /// `let c : f32 = a * b`. Only then can arithmetic on fp8 or fp4 values happen.
    fn has_written_float_result(&self) -> bool {
        matches!(&self.expected_type, Some(Type::Scalar(t)) if t.is_float())
    }

    /// `a * b` or `a < b` on fp8 or fp4 values: each narrow operand becomes `operand as f32`,
    /// and a literal operand becomes an f32 literal, so the operation happens in f32. Returns
    /// false, and changes nothing, when an operand is anything else, such as an f32 value.
    fn widen_narrow_operands(operands: &mut [(&mut Expr, &Type)]) -> bool {
        let needs_cast: Option<Vec<bool>> = operands
            .iter()
            .map(|(e, t)| match t {
                Type::Scalar(n) if n.is_narrow_float() => Some(true),
                Type::Scalar(ElementType::F32)
                    if is_widened_narrow_arithmetic(e) || is_f32_literal(e) =>
                {
                    Some(false)
                }
                _ => None,
            })
            .collect();
        let Some(needs_cast) = needs_cast else {
            return false;
        };
        if !needs_cast.iter().any(|c| *c) {
            return false;
        }
        for ((e, t), cast) in operands.iter_mut().zip(needs_cast) {
            if cast {
                widen_to_f32(e, t);
            }
        }
        true
    }

    /// The operand rule for `%`, the bitwise operators and the shifts: the three that are not
    /// defined on every element type. `+`, `-`, `*` and `/` only refuse two bools. Returns false, having reported E3030, when the operands
    /// are outside what the operator accepts.
    ///
    /// Shared by `a % b` and `a %= b` so the two cannot drift apart. Before this was
    /// shared, the compound form was checked by the plain assignment rule, which does not
    /// look at the operator at all -- so `t %= u` on two tensors type-checked and then
    /// reached codegen, where nothing can lower it.
    ///
    /// A vector or a shaped tensor takes the rule of its element type, on each element.
    /// The three differ. `%` is arithmetic, so it takes any number and refuses
    /// `bool`, which would otherwise reach `arith.remsi` on an `i1` -- an operation that
    /// verifies and answers nothing. The bitwise operators are the other way round: they
    /// are defined on bit patterns, so `bool` is fine and a float is not. A shift refuses
    /// both, because `bool` holds one bit and there is nothing useful to shift it by;
    /// Rust draws the same line.
    pub(crate) fn check_restricted_operands(
        &mut self,
        op: &BinaryOp,
        lhs_ty: &Type,
        rhs_ty: &Type,
        span: &Span,
    ) -> bool {
        let bitwise = matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor);
        let shift = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
        // The other arithmetic operators take tensors too, so they refuse only two bools.
        // As 1-bit integers, `true + true` would be `false`.
        if matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
        ) {
            // A vector of bools, such as the result of `a < b` on vectors, is refused too.
            let is_bool = |t: &Type| {
                Self::scalar_elem(t) == Some(ElementType::Bool)
                    || matches!(t, Type::Simd(ElementType::Bool, _))
            };
            // One `bool` and one number is a type mismatch, which the caller reports.
            if !(is_bool(lhs_ty) && is_bool(rhs_ty)) {
                return true;
            }
            // Bools of every kind take `&`, `|` and `^`.
            let hint = ". For bools, use `&` (and), `|` (or) or `^` (xor)";
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3030,
                format!(
                    "`{}` takes two numbers, got {} and {}{}",
                    binary_op_symbol(op),
                    lhs_ty,
                    rhs_ty,
                    hint
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            return false;
        }
        if *op != BinaryOp::Rem && !bitwise && !shift {
            return true;
        }
        // A left shift can set the top bit of a `usize`. Only a scalar shift checks for that.
        let shifts_lanes = |e: &ElementType| {
            e.is_signed_int()
                || (e.is_unsigned_int() && !(*op == BinaryOp::Shl && *e == ElementType::USize))
        };
        // Vectors and shaped tensors follow the same rule for each element.
        let elements = |t: &Type| match t {
            Type::Simd(e, _) => Some(e.clone()),
            _ => Self::as_tensor_operand(t)
                .filter(|(_, dims, _)| !dims.is_empty())
                .map(|(e, _, _)| e.clone()),
        };
        let admissible = |t: &Type| match Self::single_value_elem(t) {
            None => match elements(t) {
                Some(ElementType::Bool) => bitwise,
                Some(e) if shift => shifts_lanes(&e),
                Some(e) => !(bitwise && e.is_float()),
                None => false,
            },
            Some(ElementType::Bool) => bitwise,
            Some(e) => !((bitwise || shift) && e.is_float()),
        };
        if admissible(lhs_ty) && admissible(rhs_ty) {
            return true;
        }
        let wanted = if shift {
            "two integers"
        } else if bitwise {
            "two integers or bools"
        } else {
            "two numbers"
        };
        let message = if *op == BinaryOp::Shl && matches!(lhs_ty, Type::Simd(ElementType::USize, _))
        {
            format!(
                "`<<` does not take vectors of `usize`: a lane could get its top bit set, which a \
                 `usize` never has. Use lanes of `u64`, got {} and {}",
                lhs_ty, rhs_ty
            )
        } else if *op == BinaryOp::Shl && elements(lhs_ty) == Some(ElementType::USize) {
            format!(
                "`<<` does not take tensors of `usize`: an element could get its top bit set, \
                 which a `usize` never has. Use elements of `u64`, got {} and {}",
                lhs_ty, rhs_ty
            )
        } else {
            format!(
                "`{}` takes {}, got {} and {}",
                binary_op_symbol(op),
                wanted,
                lhs_ty,
                rhs_ty
            )
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3030,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
        false
    }

    /// The element type of an operand that holds a single value, seen through the value-carrying
    /// wrappers. `None` for a *shaped* tensor, which is what separates this from `scalar_elem`:
    /// the integer operators have no elementwise lowering, so a shaped operand has to be refused
    /// by the checker rather than declined by the emitter.
    pub(crate) fn single_value_elem(ty: &Type) -> Option<ElementType> {
        match ty {
            Type::Scalar(e) => Some(e.clone()),
            Type::Tensor(e, dims, _) if dims.is_empty() => Some(e.clone()),
            Type::Pinned(inner, _) => Self::single_value_elem(inner),
            Type::Ref(inner, _) => Self::single_value_elem(inner),
            Type::Borrow { inner, .. } => Self::single_value_elem(inner),
            _ => None,
        }
    }

    /// The length of the text that `e` names: a string literal, or a `let` without `mut` whose
    /// value is one.
    pub(crate) fn text_len(&self, e: &Expr) -> Option<usize> {
        match e {
            Expr::StringLiteral(l) => Some(l.value.as_ref().len()),
            Expr::Identifier(id) => {
                let local = self.local_of_use(id)?;
                let mut scopes = self.string_literal_lets.iter().rev();
                scopes.find_map(|s| s.get(&local)).copied()
            }
            _ => None,
        }
    }

    /// `s == "hello"` as `c_str_equals(s, "hello", 6)`, and `!=` as its `!`. The bound is the
    /// length of the text and its NUL. A name for a string literal counts as the literal. When
    /// both sides are literals, the call is in a `comptime` block, so the comparison becomes
    /// `true` or `false` while compiling.
    fn text_compare(&self, expr: &Expr) -> Option<Expr> {
        let Expr::RelationalOp(RelationalOpExpr {
            lhs, op, rhs, span, ..
        }) = expr
        else {
            return None;
        };
        let len = self.text_len(lhs).or_else(|| self.text_len(rhs))?;
        if !matches!(op, RelationalOp::Eq | RelationalOp::NotEq) {
            return None;
        }
        let bound = Expr::Number(crate::syntax::NumberExpr::new(
            (len + 1).to_string(),
            Some(ElementType::I64),
            *span,
        ));
        let mut compare = Expr::FunctionCall(crate::syntax::FunctionCallExpr::by_the_compiler(
            TEXT_EQUALS.into(),
            vec![(**lhs).clone(), (**rhs).clone(), bound],
            *span,
        ));
        if matches!(op, RelationalOp::NotEq) {
            compare = Expr::UnaryOp(crate::syntax::UnaryOpExpr::new(
                crate::syntax::UnaryOp::Not,
                Box::new(compare),
                *span,
            ));
        }
        if compares_two_literals(expr) {
            compare = Expr::ComptimeBlock(crate::syntax::ComptimeBlockExpr::new(
                Vec::new(),
                Some(Box::new(compare)),
                *span,
            ));
        }
        Some(compare)
    }

    pub(crate) fn check_relationalop_expr(&mut self, expr: &mut Expr) -> Type {
        // A placement query compares at check time: `x.topology()` is a fact of `x`'s type,
        // and nothing at run time holds one. The comparison becomes its answer.
        if let Expr::RelationalOp(RelationalOpExpr {
            lhs, op, rhs, span, ..
        }) = expr
        {
            let span = *span;
            if let Some(answer) = self.fold_placement_query(lhs, rhs, op, span) {
                *expr = Expr::Identifier(IdentifierExpr::new(
                    crate::symbol::Symbol::from(if answer { "true" } else { "false" }),
                    span,
                ));
                return Type::Scalar(ElementType::Bool);
            }
        }
        // `==` or `!=` with a string literal compares the text: it is a call of `core::c_str`'s
        // `c_str_equals`, which the parser imports for such a program.
        if let Some(call) = self.text_compare(expr) {
            *expr = call;
            return self.check_expr_type_flag(expr, false);
        }
        // `a == b` on a struct or an enum is `a.eq(&b)`, through `PartialEq`, and `a < b` is
        // `a.lt(&b)`, through `Ord`.
        if let Expr::RelationalOp(RelationalOpExpr {
            lhs, op, rhs, span, ..
        }) = expr
        {
            let method = match op {
                RelationalOp::Eq => "eq",
                RelationalOp::NotEq => "ne",
                RelationalOp::Lt => "lt",
                RelationalOp::Le => "le",
                RelationalOp::Gt => "gt",
                RelationalOp::Ge => "ge",
            };
            let span = *span;
            // `&a == &b` compares the values, as Rust's impls for references do. Two references
            // to numbers compare the numbers, and two references to a struct pass themselves to
            // its `eq`.
            if let (Type::Borrow { inner: li, .. }, Type::Borrow { inner: ri, .. }) =
                (self.operand_type(lhs), self.operand_type(rhs))
            {
                if Self::is_user_type(&li)
                    && self
                        .resolve_method_in_impls(
                            &li,
                            &method.into(),
                            &mut std::collections::HashMap::new(),
                        )
                        .is_some()
                {
                    let mut call = Expr::MethodCall(crate::syntax::MethodCallExpr {
                        base: Box::new(Self::through_reference(lhs, &li)),
                        method_name: method.into(),
                        type_args: None,
                        args: vec![(**rhs).clone()],
                        span,
                    });
                    let ty = self.check_expr_type_flag(&mut call, false);
                    *expr = call;
                    return ty;
                }
                if matches!(*li, Type::Scalar(_)) && matches!(*ri, Type::Scalar(_)) {
                    **lhs = Self::through_reference(lhs, &li);
                    **rhs = Self::through_reference(rhs, &ri);
                }
            }
            let rhs_ref = Expr::Borrow(crate::syntax::expr::BorrowExpr {
                expr: rhs.clone(),
                is_mut: false,
                span,
            });
            if let Some(mut call) = self.operator_method_call(lhs, method, Some(&rhs_ref), span) {
                let ty = self.check_expr_type_flag(&mut call, false);
                *expr = call;
                return ty;
            }
            // A type with only `PartialOrd`: `a < b` is `partial_lt(&a, &b)`, which is false when
            // the two do not compare.
            let helper = format!("partial_{method}");
            if matches!(
                op,
                RelationalOp::Lt | RelationalOp::Le | RelationalOp::Gt | RelationalOp::Ge
            ) && self.env.generic_functions.contains_key(helper.as_str())
                && self
                    .operator_method_call(lhs, "partial_cmp", Some(&rhs_ref), span)
                    .is_some()
            {
                let lhs_ref = Expr::Borrow(crate::syntax::expr::BorrowExpr {
                    expr: lhs.clone(),
                    is_mut: false,
                    span,
                });
                let mut call = Expr::FunctionCall(crate::syntax::expr::FunctionCallExpr {
                    owner_type_args: None,
                    name: helper.into(),
                    local: None,
                    type_args: None,
                    args: vec![lhs_ref, rhs_ref],
                    span,
                    by_the_compiler: false,
                });
                let ty = self.check_expr_type_flag(&mut call, false);
                *expr = call;
                return ty;
            }
        }
        match expr {
            Expr::RelationalOp(RelationalOpExpr {
                lhs,
                op,
                rhs,
                span,
                operand_ty,
            }) => {
                let (mut lhs_ty, mut rhs_ty) = self.check_operand_pair(lhs, rhs, false);
                // `v < 0.5` compares each lane with the number.
                if let Some(t) = Self::splat_beside_vector(rhs, &rhs_ty, &lhs_ty) {
                    rhs_ty = t;
                } else if let Some(t) = Self::splat_beside_vector(lhs, &lhs_ty, &rhs_ty) {
                    lhs_ty = t;
                }
                let symbol = match op {
                    RelationalOp::Eq => "==",
                    RelationalOp::NotEq => "!=",
                    RelationalOp::Lt => "<",
                    RelationalOp::Le => "<=",
                    RelationalOp::Gt => ">",
                    RelationalOp::Ge => ">=",
                };
                // A comparison of fp8 or fp4 values happens in f32, which holds them exactly, so
                // it needs no result type.
                let narrow_scalar = [&lhs_ty, &rhs_ty]
                    .iter()
                    .any(|t| matches!(t, Type::Scalar(e) if e.is_narrow_float()));
                if narrow_scalar
                    && Self::widen_narrow_operands(&mut [
                        (&mut **lhs, &lhs_ty),
                        (&mut **rhs, &rhs_ty),
                    ])
                {
                    *operand_ty = Some(ElementType::F32);
                    return Type::Scalar(ElementType::Bool);
                }
                if !narrow_scalar
                    && !self.check_no_narrow_float_operand(symbol, &[&lhs_ty, &rhs_ty], span)
                {
                    return Type::Scalar(ElementType::Bool);
                }
                // `&a == &b` compares the values, as in Rust, but a reference does not compare
                // with a value: `r < 6.0` with `r : &f32` needs `*r`.
                // The number of `&` around a type, and the type inside them.
                let borrows = |mut ty: &Type| {
                    let mut depth = 0;
                    while let Type::Borrow { inner, .. } = ty {
                        depth += 1;
                        ty = inner;
                    }
                    (depth, ty.clone())
                };
                let ((ld, li), (rd, ri)) = (borrows(&lhs_ty), borrows(&rhs_ty));
                // An `Unknown` side already has its error, a name with no `let` say.
                if ld != rd && li != Type::Unknown && ri != Type::Unknown {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3005,
                        format!(
                            "`{symbol}` cannot compare {lhs_ty} with {rhs_ty}. Write `*` before \
                             the reference to compare the value it points to"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                    return Type::Scalar(ElementType::Bool);
                }
                if self.is_struct_type(&lhs_ty) {
                    let at = if *span == crate::syntax::Span::default() {
                        lhs.span()
                    } else {
                        *span
                    };
                    self.report_missing_operator(&format!("{op:?}"), &lhs_ty, &at);
                    return Type::Scalar(ElementType::Bool);
                }
                // Recorded for code generation: `<` needs the sign, which an MLIR integer
                // does not carry.
                if let Type::Scalar(e) = &lhs_ty {
                    *operand_ty = Some(e.clone());
                }
                // Two vectors compare lane by lane, and give a vector of `bool`.
                if let (Type::Simd(e, n), Type::Simd(re, rn)) = (&lhs_ty, &rhs_ty) {
                    if e == re && n == rn {
                        *operand_ty = Some(e.clone());
                        return Type::Simd(ElementType::Bool, *n);
                    }
                }
                // Two tensors of one type compare element by element, and give a tensor of
                // `bool` of the same shape.
                let shaped = |t: &Type| match Self::as_tensor_operand(t) {
                    Some((e, dims, top)) if !dims.is_empty() => {
                        Some(Type::Tensor(e.clone(), dims.clone(), top.clone()))
                    }
                    _ => None,
                };
                if let (Some(Type::Tensor(e, dims, top)), Some(rt)) =
                    (shaped(&lhs_ty), shaped(&rhs_ty))
                {
                    let lt = Type::Tensor(e.clone(), dims.clone(), top.clone());
                    if self.is_assignable(&lt, &rt) || self.is_assignable(&rt, &lt) {
                        *operand_ty = Some(e);
                        return Type::Tensor(ElementType::Bool, dims, top);
                    }
                }
                // A relational compares element *values*, so wrapper differences
                // (Pinned/Ref/Tensor vs a bare Scalar) are fine as long as the element
                // types agree -- e.g. comparing a device-resident scalar to a constant.
                let compatible = self.is_assignable(&lhs_ty, &rhs_ty)
                    || matches!(
                        (Self::scalar_elem(&lhs_ty), Self::scalar_elem(&rhs_ty)),
                        (Some(a), Some(b)) if a == b
                    );
                // An `Unknown` side already has its error, a use of a moved value say.
                if !compatible && li != Type::Unknown && ri != Type::Unknown {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3005,
                        format!(
                            "Type mismatch in relational operation: {} vs {}",
                            lhs_ty, rhs_ty
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
                Type::Scalar(ElementType::Bool)
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    pub(crate) fn check_logicalop_expr(&mut self, expr: &mut Expr) -> Type {
        match expr {
            Expr::LogicalOp(LogicalOpExpr { lhs, op, rhs, span }) => {
                self.consteval.code_that_may_not_run_depth += 1;
                let (lhs_ty, rhs_ty) = self.check_operand_pair(lhs, rhs, false);
                self.consteval.code_that_may_not_run_depth -= 1;
                // `Unknown` is an error reported already.
                let is_bool = |t: &Type| {
                    matches!(
                        t,
                        Type::Scalar(ElementType::Bool) | Type::Generic(..) | Type::Unknown
                    )
                };
                if !self.is_assignable(&lhs_ty, &rhs_ty) {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3006,
                        format!(
                            "Type mismatch in logical operation: {} vs {}",
                            lhs_ty, rhs_ty
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                } else if !is_bool(&lhs_ty) || !is_bool(&rhs_ty) {
                    let op = match op {
                        LogicalOp::And => "&&",
                        LogicalOp::Or => "||",
                    };
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3006,
                        format!("`{op}` takes two `bool` values, but both sides are {lhs_ty}"),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
                Type::Scalar(ElementType::Bool)
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    pub(crate) fn check_unaryop_expr(&mut self, expr: &mut Expr) -> Type {
        // `-a` on a struct or an enum is `a.neg()`, and `!a` is `a.not()`.
        if let Expr::UnaryOp(UnaryOpExpr {
            op,
            expr: inner,
            span,
        }) = expr
        {
            let method = match op {
                UnaryOp::Neg => "neg",
                UnaryOp::Not => "not",
                UnaryOp::Try => return self.check_try(expr),
            };
            let span = *span;
            if let Some(mut call) = self.operator_method_call(inner, method, None, span) {
                let ty = self.check_expr_type_flag(&mut call, true);
                *expr = call;
                return ty;
            }
        }
        // `-1.5` written for an fp8 or fp4 value is one literal, not a negation the compiler
        // would have to compute.
        let mut folded = None;
        let ty = match expr {
            Expr::UnaryOp(UnaryOpExpr {
                op,
                expr: inner,
                span,
            }) => {
                let mut inner_ty = self.check_expr_type(inner);
                // An untyped literal is past the largest `i64`, but `-9223372036854775808` is
                // the smallest `i64`.
                if let (UnaryOp::Neg, Expr::Number(n)) = (&*op, &mut **inner) {
                    if n.ty.is_none() && format!("-{}", n.value).parse::<i64>().is_ok() {
                        n.ty = Some(ElementType::I64);
                        inner_ty = Type::Scalar(ElementType::I64);
                    }
                }
                if let (UnaryOp::Neg, Expr::Number(n)) = (&*op, &**inner) {
                    if Self::scalar_elem(&inner_ty).is_some_and(|e| e.is_narrow_float()) {
                        let value = match n.value.as_ref().strip_prefix('-') {
                            Some(positive) => positive.to_string(),
                            None => format!("-{}", n.value),
                        };
                        folded = Some(Expr::Number(NumberExpr::new(value, n.ty.clone(), *span)));
                    }
                }
                if folded.is_some() {
                    inner_ty
                } else {
                    self.check_unary_operand(op, inner, inner_ty, span)
                }
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        };
        if let Some(f) = folded {
            *expr = f;
        }
        ty
    }

    /// The type of `-x` or `!x` once `x` is checked: the operand rules for both operators.
    fn check_unary_operand(
        &mut self,
        op: &UnaryOp,
        inner: &mut Expr,
        inner_ty: Type,
        span: &Span,
    ) -> Type {
        // Both would leave `usize`'s range: `-x` is below zero for any `x` but 0, and
        // `!x` sets the top bit. A tensor of `usize` too, elementwise.
        let usize_operand = match &inner_ty {
            Type::Scalar(e) | Type::Tensor(e, ..) | Type::Simd(e, _) => *e == ElementType::USize,
            _ => false,
        };
        if usize_operand {
            let why = match op {
                UnaryOp::Neg => "`-` does not apply to a `usize`, which is never negative",
                UnaryOp::Not => {
                    "`!` does not apply to a `usize`: it would set the top bit, which a \
                     `usize` never has"
                }
                UnaryOp::Try => unreachable!("check_try handles `?`"),
            };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3030,
                why.to_string(),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            return Type::Unknown;
        }
        // Rust's rule: `-` takes a signed integer or a float. On another unsigned type it
        // would wrap with no error, and on a `bool` it does nothing. A negative literal is
        // left to the check that a literal fits its type (E3045).
        if *op == UnaryOp::Neg && !matches!(inner, Expr::Number(_)) {
            let elem = match &inner_ty {
                Type::Simd(e, _) => Some(e.clone()),
                _ => Self::scalar_elem(&inner_ty),
            };
            let why = match elem {
                Some(ElementType::Bool) => {
                    Some("`-` does not apply to a `bool`: use `!` to flip it".to_string())
                }
                Some(e) if e.is_unsigned_int() => Some(format!(
                    "`-` does not apply to a `{e}`, which is never negative: cast it to a \
                     signed type first, or call `wrapping_neg()` from `core::num`"
                )),
                _ => None,
            };
            if let Some(why) = why {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3030,
                    why,
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
                return Type::Unknown;
            }
        }
        let symbol = match op {
            UnaryOp::Neg => "-",
            UnaryOp::Not => "!",
            UnaryOp::Try => unreachable!("check_try handles `?`"),
        };
        if *op == UnaryOp::Neg
            && matches!(&inner_ty, Type::Scalar(e) if e.is_narrow_float())
            && self.has_written_float_result()
        {
            widen_to_f32(inner, &inner_ty);
            return Type::Scalar(ElementType::F32);
        }
        if !self.check_no_narrow_float_operand(symbol, &[&inner_ty], span) {
            return inner_ty;
        }
        self.drops_note_operands(&[(inner, &inner_ty)]);
        match op {
            // Rust's rule: logical on a `bool`, bitwise on an integer, so the result has
            // the operand's type. It used to be `bool` whatever the operand was, and each
            // code generator then lowered an integer operand its own way.
            UnaryOp::Not => match &inner_ty {
                Type::Unknown | Type::Generic(..) => inner_ty,
                // Lane by lane, on lanes of integers or bools, and on each element of a tensor.
                Type::Simd(e, _) if !e.is_float() => inner_ty,
                Type::Tensor(e, dims, _) if !dims.is_empty() && !e.is_float() => inner_ty,
                _ => match Self::single_value_elem(&inner_ty) {
                    Some(e) if !e.is_float() => Type::Scalar(e),
                    _ => {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3030,
                            format!("`!` takes a bool or an integer, got {}", inner_ty),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                        Type::Unknown
                    }
                },
            },
            UnaryOp::Neg => inner_ty,
            UnaryOp::Try => unreachable!("check_try handles `?`"),
        }
    }
}

/// The function that `==` and `!=` with a string literal call.
pub(crate) const TEXT_EQUALS: &str = "c_str_equals";

/// Whether `e` is `==` or `!=` of two string literals. The checker runs such a comparison while
/// compiling, in a `comptime` block.
pub(crate) fn compares_two_literals(e: &Expr) -> bool {
    matches!(
        e,
        Expr::RelationalOp(RelationalOpExpr { lhs, op: RelationalOp::Eq | RelationalOp::NotEq, rhs, .. })
            if matches!(**lhs, Expr::StringLiteral(_)) && matches!(**rhs, Expr::StringLiteral(_))
    )
}
