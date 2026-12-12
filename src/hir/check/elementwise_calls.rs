//===- elementwise_calls.rs - Vx Compiler --------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A call of an `elementwise fn` on a vector or a tensor: `t.exp()` with `t` a tensor of `f32` runs
// `f32::exp` on each element, and gives a tensor of the same shape. The call becomes a call of
// the method by its mangled name, with the receiver first and the type of the result as its type
// argument. Both code generators read that type argument as the sign of a call on each element.
//
//===----------------------------------------------------------------------===//

use super::super::*;

impl TypeChecker<'_> {
    /// `receiver.method(args)` as a call on each element, when the receiver is a vector or a
    /// tensor and its element type has an `elementwise fn` of that name. `arg_types` are the types
    /// that the check of the method call gave the arguments, and `untyped` says which of them were
    /// numbers with no written type. Returns the type of the result and
    /// the call that replaces the method call, or `None` when there is no such method.
    pub(crate) fn elementwise_call(
        &mut self,
        receiver_ty: &Type,
        receiver: &Expr,
        method: &crate::symbol::Symbol,
        (args, arg_types, untyped): (&mut [Expr], &[Type], &[bool]),
        span: Span,
    ) -> Option<(Type, Expr)> {
        let elem = Self::element_of_each(receiver_ty)?;
        let number = Type::Scalar(elem.clone());
        let (ib, method_fn) = self.env.impls.values().flatten().find_map(|ib| {
            if ib.trait_name.is_some() || ib.target_type != number {
                return None;
            }
            ib.methods
                .iter()
                .find(|m| m.name == *method)
                .map(|m| ((*ib).clone(), m.clone()))
        })?;
        // A method of the number that does not say `elementwise` gets a message that says so,
        // rather than "not found".
        if !method_fn.elementwise {
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3076,
                    format!(
                        "`{elem}::{method}` is not an `elementwise fn`, so it does not apply to each \
                         element of {receiver_ty}"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                );
            }
            return Some((Type::Unknown, receiver.clone()));
        }
        let params = &method_fn.params[1..];
        if params.len() != args.len() {
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3010,
                    format!(
                        "`{method}` takes {} argument(s) besides its receiver, got {}",
                        params.len(),
                        args.len()
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                );
            }
            return Some((Type::Unknown, receiver.clone()));
        }
        // Each argument is a number of the parameter's type, or a vector or a tensor of that
        // number with the shape of the receiver.
        for (((arg, arg_ty), untyped), (name, param_ty)) in
            args.iter_mut().zip(arg_types).zip(untyped).zip(params)
        {
            // A number with no written type takes the type of the parameter.
            let arg_ty = if *untyped {
                crate::hir::expr::clear_literal_type(arg);
                self.check_expr_expecting(arg, Some(param_ty.clone()), false)
            } else {
                arg_ty.clone()
            };
            let Type::Scalar(p) = param_ty else {
                unreachable!("an `elementwise fn` takes numbers only")
            };
            let fits = arg_ty == *param_ty
                || arg_ty == Type::Unknown
                || Self::element_of_each(&arg_ty).as_ref() == Some(p)
                    && Self::same_shape(receiver_ty, &arg_ty);
            if !fits && !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3004,
                    format!(
                        "argument `{name}` of `{method}` is {arg_ty}. On each element of \
                         {receiver_ty}, it takes a {p}, or a vector or a tensor of {p} of the same \
                         shape"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&arg.span())),
                );
            }
        }
        let (scalar_fn, callee) = self.instantiate_impl_method(
            &method_fn,
            &std::collections::HashMap::new(),
            &number,
            &ib,
        )?;
        let Type::Scalar(result_elem) = scalar_fn.return_type else {
            unreachable!("an `elementwise fn` returns a number")
        };
        let result = match receiver_ty {
            Type::Simd(_, lanes) => Type::Simd(result_elem, *lanes),
            other => {
                let (_, dims, top) =
                    Self::as_tensor_operand(other).expect("element_of_each found a tensor");
                Type::Tensor(result_elem, dims.clone(), top.clone())
            }
        };
        let mut call_args = vec![receiver.clone()];
        call_args.extend(args.iter().cloned());
        let mut call =
            crate::syntax::FunctionCallExpr::by_the_compiler(callee.into(), call_args, span);
        call.type_args = Some(vec![result.clone()]);
        Some((result, Expr::FunctionCall(call)))
    }

    /// The element type of a vector, or of a shaped tensor that may be borrowed.
    fn element_of_each(ty: &Type) -> Option<ElementType> {
        match ty {
            Type::Simd(e, _) => Some(e.clone()),
            other => match Self::as_tensor_operand(other) {
                Some((e, dims, _)) if !dims.is_empty() => Some(e.clone()),
                _ => None,
            },
        }
    }

    /// Whether two vectors have one count of lanes, or two tensors one shape.
    fn same_shape(a: &Type, b: &Type) -> bool {
        match (a, b) {
            (Type::Simd(_, n), Type::Simd(_, m)) => n == m,
            _ => match (Self::as_tensor_operand(a), Self::as_tensor_operand(b)) {
                (Some((_, da, _)), Some((_, db, _))) => da == db,
                _ => false,
            },
        }
    }
}

/// The type of the result when `call` is a call on each element that `elementwise_call` wrote:
/// a call that the compiler wrote, whose one type argument is a vector or a tensor.
pub(crate) fn elementwise_result(call: &crate::syntax::FunctionCallExpr) -> Option<&Type> {
    match call.type_args.as_deref() {
        Some([ty @ (Type::Simd(..) | Type::Tensor(..))])
            if call.by_the_compiler && call.name.as_ref() != "splat" =>
        {
            Some(ty)
        }
        _ => None,
    }
}
