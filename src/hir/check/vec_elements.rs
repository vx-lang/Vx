//===- vec_elements.rs - Vx Compiler ---------------------------------------===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! The prover reasons about the elements of a `Vec` as it reasons about the elements of a
//! tensor. The checker turns a read `v[i]` of a `Vec` into a call of `get`, so the prover takes
//! the element `v[i]` back from that call. Two reads with equal indices then give equal values.

use super::super::*;
use crate::syntax::MemberAccessExpr;

impl TypeChecker<'_> {
    /// The element `v[i]` that `call` reads, when it calls `get` of the `Vec` of the standard
    /// library. `v` is the receiver without its `&` or `*`, as a read `v[i]` names it.
    pub(crate) fn vec_element_read(&self, call: &FunctionCallExpr) -> Option<Expr> {
        let [receiver, index] = &call.args[..] else {
            return None;
        };
        // A parameter or a `let` of this name hides the function.
        if self.lookup(call.name.as_ref()).is_some() {
            return None;
        }
        let callee =
            (self.env.syntax_functions.get(call.name.as_ref()).copied()).or_else(|| {
                (self.mono.functions.iter())
                    .find(|(f, _)| f.name == call.name)
                    .map(|(f, _)| f)
            })?;
        let (_, receiver_ty) = callee.params.first()?;
        let vec_ty = match receiver_ty {
            Type::Borrow { inner, .. } | Type::Ref(inner, _) => &**inner,
            _ => return None,
        };
        let (name, _) = vec_ty.nominal_with_args()?;
        let decl = self.env.structs.get(name).copied()?;
        let file = decl.place.file.as_ref()?;
        if name.as_ref() != "Vec"
            || callee.file.as_ref() != Some(file)
            || !self.env.library_files.contains(file)
        {
            return None;
        }
        // An instance of a method is named for the receiver type at the call, the method and the
        // type arguments of the impl: `Vec$i64$get$i64` for a `Vec`, and
        // `ref$const$Vec$i64$get$i64` for a `&Vec`.
        let get = crate::syntax::types::mangle_method(vec_ty, None, &[], "get");
        let name = call.name.as_ref();
        let name = ["ref$const$", "ref$mut$", "ref$"]
            .iter()
            .find_map(|r| name.strip_prefix(r))
            .unwrap_or(name);
        let rest = name.strip_prefix(get.as_str())?;
        if !(rest.is_empty() || rest.starts_with('$')) {
            return None;
        }
        Some(Expr::IndexAccess(IndexAccessExpr::new(
            Box::new(vec_place(receiver).clone()),
            Box::new(index.clone()),
            call.span,
        )))
    }

    /// The field `v.len` for `v.len()` on a `Vec` of the standard library, as the `ensures` of
    /// `len` says. A `requires` holds this call before the checker resolves the method.
    pub(crate) fn vec_len_of_a_method(&self, call: &MethodCallExpr) -> Option<Expr> {
        if call.method_name.as_ref() != "len"
            || !call.args.is_empty()
            || !self.is_the_vec_of_std(&call.base)
        {
            return None;
        }
        Some(Expr::MemberAccess(MemberAccessExpr::new(
            Box::new(vec_place(&call.base).clone()),
            "len".into(),
            call.span,
        )))
    }

    /// The type of the elements of `e`, when it is a `Vec` of the standard library. The type of
    /// `v[i]` is not known before the checker turns the read into a call of `get`.
    pub(crate) fn vec_element_type(&self, e: &Expr) -> Option<Type> {
        if !self.is_the_vec_of_std(e) {
            return None;
        }
        let mut ty = self.check_expr_type_probe(e);
        while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = ty {
            ty = *inner;
        }
        self.container_element_type(&ty)
    }

    /// Whether `e` is a `Vec` of the standard library, also through references.
    fn is_the_vec_of_std(&self, e: &Expr) -> bool {
        let mut ty = self.check_expr_type_probe(e);
        while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = ty {
            ty = *inner;
        }
        let Some((name, _)) = ty.nominal_with_args() else {
            return false;
        };
        let Some(decl) = self.env.structs.get(name).copied() else {
            return false;
        };
        name.as_ref() == "Vec"
            && (decl.place.file.as_ref()).is_some_and(|f| self.env.library_files.contains(f))
    }
}

/// The place of a `Vec` that a receiver names: `v` for `v`, `&v`, `&mut v` and `&*v`.
fn vec_place(receiver: &Expr) -> &Expr {
    match receiver {
        Expr::Borrow(b) => vec_place(&b.expr),
        Expr::Dereference(d) => vec_place(&d.expr),
        e => e,
    }
}
