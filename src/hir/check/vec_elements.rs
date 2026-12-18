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
//! A write `v[i] = x` is a call of `set`, and the prover keeps the facts about the other elements
//! and about `v.len`, as for a write of an element of a tensor.

use super::super::*;
use super::element_writes::reads_only_the_fields_of;
use crate::syntax::MemberAccessExpr;

impl TypeChecker<'_> {
    /// The element `v[i]` that `call` reads, when it calls `get` of the `Vec` of the standard
    /// library. `v` is the receiver without its `&` or `*`, as a read `v[i]` names it.
    pub(crate) fn vec_element_read(&self, call: &FunctionCallExpr) -> Option<Expr> {
        let [receiver, index] = &call.args[..] else {
            return None;
        };
        self.calls_a_vec_method(call, "get").then(|| {
            Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(vec_place(receiver).clone()),
                Box::new(index.clone()),
                call.span,
            ))
        })
    }

    /// The field `v.len` for a call of `len` of the `Vec` of the standard library, as the
    /// `ensures` of `len` says.
    fn vec_len_read(&self, call: &FunctionCallExpr) -> Option<Expr> {
        let [receiver] = &call.args[..] else {
            return None;
        };
        self.calls_a_vec_method(call, "len").then(|| {
            Expr::MemberAccess(MemberAccessExpr::new(
                Box::new(vec_place(receiver).clone()),
                "len".into(),
                call.span,
            ))
        })
    }

    /// The variable `v`, the index `i` and the value `x` of `call`, when it is `v.set(i, x)` on
    /// the `Vec` of the standard library: the write `v[i] = x`. The check of a method call ends
    /// the facts of the call in its own form, before the call of its instance.
    pub(crate) fn vec_element_write(
        &self,
        call: &Expr,
    ) -> Option<(crate::symbol::Symbol, Expr, Expr)> {
        let (receiver, index, value) = match call {
            Expr::FunctionCall(c) => match &c.args[..] {
                [receiver, index, value] if self.calls_a_vec_method(c, "set") => {
                    (receiver, index, value)
                }
                _ => return None,
            },
            Expr::MethodCall(m) => match &m.args[..] {
                [index, value]
                    if m.method_name.as_ref() == "set" && self.is_the_vec_of_std(&m.base) =>
                {
                    (&*m.base, index, value)
                }
                _ => return None,
            },
            _ => return None,
        };
        let Expr::Identifier(v) = vec_place(receiver) else {
            return None;
        };
        Some((v.name.clone(), index.clone(), value.clone()))
    }

    /// Whether `call` calls the method `method` of the `Vec` of the standard library.
    fn calls_a_vec_method(&self, call: &FunctionCallExpr, method: &str) -> bool {
        // A parameter or a `let` of this name hides the function.
        if self.lookup(call.name.as_ref()).is_some() {
            return false;
        }
        let callee = (self.env.syntax_functions.get(call.name.as_ref()).copied()).or_else(|| {
            (self.mono.functions.iter())
                .find(|(f, _)| f.name == call.name)
                .map(|(f, _)| f)
        });
        let Some(callee) = callee else {
            return false;
        };
        let vec_ty = match callee.params.first() {
            Some((_, Type::Borrow { inner, .. } | Type::Ref(inner, _))) => &**inner,
            _ => return false,
        };
        let Some((name, _)) = vec_ty.nominal_with_args() else {
            return false;
        };
        let file = (self.env.structs.get(name)).and_then(|decl| decl.place.file.as_ref());
        let Some(file) = file else {
            return false;
        };
        if name.as_ref() != "Vec"
            || callee.file.as_ref() != Some(file)
            || !self.env.library_files.contains(file)
        {
            return false;
        }
        // An instance of a method is named for the receiver type at the call, the method and the
        // type arguments of the impl: `Vec$i64$get$i64` for a `Vec`, and
        // `ref$const$Vec$i64$get$i64` for a `&Vec`.
        let prefix = crate::syntax::types::mangle_method(vec_ty, None, &[], method);
        let name = call.name.as_ref();
        let name = ["ref$const$", "ref$mut$", "ref$"]
            .iter()
            .find_map(|r| name.strip_prefix(r))
            .unwrap_or(name);
        name.strip_prefix(prefix.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('$'))
    }

    /// `e` with each read of a `Vec` of the standard library in the form of a read of a tensor:
    /// `v[i]` for a call of `get`, and `v.len` for a call of `len`.
    pub(crate) fn vec_reads_as_elements(&self, e: &Expr) -> Expr {
        let mut e = e.clone();
        self.rewrite_vec_reads(&mut e);
        e
    }

    fn rewrite_vec_reads(&self, e: &mut Expr) {
        let read = match &*e {
            Expr::FunctionCall(c) => self.vec_element_read(c).or_else(|| self.vec_len_read(c)),
            Expr::MethodCall(m) => self.vec_len_of_a_method(m),
            _ => None,
        };
        if let Some(read) = read {
            *e = read;
        }
        match e {
            Expr::BinaryOp(b) => {
                self.rewrite_vec_reads(&mut b.lhs);
                self.rewrite_vec_reads(&mut b.rhs);
            }
            Expr::RelationalOp(r) => {
                self.rewrite_vec_reads(&mut r.lhs);
                self.rewrite_vec_reads(&mut r.rhs);
            }
            Expr::LogicalOp(l) => {
                self.rewrite_vec_reads(&mut l.lhs);
                self.rewrite_vec_reads(&mut l.rhs);
            }
            Expr::UnaryOp(u) => self.rewrite_vec_reads(&mut u.expr),
            Expr::AsCast(c) => self.rewrite_vec_reads(&mut c.expr),
            Expr::MemberAccess(m) => self.rewrite_vec_reads(&mut m.base),
            Expr::IndexAccess(i) => {
                self.rewrite_vec_reads(&mut i.base);
                self.rewrite_vec_reads(&mut i.index);
            }
            Expr::FunctionCall(c) => c.args.iter_mut().for_each(|a| self.rewrite_vec_reads(a)),
            Expr::Borrow(b) => self.rewrite_vec_reads(&mut b.expr),
            _ => {}
        }
    }

    /// Before the write `v[index] = value` of an element of the `Vec` `v`, which a call of `set`
    /// makes: each fact about `v` takes the form that stays true after the write, as for a tensor.
    /// The facts about `v.len` and the other fields stay. Returns the fact `v[index] == value`, or
    /// `None` inside when the prover cannot read the value. Returns `None` when the write must end
    /// each fact about `v`.
    pub(crate) fn keep_facts_over_a_vec_element_write(
        &mut self,
        v: &crate::symbol::Symbol,
        index: &Expr,
        value: &Expr,
        value_is_known: bool,
    ) -> Option<Option<Expr>> {
        let place = Expr::Identifier(IdentifierExpr::new(v.clone(), Span::default()));
        let ty = self.vec_element_type(&place)?;
        let index = self.vec_reads_as_elements(index);
        let value = self.vec_reads_as_elements(value);
        self.facts_about_a_vec_as_elements(v.as_ref());
        self.keep_facts_over_a_write_to(v, &index, &ty, &value, value_is_known, true)
    }

    /// At the start of a loop that changes the `Vec` `v` only by writes `v[i] = x`: each part of
    /// a fact that reads an element of `v` ends, and the facts about `v.len` stay.
    pub(crate) fn end_the_element_facts_of(&mut self, v: &str) {
        self.facts_about_a_vec_as_elements(v);
        self.end_the_parts_of_facts_about(v, &|part| reads_only_the_fields_of(part, v));
    }

    /// Whether `place`, the place of an assignment, is an element `v[i]` of a `Vec` of the
    /// standard library.
    pub(crate) fn is_an_element_of_a_vec(&self, place: &Expr) -> bool {
        matches!(place, Expr::IndexAccess(i) if self.is_the_vec_of_std(&i.base))
    }

    /// Puts each fact about the `Vec` `v` in the form of reads of a tensor, `v[t]` and `v.len`.
    fn facts_about_a_vec_as_elements(&mut self, v: &str) {
        for at in 0..self.consteval.constraints.len() {
            let Some(fact) = self.consteval.constraints.get(at).cloned() else {
                continue;
            };
            if !fact.mentions(v) {
                continue;
            }
            let elements = self.vec_reads_as_elements(&fact);
            if elements != *fact {
                (self.consteval.constraints).set(at, crate::hir::check_state::Fact::new(elements));
            }
        }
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
