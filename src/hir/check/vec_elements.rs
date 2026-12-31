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
//! and about `v.len`, as for a write of an element of a tensor. `v.swap(i, j)` is two such writes.
//! After `v.push(x)`, `v.pop()`, `v.truncate(n)` and `v.clear()`, the prover knows the new `v.len`
//! from the old one, and the facts about the elements stay. `v.as_mut_ptr()` takes `&mut self`
//! and changes nothing, so all the facts about `v` stay. `*v.get_ref(i)` reads `v[i]`.

use super::super::*;
use super::element_writes::{equal, logical, reads_only_the_fields_of};
use super::raw::{field_path_through_derefs, substitute_field};
use crate::hir::check_state::Fact;
use crate::syntax::{BinaryOp, BinaryOpExpr, LogicalOp, MemberAccessExpr, NumberExpr};

/// A change of a variable `v` of type `Vec` that the prover follows, so that the facts about `v`
/// that stay true after the change stay. Each one holds the use of `v` in the call.
pub(crate) enum VecChange {
    /// `v.set(i, x)`, the write `v[i] = x`.
    Set(IdentifierExpr, Box<Expr>, Box<Expr>),
    /// `v.push(x)`.
    Push(IdentifierExpr, Box<Expr>),
    /// `v.pop()`.
    Pop(IdentifierExpr),
    /// `v.truncate(n)`, and `v.clear()` with `n` 0.
    Truncate(IdentifierExpr, Box<Expr>),
    /// `v.swap(i, j)`.
    Swap(IdentifierExpr, Box<Expr>, Box<Expr>),
    /// `v.as_mut_ptr()`, or `v.f.as_mut_ptr()` on a field, which changes nothing.
    Address(IdentifierExpr),
}

impl VecChange {
    /// The use of the variable that the call changes.
    pub(crate) fn vec(&self) -> &IdentifierExpr {
        match self {
            VecChange::Set(v, ..)
            | VecChange::Push(v, _)
            | VecChange::Pop(v)
            | VecChange::Truncate(v, _)
            | VecChange::Swap(v, ..)
            | VecChange::Address(v) => v,
        }
    }
}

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

    /// The element `v[i]` that `e` reads, when it is `*v.get_ref(i)` on the `Vec` of the standard
    /// library.
    pub(crate) fn vec_element_read_through_a_reference(&self, e: &Expr) -> Option<Expr> {
        let Expr::Dereference(d) = e else {
            return None;
        };
        let Expr::FunctionCall(call) = &*d.expr else {
            return None;
        };
        let [receiver, index] = &call.args[..] else {
            return None;
        };
        self.calls_a_vec_method(call, "get_ref").then(|| {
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
    pub(crate) fn vec_element_write(&self, call: &Expr) -> Option<(IdentifierExpr, Expr, Expr)> {
        let (v, [index, value]) = self.vec_method_call(call, "set")? else {
            return None;
        };
        Some((v, index.clone(), value.clone()))
    }

    /// The change that `call` makes to a variable `v` of type `Vec`, when the prover follows it:
    /// `v.set(i, x)`, `v.push(x)`, `v.pop()`, `v.truncate(n)`, `v.clear()`, `v.swap(i, j)` or
    /// `v.as_mut_ptr()`.
    pub(crate) fn vec_change(&self, call: &Expr) -> Option<VecChange> {
        if let Some((v, index, value)) = self.vec_element_write(call) {
            return Some(VecChange::Set(v, Box::new(index), Box::new(value)));
        }
        if let Some((v, [value])) = self.vec_method_call(call, "push") {
            return Some(VecChange::Push(v, Box::new(value.clone())));
        }
        if let Some((receiver, [])) = self.vec_method_receiver(call, "as_mut_ptr") {
            let place = vec_place(receiver);
            field_path_through_derefs(place)?;
            let v = crate::hir::places::root_use(place)?.clone();
            return Some(VecChange::Address(v));
        }
        if let Some((v, [n])) = self.vec_method_call(call, "truncate") {
            return Some(VecChange::Truncate(v, Box::new(n.clone())));
        }
        if let Some((v, [])) = self.vec_method_call(call, "clear") {
            return Some(VecChange::Truncate(v, Box::new(number(0))));
        }
        if let Some((v, [i, j])) = self.vec_method_call(call, "swap") {
            return Some(VecChange::Swap(v, Box::new(i.clone()), Box::new(j.clone())));
        }
        match self.vec_method_call(call, "pop") {
            Some((v, [])) => Some(VecChange::Pop(v)),
            _ => None,
        }
    }

    /// The variable `v` and the other arguments of `call`, when it calls the method `method` of
    /// the `Vec` of the standard library on `v`. The check of a method call ends the facts of the
    /// call in its own form, before the call of its instance.
    fn vec_method_call<'e>(
        &self,
        call: &'e Expr,
        method: &str,
    ) -> Option<(IdentifierExpr, &'e [Expr])> {
        let (receiver, args) = self.vec_method_receiver(call, method)?;
        let Expr::Identifier(v) = vec_place(receiver) else {
            return None;
        };
        Some((v.clone(), args))
    }

    /// The receiver and the other arguments of `call`, when it calls the method `method` of the
    /// `Vec` of the standard library.
    pub(crate) fn vec_method_receiver<'e>(
        &self,
        call: &'e Expr,
        method: &str,
    ) -> Option<(&'e Expr, &'e [Expr])> {
        match call {
            Expr::FunctionCall(c) if self.calls_a_vec_method(c, method) => c.args.split_first(),
            Expr::MethodCall(m)
                if m.method_name.as_ref() == method && self.is_the_vec_of_std(&m.base) =>
            {
                Some((&*m.base, &m.args[..]))
            }
            _ => None,
        }
    }

    /// Whether `call` calls the method `method` of the `Vec` of the standard library.
    fn calls_a_vec_method(&self, call: &FunctionCallExpr, method: &str) -> bool {
        // A parameter or a `let` of this name hides the function. Such a call holds that variable.
        if call.local.is_some() {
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
            Expr::Dereference(_) => self.vec_element_read_through_a_reference(e),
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
            Expr::Dereference(d) => self.rewrite_vec_reads(&mut d.expr),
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
        v: &IdentifierExpr,
        index: &Expr,
        value: &Expr,
        value_is_known: bool,
    ) -> Option<Option<Expr>> {
        let ty = self.vec_element_type(&variable(v))?;
        let index = self.vec_reads_as_elements(index);
        let value = self.vec_reads_as_elements(value);
        self.facts_about_a_vec_as_elements(v.name.as_ref());
        self.keep_facts_over_a_write_to(v, &[index], &ty, &value, value_is_known, true)
    }

    /// Before `v.push(value)` on a `Vec` of the standard library. Each fact names the length
    /// before the call `$old_N`. Then the push is a write of the element `v[$old_N]`: the facts
    /// about the other elements stay. The buffer can grow, so each part of a fact that reads
    /// another field, such as `v.capacity`, ends. Returns the facts after the call:
    /// `v.len == $old_N + 1`, and `v[$old_N] == value` when the prover can read the value. Returns
    /// `None` when the call must end each fact about `v`.
    pub(crate) fn keep_facts_over_a_vec_push(
        &mut self,
        v: &IdentifierExpr,
        value: &Expr,
        value_is_known: bool,
    ) -> Option<Vec<Expr>> {
        let ty = self.vec_element_type(&variable(v))?;
        let value = self.vec_reads_as_elements(value);
        let old = self.name_the_old_length_of(v)?;
        let value = substitute_field(
            &value,
            &self.var_of_use_without_assert(v),
            &len_path(),
            &old,
        );
        let element = self.keep_facts_over_a_write_to(
            v,
            std::slice::from_ref(&old),
            &ty,
            &value,
            value_is_known,
            false,
        )?;
        let longer = equal(length_of(v), arithmetic(old, BinaryOp::Add, 1));
        Some(std::iter::once(longer).chain(element).collect())
    }

    /// Before `v.pop()` on a `Vec` of the standard library. Each fact names the length before the
    /// call `$old_N`, and the other facts about `v` stay. Returns the fact after the call: `v.len`
    /// is `$old_N - 1`, or `0` when `$old_N` is `0`. Returns `None` when the call must end each
    /// fact about `v`.
    pub(crate) fn keep_facts_over_a_vec_pop(&mut self, v: &IdentifierExpr) -> Option<Vec<Expr>> {
        self.vec_element_type(&variable(v))?;
        let old = self.name_the_old_length_of(v)?;
        let empty = logical(
            compare(old.clone(), RelationalOp::Eq, number(0)),
            LogicalOp::And,
            equal(length_of(v), number(0)),
        );
        let one_less = logical(
            compare(old.clone(), RelationalOp::Gt, number(0)),
            LogicalOp::And,
            equal(length_of(v), arithmetic(old, BinaryOp::Sub, 1)),
        );
        Some(vec![logical(empty, LogicalOp::Or, one_less)])
    }

    /// Before `v.truncate(n)` on a `Vec` of the standard library, and `v.clear()` with `n` 0. Each
    /// fact names the length before the call `$old_N`, and the facts about the elements stay, as
    /// for `pop`. Returns the fact after the call: `v.len` is `$old_N` when `$old_N <= n`, and `n`
    /// when `n < $old_N`. Returns `None` when the call must end each fact about `v`.
    pub(crate) fn keep_facts_over_a_vec_truncate(
        &mut self,
        v: &IdentifierExpr,
        n: &Expr,
        n_is_known: bool,
    ) -> Option<Vec<Expr>> {
        self.vec_element_type(&variable(v))?;
        let n = self.vec_reads_as_elements(n);
        let old = self.name_the_old_length_of(v)?;
        if !n_is_known || !crate::hir::prover::is_modelled(&n) {
            return Some(Vec::new());
        }
        let n = substitute_field(&n, &self.var_of_use_without_assert(v), &len_path(), &old);
        let stays = logical(
            compare(old.clone(), RelationalOp::Le, n.clone()),
            LogicalOp::And,
            equal(length_of(v), old.clone()),
        );
        let shorter = logical(
            compare(n.clone(), RelationalOp::Lt, old),
            LogicalOp::And,
            equal(length_of(v), n),
        );
        Some(vec![logical(stays, LogicalOp::Or, shorter)])
    }

    /// Before `v.swap(i, j)` on a `Vec` of the standard library: the write `v[i] = v[j]`, which
    /// names `v` before the call `$tensor_N`, and then the write `v[j] = $tensor_N[i]`. The facts
    /// about the other elements and about `v.len` stay. Returns the facts after the call. Returns
    /// `None` when the call must end each fact about `v`.
    pub(crate) fn keep_facts_over_a_vec_swap(
        &mut self,
        v: &IdentifierExpr,
        i: &Expr,
        j: &Expr,
    ) -> Option<Vec<Expr>> {
        let i = self.vec_reads_as_elements(i);
        let j = self.vec_reads_as_elements(j);
        let element = |of: Expr, index: &Expr| {
            Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(of),
                Box::new(index.clone()),
                Span::default(),
            ))
        };
        let tensors = self.tensor_values.len();
        let value = self.with_local_ids(element(variable(v), &j));
        let first = self.keep_facts_over_a_vec_element_write(v, &i, &value, true)?;
        // The first write names `v` before the call only when the prover reads its elements.
        let before = (self.tensor_values.len() == tensors + 1).then(|| {
            let name = format!("$tensor_{tensors}");
            Expr::Identifier(IdentifierExpr::new(name.into(), Span::default()))
        });
        let known = before.is_some();
        let old = self.with_local_ids(element(before.unwrap_or_else(|| variable(v)), &i));
        let second = self.keep_facts_over_a_vec_element_write(v, &j, &old, known)?;
        Some(first.into_iter().chain(second).collect())
    }

    /// Puts each fact about the `Vec` `v` in the form of reads of a tensor, and gives `v.len` a
    /// new name `$old_N` in each of them, as an assignment to `v.len` would. Returns that name, or
    /// `None` when the facts must end.
    fn name_the_old_length_of(&mut self, v: &IdentifierExpr) -> Option<Expr> {
        // A change inside a call ends the facts after the call, which would end these facts too.
        if !self.fact_change_frames.is_empty() {
            return None;
        }
        let len = length_of(v);
        let Type::Scalar(int) = self.check_expr_type_probe(&len) else {
            return None;
        };
        self.facts_about_a_vec_as_elements(v.name.as_ref());
        let var = self.var_of_use_without_assert(v);
        self.pointer_facts.forget_var(&var);
        let old = self.old_values.new_name(&int, &self.with_local_ids(len));
        let path = len_path();
        self.consteval
            .constraints
            .rewrite_naming(v.name.as_ref(), |fact| {
                fact.mentions_var(&var)
                    .then(|| Fact::new(substitute_field(fact, &var, &path, &old)))
            });
        Some(old)
    }

    /// At the start of a loop that changes the `Vec` `var` only by writes `var[i] = x`: each part
    /// of a fact that reads an element of `var` ends, and the facts about `var.len` stay.
    pub(crate) fn end_the_element_facts_of(&mut self, var: &crate::hir::prover::Var) {
        let v = var.name.as_ref();
        self.facts_about_a_vec_as_elements(v);
        self.end_the_parts_of_facts_about(var, &|part| reads_only_the_fields_of(part, v));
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
        self.is_the_vec_type_of_std(&ty)
    }

    /// Whether `ty` is the type `Vec<T>` of the standard library.
    pub(crate) fn is_the_vec_type_of_std(&self, ty: &Type) -> bool {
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

/// The variable of the use `v`, with its ID.
fn variable(v: &IdentifierExpr) -> Expr {
    Expr::Identifier(IdentifierExpr {
        local: v.local,
        name: v.name.clone(),
        span: Span::default(),
    })
}

/// The path of the field `len`.
fn len_path() -> [crate::symbol::Symbol; 1] {
    ["len".into()]
}

/// The field `v.len` of the `Vec` `v`.
fn length_of(v: &IdentifierExpr) -> Expr {
    Expr::MemberAccess(MemberAccessExpr::new(
        Box::new(variable(v)),
        "len".into(),
        Span::default(),
    ))
}

fn number(n: i64) -> Expr {
    Expr::Number(NumberExpr {
        written: None,
        value: n.to_string().into(),
        ty: None,
        span: Span::default(),
    })
}

/// `lhs + n` or `lhs - n`.
fn arithmetic(lhs: Expr, op: BinaryOp, n: i64) -> Expr {
    Expr::BinaryOp(BinaryOpExpr {
        lhs: Box::new(lhs),
        op,
        rhs: Box::new(number(n)),
        span: Span::default(),
        operand_ty: None,
    })
}

fn compare(lhs: Expr, op: RelationalOp, rhs: Expr) -> Expr {
    Expr::RelationalOp(RelationalOpExpr {
        lhs: Box::new(lhs),
        op,
        rhs: Box::new(rhs),
        span: Span::default(),
        operand_ty: None,
    })
}

/// The place of a `Vec` that a receiver names: `v` for `v`, `&v`, `&mut v` and `&*v`.
fn vec_place(receiver: &Expr) -> &Expr {
    match receiver {
        Expr::Borrow(b) => vec_place(&b.expr),
        Expr::Dereference(d) => vec_place(&d.expr),
        e => e,
    }
}
