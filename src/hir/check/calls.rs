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
use crate::gid::Visibility;
use crate::hir::borrow_cx::BorrowedVar;
use crate::hir::check_state::ComptimeCheckProblemKind;
use crate::hir::env::Holder;
use crate::hir::expr::{expected_numeric_elem, int_dim_expr};
use std::collections::HashMap;

/// The function of `std::string` that copies a string literal into a `String`.
const STRING_FROM_LITERAL: &str = "String::from_literal";

/// Everything `check_functioncall_expr` computes *before* the argument loop so it can decide,
/// *after* it, which reference-argument reborrows persist past the call (#243). Built by
/// `prepare_reference_arg_reborrows`, consumed by `commit_reference_arg_reborrows`.
struct ReborrowPlan {
    /// Callee `(param types, return type)` if resolvable and not speculating; `None` disables all
    /// reborrow bookkeeping.
    callee_sig: Option<(Vec<Type>, Type)>,
    /// The callee returns a reference, or a value that can hold one (only then can an argument
    /// borrow outlive the call).
    ret_is_ref: bool,
    /// The result is a value holding a reference, `View { r : &x }`, rather than a reference: a
    /// kept borrow then takes the mutability of the parameter it came through.
    ret_holds_ref: bool,
    /// The returned reference is mutable (the reborrow's mutability is the result's, not the param's).
    result_is_mut: bool,
    /// Parameter slots the returned reference derives from (in-compilation summary).
    return_prov: crate::hir::provenance::ReturnProvenance,
    /// Same, for an imported callee read from the registry inline code (`None` = use `return_prov`).
    imported_prov: Option<u8>,
    /// (arg index, base, path, param-is-mut, arg-is-a-`&x`-literal) for each reference argument.
    ref_args: Vec<(usize, BorrowedVar, Vec<String>, bool, bool)>,
    /// Pre-call borrow list of each distinct reference-argument base, for the selective revert.
    base_snapshots: Snapshots,
    /// The bases that the variable the call's value goes to, `s` in `let s = f(&a)`, borrowed
    /// before the call.
    borrowed_before: std::collections::HashSet<BorrowedVar>,
    /// (arg index, variable) for each by-value argument that can hold a reference, `s` after
    /// `let s = View { r : &x }`.
    held_args: Vec<(usize, Holder)>,
    /// (arg index, base) for each raw pointer passed by value. It borrows nothing; the result
    /// holds what it holds.
    ptr_args: Vec<(usize, Holder)>,
    /// (arg index, base) for each argument whose parameter type names a type parameter that the
    /// result type names too: `t` of `fn vid<T>(t : T) -> T`. When the argument can hold a
    /// reference, the result can be it.
    generic_args: Vec<(usize, Holder)>,
    /// The callee is an `extern`, whose body the checker cannot see.
    is_extern: bool,
    /// The whole borrow table before the arguments, when the result cannot hold a reference.
    /// The per-argument snapshots key on a base, and a reference argument that is itself a call
    /// (`BigInt::clone(c.get_ref(0))`) has none. This lets the call release every base it added.
    borrows_before: Option<crate::hir::borrow_cx::BorrowTable>,
    /// (arg index, borrows) for each argument that names no place, such as a call: the borrows
    /// that it gave the variable the call's value goes to. When the result derives from the
    /// argument, the revert of another argument's base keeps them: in
    /// `let r = first(first(&x, &y), &x)`, `r` holds the `&x` of the inner call.
    kept_by_arguments: Vec<(usize, Vec<(BorrowedVar, BorrowRecord)>)>,
}

/// The borrows of each variable that an argument borrows, from before the arguments were checked.
type Snapshots = HashMap<BorrowedVar, Option<Vec<BorrowRecord>>>;

/// A place that an argument borrows: its variable, its field path, and whether it is `&mut`.
type BorrowedPlace = (BorrowedVar, Vec<String>, bool);

/// The variable `var` as a holder of borrows.
fn as_holder(var: &BorrowedVar) -> Holder {
    Holder {
        name: var.name.to_string(),
        local: var.local,
    }
}

impl ReborrowPlan {
    /// Whether the result of the call can point where argument `i` points. For an imported
    /// callee the summary comes from the registry's inline code (#265 step 7); for an
    /// in-compilation callee, from the AST `return_provenances` summary.
    fn result_derives_from(&self, i: usize) -> bool {
        self.ret_is_ref
            && match self.imported_prov {
                Some(code) => crate::hir::provenance::inline_prov_includes(code, i),
                None => self.return_prov.includes(i),
            }
    }
}

/// How an impl block is named in a diagnostic: the trait with its arguments, so two impls of
/// one trait for one type (`From<i32>`, `From<u8>`) are told apart.
/// Could this method take `arg_types` as written?
///
/// Used to narrow several traits' same-named methods down to the one the call means. Exact types
/// only: Vx has no implicit scalar conversion (#240), so a `u8` argument does not reach an `i32`
/// parameter and the two impls really are distinguishable. A generic parameter matches anything --
/// it has not been substituted yet, and excluding it would drop a candidate that does apply.
fn params_accept(m: &Function, arg_types: &[Type]) -> bool {
    if m.params.len() != arg_types.len() {
        return false;
    }
    m.params
        .iter()
        .zip(arg_types)
        .all(|((_, p), a)| matches!(p, Type::Generic(..)) || same_for_impl_choice(p, a))
}

/// Whether a parameter of type `param` and an argument of type `arg` are the same type when a
/// call chooses an impl. Two details do not count. A struct or an enum can have a declaration
/// ID on one side only: a `-j` compile gives one to each type in a signature, and a struct
/// literal has none. Then the names decide, as in `is_assignable`. The region of a reference does
/// not count either. The check of the arguments after the choice checks both details.
fn same_for_impl_choice(param: &Type, arg: &Type) -> bool {
    let all = |ps: &[Type], args: &[Type]| {
        ps.len() == args.len() && ps.iter().zip(args).all(|(p, a)| same_for_impl_choice(p, a))
    };
    match (param, arg) {
        (
            Type::Struct(p, p_id) | Type::Enum(p, p_id),
            Type::Struct(a, a_id) | Type::Enum(a, a_id),
        ) => p == a && (p_id.is_none() || a_id.is_none() || p_id == a_id),
        (
            Type::Borrow {
                inner: p,
                mem_space: p_space,
                is_mut: p_mut,
                ..
            },
            Type::Borrow {
                inner: a,
                mem_space: a_space,
                is_mut: a_mut,
                ..
            },
        ) => p_space == a_space && p_mut == a_mut && same_for_impl_choice(p, a),
        (Type::Pointer(p, p_place, p_mut), Type::Pointer(a, a_place, a_mut)) => {
            p_place == a_place && p_mut == a_mut && same_for_impl_choice(p, a)
        }
        (Type::Ref(p, p_space), Type::Ref(a, a_space)) => {
            p_space == a_space && same_for_impl_choice(p, a)
        }
        (Type::Pinned(p, p_top), Type::Pinned(a, a_top)) => {
            p_top == a_top && same_for_impl_choice(p, a)
        }
        (Type::Verified(p), Type::Verified(a))
        | (Type::Distinct(p), Type::Distinct(a))
        | (Type::DisjointRanges(p), Type::DisjointRanges(a)) => same_for_impl_choice(p, a),
        (Type::GenericInstance(p, p_args), Type::GenericInstance(a, a_args)) => {
            same_for_impl_choice(p, a) && all(p_args, a_args)
        }
        (Type::Function(p_params, p_ret, p_unsafe), Type::Function(a_params, a_ret, a_unsafe)) => {
            p_unsafe == a_unsafe && same_for_impl_choice(p_ret, a_ret) && all(p_params, a_params)
        }
        (Type::Closure(p_params, p_ret), Type::Closure(a_params, a_ret)) => {
            same_for_impl_choice(p_ret, a_ret) && all(p_params, a_params)
        }
        _ => param == arg,
    }
}

/// Whether `a` and `b` are one impl block: the same place in the same file. A file that the
/// program both compiles and imports is read twice, and the module loader gives the two copies
/// one file name. A test that checks a program in its own process gives the impls no file
/// name. There, the two copies are the impls with the same place and the same text.
fn same_impl(a: &decl::ImplBlock, b: &decl::ImplBlock) -> bool {
    if a.place.span != b.place.span {
        return false;
    }
    match (&a.place.file, &b.place.file) {
        (Some(file_a), Some(file_b)) => file_a == file_b,
        (None, None) => a == b,
        _ => false,
    }
}

/// An impl with no trait as its file writes it, and where: `impl<T : Short> Wrap<T>` at
/// `wrap.vx:7`.
fn impl_header_and_place(ib: &decl::ImplBlock) -> String {
    let generics: Vec<String> = ib
        .generics
        .iter()
        .map(|g| match g {
            decl::GenericParam::Type { name, bounds } if bounds.is_empty() => name.to_string(),
            decl::GenericParam::Type { name, bounds } => {
                let bounds: Vec<String> = bounds.iter().map(|b| b.to_string()).collect();
                format!("{name} : {}", bounds.join(" + "))
            }
            decl::GenericParam::Const { name, ty } => format!("const {name} : {ty}"),
        })
        .collect();
    let generics = if generics.is_empty() {
        String::new()
    } else {
        format!("<{}>", generics.join(", "))
    };
    let keyword = if ib.is_extern { "extern impl" } else { "impl" };
    let line = ib.place.span.line;
    let place = match &ib.place.file {
        Some(file) => {
            let name = std::path::Path::new(file.as_ref()).file_name();
            let name = name.map_or(file.to_string(), |n| n.to_string_lossy().into_owned());
            format!("{name}:{line}")
        }
        None => format!("line {line}"),
    };
    format!("`{keyword}{generics} {}` at {place}", ib.target_type)
}

fn impl_display(trait_name: &crate::symbol::Symbol, ib: &decl::ImplBlock) -> String {
    if ib.trait_args.is_empty() {
        return trait_name.to_string();
    }
    let args: Vec<String> = ib.trait_args.iter().map(|a| a.to_string()).collect();
    format!("{}<{}>", trait_name, args.join(", "))
}

/// Can a call run a value of type `ty`: a function, a closure value or a closure literal?
fn is_callable(ty: &Type) -> bool {
    match ty {
        Type::Function(..) | Type::Closure(..) => true,
        Type::Struct(name, _) => name.starts_with("Closure_"),
        _ => false,
    }
}

/// The byte index of the first `::` in `name` that is outside angle brackets.
pub(crate) fn top_level_path_sep(name: &str) -> Option<usize> {
    let mut depth = 0i32;
    let bytes = name.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'<' => depth += 1,
            b'>' if i > 0 && bytes[i - 1] == b'-' => {}
            b'>' => depth -= 1,
            b':' if depth == 0 && bytes.get(i + 1) == Some(&b':') => return Some(i),
            _ => {}
        }
    }
    None
}

/// A call `splat(x)` that has no vector type yet, so it takes one from where its value goes.
fn is_bare_splat(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall(fc) if fc.name.as_ref() == "splat" && fc.type_args.is_none())
}

impl<'a> TypeChecker<'a> {
    pub(crate) fn check_indirectcall_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let (callee, args, call_span) = match expr {
            Expr::IndirectCall(c) => (&mut c.callee, &mut c.args, c.span),
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        };
        // `(*f)(x)` reads what `f` points at, and does not move it.
        let through = match &**callee {
            Expr::Dereference(d) => Some(self.operand_type(&d.expr)),
            _ => None,
        };
        let callee_ty = self.check_expr_type_flag(callee, consume && through.is_none());
        let shared = matches!(
            through,
            Some(Type::Borrow { is_mut: false, .. } | Type::Ref(..))
        );
        // As for a call by name: the arguments are moved whatever is done with the result.
        let mut arg_types = Vec::new();
        for arg in args.iter_mut() {
            arg_types.push(self.check_expr_type_flag(arg, true));
        }
        let named = match &**callee {
            Expr::Dereference(d) => &*d.expr,
            callee => callee,
        };
        let shown = crate::hir::prover::to_source(named);
        self.prove_invariants_before_a_closure_call(shown.as_deref(), args, &call_span);

        if let Type::Struct(struct_name, _) = callee_ty {
            if struct_name.starts_with("Closure_") {
                if shared && !self.speculating {
                    self.refuse_a_closure_call_through_a_shared_reference(&struct_name, &call_span);
                }
                let call_name = format!("{}_call", struct_name);
                if let Some((param_types, closure_ret)) = self
                    .mono
                    .functions
                    .iter()
                    .find(|f| {
                        f.0.name == <std::string::String as Clone>::clone(&call_name.clone()).into()
                    })
                    .map(|func| {
                        (
                            func.0
                                .params
                                .iter()
                                .skip(1)
                                .map(|(_, t)| t.clone())
                                .collect::<Vec<Type>>(),
                            func.0.return_type.clone(),
                        )
                    })
                {
                    self.record_call_edge(&call_name, &call_span);
                    if args.len() != param_types.len() {
                        if !self.speculating {
                            self.errors.push(format!(
                                "Closure expects {} arguments, got {}",
                                param_types.len(),
                                args.len()
                            ));
                        }
                    } else {
                        for (i, param_ty) in param_types.iter().enumerate() {
                            let arg_ty =
                                &self.refine_literal_arg(&mut args[i], param_ty, &arg_types[i]);
                            if !self.is_assignable(param_ty, arg_ty) && !self.speculating {
                                self.errors.push(format!(
                                    "Type mismatch in argument {} for closure. Expected {}, got {}",
                                    i + 1,
                                    param_ty,
                                    arg_ty
                                ));
                            }
                        }
                    }

                    let mut new_args = vec![Expr::Borrow(BorrowExpr {
                        expr: callee.clone(),
                        is_mut: true,
                        span: Span::default(),
                    })];
                    new_args.extend(args.clone());

                    *expr = Expr::FunctionCall(FunctionCallExpr {
                        owner_type_args: None,
                        name: call_name.into(),
                        local: None,
                        type_args: None,
                        args: new_args,
                        span: Span::default(),
                        by_the_compiler: false,
                    });

                    return closure_ret;
                } else {
                    if !self.speculating {
                        self.errors.push(format!(
                            "Missing call method for closure struct '{}'",
                            struct_name
                        ));
                    }
                }
            } else {
                if !self.speculating {
                    self.errors
                        .push(format!("Cannot call non-closure struct '{}'", struct_name));
                }
            }
        } else if let Type::Closure(param_types, ret_ty) = &callee_ty {
            if args.len() != param_types.len() {
                if !self.speculating {
                    self.errors.push(format!(
                        "Closure fat pointer expects {} arguments, got {}",
                        param_types.len(),
                        args.len()
                    ));
                }
            } else {
                for (i, param_ty) in param_types.iter().enumerate() {
                    let arg_ty = &self.refine_literal_arg(&mut args[i], param_ty, &arg_types[i]);
                    if !self.is_assignable(param_ty, arg_ty) && !self.speculating {
                        self.errors.push(format!(
                            "Type mismatch in argument {} for closure fat pointer. Expected {}, got {}",
                            i + 1, param_ty, arg_ty
                        ));
                    }
                }
            }

            if let Expr::IndirectCall(ref mut ic) = expr {
                ic.target_func_ty = Some(callee_ty.clone());
            }

            return *ret_ty.clone();
        } else if let Type::Function(param_types, ret_ty, callee_unsafe) = &callee_ty {
            if *callee_unsafe && self.unsafe_is_missing() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E5001,
                    "Call to an unsafe function is unsafe and requires unsafe function or block"
                        .to_string(),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                );
            }
            if args.len() != param_types.len() {
                if !self.speculating {
                    self.errors.push(format!(
                        "Function pointer expects {} arguments, got {}",
                        param_types.len(),
                        args.len()
                    ));
                }
            } else {
                for (i, param_ty) in param_types.iter().enumerate() {
                    let arg_ty = &self.refine_literal_arg(&mut args[i], param_ty, &arg_types[i]);
                    if !self.is_assignable(param_ty, arg_ty) && !self.speculating {
                        self.errors.push(format!(
                            "Type mismatch in argument {} for function pointer. Expected {}, got {}",
                            i + 1,
                            param_ty,
                            arg_ty
                        ));
                    }
                }
            }
            let ret_ty = *ret_ty.clone();
            if let Expr::IndirectCall(ref mut ic) = expr {
                ic.target_func_ty = Some(callee_ty.clone());
            }
            return ret_ty;
        } else {
            if !self.speculating {
                self.errors
                    .push(format!("Cannot call expression of type {}", callee_ty));
            }
        }

        Type::Unknown
    }

    /// A call through `&F` can run a closure many times, and at the same time from many tasks.
    /// So the closure must not change or move a value that it captures.
    fn refuse_a_closure_call_through_a_shared_reference(
        &mut self,
        closure: &crate::symbol::Symbol,
        at: &crate::syntax::Span,
    ) {
        let at = Some(crate::diagnostic::SourceSpan::from_ast_span(at));
        if let Some(moved) = self.mono.closures_that_run_once.get(closure).cloned() {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4008,
                format!(
                    "this call runs a closure through a `&` reference, but the closure moves \
                     `{moved}`, a value that it captures, so it can run only once. Pass the \
                     closure by value"
                ),
                at,
            );
        } else if let Some(changed) = self
            .mono
            .closures_that_change_captures
            .get(closure)
            .cloned()
        {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4006,
                format!(
                    "this call runs a closure through a `&` reference, but the closure changes \
                     `{changed}`, a value that it captures. Pass the closure by value or as `&mut`"
                ),
                at,
            );
        }
    }

    /// A value that a call of the closure `closure` can write, of the ones that it captures: one
    /// that holds a `&mut`. The closure holds `&mut` of each local that its body changes, so that
    /// local is one too. `None` when a call only reads what the closure captures.
    pub(crate) fn capture_that_a_closure_call_can_write(
        &self,
        closure: &crate::symbol::Symbol,
    ) -> Option<crate::symbol::Symbol> {
        let env = self
            .mono
            .generated_structs
            .iter()
            .find(|s| s.name == *closure)?;
        env.fields
            .iter()
            .find(|(_, ty)| self.can_hold_mut_reference(ty, &mut std::collections::HashSet::new()))
            .map(|(name, _)| name.clone())
    }

    /// A call of the closure in the variable `callee` borrows it: as mutable when the call can
    /// write `writes`, a value that the closure captures, and as immutable when not. That borrow
    /// must not overlap a live one unless both are immutable.
    fn check_closure_call_conflicts(
        &mut self,
        callee: &IdentifierExpr,
        writes: Option<&crate::symbol::Symbol>,
        span: &crate::syntax::Span,
    ) {
        if self.borrow.skip_borrow_check || self.speculating {
            return;
        }
        let closure = &callee.name;
        let base = self.borrowed_var_of_use(callee);
        for b in &self.borrow.live_borrows(&base).to_vec() {
            let (code, message) = match writes {
                _ if b.is_mut => (
                    crate::diagnostic::DiagnosticCode::E4004,
                    format!("Cannot call '{closure}' because it is already borrowed as mutable."),
                ),
                Some(capture) => (
                    crate::diagnostic::DiagnosticCode::E4003,
                    format!(
                        "Cannot call '{closure}' because it is also borrowed as immutable. The \
                         closure can write `{capture}`, a value that it captures, so a call \
                         borrows '{closure}' as mutable."
                    ),
                ),
                None => continue,
            };
            let note = self.held_by_note(b, &base);
            self.errors.error_with_code(
                code,
                format!("{message}{note}"),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            return;
        }
    }

    /// Type-check `e` under an explicit expected type, restoring the previous one after. The
    /// mechanism by which an untyped numeric literal in a *checking position* adopts that
    /// position's type (#240): only [`Self::check_number_literal`] consults `expected_type`, so
    /// this affects a bare literal (and literals inside a nested checking position) and nothing
    /// else. The expected type does not leak past `e`.
    pub(crate) fn check_expr_expecting(
        &mut self,
        e: &mut Expr,
        expected: Option<Type>,
        consume: bool,
    ) -> Type {
        let prev = self.expected_type.take();
        self.expected_type = expected;
        let ty = self.check_expr_type_flag(e, consume);
        self.expected_type = prev;
        ty
    }

    /// Refine a call argument's type against its parameter, letting an untyped numeric literal
    /// adopt the parameter's scalar type — the call-argument checking position (#240). Arguments
    /// are type-checked eagerly (before the callee is resolved), so a literal has already taken its
    /// spelling default by the time the parameter type is known; this re-types it in place to the
    /// parameter (when kind-compatible: an integer literal to an integer parameter, a float literal
    /// to a float parameter). A non-literal argument is returned unchanged, so a genuine typed-value
    /// mismatch (`f(some_i64)` into an `i32` parameter) is left for the caller's `is_assignable`
    /// check to reject — the programmer writes an explicit `as`. A literal with a suffix, such as
    /// `5u64`, keeps the type of its suffix. Returns the argument's type after refinement.
    pub(crate) fn refine_literal_arg(
        &mut self,
        arg: &mut Expr,
        param_ty: &Type,
        arg_ty: &Type,
    ) -> Type {
        let literal = crate::hir::expr::numeric_literal_mut(arg).filter(|n| !n.has_suffix());
        if let Some(n) = literal {
            if let Some(elem) = expected_numeric_elem(param_ty, &n.value) {
                let was_usize = n.ty == Some(ElementType::USize);
                n.ty = Some(elem.clone());
                // `takes_usize(-5)`: the `-` was checked before the literal became a `usize`.
                // When it already was one, that check gave the error.
                if let (Expr::UnaryOp(u), ElementType::USize) = (&*arg, &elem) {
                    if u.op == UnaryOp::Neg && !was_usize && !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3030,
                            "`-` does not apply to a `usize`, which is never negative".to_string(),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&u.span)),
                        );
                    }
                }
                return Type::Scalar(elem);
            }
        }
        self.closure_literal_as(arg, param_ty)
            .unwrap_or_else(|| arg_ty.clone())
    }

    /// A closure literal passed for a parameter of closure type takes its closure type, as if
    /// the call wrote `as`. A closure in a variable still needs the `as`. Gives the literal's
    /// closure type, which may not fit the parameter, or `None` when `arg` is not a literal.
    pub(crate) fn closure_literal_as(&mut self, arg: &mut Expr, param_ty: &Type) -> Option<Type> {
        let Expr::StructInit(init) = &*arg else {
            return None;
        };
        let name = init.name.clone();
        let closure_ty = self.closure_literal_as_value(arg, param_ty)?;
        // Every argument of the call is checked by now, and the callee cannot keep a closure.
        // So the literal's borrows end with the call.
        for (base, is_mut) in self
            .mono
            .closure_literal_borrows
            .remove(&name)
            .unwrap_or_default()
        {
            self.borrow.forget_unheld_borrow(&base, is_mut);
        }
        Some(closure_ty)
    }

    /// A closure literal stored where a closure type is expected, such as in a `let` with a
    /// type, a struct field or an enum payload, takes that type as if the code wrote `as`. The
    /// literal keeps its borrows, because the place keeps the closure. Gives the literal's closure
    /// type, which may not fit, or `None` when `value` is not a closure literal.
    pub(crate) fn closure_literal_as_value(
        &mut self,
        value: &mut Expr,
        expected: &Type,
    ) -> Option<Type> {
        let Type::Closure(..) = expected else {
            return None;
        };
        let Expr::StructInit(init) = &*value else {
            return None;
        };
        let (name, span) = (init.name.clone(), init.span);
        let (params, ret) = self.mono.closure_signatures.get(&name)?.clone();
        let closure_ty = Type::Closure(params, Box::new(ret));
        let literal = std::mem::replace(
            value,
            Expr::Number(NumberExpr::new("0".to_string(), None, span)),
        );
        *value = Expr::AsCast(AsCastExpr {
            expr: Box::new(literal),
            target_ty: closure_ty.clone(),
            source_ty: Some(Type::Struct(name, None)),
            span,
        });
        Some(closure_ty)
    }

    /// Where the result of the call `fc` may point, by argument. A call through a closure or
    /// through a variable that hides a function gives `AnyParam`. Such a call holds the local
    /// that it calls, so this needs no scope of it, and a walk can ask after its scope ends.
    pub(crate) fn call_summary(
        &self,
        fc: &FunctionCallExpr,
    ) -> crate::hir::provenance::ReturnProvenance {
        use crate::hir::provenance::ReturnProvenance;
        let name = fc.name.as_ref();
        if fc.local.is_some() || Self::is_closure_body(name) {
            return ReturnProvenance::AnyParam;
        }
        if let Some(&prov) = self.mono.return_provenances.get(&fc.name) {
            if prov != ReturnProvenance::AnyParam {
                return prov;
            }
        }
        // A generic function is summarized under its own name: `first` for `first<i64>`.
        let base = match name.find('<') {
            Some(i) if name.ends_with('>') => &name[..i],
            _ => name,
        };
        if let Some(&prov) = self.env.return_provenances.get(base) {
            return prov;
        }
        self.worker
            .global
            .registry
            .fn_sigs
            .get(&crate::symbol::Symbol::from(base))
            .map_or(ReturnProvenance::AnyParam, |sig| {
                ReturnProvenance::from_inline_code(sig.ret_prov)
            })
    }

    /// Whether `not_kept` says the call never stores argument `slot`.
    pub(crate) fn param_not_kept(not_kept: u32, slot: usize) -> bool {
        slot < 32 && (not_kept & (1u32 << slot)) != 0
    }

    /// What a call's result can keep of argument `slot`, combining its return summary with its
    /// `!keeps` bits. An argument that the summary omits can still reach the result when the
    /// call stores it into another argument that it returns.
    pub(crate) fn call_arg_flow(
        summary: crate::hir::provenance::ReturnProvenance,
        not_kept: u32,
        slot: usize,
    ) -> crate::hir::provenance::ArgFlow {
        use crate::hir::provenance::ArgFlow;
        match summary.flow_of(slot) {
            ArgFlow::NotInResult if Self::param_not_kept(not_kept, slot) => ArgFlow::NotInResult,
            ArgFlow::NotInResult => ArgFlow::Into,
            other => other,
        }
    }

    /// Compute, *before* the argument loop, everything the post-call reborrow revert needs (#243):
    /// the callee signature, whether it returns a (mutable) reference, the parameter slots the
    /// return derives from (in-compilation summary + imported inline code), and — per reference
    /// argument — its base/path plus a snapshot of that base's pre-call borrow list. Consumed by
    /// `commit_reference_arg_reborrows`. Split out of `check_functioncall_expr` (R4, #279).
    fn prepare_reference_arg_reborrows(
        &mut self,
        callee: &IdentifierExpr,
        args: &[Expr],
    ) -> ReborrowPlan {
        let resolved_name = callee.name.clone();
        // Reborrow tracking (#243). Passing a reference to a reference parameter reborrows
        // the underlying storage; whether that reborrow *persists past the call* is decided
        // per argument by the callee's return-provenance summary — only an argument the
        // returned reference actually derives from stays borrowed once the call returns
        // (`pick(&x, &y)` returning from `b` must keep `y` borrowed but release `x`). We
        // snapshot each reference-argument base *before* the arguments are checked, let the
        // arguments record their borrows (so intra-call conflicts like `f(&mut x, &x)` still
        // fire), then revert the non-deriving bases to their pre-call state.
        let callee_sig = if self.speculating {
            None
        } else {
            self.resolve_callee_ref_signature(callee)
        };
        // A generic function is summarized under its own name: `first` for `first<i32>(..)`.
        let resolved_name: crate::symbol::Symbol = match resolved_name.find('<') {
            Some(i) if resolved_name.ends_with('>') => resolved_name[..i].into(),
            _ => resolved_name,
        };
        let return_prov = self.env.return_provenance_of(resolved_name.as_ref());
        // Cross-module refinement (#265 step 7): an *imported* callee has no AST body, so it is
        // absent from the `return_provenances` summary map and `return_provenance_of` falls to
        // the conservative `AnyParam`. Its per-parameter provenance instead travels in the
        // frozen registry's `FnSig.ret_prov` (populated by a `.vxlib` deserialize). Read it
        // only on a genuine summary *miss*, so a local definition's summary always wins; a hit
        // (any in-compilation function, even one that is legitimately `AnyParam`) is untouched.
        let imported_prov: Option<u8> = if self
            .env
            .return_provenances
            .contains_key(resolved_name.as_ref())
        {
            None
        } else {
            self.worker
                .global
                .registry
                .fn_sigs
                .get(&crate::symbol::Symbol::from(resolved_name.as_ref()))
                .map(|sig| sig.ret_prov)
        };
        // (#265) The same summary lowers into the return type's inline slot-0 provenance code,
        // which the cross-module path (step 7, `.vxlib`) will read straight from the `TypeId`
        // with no side table. Intra-compilation the side table above still drives the persist
        // decision; here we populate and *check* the inline form on every real call — proving
        // it round-trips through the `TypeId` API and stays a conservative refinement of the
        // summary it will replace, so wiring the consumer later can never silently read a
        // narrower (unsound) alias set. Debug-only: the release hot path is untouched.
        #[cfg(debug_assertions)]
        {
            let code = crate::hir::provenance::encode_return_provenance(&return_prov);
            let mut sig = crate::gid::TypeId::new(0, 0, 0, 0);
            sig.set_return_provenance(code);
            debug_assert_eq!(
                sig.extract_return_provenance(),
                code,
                "slot-0 provenance code must round-trip through the TypeId encoding"
            );
            debug_assert!(
                (0..32).all(|slot| {
                    !return_prov.includes(slot)
                        || crate::hir::provenance::inline_prov_includes(
                            sig.extract_return_provenance(),
                            slot,
                        )
                }),
                "inline provenance must conservatively refine the summary for '{}'",
                resolved_name.as_ref()
            );
        }
        // A reference argument's borrow can only outlive the call if the callee actually
        // returns a reference. Gating on the return *type* (not just the summary) keeps
        // void/value-returning callees correct even when their summary is absent — e.g. an
        // impl method, which `build` does not summarize (it defaults to the conservative
        // `AnyParam`). Without this, `foo(&mut x)` on a void method would wrongly persist a
        // mutable borrow of `x` and fire a spurious `E4004` at the next use.
        let ret_holds_ref = callee_sig
            .as_ref()
            .is_some_and(|(_, ret)| !Self::is_ref_type(ret) && self.result_can_hold_reference(ret));
        let ret_is_ref = ret_holds_ref
            || callee_sig
                .as_ref()
                .map(|(_, ret)| Self::is_ref_type(ret))
                .unwrap_or(false);
        // A result that cannot hold a reference ends every borrow its arguments make. Some
        // arguments are calls themselves, `BigInt::clone(c.get_ref(0))`, and have no base for
        // the per-argument snapshots. Keep the whole table for those, to release what the call
        // adds.
        let mut has_unbased_ref_arg = false;
        // A reborrow's mutability is the *result* reference's, not the parameter's: `found =
        // probe_mut(m)` where `probe_mut(m: &mut Map) -> &i32` yields a *shared* alias of
        // `*m`, so the reborrow is shared. Keying on the return type (rather than the param)
        // is both more correct and what keeps a shared-returning generic from marking its
        // argument mutably borrowed — which would collide with the callee body's own reads
        // of a same-named parameter during instantiation (#268).
        let result_is_mut = callee_sig
            .as_ref()
            .map(|(_, ret)| Self::is_mut_ref(ret))
            .unwrap_or(false);
        // (index, base, path, param-is-mut, arg-is-a-`&x`-literal) for each reference arg,
        // plus a snapshot of each distinct base's pre-call borrow list.
        let mut ref_args: Vec<(usize, BorrowedVar, Vec<String>, bool, bool)> = Vec::new();
        let mut base_snapshots: Snapshots = HashMap::new();
        let mut borrowed_before = std::collections::HashSet::new();
        let mut held_args = Vec::new();
        let mut ptr_args = Vec::new();
        let mut generic_args = Vec::new();
        let ret_params = callee_sig
            .as_ref()
            .map(|(_, ret)| ret.generic_params())
            .unwrap_or_default();
        let is_extern = self
            .env
            .externs
            .iter()
            .any(|e| e.name.as_ref() == resolved_name.as_ref());
        if let Some((param_types, _)) = &callee_sig {
            for (i, arg) in args.iter().enumerate() {
                match param_types.get(i) {
                    Some(pty) if Self::is_ref_type(pty) => {
                        // `(&mut b) as *mut u8` passes a borrow of `b`, as `&mut b` does.
                        let mut arg = arg;
                        while let Expr::AsCast(cast) = arg {
                            arg = &cast.expr;
                        }
                        // A raw pointer passed by value is a copy. The callee cannot reach the
                        // caller's variable through it, and two raw pointers may alias, so the
                        // variable is not borrowed: `add_mut(p, 4)` leaves `p` free, for every
                        // callee, `extern` or not. The result may point where the pointer
                        // points, so it holds what the pointer holds: `p` after
                        // `let p = (&mut x) as *mut i64` holds `&mut x`, and so does the result.
                        // Only a borrow written at the call, `(&mut b) as *mut u8`, borrows a
                        // place.
                        if matches!(pty, Type::Pointer(..)) && !matches!(arg, Expr::Borrow(_)) {
                            if let Some((base, _)) = self.arg_reborrow_var(arg) {
                                ptr_args.push((i, as_holder(&base)));
                            }
                            continue;
                        }
                        match self.arg_reborrow_var(arg) {
                            Some((base, path)) => {
                                base_snapshots
                                    .entry(base.clone())
                                    .or_insert_with(|| self.borrow.snapshot_base(&base));
                                if let Some(target) = self.current_assignment_target.holder() {
                                    if self.borrow.has_borrowed(&base, &target) {
                                        borrowed_before.insert(base.clone());
                                    }
                                }
                                ref_args.push((
                                    i,
                                    base,
                                    path,
                                    Self::is_mut_ref(pty),
                                    matches!(arg, Expr::Borrow(_)),
                                ));
                            }
                            // A reference argument that is itself a call has no base to snapshot.
                            None => has_unbased_ref_arg = true,
                        }
                    }
                    Some(pty) if self.result_can_hold_reference(pty) => {
                        if let Expr::Identifier(id) = arg {
                            held_args.push((i, self.holder_of_use(id)));
                        }
                    }
                    Some(pty) if pty.generic_params().iter().any(|p| ret_params.contains(p)) => {
                        if let Some((base, _)) = self.arg_reborrow_var(arg) {
                            generic_args.push((i, as_holder(&base)));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Only a call that cannot keep a borrow, and that has a reference argument with no
        // base, needs the whole table. A call with based arguments uses `base_snapshots`.
        let borrows_before = (callee_sig.is_some() && !ret_is_ref && has_unbased_ref_arg)
            .then(|| self.borrow.snapshot());
        ReborrowPlan {
            callee_sig,
            ret_is_ref,
            ret_holds_ref,
            result_is_mut,
            return_prov,
            imported_prov,
            ref_args,
            base_snapshots,
            borrowed_before,
            held_args,
            ptr_args,
            generic_args,
            is_extern,
            borrows_before,
            kept_by_arguments: Vec::new(),
        }
    }

    /// Two `&mut` arguments of one call, or a `&mut` and a `&`, must not reach the same variable,
    /// as in `f(&mut x, &mut x)` or `f(&mut h, &h.n)`: the callee would see one value through two
    /// names that it may assume are separate. Raw pointer parameters (`*mut`) may alias, as in Rust.
    fn check_overlapping_reference_args(
        &mut self,
        plan: &ReborrowPlan,
        errors_before_args: usize,
        span: &Span,
    ) {
        let Some((param_types, _)) = &plan.callee_sig else {
            return;
        };
        let mut borrows = plan
            .ref_args
            .iter()
            .filter(|(i, ..)| matches!(param_types.get(*i), Some(Type::Borrow { .. })))
            .map(|(_, base, path, is_mut, _)| (base.clone(), path.clone(), *is_mut))
            .collect::<Vec<_>>();
        let held: Vec<Holder> = plan.held_args.iter().map(|(_, v)| v.clone()).collect();
        Self::add_held_borrows(&mut borrows, &held, &plan.base_snapshots);
        self.check_overlapping_borrows(
            &borrows,
            &plan.base_snapshots,
            errors_before_args,
            span,
            "call",
        );
    }

    /// `q.set(q.p)`, with `p : &T` and `q` not a reference, copies the reference in `q.p` before
    /// the call borrows `q`, as in Rust. So the argument reaches what `q.p` points at, not `q`.
    fn copies_out_of_the_receiver(
        &self,
        receiver: &Expr,
        args: &[Expr],
        params: &[(crate::symbol::Symbol, Type)],
        checked_arg_types: &[Type],
        snapshots: &Snapshots,
        borrows: &mut Vec<BorrowedPlace>,
    ) {
        if !matches!(params.first(), Some((_, Type::Borrow { .. }))) {
            return;
        }
        let Some((root, root_path)) = self.arg_reborrow_var(receiver) else {
            return;
        };
        if self.is_reference_var(&root) {
            return;
        }
        for (arg, ty) in args.iter().zip(checked_arg_types) {
            // A `&mut` field is reborrowed, not copied.
            if !matches!(ty, Type::Borrow { is_mut: false, .. }) {
                continue;
            }
            let (Some((_, path)), Some(id)) = (
                Self::extract_base_and_path(arg),
                crate::hir::places::root_use(arg),
            ) else {
                continue;
            };
            let base = self.borrowed_var_of_use(id);
            if base != root || !path.starts_with(&root_path) {
                continue;
            }
            let field = (base, path, false);
            if let Some(at) = borrows.iter().position(|b| *b == field) {
                borrows.remove(at);
                borrows.extend(Self::places_held_by(&as_holder(&root), snapshots));
            }
        }
    }

    /// Each place that `holder` holds a borrow of in `snapshots`, as a shared borrow.
    fn places_held_by(holder: &Holder, snapshots: &Snapshots) -> Vec<BorrowedPlace> {
        let mut places = Vec::new();
        for (borrowed, records) in snapshots {
            for record in records.iter().flatten() {
                if record.is_held_by(holder) {
                    places.push((borrowed.clone(), record.path.clone(), false));
                }
            }
        }
        // The same order in each run, so the same error comes first.
        places.sort();
        places
    }

    /// A by-value argument that holds a borrow takes part in the overlap check too, as mutable
    /// as the borrow it holds: `f(&mut x, s)`, where `s` holds `&x`, gives the callee `x` twice.
    /// The other argument's snapshot of `x`, taken before the arguments were checked, still has
    /// `s`'s borrow, which may have ended at this call since.
    pub(crate) fn add_held_borrows(
        borrows: &mut Vec<BorrowedPlace>,
        held: &[Holder],
        snapshots: &Snapshots,
    ) {
        for var in held {
            let is_mut = snapshots
                .values()
                .flatten()
                .flatten()
                .any(|record| record.is_held_by(var) && record.is_mut);
            let borrowed = BorrowedVar {
                name: var.name.as_str().into(),
                local: var.local,
            };
            borrows.push((borrowed, Vec::new(), is_mut));
        }
    }

    /// The shared part of the check above, also used for a method's receiver and arguments, and
    /// for the parts of a tuple or struct literal. `borrows` holds each borrowed argument's
    /// variable, field path and whether it is `&mut`; `snapshots` holds the borrows of those
    /// variables from before the arguments were checked. `what` names the call or the literal in
    /// the message.
    pub(crate) fn check_overlapping_borrows(
        &mut self,
        borrows: &[BorrowedPlace],
        snapshots: &Snapshots,
        errors_before_args: usize,
        span: &Span,
        what: &str,
    ) {
        if self.speculating {
            return;
        }
        let borrows = borrows
            .iter()
            .map(|(base, path, is_mut)| {
                // An argument that is a reference variable, `a` after `let a = &mut x`, also
                // reaches `x`: the call's other arguments must not borrow `x` either. It
                // reaches `x` mutably only if it is mutable and borrows `x` mutably: `&mut s`,
                // where `s` holds `&x`, cannot change `x`.
                let mut direct_path = path.clone();
                if self.is_broadcast_root_use(&base.as_use()) {
                    crate::hir::places::collapse_indices(&mut direct_path);
                }
                let mut places = vec![(base.clone(), direct_path, *is_mut)];
                let holder = as_holder(base);
                for (borrowed, records) in snapshots {
                    for record in records.iter().flatten() {
                        if record.is_held_by(&holder) {
                            let through = crate::hir::places::join_paths(&record.path, path);
                            places.push((borrowed.clone(), through, *is_mut && record.is_mut));
                        }
                    }
                }
                places
            })
            .collect::<Vec<_>>();
        for (i, places) in borrows.iter().enumerate() {
            for other_places in &borrows[i + 1..] {
                // Of the places both arguments reach, the one where the most is mutable.
                let checker = &*self;
                let shared = places
                    .iter()
                    .flat_map(|(base, path, is_mut)| {
                        other_places.iter().filter_map(
                            move |(other_base, other_path, other_is_mut)| {
                                (base == other_base && checker.places_may_alias(path, other_path))
                                    .then_some((base, *is_mut as u8 + *other_is_mut as u8))
                            },
                        )
                    })
                    .max_by_key(|&(_, muts)| muts);
                let Some((base, muts)) = shared else {
                    continue;
                };
                let (code, message) = match muts {
                    2 => (
                        crate::diagnostic::DiagnosticCode::E4004,
                        format!("Cannot borrow '{base}' as mutable twice in one {what}."),
                    ),
                    1 => (
                        crate::diagnostic::DiagnosticCode::E4003,
                        format!(
                            "Cannot borrow '{base}' as mutable and as immutable in one {what}."
                        ),
                    ),
                    _ => continue,
                };
                // A borrow still held after this statement is already reported by the argument's
                // own borrow check.
                let quoted = format!("'{base}'");
                let already_reported = self.errors.inner[errors_before_args..].iter().any(|d| {
                    matches!(
                        d.code,
                        Some(
                            crate::diagnostic::DiagnosticCode::E4003
                                | crate::diagnostic::DiagnosticCode::E4004
                        )
                    ) && d.message.contains(&quoted)
                });
                if already_reported {
                    continue;
                }
                self.errors.error_with_code(
                    code,
                    message,
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
        }
    }

    /// The arguments of a method call after its receiver, as `commit_reference_arg_reborrows`
    /// handles a function call's: the result holds what an argument holds where `summary` says it
    /// can reach it, a bare reference that it points through stays borrowed, and the borrow of an
    /// argument that it cannot point into ends with the call. The receiver is slot 0 of
    /// `summary`. `result` is whether the result is a `&mut`, and whether it holds a reference.
    #[allow(clippy::too_many_arguments)]
    fn commit_method_arg_borrows(
        &mut self,
        receiver: &Expr,
        args: &[Expr],
        params: &[(crate::symbol::Symbol, Type)],
        summary: &crate::hir::provenance::ReturnProvenance,
        snapshots: &Snapshots,
        kept_by_arguments: &[(usize, Vec<(BorrowedVar, BorrowRecord)>)],
        result: (bool, bool),
        span: &Span,
    ) {
        let (result_is_mut, result_holds_ref) = result;
        let target = self.current_assignment_target.holder();
        let mut deriving = std::collections::HashSet::new();
        if summary.includes(0) {
            if let Some((base, _)) = self.arg_reborrow_var(receiver) {
                deriving.insert(base);
            }
        }
        for (i, arg) in args.iter().enumerate() {
            let slot = i + 1;
            let Some((base, path)) = self.arg_reborrow_var(arg) else {
                continue;
            };
            let param = params.get(slot).map(|(_, ty)| ty);
            if summary.includes(slot) {
                deriving.insert(base.clone());
                if let Some(pty @ Type::Borrow { .. }) = param {
                    if !matches!(arg, Expr::Borrow(_)) && self.is_reference_var(&base) {
                        let is_mut = Self::is_mut_ref(pty);
                        self.track_reference_arg_borrow(
                            &base,
                            path,
                            is_mut,
                            result_is_mut || (result_holds_ref && is_mut),
                            true,
                            span,
                        );
                    }
                }
            }
            if summary.holds(slot) {
                self.copy_borrows_to_call_result(&as_holder(&base));
            }
        }
        for arg in args {
            let Some((base, _)) = self.arg_reborrow_var(arg) else {
                continue;
            };
            let Some(snap) = snapshots.get(&base) else {
                continue;
            };
            // As for a function call, keep what an argument the result derives from gave it.
            let mut prev: Vec<BorrowRecord> = snap.clone().unwrap_or_default();
            let derives = |i: usize| summary.includes(i + 1);
            prev.extend(Self::kept_for(kept_by_arguments, derives, &base));
            if deriving.contains(&base) {
                self.borrow
                    .coarsen_new_borrows(&base, &prev, target.as_ref());
            } else {
                self.borrow.retain_present(&base, &prev, target.as_ref());
            }
        }
    }

    /// Before an argument that names no place, such as a call: the borrows that the variable
    /// the call's value goes to holds now. `None` for any other argument.
    fn borrows_of_the_result_before(
        &self,
        arg: &Expr,
    ) -> Option<Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>> {
        if self.speculating || Self::arg_reborrow_base(arg).is_some() {
            return None;
        }
        let target = self.current_assignment_target.holder()?;
        Some(self.borrow.records_held_by(&target))
    }

    /// After the argument: what it gave the variable the call's value goes to, as
    /// [`ReborrowPlan::kept_by_arguments`] keeps it. `before` comes from
    /// [`Self::borrows_of_the_result_before`].
    fn borrows_the_argument_gave_the_result(
        &self,
        before: Option<Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>>,
    ) -> Option<Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>> {
        let mut before = before?;
        let target = self.current_assignment_target.holder()?;
        // Count the copies: `&x` in an earlier argument can give the result the same record.
        let gave: Vec<_> = self
            .borrow
            .records_held_by(&target)
            .into_iter()
            .filter(|held| match before.iter().position(|b| b == held) {
                Some(at) => {
                    before.swap_remove(at);
                    false
                }
                None => true,
            })
            .collect();
        (!gave.is_empty()).then_some(gave)
    }

    /// The borrows of `base` that an argument gave the result, among the arguments for which
    /// `derives` holds.
    fn kept_for<'k>(
        kept: &'k [(usize, Vec<(BorrowedVar, BorrowRecord)>)],
        derives: impl Fn(usize) -> bool + 'k,
        base: &'k BorrowedVar,
    ) -> impl Iterator<Item = BorrowRecord> + 'k {
        kept.iter()
            .filter(move |(i, _)| derives(*i))
            .flat_map(|(_, records)| records.iter())
            .filter(move |(b, _)| b == base)
            .map(|(_, r)| r.clone())
    }

    /// The variable at the root of the place that the argument `arg` reborrows, as the borrow
    /// table keys it, and the path to the place. [`Self::arg_reborrow_base`] gives its name.
    pub(crate) fn arg_reborrow_var(&self, arg: &Expr) -> Option<(BorrowedVar, Vec<String>)> {
        let (_, path) = Self::arg_reborrow_base(arg)?;
        let root = crate::hir::places::reborrow_base_use(arg)?;
        Some((self.borrowed_var_of_use(root), path))
    }

    fn copy_borrows_to_call_result(&mut self, source: &Holder) {
        if !self.current_assignment_target.collects_borrows() {
            return;
        }
        let target = self.current_assignment_target.holder();
        let depth = self.target_borrow_depth(target.as_ref());
        self.copy_borrows_through_to_coarsened_tracked(source, target.as_ref(), depth);
    }

    /// After the argument loop, decide which reference-argument reborrows persist past the call
    /// and revert the rest (#243). A reborrow outlives the call iff the callee returns a reference
    /// the argument's slot derives from; every other base is restored to the borrows it had before
    /// the call (releasing the `&x` literals `check_borrow_expr` over-recorded). No-op while
    /// speculating or when the callee signature was unresolved. Split out of
    /// `check_functioncall_expr` (R4, #279).
    fn commit_reference_arg_reborrows(
        &mut self,
        plan: &ReborrowPlan,
        arg_types: &[Type],
        atomic_params: &[usize],
        span: &Span,
    ) {
        if self.speculating || plan.callee_sig.is_none() {
            return;
        }
        // An argument's reborrow outlives the call iff the callee returns a reference
        // and its result derives from that argument's parameter slot.
        let persists = |i: usize| plan.result_derives_from(i);
        // The result may point where a reference that the argument holds points, so it holds
        // each borrow that the argument holds. An imported callee's code has no held set.
        let holds = |i: usize| {
            plan.ret_is_ref
                && match plan.imported_prov {
                    Some(code) => crate::hir::provenance::inline_prov_includes(code, i),
                    None => plan.return_prov.holds(i),
                }
        };
        // (a) Record reborrows for bare-reference arguments (`foo(m)`); `&x` literals
        //     were already recorded by `check_borrow_expr` during the arg loop. A
        //     non-deriving argument still runs the conflict check but records nothing —
        //     so passing the same reference to two parameters of a non-reference-
        //     returning call (`rmsnorm(x, x, ..)`, an in-place reborrow) does not
        //     self-conflict, matching the pre-#243 behaviour.
        for (i, base, path, is_mut_param, is_borrow_lit) in &plan.ref_args {
            if !*is_borrow_lit && !Self::is_ref_type(&arg_types[*i]) {
                continue;
            }
            if !*is_borrow_lit {
                // What the result keeps of an argument behind a `&` is a shared borrow, also
                // when the result is a `*mut`: nothing mutable comes through a `&`.
                let outer_operand =
                    std::mem::replace(&mut self.tasks.atomic_operand, atomic_params.contains(i));
                self.track_reference_arg_borrow(
                    base,
                    path.clone(),
                    *is_mut_param,
                    *is_mut_param && (plan.result_is_mut || plan.ret_holds_ref),
                    persists(*i),
                    span,
                );
                self.tasks.atomic_operand = outer_operand;
            }
            // `let r = keep(m)`: `r` may point where `m` points, so it holds every borrow
            // `m` holds, as it would after `let r = m`. After `keep(&x)`, it holds what `x`
            // holds.
            if holds(*i) {
                self.copy_borrows_to_call_result(&as_holder(base));
            }
        }
        // A raw pointer argument borrows nothing, but the result holds what the pointer holds.
        // The checker cannot see an `extern` function's body, so its provenance is "any
        // parameter": a pointer that one returns may come from any of its pointer arguments.
        for (i, base) in &plan.ptr_args {
            assert!(
                !(plan.is_extern && plan.ret_is_ref) || persists(*i),
                "an extern's result must hold what each of its pointer arguments holds"
            );
            if holds(*i) {
                self.copy_borrows_to_call_result(base);
            }
        }
        // `let g = vid(f)` with `fn vid<T>(t : T) -> T`: when `f` is a reference or a closure
        // that holds one, `g` can be `f`, so it holds what `f` holds.
        for (i, base) in &plan.generic_args {
            if self.type_can_hold_reference(&arg_types[*i]) {
                self.copy_borrows_to_call_result(base);
            }
        }
        // `let w = wrap(s)` with `s` a `View { r : &x }`: `w` holds what `s` holds.
        for (i, var) in &plan.held_args {
            if holds(*i) {
                self.copy_borrows_to_call_result(var);
            }
        }
        // (b) Selective revert: a base keeps its borrow past the call iff at least one
        //     of its argument positions is one the return derives from. Non-deriving
        //     bases are restored to their pre-call state (call-duration borrow only).
        //     This is what releases the `&x` literals `check_borrow_expr` over-recorded.
        let deriving: std::collections::HashSet<&BorrowedVar> = plan
            .ref_args
            .iter()
            .filter(|(i, _, _, _, _)| persists(*i))
            .map(|(_, base, _, _, _)| base)
            .collect();
        for (base, snap) in &plan.base_snapshots {
            // Keep what was present pre-call and what an argument the result derives from gave
            // the result.
            let mut prev: Vec<BorrowRecord> = snap.clone().unwrap_or_default();
            prev.extend(Self::kept_for(&plan.kept_by_arguments, persists, base));
            if deriving.contains(base) {
                self.borrow.coarsen_new_borrows(
                    base,
                    &prev,
                    self.current_assignment_target.holder().as_ref(),
                );
                continue;
            }
            // Drop only the borrows *this call* added; keep exactly the records that
            // were present pre-call and still are. Restoring the raw snapshot instead
            // would resurrect borrows the arg loop legitimately NLL-released, firing
            // spurious conflicts later.
            self.borrow.retain_present(
                base,
                &prev,
                self.current_assignment_target.holder().as_ref(),
            );
            // A result that cannot hold a reference does not keep `base` alive.
            if !plan.ret_is_ref && !plan.borrowed_before.contains(base) {
                if let Some(target) = self.current_assignment_target.holder() {
                    self.borrow.forget_borrower(base, &target);
                }
            }
        }
        // (c) The result cannot hold a reference, so it also ends a borrow that an argument
        //     made through a call, as in `BigInt::clone(c.get_ref(0))`. Such an argument has
        //     no base, so (b) does not see it. Release every base this call added.
        if let Some(before) = &plan.borrows_before {
            let bases: Vec<crate::hir::borrow_cx::BorrowedVar> =
                self.borrow.snapshot().into_keys().collect();
            for base in bases {
                let prev: &[BorrowRecord] = before.get(&base).map(Vec::as_slice).unwrap_or(&[]);
                self.borrow.retain_present(
                    &base,
                    prev,
                    self.current_assignment_target.holder().as_ref(),
                );
            }
        }
    }

    /// The place that the argument `e` of a call gives to a reference parameter: `x` for `&x`,
    /// and `r` for the reborrow `&*r` of a reference `r`. A raw pointer `p` keeps `*p`, because
    /// `p[i]` is an element of memory at `p` and not an element of `*p`.
    pub(crate) fn argument_place<'e>(&self, e: &'e Expr) -> &'e Expr {
        match (e, crate::hir::prover::without_borrow(e)) {
            (Expr::Borrow(_), Expr::Dereference(d)) => match d.expr.as_ref() {
                Expr::Identifier(id)
                    if matches!(self.lookup_local(id), Some((Type::Borrow { .. }, _))) =>
                {
                    &d.expr
                }
                _ => crate::hir::prover::without_borrow(e),
            },
            (_, place) => place,
        }
    }

    /// E8006: a call must meet the called function's `requires`. Each one, with the call's
    /// arguments in place of the parameters, must follow from what the prover knows at the call.
    /// An argument the prover cannot model, such as another call, is an unknown value.
    /// Proves the `requires` of the call of `name`, which an error calls `shown`. A method call
    /// reaches here as a call of the instance of the method, with the receiver as the first
    /// argument.
    pub(crate) fn check_call_requires(
        &mut self,
        name: &str,
        shown: &str,
        args: &[Expr],
        span: &crate::syntax::Span,
    ) {
        if self.speculating {
            return;
        }
        self.prove_invariants_before_a_call(name, shown, args, span);
        let callee = self.env.syntax_functions.get(name).copied().or_else(|| {
            self.mono
                .functions
                .iter()
                .find(|(f, _)| f.name.as_ref() == name)
                .map(|(f, _)| f)
        });
        let Some((callee_params, callee_requires, callee_return)) =
            callee.map(|f| (f.params.clone(), f.requires.clone(), f.return_type.clone()))
        else {
            return;
        };
        // The callee's extent names are the extents of the arguments. The prover knows nothing
        // about an extent that the caller does not know.
        let extents = self.callee_extent_values(&callee_params, args, &mut |name| {
            Expr::Identifier(IdentifierExpr {
                local: None,
                name: format!("$extent_{}_{}_{name}", span.line, span.column).into(),
                span: *span,
            })
        });
        self.report_extent_mismatches(shown, &extents.mismatches, span);
        if callee_requires.is_empty() {
            return;
        }
        let params: Vec<_> = callee_params.iter().map(|(p, _)| p.clone()).collect();
        let requires = callee_requires
            .iter()
            .map(|req| {
                self.typed_callee_contract(
                    req,
                    &callee_params,
                    &callee_return,
                    crate::hir::check::range_quantifiers::ClauseUse::Goal,
                )
            })
            .collect::<Vec<_>>();
        let mut names = extents.values;
        for (i, (param, arg)) in params.iter().zip(args).enumerate() {
            let arg = self.argument_place(arg);
            // After `let r = &x;`, the argument `*r` is `x`.
            let read = self.read_through_references_in(arg);
            let arg = read.as_ref().unwrap_or(arg);
            let value = if crate::hir::prover::is_modelled(arg) {
                arg.clone()
            } else {
                Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: format!("$arg_{}_{}_{i}", span.line, span.column).into(),
                    span: *span,
                })
            };
            names.insert(param.clone(), value);
        }
        for (req, written) in requires
            .iter()
            .zip(&callee_requires)
            .filter(|(e, _)| crate::hir::check::atomic_contracts::is_prover_clause(e))
        {
            let req = crate::hir::check::reference_places::read_through_borrowed_arguments(
                req, &params, args,
            );
            let at_call = crate::hir::prover::substitute_names(&req, &names);
            if !self.prove_expr(&at_call) {
                // As the program wrote it, with the name of each `const`.
                let condition = crate::hir::prover::to_source(written)
                    .map(|c| format!(" `{c}`"))
                    .unwrap_or_default();
                let note = self.note_of_a_lost_invariant(|c| c.prove_expr(&at_call));
                let error = self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E8006,
                    format!(
                        "this call to '{shown}' may not meet its precondition{condition}: \
                         the compiler cannot prove it from what is known here"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
                error.notes.extend(note);
            }
        }
    }

    pub(crate) fn check_functioncall_expr(&mut self, expr: &mut Expr) -> Type {
        // A body is checked again after the checker made `f()` into `Closure_1_call(&mut f)`.
        // That call uses up a closure that runs once, as `f()` did.
        let runs_once = match expr {
            Expr::FunctionCall(fc) if !self.speculating => self.closure_that_runs_once(fc),
            _ => None,
        };
        let ty = self.check_named_call_expr(expr);
        if let Some(closure) = runs_once {
            self.consume_use(&closure);
        }
        ty
    }

    /// `f` in `Closure_1_call(&mut f)`, when the closure `f` holds a value that its body moves.
    /// Its struct has a drop just then, and the call takes the value.
    fn closure_that_runs_once(&mut self, fc: &FunctionCallExpr) -> Option<IdentifierExpr> {
        let struct_name = fc.name.as_ref().strip_suffix("_call")?;
        if !struct_name.starts_with("Closure_") {
            return None;
        }
        let Some(Expr::Borrow(b)) = fc.args.first() else {
            return None;
        };
        let Expr::Identifier(id) = &*b.expr else {
            return None;
        };
        let ty = Type::Struct(struct_name.into(), None);
        (b.is_mut && !self.drops_glue(&ty).is_empty()).then(|| id.clone())
    }

    fn check_named_call_expr(&mut self, expr: &mut Expr) -> Type {
        // `assume e;`: the checker adds the fact, and the call becomes an empty block, so it
        // generates no code.
        if let Expr::FunctionCall(fc) = expr {
            if fc.name.as_ref() == crate::syntax::stmt::ASSUME {
                assert_eq!(fc.args.len(), 1, "the parser gives `assume` one fact");
                let (fact, at) = (fc.args[0].clone(), fc.span);
                self.check_assume(&fact, at);
                let mut block = UnsafeBlockExpr::new(Vec::new(), None, at);
                block.generated = true;
                *expr = Expr::UnsafeBlock(block);
                return Type::Struct("void".into(), None);
            }
        }
        // `Distinct::check(t)` and `DisjointRanges::check(t)` are calls of the function in
        // `core::distinct` for the element type of `t`, which the parser imports for such a
        // program.
        if let Expr::FunctionCall(fc) = expr {
            let claim = match fc.name.as_ref() {
                "Distinct::check" => Some(("Distinct", "distinct_check")),
                "DisjointRanges::check" => Some(("DisjointRanges", "disjoint_ranges_check")),
                _ => None,
            };
            if let Some((claim, prefix)) = claim {
                let ty = match fc.args.as_slice() {
                    [t] => self.operand_type(t),
                    _ => Type::Unknown,
                };
                if let Type::Tensor(_, _, Some(p)) = &ty {
                    if p.space != crate::syntax::MemorySpace::CPUDRAM {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3004,
                            format!(
                                "`{claim}::check(t)` reads the values of `t` on the CPU, but `t` \
                                 is in {}. Check the tensor before the transfer, and transfer \
                                 the `{claim}` tensor",
                                p.space.name()
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&fc.span)),
                        );
                        return Type::Unknown;
                    }
                }
                let shape_holds = |dims: &[crate::syntax::Dim]| match claim {
                    "Distinct" => dims.len() == 1,
                    _ => dims.len() == 2 && dims[1].literal() == Some("2"),
                };
                let checked = match fc.args.as_slice() {
                    [_] => match ty {
                        Type::Tensor(el, dims, _) if shape_holds(&dims) => match el {
                            ElementType::I32 => Some("i32"),
                            ElementType::I64 => Some("i64"),
                            ElementType::U32 => Some("u32"),
                            ElementType::U64 => Some("u64"),
                            _ => None,
                        },
                        _ => None,
                    },
                    _ => None,
                };
                let Some(el) = checked else {
                    let shape = if claim == "Distinct" {
                        "with one dimension"
                    } else {
                        "of shape `[?, 2]`"
                    };
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3004,
                        format!(
                            "`{claim}::check(t)` takes one tensor {shape} of `i32`, `i64`, `u32` \
                             or `u64`, by value"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&fc.span)),
                    );
                    return Type::Unknown;
                };
                fc.name = format!("{prefix}_{el}").into();
            }
        }
        // A closure literal written as the `body` of `within` runs within its time limit.
        if let Expr::FunctionCall(fc) = expr {
            if fc.name.rsplit("::").next() == Some("within") && fc.args.len() == 2 {
                if let Expr::Closure(body) = &fc.args[1] {
                    self.within_bodies.insert(body.span);
                }
            }
        }
        // `core::mem::needs_drop<T>()` answers whether dropping a `T` runs anything, which only
        // the checker knows, so the call becomes `true` or `false` here.
        if let Expr::FunctionCall(fc) = expr {
            if fc.name.as_ref() == "needs_drop"
                && fc.args.is_empty()
                && self.env.generic_functions.contains_key("needs_drop")
            {
                if let Some([ty]) = fc.type_args.as_deref() {
                    if !ty.has_generic_params() {
                        let answer = !self.drops_glue(ty).is_empty();
                        *expr = Expr::Identifier(IdentifierExpr {
                            local: None,
                            name: if answer { "true" } else { "false" }.into(),
                            span: fc.span,
                        });
                        return Type::Scalar(ElementType::Bool);
                    }
                }
            }
        }
        match expr {
            Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: _,
                name,
                local,
                type_args,
                args,
                span,
                by_the_compiler,
            }) => {
                // The flat code generator checks the body again after the checker adds `splat`.
                // Handle those generated broadcasts before looking up local or user `splat` names.
                if *by_the_compiler && name.as_ref() == "splat" {
                    if let (Some([target @ Type::Simd(lane, _)]), [_]) =
                        (type_args.as_deref(), args.as_slice())
                    {
                        let lane = lane.clone();
                        let target = target.clone();
                        self.check_expr_expecting(&mut args[0], Some(Type::Scalar(lane)), true);
                        return target;
                    }
                }
                let resolved_name = name.clone();
                // The local that the call calls, when it calls one. The numbering pass gave it.
                let callee_var = IdentifierExpr {
                    local: *local,
                    name: resolved_name.clone(),
                    span: *span,
                };
                // Calling a local, `p(env, x)` with `p` a closure's function, uses it.
                if self.lookup_local(&callee_var).is_some() {
                    let found = local.expect("a call of a local holds the local");
                    self.used_vars.insert(found);
                } else if resolved_name.as_ref() == "main" {
                    self.refuse_a_use_of_main(span);
                    return Type::Unknown;
                } else if !*by_the_compiler {
                    self.refuse_a_call_of_a_private_function(resolved_name.as_ref(), span);
                }
                // `f(x)` with `f : &F` calls the closure or the function that `f` points at.
                if let Some((Type::Borrow { inner, .. }, _)) = self.lookup_local(&callee_var) {
                    if is_callable(inner) {
                        let callee = Expr::Dereference(crate::syntax::expr::DereferenceExpr {
                            expr: Box::new(Expr::Identifier(callee_var.clone())),
                            ty: Some((**inner).clone()),
                            span: *span,
                        });
                        let call =
                            IndirectCallExpr::new(Box::new(callee), std::mem::take(args), *span);
                        *expr = Expr::IndirectCall(call);
                        return self.check_indirectcall_expr(expr, true);
                    }
                }
                let mut base_name = resolved_name.clone();
                let mut explicit_generic_args = type_args.clone().unwrap_or_default();
                if explicit_generic_args.is_empty() {
                    if let Some(start_idx) = resolved_name.find('<') {
                        if let Some(end_idx) = resolved_name.rfind('>') {
                            base_name = format!(
                                "{}{}",
                                &resolved_name[..start_idx],
                                &resolved_name[end_idx + 1..]
                            )
                            .into();
                            let args_str = &resolved_name[start_idx + 1..end_idx];
                            explicit_generic_args = crate::syntax::split_type_args(args_str)
                                .into_iter()
                                .map(|s| self.parse_ty_str(s))
                                .collect();
                        }
                    }
                } else if let Some(idx) = resolved_name.find('<') {
                    base_name = resolved_name[..idx].to_string().into();
                }
                self.fold_const_generic_args(&mut explicit_generic_args);
                // The code generators read `Tensor<f32, [N]>::new()`'s type off the call.
                if let Some(written) = type_args.as_mut() {
                    if *written != explicit_generic_args {
                        *written = explicit_generic_args.clone();
                    }
                }

                // Mocking built-ins
                let mut arg_types = Vec::new();
                // A view reads the pointer it is handed and aliases the
                // storage behind it; it takes nothing (#336). `Verified(t)` is `t` itself,
                // wrapped, so it moves `t`.
                let is_builtin_ref = resolved_name == "print".into()
                    || crate::syntax::expr::tensor_view_rank(resolved_name.as_ref()).is_some()
                    || resolved_name == "matmul_into".into();
                // A call moves what it takes by value, whatever happens to its own result: inside
                // `print(take(t))`, `t` is moved into `take` though `print` takes nothing.
                let arg_consume = !is_builtin_ref;

                // Reference-argument reborrow bookkeeping (#243): snapshot each base before the
                // args are checked so the post-call revert can tell a call-duration borrow from
                // one the return keeps alive.
                let mut reborrow_plan =
                    self.prepare_reference_arg_reborrows(&callee_var, args.as_slice());
                // A lane reduction gives a number, so the borrows of its tensors end with the
                // call. It has no signature for the plan to read. The token of a lane copy keeps
                // its borrows until its wait.
                let lane_bases: Vec<(BorrowedVar, Option<Vec<BorrowRecord>>)> =
                    if resolved_name.as_ref().starts_with("lanes::")
                        && resolved_name.as_ref() != "lanes::copy_async"
                        && resolved_name.as_ref() != crate::hir::check::lanes::COPY_ROWS_ASYNC
                        && !self.speculating
                    {
                        args.iter()
                            .filter_map(|arg| self.arg_reborrow_var(arg))
                            .map(|(base, _)| {
                                let snap = self.borrow.snapshot_base(&base);
                                (base, snap)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                if let Some((params, _)) = self.resolve_callee_ref_signature(&callee_var) {
                    self.fill_caller_arg(&params, args, span);
                }
                if resolved_name == "panic".into() {
                    if args.len() == 2 {
                        let ty = self.check_expr_type_flag(&mut args[1], false);
                        if !matches!(&ty, Type::Struct(n, _) if n.as_ref() == "Caller") {
                            self.errors.push(format!(
                                "Function 'panic' expects a Caller after the message, got {ty}"
                            ));
                            args.pop();
                        }
                    }
                    self.give_panic_its_place(args, span);
                }
                let errors_before_args = self.errors.inner.len();
                // A function written in Vx gets the handle of a tensor. Its own body is checked
                // where it runs. A built-in such as `print` reads the elements here.
                // `Distinct(t)` and `Verified(t)` wrap `t` and read nothing.
                let declared = self.env.functions.contains_key(base_name.as_ref())
                    || self.env.generic_functions.contains_key(base_name.as_ref())
                    || matches!(
                        base_name.as_ref(),
                        "Distinct" | "DisjointRanges" | "Verified"
                    );
                let before_operands = if args.len() > 1 {
                    self.borrows_before_the_operands()
                } else {
                    None
                };
                let held = args.len() > 1
                    && self.hold_for_the_arguments(None, false, before_operands.as_ref());
                // The call uses the function, which can be a closure, and the values of its
                // arguments after its arguments run.
                let arg_names = if args.is_empty() || self.speculating {
                    Vec::new()
                } else {
                    self.holders_in_each(args)
                };
                let mut held_names =
                    std::iter::once(crate::hir::env::Use::of(&callee_var)).collect();
                let operands = !arg_names.is_empty()
                    && self.start_the_operands(std::collections::HashSet::new());
                let builtin_splat = resolved_name.as_ref() == "splat"
                    && !declared
                    && !self
                        .lookup_local(&callee_var)
                        .is_some_and(|(ty, _)| is_callable(ty));
                // The argument of `splat` expects the lane type, so `splat(1.0)` in a `let` of
                // `<2 x f64>` fills the lanes with an `f64`.
                let splat_lane = if builtin_splat {
                    match explicit_generic_args
                        .first()
                        .or(self.expected_type.as_ref())
                    {
                        Some(Type::Simd(e, _)) => Some(Type::Scalar(e.clone())),
                        _ => None,
                    }
                } else {
                    None
                };
                let atomic_params = self.atomic_params_of(resolved_name.as_ref());
                let pointer_arguments_before = self.borrow.pointer_arguments.len();
                let operand_borrows = args.len() > 1 && self.start_operand_borrows();
                for (i, arg) in args.iter_mut().enumerate() {
                    if i > 0 {
                        self.hold_the_borrows_of_the_operands(held, before_operands.as_ref());
                    }
                    // `&mut x` given to a raw-pointer parameter: the later arguments may borrow
                    // `x` again, as `check_overlapping_reference_args` allows.
                    let to_a_pointer = !self.speculating
                        && Self::is_written_borrow(arg)
                        && reborrow_plan
                            .callee_sig
                            .as_ref()
                            .and_then(|(params, _)| params.get(i))
                            .is_some_and(|t| matches!(t, Type::Pointer(..)));
                    let before_pointer = to_a_pointer.then(|| self.borrow.snapshot());
                    // A tensor that the function's `atomic` clause names is used in an atomic
                    // operation.
                    let atomic_operand = atomic_params.contains(&i)
                        && crate::hir::check::atomic_contracts::passed_tensor(arg).is_some();
                    let outer_operand =
                        std::mem::replace(&mut self.tasks.atomic_operand, atomic_operand);
                    let result_before = reborrow_plan
                        .result_derives_from(i)
                        .then(|| self.borrows_of_the_result_before(arg))
                        .flatten();
                    self.next_operand(
                        operands,
                        Self::used_after_operand(&held_names, &arg_names, i),
                    );
                    // A `splat(x)` takes the vector type of its parameter.
                    let splat_ty = reborrow_plan
                        .callee_sig
                        .as_ref()
                        .and_then(|(params, _)| params.get(i))
                        .filter(|t| matches!(t, Type::Simd(..)) && is_bare_splat(arg))
                        .cloned();
                    let ty = self.check_operand(operand_borrows, arg, |c, arg| {
                        if let Some(t) = splat_ty {
                            c.check_expr_expecting(arg, Some(t), arg_consume)
                        } else if let Some(lane) = &splat_lane {
                            c.check_expr_expecting(arg, Some(lane.clone()), arg_consume)
                        } else if declared {
                            c.check_whole_value(arg, |c, e| c.check_expr_type_flag(e, arg_consume))
                        } else {
                            c.check_expr_type_flag(arg, arg_consume)
                        }
                    });
                    self.tasks.atomic_operand = outer_operand;
                    if let Some(before) = before_pointer {
                        let made = self.borrow.added_since(&before);
                        self.borrow.pointer_arguments.extend(made);
                    }
                    self.hold_the_value(arg, &ty, arg_names.get(i), &mut held_names);
                    arg_types.push(ty);
                    if let Some(gave) = self.borrows_the_argument_gave_the_result(result_before) {
                        reborrow_plan.kept_by_arguments.push((i, gave));
                    }
                }
                self.borrow
                    .pointer_arguments
                    .truncate(pointer_arguments_before);
                self.end_operand_borrows(operand_borrows);
                self.release_the_arguments(held);
                self.end_the_operands(operands);
                if resolved_name == "Tensor".into() {
                    self.fold_shape_args(args);
                }
                // A number literal given to `Tensor<T, ..>::fill` takes the element type `T`.
                if resolved_name == "Tensor::fill".into() {
                    if let (Some(Type::Tensor(elem, _, _)), Some(value)) =
                        (explicit_generic_args.first(), args.last_mut())
                    {
                        if crate::hir::expr::numeric_literal_mut(value).is_some() {
                            crate::hir::expr::clear_literal_type(value);
                            let ty = self.check_expr_expecting(
                                value,
                                Some(Type::Scalar(elem.clone())),
                                arg_consume,
                            );
                            if let Some(last) = arg_types.last_mut() {
                                *last = ty;
                            }
                        }
                    }
                }

                self.check_overlapping_reference_args(&reborrow_plan, errors_before_args, span);
                if let Some((params, _)) = &reborrow_plan.callee_sig {
                    let params = params.clone();
                    self.check_views_passed_by_value(resolved_name.as_ref(), &params, args);
                    let args: Vec<&Expr> = args.iter().collect();
                    self.check_broadcasts_passed(resolved_name.as_ref(), &params, &args);
                }
                self.commit_reference_arg_reborrows(
                    &reborrow_plan,
                    &arg_types,
                    &atomic_params,
                    span,
                );
                for (base, snap) in &lane_bases {
                    self.borrow.retain_present(
                        base,
                        snap.as_deref().unwrap_or(&[]),
                        self.current_assignment_target.holder().as_ref(),
                    );
                }
                if resolved_name == "print".into() && args.len() == 1 {
                    Self::prepare_print_operand(&mut args[0], &arg_types[0], true);
                }
                // `channel<T>(n)` of `std::sync::channel`, which returns its two ends.
                let makes_a_channel = base_name.as_ref() == "channel"
                    && self
                        .env
                        .generic_functions
                        .get("channel")
                        .is_some_and(|(f, _)| {
                            matches!(&f.return_type, Type::GenericInstance(_, ends)
                            if ends.len() == 2 && ends.iter().all(Self::is_channel_end_type))
                        });
                if let (true, [t], Some(n)) = (
                    makes_a_channel,
                    explicit_generic_args.as_slice(),
                    args.first(),
                ) {
                    let (t, n) = (t.clone(), n.clone());
                    self.count_channel_room(&t, &n, span);
                }
                if let Some(intrinsic_ty) = self.resolve_intrinsic_function(
                    &resolved_name,
                    builtin_splat,
                    args,
                    &arg_types,
                    &explicit_generic_args,
                    *span,
                ) {
                    // `splat(x)` takes its vector type from where its value goes. The call keeps
                    // it, so that the code generators know the count of lanes.
                    if builtin_splat && matches!(intrinsic_ty, Type::Simd(..)) {
                        *type_args = Some(vec![intrinsic_ty.clone()]);
                    }
                    return intrinsic_ty;
                }

                // A call through a variable reads the variable, so a task takes it.
                self.note_task_use(&callee_var, span);
                if let Some((Type::Function(param_types, ret_ty, callee_unsafe), _)) =
                    self.lookup_local(&callee_var).cloned()
                {
                    // The contract rides on the type, so a call through a name honours it just
                    // as a call through the declaration does.
                    if callee_unsafe && self.unsafe_is_missing() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E5001,
                            format!(
                                "Call to unsafe function '{}' is unsafe and requires unsafe \
                                 function or block",
                                resolved_name
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    if args.len() != param_types.len() && !self.speculating {
                        self.errors.push(format!(
                            "Function pointer '{}' expects {} arguments, got {}",
                            resolved_name,
                            param_types.len(),
                            args.len()
                        ));
                    } else {
                        for (i, param_ty) in param_types.iter().enumerate() {
                            let arg_ty =
                                &self.refine_literal_arg(&mut args[i], param_ty, &arg_types[i]);
                            if !self.is_assignable(param_ty, arg_ty) && !self.speculating {
                                self.errors.push(format!(
                                        "Type mismatch in argument {} for function pointer '{}'. Expected {}, got {}",
                                        i + 1, resolved_name, param_ty, arg_ty
                                    ));
                            }
                        }
                    }
                    *ret_ty
                } else if let Some((Type::Closure(param_types, ret_ty), _)) =
                    self.lookup_local(&callee_var).cloned()
                {
                    if args.len() != param_types.len() && !self.speculating {
                        self.errors.push(format!(
                            "Closure '{}' expects {} arguments, got {}",
                            resolved_name,
                            param_types.len(),
                            args.len()
                        ));
                    } else {
                        for (i, param_ty) in param_types.iter().enumerate() {
                            let arg_ty =
                                &self.refine_literal_arg(&mut args[i], param_ty, &arg_types[i]);
                            if !self.is_assignable(param_ty, arg_ty) && !self.speculating {
                                self.errors.push(format!(
                                        "Type mismatch in argument {} for closure '{}'. Expected {}, got {}",
                                        i + 1, resolved_name, param_ty, arg_ty
                                    ));
                            }
                        }
                    }
                    *ret_ty
                } else if let Some((Type::Struct(struct_name, _), _)) =
                    self.lookup_local(&callee_var).cloned()
                {
                    if struct_name.starts_with("Closure_") {
                        let writes = self.capture_that_a_closure_call_can_write(&struct_name);
                        self.check_closure_call_conflicts(&callee_var, writes.as_ref(), span);
                        // A call uses up a closure that runs once.
                        let once = self.mono.closures_that_run_once.get(&struct_name).cloned();
                        if let (Some(moved), false) = (once, self.speculating) {
                            if self.is_moved_use(&callee_var) {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E4001,
                                    format!(
                                        "`{resolved_name}` already ran. It moves `{moved}`, a \
                                         value that it captures, so it can run only once"
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                                );
                            } else {
                                self.consume_use(&callee_var);
                            }
                        }
                        let call_name = format!("{}_call", struct_name);
                        if let Some((param_types, closure_ret)) = self
                            .mono
                            .functions
                            .iter()
                            .find(|f| f.0.name == call_name.as_str().into())
                            .map(|func| {
                                (
                                    func.0
                                        .params
                                        .iter()
                                        .skip(1)
                                        .map(|(_, t)| t.clone())
                                        .collect::<Vec<Type>>(),
                                    func.0.return_type.clone(),
                                )
                            })
                        {
                            if args.len() != param_types.len() {
                                if !self.speculating {
                                    self.errors.push(format!(
                                        "Closure '{}' expects {} arguments, got {}",
                                        resolved_name,
                                        param_types.len(),
                                        args.len()
                                    ));
                                }
                            } else {
                                for (i, param_ty) in param_types.iter().enumerate() {
                                    let arg_ty = &self.refine_literal_arg(
                                        &mut args[i],
                                        param_ty,
                                        &arg_types[i],
                                    );
                                    if !self.is_assignable(param_ty, arg_ty) && !self.speculating {
                                        self.errors.push(format!(
                                                "Type mismatch in argument {} for closure '{}'. Expected {}, got {}",
                                                i + 1, resolved_name, param_ty, arg_ty
                                            ));
                                    }
                                }
                            }
                            self.prove_invariants_before_a_closure_call(
                                Some(resolved_name.as_ref()),
                                args,
                                span,
                            );

                            let mut new_args = vec![Expr::Borrow(BorrowExpr {
                                expr: Box::new(Expr::Identifier(IdentifierExpr {
                                    local: callee_var.local,
                                    ..IdentifierExpr::new(resolved_name.clone(), Span::default())
                                })),
                                is_mut: true,
                                span: Span::default(),
                            })];
                            new_args.extend(args.clone());

                            *expr = Expr::FunctionCall(FunctionCallExpr {
                                owner_type_args: None,
                                name: call_name.into(),
                                local: None,
                                type_args: None,
                                args: new_args,
                                span: Span::default(),
                                by_the_compiler: false,
                            });

                            closure_ret
                        } else {
                            if !self.speculating {
                                self.errors.push(format!(
                                    "Missing call method for closure struct '{}'",
                                    struct_name
                                ));
                            }
                            Type::Unknown
                        }
                    } else {
                        if !self.speculating {
                            self.errors.push(format!(
                                "Cannot call non-closure struct '{}'",
                                resolved_name
                            ));
                        }
                        Type::Unknown
                    }
                } else if let Some((ret_ty, is_unsafe, param_types, req_topology, _, _)) =
                    self.env.functions.get(resolved_name.as_ref())
                {
                    self.record_call_edge(resolved_name.as_ref(), span);
                    if !req_topology.same_device(&self.active_topology) && !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6001,
                            format!(
                                "Type error: Function '{}' requires topology '{}', but is called from '{}'",
                                resolved_name,
                                req_topology.display_name(),
                                self.active_topology.display_name()
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    if *is_unsafe && self.unsafe_is_missing() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E5001,
                            format!("Call to unsafe function '{}' is unsafe and requires unsafe function or block", resolved_name),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    self.check_call_args(
                        resolved_name.as_ref(),
                        param_types,
                        args,
                        &arg_types,
                        span,
                    );
                    self.check_call_requires(
                        resolved_name.as_ref(),
                        resolved_name.as_ref(),
                        args,
                        span,
                    );
                    ret_ty.clone()
                } else if let Some((mono_topology, param_types, mono_ret, mono_unsafe)) = self
                    .mono
                    .functions
                    .iter()
                    .find(|f| f.0.name == resolved_name)
                    .map(|func| {
                        (
                            func.0.topology.clone(),
                            func.0
                                .params
                                .iter()
                                .map(|(_, t)| t.clone())
                                .collect::<Vec<Type>>(),
                            func.0.return_type.clone(),
                            func.0.is_unsafe,
                        )
                    })
                {
                    self.record_call_edge(resolved_name.as_ref(), span);
                    // An instance made by an earlier call keeps the template's `unsafe`.
                    if mono_unsafe && self.unsafe_is_missing() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E5001,
                            format!(
                                "Call to unsafe function '{}' is unsafe and requires unsafe \
                                 function or block",
                                resolved_name
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    // `Type::method(..)` checks no placement, so a later call to the instance that
                    // it made must not check one either.
                    let from_static_method =
                        self.mono.static_method_instances.contains(&resolved_name);
                    if !from_static_method
                        && !mono_topology.same_device(&self.active_topology)
                        && !self.speculating
                    {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6001,
                            format!(
                                "Type error: Function '{}' requires topology '{}', but is called from '{}'",
                                resolved_name,
                                mono_topology.display_name(),
                                self.active_topology.display_name()
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    self.check_call_args(
                        resolved_name.as_ref(),
                        &param_types,
                        args,
                        &arg_types,
                        span,
                    );
                    self.check_call_requires(
                        resolved_name.as_ref(),
                        resolved_name.as_ref(),
                        args,
                        span,
                    );
                    mono_ret
                } else if let Some((generic_func, origin_hash)) =
                    self.env.generic_functions.get(base_name.as_ref()).cloned()
                {
                    // A generic `unsafe fn` resolves here rather than through `env.functions`,
                    // so the rule is repeated: being generic does not discharge a contract.
                    if generic_func.is_unsafe && self.unsafe_is_missing() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E5001,
                            format!(
                                "Call to unsafe function '{}' is unsafe and requires unsafe \
                                 function or block",
                                resolved_name
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    // A call that fails still returns a scalar that the function declares, such
                    // as the `i32` of `fn f<T>(x : &T) -> i32`. With no type, later checks
                    // report errors about the value.
                    let declared_scalar = match &generic_func.return_type {
                        ty @ Type::Scalar(_) if !ty.has_generic_params() => ty.clone(),
                        _ => Type::Unknown,
                    };
                    let ret = self.instantiate_generic_function_call(
                        generic_func,
                        origin_hash,
                        &resolved_name,
                        name,
                        args,
                        &arg_types,
                        &explicit_generic_args,
                        span,
                    );
                    // `name` is the instance now, which has the `requires` of the template.
                    if ret.is_some() {
                        self.check_call_requires(name.as_ref(), &resolved_name, args, span);
                    }
                    ret.unwrap_or(declared_scalar)
                } else if resolved_name.contains("::") {
                    self.check_static_method_call(&resolved_name, name, args, &arg_types, span)
                } else if let Some(sig) = self
                    .worker
                    .global
                    .registry
                    .fn_sigs
                    .get(&crate::symbol::Symbol::from(resolved_name.as_ref()))
                    .cloned()
                {
                    self.record_call_edge(resolved_name.as_ref(), span);
                    // Imported callee resolved from a merged `.vxlib` interface (#219 flip, phase 2):
                    // its AST is absent from this compile, so type-check the call against the registry
                    // `FnSig` — arg count + per-argument assignability against `params`, result type is
                    // `ret_ty`. The flat codegen links the body separately via `body_of`. In a normal
                    // compile the registry is empty, so this arm is inert and the call falls to E2002.
                    // The signature carries the callee's unsafe-ness precisely so an importing
                    // module can refuse the call without seeing the body. Read it here, or the
                    // flag crosses the boundary and means nothing. The level is the same.
                    self.refuse_a_private_imported_function(&resolved_name, &sig, span);
                    if sig.is_unsafe && self.unsafe_is_missing() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E5001,
                            format!(
                                "Call to unsafe function '{}' is unsafe and requires unsafe \
                                 function or block",
                                resolved_name
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    self.check_call_args(
                        resolved_name.as_ref(),
                        &sig.params,
                        args,
                        &arg_types,
                        span,
                    );
                    sig.ret_ty.clone()
                } else if self
                    .worker
                    .global
                    .registry
                    .poisoned_reason(&crate::symbol::Symbol::from(resolved_name.as_ref()))
                    .is_some()
                {
                    // Not undefined — defined in *more than one* imported artifact and tombstoned
                    // by the order-independent merge (#291). "Undefined" would send the reader
                    // hunting for a missing import when the cause is a duplicate one; report the
                    // ambiguity, in the same wording as the struct path (#294). `Unknown` is the
                    // poison result type, so the return check doesn't add a noise mismatch.
                    if !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E2002,
                            crate::registry::ambiguous_import_message("Function", &resolved_name),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    Type::Unknown
                } else {
                    if !self.speculating {
                        let name: &str = resolved_name.as_ref();
                        let mut message = format!("Undefined function '{name}'");
                        // A Rust writer often leaves out the `!` of a macro call.
                        if crate::parser::macro_expand::BUILT_IN_MACROS.contains(&name) {
                            message += &format!(". To call the macro `{name}`, write `{name}!`");
                        }
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E2002,
                            message,
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    Type::Unknown
                }
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// The parameters of a call to an extern function with memory parameters, with each one
    /// bound to the memory of the first pointer argument whose parameter names it. A later
    /// argument in another memory then gets E6029. `None` for any other callee.
    fn bind_extern_memories(
        &self,
        callee: &str,
        params: &[Type],
        arg_types: &[Type],
    ) -> Option<Vec<Type>> {
        let ext = self
            .env
            .externs
            .iter()
            .find(|e| e.name.as_ref() == callee && !e.memories.is_empty())?;
        let variable = |ty: &Type| match ty {
            Type::Pointer(_, Some(place), _) => crate::syntax::types::memory_variable(place)
                .filter(|name| ext.memories.contains(name))
                .cloned(),
            _ => None,
        };
        let mut binding: HashMap<crate::symbol::Symbol, Option<crate::syntax::Placement>> =
            HashMap::new();
        for (param, arg) in params.iter().zip(arg_types) {
            if let (Some(name), Type::Pointer(_, place, _)) = (variable(param), arg) {
                binding.entry(name).or_insert_with(|| place.clone());
            }
        }
        Some(
            params
                .iter()
                .map(|param| match (param, variable(param)) {
                    (Type::Pointer(inner, _, is_mut), Some(name))
                        if binding.contains_key(&name) =>
                    {
                        Type::Pointer(inner.clone(), binding[&name].clone(), *is_mut)
                    }
                    _ => param.clone(),
                })
                .collect(),
        )
    }

    /// The file of this compile, as the compiler was given it.
    /// E5004 for a call of `main` or for `main` as a value, so that no code gets a second `Root`.
    pub(crate) fn refuse_a_use_of_main(&mut self, at: &crate::syntax::Span) {
        if self.speculating {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5004,
            "A program cannot call `main` or use it as a value. Only the runtime starts `main`. \
             A `main` that takes a `Root` would make a new `Root` at each call"
                .to_string(),
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// E5005 when the current function may not call `place`, a function that it calls or
    /// names. `shown` is the function as the program writes it, and `short` its own name.
    pub(crate) fn refuse_a_private_function(
        &mut self,
        shown: &str,
        short: &str,
        place: &FunctionPlace,
        at: &crate::syntax::Span,
    ) {
        if self.speculating || self.may_call(place, at) {
            return;
        }
        let Some(theirs) = &place.file else {
            return;
        };
        let package = place.package.as_ref();
        let file = std::path::Path::new(theirs.as_ref())
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| theirs.to_string());
        let message = match (place.visibility, package) {
            (Visibility::Package, Some(package)) => {
                format!(
                    "`{shown}` is `pkg` in `{file}`, so only the package `{}` can call it. \
                 Write `pub fn {short}` there, so that other packages can call it",
                    if package.is_empty() {
                        "of the program"
                    } else {
                        package.as_ref()
                    }
                )
            }
            _ => format!(
                "`{shown}` is private to `{file}`. Write `pub fn {short}` there, so that other \
                 files can call it"
            ),
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5005,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// E5005 when the current function calls `shown`, a method of an impl of the trait
    /// `trait_name`, and the level of the trait does not reach it. The method has that level.
    pub(crate) fn refuse_a_private_trait_method(
        &mut self,
        shown: &str,
        trait_name: &str,
        at: &crate::syntax::Span,
    ) {
        let Some(t) = self.env.traits.get(trait_name) else {
            return;
        };
        let file = t.place.file.clone();
        let place = FunctionPlace {
            package: file
                .as_ref()
                .and_then(|f| self.env.file_packages.get(f))
                .cloned(),
            file,
            visibility: t.visibility,
        };
        if self.speculating || self.may_call(&place, at) {
            return;
        }
        let Some(theirs) = &place.file else {
            return;
        };
        let file = std::path::Path::new(theirs.as_ref())
            .file_name()
            .map_or_else(|| theirs.to_string(), |n| n.to_string_lossy().to_string());
        let message = match (place.visibility, &place.package) {
            (Visibility::Package, Some(package)) => format!(
                "`{shown}` is a method of the trait `{trait_name}`, which is `pkg` in `{file}`. So \
                 only the package `{}` can call it. Write `pub trait {trait_name}` there, so that \
                 other packages can call its methods",
                if package.is_empty() {
                    "of the program"
                } else {
                    package.as_ref()
                }
            ),
            _ => format!(
                "`{shown}` is a method of the trait `{trait_name}`, which is private to `{file}`. \
                 Write `pub trait {trait_name}` there, so that other files can call its methods"
            ),
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5005,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// Whether some impl of the trait `name` is a `pkg impl`.
    fn trait_has_a_pkg_impl(&self, name: &str) -> bool {
        (self.env.impls.get(name))
            .is_some_and(|all| all.iter().any(|ib| ib.visibility != Visibility::Public))
    }

    /// E5009 for each bound on the parameters of `ib` that a `pkg impl` meets for the code at
    /// `at`, which calls `shown`. `impl<T : Clone> Clone for Option<T>` uses the impl of `Clone`
    /// for the `T` of the call.
    fn refuse_pkg_impls_for_impl_bounds(
        &mut self,
        ib: &decl::ImplBlock,
        mapping: &HashMap<crate::symbol::Symbol, Type>,
        shown: &str,
        at: &crate::syntax::Span,
    ) {
        for param in &ib.generics {
            let decl::GenericParam::Type { bounds, .. } = param else {
                continue;
            };
            let Some(ty) = mapping.get(param.name()) else {
                continue;
            };
            for bound in bounds {
                if !self.trait_has_a_pkg_impl(&bound.trait_name) {
                    continue;
                }
                let bound = self.substitute_bound(bound, mapping);
                if let Some(found) = self.impl_for_bound(&bound, ty) {
                    self.refuse_a_pkg_impl(found, ty, ImplUse::Bound(shown), at);
                }
            }
        }
    }

    /// E5009 when the current function uses `ib`, a `pkg impl`, for `ty` outside the package of
    /// the impl. In the body of a generic function, a type argument does not count: the call
    /// that chose it checked the impls that its bounds need.
    pub(crate) fn refuse_a_pkg_impl(
        &mut self,
        ib: &decl::ImplBlock,
        ty: &Type,
        how: ImplUse<'_>,
        at: &crate::syntax::Span,
    ) {
        let ty = without_refs(ty);
        let name = impl_type_name(ty);
        let from_a_type_argument =
            (self.mono.instance_type_args.last()).is_some_and(|args| args.contains(&name));
        if ib.visibility == Visibility::Public || self.speculating || from_a_type_argument {
            return;
        }
        let (Some(trait_name), Some(theirs)) = (&ib.trait_name, &ib.place.file) else {
            return;
        };
        let package = self.env.file_packages.get(theirs).cloned();
        let place = FunctionPlace {
            file: Some(theirs.clone()),
            package: package.clone(),
            visibility: ib.visibility,
        };
        if self.may_call(&place, at) {
            return;
        }
        let file = std::path::Path::new(theirs.as_ref())
            .file_name()
            .map_or_else(|| theirs.to_string(), |n| n.to_string_lossy().to_string());
        let named = format!("`pkg impl {trait_name} for {}` in `{file}`", ib.target_type);
        let who = match package.as_ref().map(|p| p.to_string()) {
            Some(p) if p.is_empty() => "the files of the program".to_string(),
            Some(p) => format!("the package `{p}`"),
            None => format!("`{file}`"),
        };
        let message = match how {
            ImplUse::Method(shown) => format!(
                "`{shown}` is a method of {named}. So only {who} can call it. Remove `pkg` from \
                 the impl, so that other packages can call its methods"
            ),
            ImplUse::Bound(callee) => format!(
                "`{callee}` needs `{ty} : {trait_name}`, which {named} gives. So only {who} can \
                 call `{callee}` with `{ty}`. Remove `pkg` from the impl, so that other packages \
                 can use the impl"
            ),
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5009,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// E5005 for a call of `name`, a function of a library that this program links through its
    /// `.vxlib` interface. The library is another compile, with its own files and package, so the
    /// program can call only its `pub` functions.
    fn refuse_a_private_imported_function(
        &mut self,
        name: &str,
        sig: &crate::registry::FnSig,
        at: &crate::syntax::Span,
    ) {
        if self.speculating || sig.visibility == Visibility::Public {
            return;
        }
        let file = match &sig.file {
            Some(file) => format!("`{file}`"),
            None => "its file".to_string(),
        };
        let message = match sig.visibility {
            Visibility::Package => format!(
                "`{name}` is `pkg` in {file} of a library that this program links, so only that \
                 library can call it. Write `pub fn {name}` there, so that other packages can call it"
            ),
            _ => format!(
                "`{name}` is private to {file}. Write `pub fn {name}` there, so that other files \
                 can call it"
            ),
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5005,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// E5005 for a call of `name`, a function or `Type::method`, that the current function may
    /// not call. A method of a trait impl has the level of its trait, which
    /// `check_static_method_call` checks when it finds the impl.
    pub(crate) fn refuse_a_call_of_a_private_function(
        &mut self,
        name: &str,
        at: &crate::syntax::Span,
    ) {
        let found = match top_level_path_sep(name) {
            Some(idx) => {
                let ty = name[..idx].split('<').next().unwrap_or_default();
                let method = name[idx + 2..].split('<').next().unwrap_or_default();
                let place = self
                    .env
                    .impls
                    .values()
                    .flatten()
                    .filter(|ib| ib.trait_name.is_none() && impl_type_name(&ib.target_type) == ty)
                    .flat_map(|ib| ib.methods.iter())
                    .find(|m| m.name.as_ref() == method)
                    .map(FunctionPlace::of);
                place.map(|p| (format!("{ty}::{method}"), method.to_string(), p))
            }
            None => {
                let base = name.split('<').next().unwrap_or_default();
                self.place_of_function(base, at)
                    .map(|p| (base.to_string(), base.to_string(), p))
            }
        };
        if let Some((shown, short, place)) = found {
            self.refuse_a_private_function(&shown, &short, &place, at);
        }
    }

    /// Whether the name at `at` may call a function at `place`: a `pub` function, one of its
    /// own file, or a `pkg` function of its own package. A name that a macro of another file
    /// wrote has the privileges of that file.
    pub(crate) fn may_call(&self, place: &FunctionPlace, at: &crate::syntax::Span) -> bool {
        if place.visibility == Visibility::Public {
            return true;
        }
        let (Some(theirs), Some(ours)) = (&place.file, &self.errors.file) else {
            return true;
        };
        let home = (at.expansion.checked_sub(1))
            .and_then(|i| self.env.macro_homes.get(ours)?.get(i as usize)?.as_ref());
        let ours = home.unwrap_or(ours);
        if theirs == ours {
            return true;
        }
        let package = place.package.as_ref();
        place.visibility == Visibility::Package
            && package.is_some()
            && package == self.env.file_packages.get(ours)
    }

    /// The file, package and visibility of the function, generic function or C function `name`.
    /// Every `extern` declaration of a C function names the same C symbol, so a C function has
    /// the place of a declaration that the name at `at` may call, when one exists. The order
    /// of the declarations is not fixed.
    pub(crate) fn place_of_function(
        &self,
        name: &str,
        at: &crate::syntax::Span,
    ) -> Option<FunctionPlace> {
        if let Some(f) = self.env.syntax_functions.get(name) {
            return Some(FunctionPlace::of(f));
        }
        if let Some((f, _)) = self.env.generic_functions.get(name) {
            return Some(FunctionPlace::of(f));
        }
        let mut first = None;
        for e in self.env.externs.iter().filter(|e| e.name.as_ref() == name) {
            let place = FunctionPlace {
                file: e.file.clone(),
                package: e.package.clone(),
                visibility: e.visibility,
            };
            if self.may_call(&place, at) {
                return Some(place);
            }
            first.get_or_insert(place);
        }
        first
    }

    /// E3074 for a call of `String::from_literal` whose argument is not a string literal or a
    /// name for one. The function reads its argument as a C string, and its call needs no
    /// `unsafe`, so no other pointer may reach it.
    ///
    /// `call` is the call after its check, and `ty` is the type that the check gave it. A call
    /// that found no function has the type `Unknown`, and an error of its own.
    pub(crate) fn check_from_literal_arg(&mut self, call: &Expr, ty: &Type) {
        let Expr::FunctionCall(fc) = call else {
            return;
        };
        if fc.name.as_ref() != STRING_FROM_LITERAL || *ty == Type::Unknown || self.speculating {
            return;
        }
        // A call with another number of arguments gets the error for the count.
        let [arg] = fc.args.as_slice() else {
            return;
        };
        if self.text_len(arg).is_some() {
            return;
        }
        let span = fc.span;
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3074,
            "the argument of `String::from_literal` must be a string literal, or a `let` \
             without `mut` whose value is a string literal. For another C string, call \
             `String::from_c_str` in `unsafe` code"
                .to_string(),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
        );
    }

    pub(crate) fn file_name(&self) -> String {
        self.errors
            .file
            .as_ref()
            .map(|f| f.to_string())
            .unwrap_or_default()
    }

    /// `panic(msg)` gets two more arguments: the file and the line of the call. `panic(msg, at)`
    /// gets the file and the line of the `Caller` `at` in their place. The code generators print
    /// them under the message.
    pub(crate) fn give_panic_its_place(&self, args: &mut Vec<Expr>, span: &crate::syntax::Span) {
        match args.len() {
            1 => {
                args.push(Expr::StringLiteral(crate::syntax::StringLiteralExpr::new(
                    self.file_name(),
                    *span,
                )));
                args.push(Expr::Number(crate::syntax::NumberExpr::new(
                    span.line.to_string(),
                    Some(ElementType::I32),
                    *span,
                )));
            }
            2 => {
                let at = args.pop().unwrap();
                let member = |base: Expr, name: &str| {
                    Expr::MemberAccess(crate::syntax::MemberAccessExpr::new(
                        Box::new(base),
                        name.into(),
                        *span,
                    ))
                };
                let location = member(at, "location");
                args.push(member(location.clone(), "file"));
                args.push(member(location, "line"));
            }
            _ => {}
        }
    }

    /// A call that leaves out a last parameter of type `Caller` gets the place of the call:
    /// `Caller { location : Location { file : "<file>", line : <line>, column : <column> } }`.
    /// `params` are the parameters after any receiver.
    pub(crate) fn fill_caller_arg(
        &self,
        params: &[Type],
        args: &mut Vec<Expr>,
        span: &crate::syntax::Span,
    ) -> bool {
        let wants = params.len() == args.len() + 1
            && matches!(params.last(), Some(Type::Struct(n, _)) if n.as_ref() == "Caller");
        if !wants {
            return false;
        }
        let file = self.file_name();
        let number = |n: usize| {
            Expr::Number(crate::syntax::NumberExpr::new(
                n.to_string(),
                Some(ElementType::I32),
                *span,
            ))
        };
        let location = Expr::StructInit(crate::syntax::StructInitExpr {
            name: "Location".into(),
            type_args: Vec::new(),
            fields: vec![
                (
                    "file".into(),
                    Expr::StringLiteral(crate::syntax::StringLiteralExpr::new(file, *span)),
                ),
                ("line".into(), number(span.line)),
                ("column".into(), number(span.column)),
            ],
            type_id: None,
            made_by_the_compiler: true,
            span: *span,
        });
        args.push(Expr::StructInit(crate::syntax::StructInitExpr {
            name: "Caller".into(),
            type_args: Vec::new(),
            fields: vec![("location".into(), location)],
            type_id: None,
            made_by_the_compiler: true,
            span: *span,
        }));
        true
    }

    /// Check a call's arguments against the callee's parameter list: the count first (E3010),
    /// then each argument's type against its parameter (E3003). A literal argument is refined to
    /// the parameter's type before the comparison, so `f(7)` fits an `i64` parameter. Every
    /// resolution path in `check_functioncall_expr` runs this same check, so it lives here once.
    pub(crate) fn check_call_args(
        &mut self,
        callee: &str,
        params: &[Type],
        args: &mut [Expr],
        arg_types: &[Type],
        span: &crate::syntax::Span,
    ) {
        if args.len() != params.len() {
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3010,
                    format!(
                        "Function '{}' expects {} arguments, got {}",
                        callee,
                        params.len(),
                        args.len()
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            return;
        }
        let bound = self.bind_extern_memories(callee, params, arg_types);
        let params = bound.as_deref().unwrap_or(params);
        for (i, param_ty) in params.iter().enumerate() {
            // `&mut a` passed as a raw pointer keeps no borrow of `a`.
            if Self::is_raw_pointer(param_ty) {
                self.borrow.drops.note_raw_pointer();
            }
            let arg_ty = self.refine_literal_arg(&mut args[i], param_ty, &arg_types[i]);
            // An `Unknown` argument already has its error, a use of a moved value say.
            if !self.is_assignable(param_ty, &arg_ty)
                && arg_ty != Type::Unknown
                && !self.speculating
            {
                // Two pointers to the same thing in different memories: say so, rather than
                // printing two types that differ only after `in`.
                if let (Type::Pointer(p_inner, p_place, _), Type::Pointer(a_inner, a_place, _)) =
                    (param_ty, &arg_ty)
                {
                    if !self
                        .transfer_cost_graph
                        .is_same_pointer_place(p_place, a_place)
                        && self.is_assignable(p_inner, a_inner)
                    {
                        let memory = |place: &Option<crate::syntax::Placement>| match place {
                            Some(p) => p.as_written(),
                            None => "host memory".to_string(),
                        };
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6029,
                            format!(
                                "argument {} of '{}' is a pointer into {}, but the parameter \
                                 wants a pointer into {}: a pointer is only passed where its \
                                 memory is expected",
                                i + 1,
                                callee,
                                memory(a_place),
                                memory(p_place),
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                        continue;
                    }
                }
                if self.refuse_untyped_closure_parameter(callee, i, param_ty, &arg_ty, span) {
                    continue;
                }
                let got = match (&args[i], &arg_ty, param_ty) {
                    (Expr::Identifier(id), Type::Struct(n, _), Type::Closure(..))
                        if n.starts_with("Closure_") =>
                    {
                        format!(
                            "the closure '{0}'. A closure in a variable needs `as`: \
                             `{0} as {param_ty}`",
                            id.name
                        )
                    }
                    _ => arg_ty.to_string(),
                };
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3003,
                    format!(
                        "Type mismatch in argument {} for function '{}'. Expected {}, got {}{}",
                        i + 1,
                        callee,
                        param_ty,
                        got,
                        Self::rank_note(param_ty, &arg_ty)
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
        }
    }

    /// E3003: a closure literal with a parameter that has no type cannot match a closure
    /// parameter, so say that the closure needs the type. Gives `true` when it reported.
    /// It stays silent when the parameter is not a closure with the same number of parameters.
    fn refuse_untyped_closure_parameter(
        &mut self,
        callee: &str,
        i: usize,
        param_ty: &Type,
        arg_ty: &Type,
        span: &crate::syntax::Span,
    ) -> bool {
        // A closure literal is a `Closure_N` struct, or a `Type::Closure` when the callee wrote
        // its parameter as a closure type such as `| i64 | -> i64`.
        let closure_params = match arg_ty {
            Type::Closure(params, _) => params,
            Type::Struct(closure, _) => match self.mono.closure_signatures.get(closure) {
                Some((params, _)) => params,
                None => return false,
            },
            _ => return false,
        };
        let Some(untyped) = closure_params.iter().position(|t| *t == Type::Unknown) else {
            return false;
        };
        // Only a parameter that takes a closure with as many parameters as this one is
        // fixed by giving the closure parameter a type. Other mismatches keep the usual error.
        let wanted = match param_ty {
            Type::Closure(args, _) if args.len() == closure_params.len() => args.get(untyped),
            Type::GenericInstance(inner, args)
                if matches!(&**inner, Type::Struct(n, _) if n.starts_with("Closure"))
                    && args.len() == closure_params.len() + 1 =>
            {
                args.get(untyped)
            }
            _ => None,
        };
        let Some(wanted) = wanted else {
            return false;
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3003,
            format!(
                "argument {} of '{}' is a closure whose parameter {} has no type. A closure \
                 parameter needs a type. Write parameter {} as `name : {}`",
                i + 1,
                callee,
                untyped + 1,
                untyped + 1,
                wanted
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
        true
    }

    /// E6003: a generic parameter that names no memory, `Tensor<T, [4]>`, matches a tensor in
    /// any memory, and the body then reads it as a tensor here. So it must not take a tensor in
    /// a memory that the active topology cannot see.
    fn refuse_an_unseen_tensor(
        &mut self,
        callee: &str,
        i: usize,
        param_ty: &Type,
        arg_ty: &Type,
        span: &crate::syntax::Span,
    ) {
        let (param, arg) = match (param_ty, arg_ty) {
            (Type::Borrow { inner: p, .. }, Type::Borrow { inner: a, .. }) => (&**p, &**a),
            pair => pair,
        };
        let (Type::Tensor(_, _, None), Some(place)) = (param, arg.placement()) else {
            return;
        };
        let here = self.active_topology.clone();
        if self.speculating
            || self
                .transfer_cost_graph
                .is_type_accessible(&here, &here, arg)
        {
            return;
        }
        let memory = self.transfer_cost_graph.placement_space(place).name();
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E6003,
            format!(
                "argument {} of '{callee}' is a tensor in {memory}, and {} cannot see {memory}. \
                 The parameter type {param_ty} names no memory, so '{callee}' reads the tensor \
                 on {}. Transfer the tensor first, or write its memory in the parameter type",
                i + 1,
                here.display_name(),
                here.display_name(),
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Refuse a call whose mapping leaves one of the callee's type parameters unbound (E3016,
    /// once per parameter). Left alone, the parameter travels into the instance's symbol name
    /// as its bare letter and `sizeof<T>()` in the body folds to a default. Const and topology
    /// parameters bind through their own bookkeeping and are not looked at here.
    pub(crate) fn require_type_params_bound(
        &mut self,
        callee: &str,
        generics: &[decl::GenericParam],
        mapping: &HashMap<crate::symbol::Symbol, Type>,
        span: &crate::syntax::Span,
    ) -> bool {
        let mut all_bound = true;
        for param in generics {
            let decl::GenericParam::Type { name, bounds } = param else {
                continue;
            };
            if bounds.iter().any(|b| b.trait_name.as_ref() == "Topology") {
                continue;
            }
            // A dimension parameter (`<N>` in `Tensor<f32, [N]>`) binds to its extent as a
            // `Type::Generic` holding the name or literal, so presence is all that is asked.
            if mapping.contains_key(name) {
                continue;
            }
            all_bound = false;
            if !self.speculating {
                let message = if bounds.iter().any(|b| b.trait_name.as_ref() == "Memory") {
                    format!(
                        "Memory parameter '{name}' of '{callee}' is not determined by this call: \
                         only a tensor argument of type `Tensor<_, _, Memory::{name}>` gives it \
                         a memory"
                    )
                } else {
                    format!(
                        "Type parameter '{}' of '{}' is not determined by this call: no argument \
                         or declared result type binds it. Spell it out as a type argument, or \
                         give the result a type.",
                        name, callee
                    )
                };
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3016,
                    message,
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
        }
        all_bound
    }

    /// Fold a call to a comptime lambda, or refuse it.
    ///
    /// A comptime lambda is a function that runs while compiling, so every call has to work
    /// out to a value: with all its calls folded the lambda itself is unused and goes away,
    /// which is what keeps a `comptime` block from leaving anything behind. A call it cannot
    /// fold -- an argument only known at run time, say -- has nowhere to go and is refused.
    /// That is stricter than a C++ `constexpr`, which would fall back to a run-time call.
    /// `ty` is the call's type, which the folded value takes.
    pub(crate) fn fold_comptime_lambda_call(
        &mut self,
        expr: &mut Expr,
        span: &crate::syntax::Span,
        ty: &Type,
    ) {
        let Expr::FunctionCall(call) = expr else {
            return;
        };
        if !Self::is_closure_body(call.name.as_ref()) {
            if self
                .callee_body(call.name.as_ref())
                .is_some_and(Self::is_comptime_fn)
            {
                self.fold_comptime_fn_call(expr, span);
            }
            return;
        }
        if !self.callee_is_comptime(call.name.as_ref()) {
            return;
        }
        // The enclosing comptime interpreter must observe the call before it is replaced with a
        // constant. Folding it here erases a captured write from that outer observation.
        if self.consteval.comptime_depth > 0 {
            return;
        }
        let folded = self
            .eval_with_known_values(expr)
            .and_then(|value| Self::value_to_expr(&value, span));
        match folded {
            // Left bare, a number literal is an `i32`.
            Some(mut constant) => {
                Self::give_numbers_the_type(&mut constant, ty);
                *expr = constant
            }
            None => {
                if !self.speculating {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3033,
                        "this call to a `comptime` lambda cannot be evaluated: a comptime \
                         lambda runs while compiling, so every argument has to be known then, \
                         and every assert in it has to hold"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
        }
    }

    /// Fold a call to a comptime function, or refuse it, as a comptime lambda's call is.
    ///
    /// The call runs in the `comptime` interpreter, so the function's body can use what a
    /// `comptime` block can: byte buffers made from string literals, among them.
    fn fold_comptime_fn_call(&mut self, expr: &mut Expr, span: &crate::syntax::Span) {
        // The enclosing comptime interpreter must observe the call before it is replaced.
        if self.consteval.comptime_depth > 0 {
            return;
        }
        let (ret_ty, takes_params) = match &*expr {
            Expr::FunctionCall(call) => match self.callee_body(call.name.as_ref()) {
                Some(func) => (Some(func.return_type.clone()), !func.params.is_empty()),
                None => (None, true),
            },
            _ => (None, true),
        };
        let before = self.consteval_snapshot();
        let observed = self.observe_comptime_block(&[], Some(&*expr), &before);
        let outcome = &observed.outcome;
        // Without parameters, the function's block reported these already.
        if takes_params {
            let failed: Vec<_> = observed
                .check_problems
                .iter()
                .filter(|problem| problem.kind == ComptimeCheckProblemKind::Fails)
                .collect();
            if !failed.is_empty() {
                for problem in failed {
                    self.report_comptime_check_failure(problem);
                }
                return;
            }
            if let Some(loop_span) = observed.loop_limit_reached_at {
                self.report_comptime_loop_limit(&loop_span);
                return;
            }
            if observed.call_limit_reached {
                self.report_comptime_call_limit(span);
                return;
            }
        }
        let folded = (observed.escaping_write.is_none()
            && observed.check_problems.is_empty()
            && !observed.call_depth_exceeded
            && !observed.call_limit_reached
            && !outcome.requires_refusal
            && outcome.support.is_supported())
        .then_some(outcome.value.concrete.as_ref())
        .flatten()
        .and_then(|value| Self::value_to_expr(value, span));
        match folded {
            Some(mut constant) => {
                // The literal takes the function's return type. Left bare it is an `i32`.
                if let Some(ty) = &ret_ty {
                    Self::give_numbers_the_type(&mut constant, ty);
                }
                *expr = constant;
            }
            // Without parameters the function's block was worked out where it is written, and
            // a failure was reported there.
            None => {
                if !self.speculating && takes_params {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3033,
                        "this call to a `comptime` function cannot be evaluated: it runs \
                         while compiling, so every argument has to be known then"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
        }
    }

    /// Whether a function is a comptime function: its whole body is `return comptime { .. };`.
    /// It runs only while compiling, so every call folds and the function is never emitted.
    pub fn is_comptime_fn(func: &Function) -> bool {
        !Self::is_closure_body(func.name.as_ref())
            && matches!(func.body.as_slice(),
                [Statement::Return(r)] if matches!(&r.expr, Some(Expr::ComptimeBlock(_))))
    }

    /// Whether a function is the generated body of a comptime lambda.
    pub fn is_comptime_lambda_body(func: &Function) -> bool {
        Self::is_closure_body(func.name.as_ref())
            && func.body.iter().any(|stmt| match stmt {
                Statement::Return(r) => matches!(&r.expr, Some(Expr::ComptimeBlock(_))),
                Statement::ExprStmt(e) => matches!(&e.expr, Expr::ComptimeBlock(_)),
                _ => false,
            })
    }

    /// Whether a generated closure body is a `comptime` one.
    fn callee_is_comptime(&self, name: &str) -> bool {
        let Some(func) = self.comptime_closure_body(name) else {
            return false;
        };
        func.body.iter().any(|stmt| match stmt {
            Statement::Return(r) => {
                matches!(&r.expr, Some(Expr::ComptimeBlock(_)))
            }
            Statement::ExprStmt(e) => matches!(&e.expr, Expr::ComptimeBlock(_)),
            _ => false,
        })
    }

    /// `Tensor<f32>([R * C])` in an instance of `<const R, const C>` reads `[2 * 3]`. Each extent
    /// that works out is written as the number, checked like one written there, since the code
    /// generators take only a number as a static extent.
    fn fold_shape_args(&mut self, args: &mut [Expr]) {
        if matches!(args, [Expr::Array(arr)] if arr.initializer_shape().is_some()) {
            return;
        }
        let dims: &mut [Expr] = match args {
            [Expr::Array(arr)] => &mut arr.elements,
            _ => args,
        };
        for d in dims {
            if let Some(v) = self.extent_value(d) {
                *d = Expr::Number(NumberExpr {
                    written: None,
                    value: v.to_string().into(),
                    ty: None,
                    span: d.span(),
                });
                self.check_expr_type_flag(d, false);
            }
        }
    }

    /// Reduce each constant generic argument to the number it works out to.
    ///
    /// `countdown<N - 1>()` inside `countdown<3>` has to become `countdown<2>`, not
    /// `countdown<3 - 1>`. The instance is named after its arguments, so an unfolded one
    /// names a different instance every time round and the recursion never meets a base
    /// case -- it took the compiler's stack down rather than terminating.
    ///
    /// An argument the evaluator cannot work out is left as written, which is what it did
    /// before this. A module `const` is worked out too: `fill<N>()`, where a name parses as a
    /// type, becomes `fill<4>()`, and the extents of a type argument are folded.
    fn fold_const_generic_args(&mut self, args: &mut [Type]) {
        for arg in args.iter_mut() {
            if let Type::Struct(name, None) = arg {
                if !self.env.structs.contains_key(name) && !self.env.enums.contains_key(name) {
                    if let Some(v) = self.const_int(name) {
                        *arg =
                            Type::Const(crate::syntax::ConstArg::new(Expr::Number(NumberExpr {
                                written: None,
                                value: v.to_string().into(),
                                ty: None,
                                span: Span::default(),
                            })));
                    }
                }
                continue;
            }
            let Type::Const(expr) = arg else {
                self.fold_extents(arg);
                continue;
            };
            if matches!(&**expr, Expr::Number(_)) {
                continue;
            }
            let mut env = self.consteval_values_for(expr);
            self.add_const_ints(expr, &mut env);
            let Some(value) = self.eval_expr(expr, &env).and_then(|v| match v {
                Value::Int(i) => Some(i.to_string()),
                Value::Number(n) if n.fract() == 0.0 => Some((n as i64).to_string()),
                _ => None,
            }) else {
                continue;
            };
            **expr = Expr::Number(NumberExpr {
                written: None,
                value: value.into(),
                ty: None,
                span: Span::default(),
            });
        }
    }

    /// A sentence that names the import a common standard type needs, or an empty string when
    /// the type is not in the table or the program defines a type with that name.
    pub(crate) fn missing_import_hint(&self, type_name: &str) -> String {
        let defined =
            self.env.structs.contains_key(type_name) || self.env.enums.contains_key(type_name);
        match standard_type_module(type_name) {
            Some(module) if !defined => format!(
                " '{}' is in '{}'. Add `import {};`.",
                type_name, module, module
            ),
            _ => String::new(),
        }
    }

    /// Resolve and instantiate a `Struct::method(...)` static call (an inherent-impl method
    /// named through its type). Parses any explicit type args on the struct or method, finds the
    /// matching `_inherent` impl method, deduces what those left open from the arguments and
    /// from the type declared for the result, instantiates it, checks the arguments against the
    /// instance, rewrites `name` to the mangled instance and checks that instance once. Returns
    /// the instance return type, or `Unknown` after an undefined-method error or when a type
    /// parameter is left unbound. Split out of `check_functioncall_expr`.
    fn check_static_method_call(
        &mut self,
        resolved_name: &crate::symbol::Symbol,
        name: &mut crate::symbol::Symbol,
        args: &mut [Expr],
        arg_types: &[Type],
        span: &crate::syntax::Span,
    ) -> Type {
        // The first `::` outside `<..>`: `Vec<Tensor<f32, [4], Memory::W>>::new` names `new`.
        let idx = top_level_path_sep(resolved_name).expect("caller guards on `::`");
        let mut struct_name = resolved_name[..idx].to_string();
        let mut method_name = resolved_name[idx + 2..].to_string();
        let mut explicit_ty_str = String::new();

        if let Some(lt) = struct_name.find('<') {
            if struct_name.ends_with('>') {
                explicit_ty_str = struct_name[lt + 1..struct_name.len() - 1].to_string();
                struct_name = struct_name[..lt].to_string();
            }
        }

        if let Some(lt) = method_name.find('<') {
            if method_name.ends_with('>') {
                let method_ty_str = method_name[lt + 1..method_name.len() - 1].to_string();
                if explicit_ty_str.is_empty() {
                    explicit_ty_str = method_ty_str;
                } else {
                    explicit_ty_str = format!("{}, {}", explicit_ty_str, method_ty_str);
                }
                method_name = method_name[..lt].to_string();
            }
        }

        // `Trait::method(&x)`: the trait chooses the impl, and the first argument's type is the
        // type that impl is for. This is how a call picks between two traits' same-named methods.
        let mut only_trait: Option<String> = None;
        if self.env.traits.contains_key(struct_name.as_str()) {
            let self_ty = arg_types.first().map(|t| match t {
                Type::Borrow { inner, .. } | Type::Ref(inner, _) => inner.as_ref(),
                other => other,
            });
            let self_name = match self_ty {
                Some(Type::Struct(n, _) | Type::Enum(n, _)) => Some(n.to_string()),
                Some(Type::GenericInstance(inner, _)) => match inner.as_ref() {
                    Type::Struct(n, _) | Type::Enum(n, _) => Some(n.to_string()),
                    _ => None,
                },
                Some(Type::Scalar(el)) => Some(el.to_string()),
                _ => None,
            };
            let Some(self_name) = self_name else {
                if !self.speculating {
                    self.errors.push(format!(
                        "'{}' needs the value whose '{}' impl it calls as its first argument.",
                        resolved_name, struct_name
                    ));
                }
                return Type::Unknown;
            };
            only_trait = Some(std::mem::replace(&mut struct_name, self_name));
        }

        let mut found_generic_func = None;
        // The impl block's parameters and the method's own: every one has to end up bound.
        let mut found_generics: Vec<decl::GenericParam> = Vec::new();
        let mut found_mapping: HashMap<crate::symbol::Symbol, Type> = HashMap::new();

        // Every impl block that targets the named type and has the method: the inherent one
        // and each trait's. A scalar target (`impl u64 { .. }`, `impl Default for i32`) is
        // matched by its spelling, which a name-only match over structs and enums never was.
        let target_matches = |ib: &decl::ImplBlock| -> bool {
            match &ib.target_type {
                Type::Struct(n, _) | Type::Enum(n, _) | Type::Generic(n, _) => *struct_name == **n,
                Type::GenericInstance(inner, _) => match &**inner {
                    Type::Struct(n, _) | Type::Enum(n, _) => *struct_name == **n,
                    _ => false,
                },
                Type::Scalar(el) => struct_name == el.to_string(),
                _ => false,
            }
        };
        let mut inherent: Vec<&decl::ImplBlock> = Vec::new();
        let mut from_traits: Vec<(&crate::symbol::Symbol, &decl::ImplBlock)> = Vec::new();
        for (trait_key, impl_blocks) in self.env.impls.iter() {
            if only_trait.as_ref().is_some_and(|t| t != trait_key.as_ref()) {
                continue;
            }
            for ib in impl_blocks {
                if !target_matches(ib)
                    || !ib
                        .methods
                        .iter()
                        .any(|m| m.name == method_name.as_str().into())
                {
                    continue;
                }
                if trait_key.as_ref() == "_inherent" {
                    inherent.push(ib);
                } else {
                    from_traits.push((trait_key, ib));
                }
            }
        }
        // An inherent method shadows a trait's, as in Rust. Two traits' is a refusal rather
        // than a choice: the impls live in a hash map, and which one a call reached used to
        // change between runs of the compiler.
        // Kept before narrowing, so a call that no impl accepts can still name them all.
        let candidate_impls = from_traits.clone();
        // Several traits supplying this method name is not yet an ambiguity: the arguments
        // usually say which one is meant. Rust settles `i64::from(x)` the same way -- it does not
        // choose between impls at all, it infers the argument's type and then exactly one impl
        // applies. An untyped integer literal is already `i32` by the time it reaches here, which
        // is Rust's integer fallback arriving by a different route.
        if inherent.is_empty() && from_traits.len() > 1 {
            from_traits.retain(|(_, ib)| {
                ib.methods
                    .iter()
                    .find(|m| m.name == method_name.as_str().into())
                    .is_some_and(|m| params_accept(m, arg_types))
            });
        }
        // The trait and its arguments belong in the instantiated name for the same reason they
        // belong in instance dispatch's: `impl MyFrom<i32> for i64` and `impl MyFrom<u8> for i64`
        // are both `i64::my_from` without them, and whichever is instantiated first answers for
        // both. Empty for an inherent impl, which cannot collide.
        let chosen: Option<&decl::ImplBlock> = if let Some(ib) = inherent.first() {
            Some(ib)
        } else if from_traits.len() > 1 {
            // Still more than one after the arguments have had their say: two traits whose
            // methods take the same types. Nothing at the call can decide, so refuse.
            if !self.speculating {
                let mut names: Vec<String> = from_traits
                    .iter()
                    .map(|(t, ib)| impl_display(t, ib))
                    .collect();
                names.sort();
                let mut traits: Vec<&str> = from_traits.iter().map(|(t, _)| t.as_ref()).collect();
                traits.sort();
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3035,
                    format!(
                        "Method '{}' on '{}' is defined by more than one impl ({}); name the \
                         trait to choose one, as in '{}::{}(..)'",
                        method_name,
                        struct_name,
                        names.join(", "),
                        traits[0],
                        method_name
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            return Type::Unknown;
        } else if from_traits.is_empty() && !candidate_impls.is_empty() {
            // Every candidate was ruled out by the arguments. Name what IS implemented rather
            // than reporting an ambiguity, which is not what went wrong: the same shape in Rust
            // reports the bound that failed and lists the impls that exist.
            if !self.speculating {
                let mut names: Vec<String> = candidate_impls
                    .iter()
                    .map(|(t, ib)| impl_display(t, ib))
                    .collect();
                names.sort();
                let got: Vec<String> = arg_types.iter().map(|a| a.to_string()).collect();
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3036,
                    format!(
                        "No impl of '{}' on '{}' takes ({}); '{}' implements {}",
                        method_name,
                        struct_name,
                        got.join(", "),
                        struct_name,
                        names.join(", ")
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            return Type::Unknown;
        } else {
            from_traits.first().map(|(_, ib)| *ib)
        };
        // `Trait::method(&x)` names the trait, and the name has its own check.
        let from_a_trait = from_traits.first().filter(|_| inherent.is_empty());
        let shown = format!("{struct_name}::{method_name}");
        if let (Some((t, _)), None) = (from_a_trait, &only_trait) {
            self.refuse_a_private_trait_method(&shown, t, span);
        }
        if let Some((_, ib)) = from_a_trait {
            let how = ImplUse::Method(&shown);
            self.refuse_a_pkg_impl(ib, &ib.target_type, how, span);
        }
        // Computed here, while both lists are still in scope: an inherent impl cannot collide, so
        // it keeps the bare `Type::method` spelling it has always had.
        let chosen_seg = if inherent.is_empty() {
            from_traits
                .first()
                .map(|(tr, ib)| {
                    let seg = crate::syntax::types::trait_segment(Some(*tr), &ib.trait_args);
                    // A trait with no arguments adds nothing to the name, so `A::f` and `B::f`
                    // on one type would both be `i32::f`. A trait-qualified call names the trait.
                    if seg.is_empty() && only_trait.is_some() {
                        format!("{}$", tr)
                    } else {
                        seg
                    }
                })
                .unwrap_or_default()
        } else {
            String::new()
        };
        if let Some(ib) = chosen {
            for m in &ib.methods {
                if m.name == method_name.as_str().into() {
                    found_generic_func = Some(m.clone());
                    // A method's own list repeats the impl block's parameters, so
                    // take each name once or an unbound one is reported twice.
                    found_generics = ib.generics.clone();
                    for g in &m.generics {
                        if !found_generics.iter().any(|f| f.name() == g.name()) {
                            found_generics.push(g.clone());
                        }
                    }
                    if !explicit_ty_str.is_empty() {
                        let mut explicit_args = Vec::new();
                        let mut depth = 0;
                        let mut current = String::new();
                        for c in explicit_ty_str.chars() {
                            if c == '<' {
                                depth += 1;
                                current.push(c);
                            } else if c == '>' {
                                depth -= 1;
                                current.push(c);
                            } else if c == ',' && depth == 0 {
                                explicit_args.push(self.parse_ty_str(&current));
                                current.clear();
                            } else {
                                current.push(c);
                            }
                        }
                        if !current.trim().is_empty() {
                            explicit_args.push(self.parse_ty_str(&current));
                        }

                        for (i, parsed_ty) in explicit_args.into_iter().enumerate() {
                            if i < ib.generics.len() {
                                found_mapping.insert(ib.generics[i].name().into(), parsed_ty);
                            }
                        }
                    }
                    break;
                }
            }
        }

        if let Some(generic_func) = found_generic_func {
            // `Type::method(..)` calling an `unsafe fn` needs an unsafe context too.
            if generic_func.is_unsafe && self.unsafe_is_missing() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E5001,
                    format!(
                        "Call to unsafe function '{}' is unsafe and requires unsafe \
                         function or block",
                        resolved_name
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            // Whatever the explicit type arguments left open, the arguments may fix, the way a
            // generic free function's call does: `Holder::make(7i32)` binds `T` without `<i32>`.
            // Walk only as far as both lists reach; a count mismatch is reported below.
            for ((_, param_ty), arg_ty) in generic_func.params.iter().zip(arg_types.iter()) {
                self.unify_types(param_ty, arg_ty, &mut found_mapping);
            }
            // What the arguments leave open, the type declared for the result may still fix:
            // `let v : Vec<i32> = Vec::new();` binds `T` from the annotation, as a generic
            // free function's call already does.
            if let Some(expected) = self.expected_type.clone() {
                let _ = self.unify_types(&generic_func.return_type, &expected, &mut found_mapping);
            }
            if !self.require_type_params_bound(
                resolved_name.as_ref(),
                &found_generics,
                &found_mapping,
                span,
            ) {
                return Type::Unknown;
            }
            if let Some(ib) = chosen {
                self.refuse_pkg_impls_for_impl_bounds(ib, &found_mapping, &shown, span);
            }

            let mut modified_func = generic_func.clone();
            modified_func.name = format!("{}::{}{}", struct_name, chosen_seg, method_name).into();
            modified_func.generics = instance_generics(&found_generics, &found_mapping);

            let inst_func = self.instantiate_function(
                &modified_func,
                &found_mapping,
                &std::collections::HashMap::new(),
            );
            let Some(mut inst_func) = inst_func else {
                return Type::Unknown;
            };
            let inst_ret = inst_func.return_type.clone();
            let inst_name = inst_func.name.clone();
            let inst_params: Vec<Type> = inst_func.params.iter().map(|(_, t)| t.clone()).collect();

            *name = inst_name.clone();
            self.record_call_edge(inst_name.as_ref(), span);
            self.check_call_args(resolved_name.as_ref(), &inst_params, args, arg_types, span);

            if !self.env.functions.contains_key(inst_name.as_ref())
                && !self.mono.functions.iter().any(|(f, _)| f.name == inst_name)
                && self.mono.being_checked.insert(inst_name.clone())
            {
                let saved_edge = self.seam.lowering_edge.take();
                self.check_instance(&generic_func, &mut inst_func, &found_mapping);
                self.seam.lowering_edge = saved_edge;
                self.mono.being_checked.remove(&inst_name);
                self.mono.static_method_instances.insert(inst_name.clone());
                self.summarize_instance(&inst_func, false);
                self.mono.functions.push((inst_func, 0));
            }
            // The check needs the instance, which has the `requires` of the method.
            self.check_call_requires(inst_name.as_ref(), resolved_name.as_ref(), args, span);

            inst_ret
        } else {
            if !self.speculating {
                match &only_trait {
                    Some(t) => self.errors.push(format!(
                        "'{}' has no impl of '{}' with a method '{}'.",
                        struct_name, t, method_name
                    )),
                    None => self.errors.push(format!(
                        "Undefined static method '{}'.{}",
                        resolved_name,
                        self.missing_import_hint(&struct_name)
                    )),
                }
            }
            Type::Unknown
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn instantiate_generic_function_call(
        &mut self,
        generic_func: &Function,
        origin_hash: u64,
        resolved_name: &str,
        name: &mut crate::symbol::Symbol,
        args: &mut [Expr],
        arg_types: &[Type],
        explicit_generic_args: &[Type],
        span: &crate::syntax::Span,
    ) -> Option<Type> {
        // A recursion through the generic arguments themselves makes a fresh instance every
        // time round, each checked inside the last. Stop, and say so, rather than running
        // out of stack.
        if self.mono.instantiation_depth >= crate::hir::check_state::MAX_INSTANTIATION_DEPTH {
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3032,
                    format!(
                        "instantiating '{}' went more than {} generic calls deep and was \
                         stopped. A recursive generic whose base case is never reached is the \
                         usual cause.",
                        resolved_name,
                        crate::hir::check_state::MAX_INSTANTIATION_DEPTH
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            return None;
        }
        self.mono.instantiation_depth += 1;
        let result = self.instantiate_generic_function_call_inner(
            generic_func,
            origin_hash,
            resolved_name,
            name,
            args,
            arg_types,
            explicit_generic_args,
            span,
        );
        self.mono.instantiation_depth -= 1;
        result
    }

    /// A parameter whose type the generic types already fix, `n : i64` or `p : *const T` once
    /// `T` is known, takes what a call to a plain function takes there: a literal of that type,
    /// or a `*mut` for a `*const`.
    fn accepts_like_a_plain_call(
        &mut self,
        param_ty: &Type,
        mapping: &HashMap<crate::symbol::Symbol, Type>,
        arg: &mut Expr,
        arg_ty: &Type,
    ) -> bool {
        let param_ty = param_ty.substitute(mapping);
        if param_ty.has_generic_params() {
            return false;
        }
        let arg_ty = self.refine_literal_arg(arg, &param_ty, arg_ty);
        self.is_assignable(&param_ty, &arg_ty)
    }

    #[allow(clippy::too_many_arguments)]
    fn instantiate_generic_function_call_inner(
        &mut self,
        generic_func: &Function,
        origin_hash: u64,
        resolved_name: &str,
        name: &mut crate::symbol::Symbol,
        args: &mut [Expr],
        arg_types: &[Type],
        explicit_generic_args: &[Type],
        span: &crate::syntax::Span,
    ) -> Option<Type> {
        let mut mapping: std::collections::HashMap<crate::symbol::Symbol, Type> = HashMap::new();
        let mut success = true;
        // Topology generic parameters (`<D: Topology>`): make `unify_types` bind a
        // `Pinned<_, D>` param's topology to the argument's concrete topology.
        self.mono.pending_topo_vars = generic_func
            .generics
            .iter()
            .filter_map(|g| match g {
                decl::GenericParam::Type { name, bounds }
                    if bounds.iter().any(|b| b.trait_name.as_ref() == "Topology") =>
                {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();
        self.mono.pending_topo_bindings.clear();
        self.mono.pending_memory_vars = generic_func
            .generics
            .iter()
            .filter_map(|g| match g {
                decl::GenericParam::Type { name, bounds }
                    if bounds.iter().any(|b| b.trait_name.as_ref() == "Memory") =>
                {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();
        if args.len() != generic_func.params.len() {
            if !self.speculating {
                self.errors.push(format!(
                    "Generic function '{}' expects {} arguments, got {}",
                    resolved_name,
                    generic_func.params.len(),
                    args.len()
                ));
            }
            success = false;
        } else {
            for (i, param) in generic_func.generics.iter().enumerate() {
                if i < explicit_generic_args.len() {
                    let written = self
                        .transfer_cost_graph
                        .with_complete_placements(&explicit_generic_args[i]);
                    mapping.insert(param.name().into(), written.into_owned());
                }
            }
            // Which argument first bound each generic name, so a later conflict can say where
            // the binding came from. Names the call spelled out explicitly stay out of the map,
            // because no argument bound them.
            let explicit: Vec<crate::symbol::Symbol> = mapping.keys().cloned().collect();
            let mut bound_by: HashMap<crate::symbol::Symbol, usize> = HashMap::new();
            for (i, arg) in args.iter_mut().enumerate() {
                let param_ty = &generic_func.params[i].1;
                let mut arg_ty = self
                    .closure_literal_as(arg, param_ty)
                    .unwrap_or_else(|| arg_types[i].clone());
                // A `&mut` can stand for a `&`, as in a call of a function that is not generic:
                // `atomic_fetch_add_u32(t, ..)` with `t : &mut Tensor<..>`.
                if let (
                    Type::Borrow { is_mut: false, .. },
                    Type::Borrow {
                        is_mut: is_mut @ true,
                        ..
                    },
                ) = (param_ty, &mut arg_ty)
                {
                    *is_mut = false;
                }
                let unified = self.unify_types(param_ty, &arg_ty, &mut mapping);
                if unified {
                    self.refuse_an_unseen_tensor(name, i, param_ty, &arg_ty, span);
                }
                if !unified && !self.accepts_like_a_plain_call(param_ty, &mapping, arg, &arg_ty) {
                    if !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3003,
                            format!(
                                "Failed to deduce types for generic function '{}': Expected {}, got {}{}{}",
                                name,
                                param_ty,
                                arg_ty,
                                self.const_extent_note(param_ty, &arg_ty),
                                Self::dim_conflict_note(param_ty, &arg_ty, &mapping, &bound_by, i + 1)
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                    success = false;
                } else {
                    for bound_name in mapping.keys() {
                        if !bound_by.contains_key(bound_name) && !explicit.contains(bound_name) {
                            bound_by.insert(bound_name.clone(), i + 1);
                        }
                    }
                }
            }
            // Deduce return-only variables (a topology `D` in `-> Pinned<T, D>`, or a
            // return-only type generic) from the call's expected type, if known. Best-effort:
            // the return-type unify binds topology variables into `pending_topo_bindings`
            // (via the `Pinned` arm) and type generics into `mapping`.
            if let Some(expected) = self.expected_type.clone() {
                let ret_ty = generic_func.return_type.clone();
                let _ = self.unify_types(&ret_ty, &expected, &mut mapping);
            }
            // `on Topology::D` with no argument that binds `D` runs where it is called.
            if let Topology::Custom(d, None) = &generic_func.topology {
                if self.mono.pending_topo_vars.contains(d)
                    && !self.mono.pending_topo_bindings.contains_key(d)
                {
                    self.mono
                        .pending_topo_bindings
                        .insert(d.clone(), self.active_topology.clone());
                }
            }
        }
        self.mono.pending_memory_vars.clear();

        if success
            && !self.require_type_params_bound(
                resolved_name,
                &generic_func.generics,
                &mapping,
                span,
            )
        {
            success = false;
        }

        if success {
            for param in &generic_func.generics {
                let g_name = param.name();
                let bounds = match param {
                    decl::GenericParam::Type { bounds, .. } => bounds.clone(),
                    _ => Vec::new(),
                };
                // Every bound has to hold, and every failing one is reported: told about
                // only the first, a caller fixes it and is handed the next.
                // A memory is not a type, so `Memory` is a kind rather than a trait to check.
                for bound in bounds
                    .into_iter()
                    .filter(|b| b.trait_name.as_ref() != "Memory")
                {
                    if let Some(concrete_ty) = mapping.get(g_name).cloned() {
                        let bound = self.substitute_bound(&bound, &mapping);
                        if !self.bound_holds(&bound, &concrete_ty) {
                            if !self.speculating {
                                // For `Send` and `Sync`, say which field is the reason.
                                let why = self
                                    .env
                                    .thread_trait(&bound.trait_name)
                                    .and_then(|which| {
                                        self.why_not_thread_trait(&concrete_ty, which)
                                    })
                                    .map(|why| format!(": {why}"))
                                    .unwrap_or_default();
                                let bound_shown = self.env.display_bound(&bound);
                                self.errors.push(format!(
                                    "Type '{}' does not implement trait '{}' required by parameter '{}'{}",
                                    concrete_ty, bound_shown, g_name, why
                                ));
                            }
                            success = false;
                        } else if self.trait_has_a_pkg_impl(&bound.trait_name) {
                            if let Some(ib) = self.impl_for_bound(&bound, &concrete_ty) {
                                let how = ImplUse::Bound(&generic_func.name);
                                self.refuse_a_pkg_impl(ib, &concrete_ty, how, span);
                            }
                        }
                    }
                }
            }
        }

        if success {
            let params: Vec<&Type> = generic_func.params.iter().map(|(_, t)| t).collect();
            success = self.resolve_projections_for(
                resolved_name,
                &params,
                &generic_func.return_type,
                &mut mapping,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }

        if success {
            let topo_mapping = std::mem::take(&mut self.mono.pending_topo_bindings);
            self.mono.pending_topo_vars.clear();

            // Discharge `where Reachable<A, B>` now that the topology variables are bound:
            // a transfer path from A's memory to B's must exist in the cost graph.
            let is_param = |t: &Topology| matches!(t, Topology::Custom(n, None) if generic_func.is_topology_param(n));
            for (a, b) in &generic_func.where_transfers {
                // A clause with no parameter was checked at the declaration, and so was a
                // clause that names no topology.
                if !is_param(&a.topology) && !is_param(&b.topology)
                    || [a, b]
                        .iter()
                        .any(|t| self.where_reachable_problem(generic_func, t).is_some())
                {
                    continue;
                }
                let ta = Self::substitute_topology(a.topology.clone(), &topo_mapping);
                let tb = Self::substitute_topology(b.topology.clone(), &topo_mapping);
                // A parameter that the call does not bind cannot be checked.
                if is_param(&ta) || is_param(&tb) {
                    continue;
                }
                let ma = self.transfer_cost_graph.default_memory_for(&ta);
                let mb = self.transfer_cost_graph.default_memory_for(&tb);
                if self.transfer_cost_graph.transfer_path(&ma, &mb).is_none() {
                    if !self.speculating {
                        self.errors.push(format!(
                            "unsatisfied `where Reachable<{}, {}>` in call to '{}': no transfer \
                             path from {} to {}",
                            a,
                            b,
                            name,
                            ta.display_name(),
                            tb.display_name()
                        ));
                    }
                    return None;
                }
            }

            let mut inst_func = self.instantiate_function(generic_func, &mapping, &topo_mapping)?;
            let inst_ret = inst_func.return_type.clone();
            let inst_name = inst_func.name.clone();

            *name = inst_name.clone();
            self.record_call_edge(inst_name.as_ref(), span);

            // The instance carries the placement, not the template: a generic bound to a device is
            // a device function for every argument it is instantiated with. The two concrete call
            // paths check this and this one must too -- the call site names the template, so it
            // never reaches the `mono.functions` arm that would have caught it, and without this
            // an `on Topology::..` on a generic was accepted from anywhere.
            if !inst_func.topology.same_device(&self.active_topology) && !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6001,
                    format!(
                        "Type error: Function '{}' requires topology '{}', but is called from '{}'",
                        generic_func.name,
                        inst_func.topology.display_name(),
                        self.active_topology.display_name()
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }

            if !self.env.functions.contains_key(inst_name.as_ref())
                && !self.mono.functions.iter().any(|(f, _)| f.name == inst_name)
                && self.mono.being_checked.insert(inst_name.clone())
            {
                // `check_function` checks the body in a borrow table of its own (#268).
                // An instantiated generic is ordinary code even when the call site sits in
                // a transfer lowering; the raw:: primitives must not resolve inside it.
                let saved_edge = self.seam.lowering_edge.take();
                self.check_instance(generic_func, &mut inst_func, &mapping);
                self.seam.lowering_edge = saved_edge;
                self.mono.being_checked.remove(&inst_name);
                self.summarize_instance(&inst_func, true);
                self.mono.functions.push((inst_func, origin_hash));
            }
            Some(inst_ret)
        } else {
            None
        }
    }

    fn deref_number_operand_unless_borrow(arg: &mut Expr, ty: &Type) -> Option<Type> {
        if matches!(arg, Expr::Borrow(_)) {
            return None;
        }
        Self::deref_number_operand(arg, ty)
    }

    /// Get a `print` operand ready for code generation.
    ///
    /// A reference to a number prints the number, as in Rust: `x` becomes `*x`. A written
    /// A `{:.N}` in a format string prints a float with `N` decimals, so its value must be an
    /// `f32` or an `f64`.
    pub(crate) fn check_print_precision_operand(&mut self, arg: &Expr, ty: &Type) {
        if matches!(
            ty,
            Type::Scalar(ElementType::F32 | ElementType::F64) | Type::Unknown
        ) {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3004,
            format!(
                "Type mismatch in a format string: `{{:.N}}` prints a float with N decimals, so \
                 its value must be an f32 or an f64, not {ty}"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&arg.span())),
        );
    }

    /// `&x` is left alone, since `print` already looks through it.
    ///
    /// MLIR integers carry no sign, so the AST code generator cannot tell a `u64` from an
    /// `i64` when it picks the runtime print function. An unsigned operand is wrapped in a
    /// cast to its own type (`x as u64`), which changes no value and tells it which to pick.
    /// `mark_tensors` is false for `print!`/`println!`, whose AST path only prints rank-0 tensors.
    pub(crate) fn prepare_print_operand(arg: &mut Expr, ty: &Type, mark_tensors: bool) {
        let read_through;
        let ty = match Self::deref_number_operand_unless_borrow(arg, ty) {
            Some(t) => {
                read_through = t;
                &read_through
            }
            None => ty,
        };
        let (arg, ty) = match (arg, ty) {
            (Expr::Borrow(b), Type::Borrow { inner, .. }) => (&mut *b.expr, &**inner),
            (arg, ty) => (arg, ty),
        };
        let elem = match ty {
            Type::Scalar(e) => Some(e),
            Type::Tensor(e, dims, _) if dims.is_empty() => Some(e),
            _ if mark_tensors => ty.peel_tensor_element(),
            _ => None,
        };
        let unsigned = matches!(
            elem,
            Some(
                ElementType::U8
                    | ElementType::U16
                    | ElementType::U32
                    | ElementType::U64
                    | ElementType::U128
                    | ElementType::U256
            )
        );
        if !unsigned {
            return;
        }
        if matches!(arg, Expr::AsCast(c) if c.target_ty == *ty) {
            return;
        }
        let span = arg.span();
        *arg = Expr::AsCast(crate::syntax::expr::AsCastExpr {
            expr: Box::new(arg.clone()),
            target_ty: ty.clone(),
            source_ty: Some(ty.clone()),
            span,
        });
    }

    /// `print` reads its operand where the program is running, so a value the active topology
    /// cannot see is refused -- the same question `o[0][0]` is refused on.
    ///
    /// It used to be asked only of an identifier, so `print(o)` on a binding was refused while
    /// `print(mk())` on a call returning the same placed type was accepted. That one lowers to
    /// MLIR's `printMemrefF32`, which walks the memref on the host: with a device present the
    /// data pointer is device memory and the walk faults.
    fn check_print_operand_is_visible(&mut self, ty: Option<&Type>, span: crate::syntax::Span) {
        if self.speculating || self.allow_cross_topology {
            return;
        }
        let Some(ty) = ty else { return };
        // A reference to a placed tensor is read where the tensor is.
        let ty = match ty {
            Type::Borrow { inner, .. } => inner.as_ref(),
            other => other,
        };
        let Some(p) = ty.placement() else { return };
        let owner = self.transfer_cost_graph.placement_topology(p);
        let src = self.transfer_cost_graph.placement_space(p);
        // Same admission the identifier rule applies: a space declared `managed: cached` is
        // hardware-coherent, so reading it across the boundary is legal when a path exists. Only
        // an `explicit` space obliges a transfer -- refusing a cached one here would refuse what
        // the model permits everywhere else.
        let reach = self
            .transfer_cost_graph
            .reachable(&self.active_topology, &owner, ty);
        if matches!(reach, crate::arch::Reachability::Visible)
            || (matches!(reach, crate::arch::Reachability::NeedsSeam { .. })
                && self.space_is_cached(&src))
        {
            return;
        }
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
                "`print` reads its argument on {}, which sees only [{}], but the value \
                 lives in {}; bring it home first with `transfer(.., Memory::{})`",
                self.active_topology.display_name(),
                visible,
                src.name(),
                dst.name()
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
        );
    }

    /// The shape of `Tensor<T, [?, 4]>::new([n, 4])` is a list in brackets with one extent for
    /// each dimension, and a fixed dimension gets the extent of the type. The code generators
    /// make the tensor from the list, so any other list gives a tensor that its type misreads.
    fn check_run_time_shape(&mut self, ty: &Type, shape: &Expr) {
        let Type::Tensor(_, dims, _) = ty else {
            return;
        };
        let code = crate::diagnostic::DiagnosticCode::E3070;
        let at = |e: &Expr| Some(crate::diagnostic::SourceSpan::from_ast_span(&e.span()));
        let Expr::Array(list) = shape else {
            self.errors.error_with_code(
                code,
                format!(
                    "write the shape of `{ty}` as a list of extents in brackets, such as `[n, m]`"
                ),
                at(shape),
            );
            return;
        };
        if list.elements.len() != dims.len() {
            let count =
                |n: usize, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
            self.errors.error_with_code(
                code,
                format!(
                    "`{ty}` has {}, so its shape needs {}, one for each dimension. This shape \
                     has {}",
                    count(dims.len(), "dimension"),
                    count(dims.len(), "extent"),
                    count(list.elements.len(), "extent")
                ),
                at(shape),
            );
            return;
        }
        for (i, (dim, extent)) in dims.iter().zip(&list.elements).enumerate() {
            // An extent of the type that does not evaluate is a run-time value, such as `k` in
            // `Tensor<f32, [?, k]>`, so the checker cannot compare it.
            let Some(want) = dim.as_static().and_then(|e| self.eval_with_known_values(e)) else {
                continue;
            };
            if self.eval_with_known_values(extent).as_ref() != Some(&want) {
                let want = match want {
                    Value::Int(n) => n.to_string(),
                    other => format!("{other:?}"),
                };
                self.errors.error_with_code(
                    code,
                    format!(
                        "dimension {i} of `{ty}` has the extent {want}, so write {want} for it \
                         in the shape"
                    ),
                    at(extent),
                );
            }
        }
    }

    pub(crate) fn resolve_intrinsic_function(
        &mut self,
        resolved_name: &str,
        builtin_splat: bool,
        args: &[Expr],
        arg_types: &[Type],
        explicit_generic_args: &[Type],
        call_span: crate::syntax::Span,
    ) -> Option<Type> {
        // The `raw::` prefix is reserved for the transfer-lowering primitives (Vx#353).
        // Intercepted before every other lookup so the namespace cannot be shadowed by user
        // code, and so a use outside an `impl transfer` body gets a targeted error instead
        // of "Undefined static method".
        if let Some(prim) = resolved_name.strip_prefix("raw::") {
            return Some(self.check_raw_primitive(prim, args, arg_types, call_span));
        }
        // `lanes::` is reserved for the lane reductions, in the same way.
        if resolved_name.starts_with("lanes::") {
            return Some(self.check_lane_routine(resolved_name, args, arg_types, call_span));
        }
        // `Tensor<T, [..], P>::uninit()` and the run-time-extent form: the type is written, so it is
        // read off the call rather than rebuilt from the call's name and arguments. That
        // reconstruction is what the older spelling forces on three separate places, and it cannot
        // carry a placement at all -- there is nowhere in `Tensor<f32>([4, 4])` to put one.
        if matches!(
            resolved_name,
            "Tensor::new" | "Tensor::uninit" | "Tensor::fill"
        ) {
            let Some(ty) = explicit_generic_args.first() else {
                self.errors
                    .push(format!("'{resolved_name}' has no type to build"));
                return Some(Type::Unknown);
            };
            // A static shape lives in the type and a dynamic one in the argument, so each form
            // takes exactly the arguments the other cannot. `::fill(v)` adds one on top: the
            // value, which no other constructor takes.
            let fills = resolved_name == "Tensor::fill";
            let dynamic = matches!(ty, Type::Tensor(_, dims, _) if dims.iter().any(|d| matches!(d, Dim::Dyn(_))));
            let wanted = usize::from(dynamic) + usize::from(fills);
            if args.len() != wanted {
                let why = if fills && dynamic {
                    "a run-time extent is not in the type, so `::fill` takes the shape and then \
                     the value: `::fill([n, m], v)`"
                } else if fills {
                    "`::fill` takes the value to write into every element"
                } else if wanted == 0 {
                    "a Tensor's shape is part of its type, so the constructor takes no arguments"
                } else {
                    "a run-time extent is not in the type, so the constructor takes the shape: \
                     `::new([n, m])`"
                };
                self.errors.push(format!(
                    "'{resolved_name}' expects {wanted} argument(s): {why}"
                ));
            }
            if let (true, Some(shape)) = (dynamic, args.first()) {
                self.check_run_time_shape(ty, shape);
            }
            // `unsafe` is where a program says it writes every element of `::uninit()` storage
            // before reading it, so the call is what an `unsafe` block around it is for (W1010).
            if resolved_name == "Tensor::uninit" && self.unsafe_is_missing() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E5001,
                    "`::uninit()` is unsafe and needs an `unsafe` block: its elements hold \
                     whatever the memory held, so reading one before writing it reads data the \
                     program never wrote. Call it inside `unsafe { .. }` to say every element is \
                     written first, or use `::new()` for zeroed storage",
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                );
            }
            // The fill value has the tensor's element type: a number literal was given it when
            // the arguments were checked, and a typed value needs `as`.
            if let (true, Type::Tensor(elem, _, _), Some(Type::Scalar(got)), Some(value)) =
                (fills, ty, arg_types.last(), args.last())
            {
                if got != elem {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3003,
                        format!(
                            "'{resolved_name}' fills a tensor of {elem}, but the value is {got}; \
                             convert it with `as {elem}`"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&value.span())),
                    );
                }
            }
            // A `Tensor`'s extents are part of its type, so an extent nothing can evaluate is not
            // a static extent (Vx#399). Refused rather than quietly answered with a `?`:
            // the type was written down, and handing back a different one is how a shape nobody
            // can read comes to be trusted by a later check. A const generic does evaluate.
            if let (false, Type::Tensor(_, dims, _)) = (dynamic, ty) {
                if !dims.iter().all(|d| {
                    d.as_static()
                        .is_some_and(|e| self.eval_with_known_values(e).is_some())
                }) {
                    self.errors.push(
                        "a Tensor's shape is part of its type, so every extent has to be known \
                         at compile time; write `Tensor<T, [?, ?]>::new([..])` for a shape \
                         that is not"
                            .to_string(),
                    );
                }
            }
            if let Type::Tensor(elem, dims, _) = ty {
                self.refuse_unrepresentable_shape(elem, dims, &call_span);
            }
            return Some(ty.clone());
        }
        if resolved_name == "Verified" {
            if args.len() != 1 {
                self.errors.push(format!(
                    "Function 'Verified' expects 1 argument, got {}",
                    args.len()
                ));
            }
            let inner_ty = arg_types[0].clone();
            Some(Type::Verified(Box::new(inner_ty)))
        } else if resolved_name == "Distinct" {
            // The checker cannot see the values, so the program states that no two are equal.
            if self.unsafe_is_missing() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E5001,
                    "`Distinct(t)` is unsafe and needs an `unsafe` block: it states that no two \
                     elements of `t` are equal, and the program does not check it. Two blocks \
                     that write at the rows it gives may then write the same row",
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                );
            }
            match arg_types {
                [ty @ Type::Tensor(elem, dims, _)]
                    if dims.len() == 1 && (elem.is_signed_int() || elem.is_unsigned_int()) =>
                {
                    Some(Type::Distinct(Box::new(ty.clone())))
                }
                _ => {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3004,
                        "`Distinct(t)` takes one tensor of integers with one dimension, by value"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                    );
                    Some(Type::Unknown)
                }
            }
        } else if resolved_name == "DisjointRanges" {
            // The checker cannot see the values, so the program states that no ranges overlap.
            if self.unsafe_is_missing() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E5001,
                    "`DisjointRanges(t)` is unsafe and needs an `unsafe` block: it states that no \
                     two ranges `[t[i][0], t[i][1])` overlap, and the program does not check it. \
                     Two blocks that write the rows of their ranges may then write the same row",
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                );
            }
            match arg_types {
                [ty @ Type::Tensor(elem, dims, _)]
                    if dims.len() == 2
                        && dims[1].literal() == Some("2")
                        && (elem.is_signed_int() || elem.is_unsigned_int()) =>
                {
                    Some(Type::DisjointRanges(Box::new(ty.clone())))
                }
                _ => {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3004,
                        "`DisjointRanges(t)` takes one tensor of integers of shape `[?, 2]`, by \
                         value: the start and the end of each range"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                    );
                    Some(Type::Unknown)
                }
            }
        // The older spelling, `Tensor<f32>([2, 3])`, names the constructor by its prefix. A name
        // holding `::` is a path -- the four constructors above are matched exactly, so anything
        // else is a method nothing defines, and reporting it undefined beats building a tensor
        // out of whatever its arguments were.
        } else if resolved_name.starts_with("Tensor")
            && !resolved_name.contains("::")
            && !resolved_name.contains("$")
            && !resolved_name.contains("__")
        {
            let el_ty = if !explicit_generic_args.is_empty() {
                if let Type::Scalar(el) = &explicit_generic_args[0] {
                    el.clone()
                } else {
                    self.errors
                        .push("Generic argument to Tensor must be a scalar type.".to_string());
                    ElementType::F32
                }
            } else {
                self.errors
                    .push("Missing generic argument for Tensor initialization.".to_string());
                ElementType::F32
            };
            let mut dims = Vec::new();
            if !args.is_empty() {
                if let Expr::Array(arr) = &args[0] {
                    if let Some(shape) = arr.initializer_shape() {
                        // Initializer list `Tensor<T>([[..],[..]])`: shape from the nesting.
                        dims = shape.into_iter().map(int_dim_expr).collect();
                    } else {
                        dims = arr.elements.clone();
                    }
                } else {
                    dims = args.to_vec();
                }
            }
            // A dimension the compiler cannot evaluate is a run-time value, so that position is
            // `?`: recording `[n, 3]` as static would let later checks read an extent that does
            // not exist yet, which is what W1029 warns about. A const-generic dimension does
            // evaluate, so `Tensor<f32, [N, N]>` stays statically shaped. (Vx#399)
            let dims = dims
                .into_iter()
                .map(|d| {
                    if self.eval_with_known_values(&d).is_some() {
                        Dim::Static(d)
                    } else {
                        Dim::Dyn(None)
                    }
                })
                .collect::<Vec<_>>();
            self.refuse_unrepresentable_shape(&el_ty, &dims, &call_span);
            Some(Type::Tensor(el_ty, dims, None))
        } else if resolved_name.starts_with("Math::") {
            if args.len() != 1 {
                self.errors.push(format!(
                    "Function '{}' expects 1 argument, got {}",
                    resolved_name,
                    args.len()
                ));
            }
            let inner_ty = arg_types[0].clone();
            if inner_ty != Type::Scalar(ElementType::F32) {
                self.errors.push(format!(
                    "Function '{}' expects f32 argument, got {:?}",
                    resolved_name, inner_ty
                ));
            }
            Some(Type::Scalar(ElementType::F32))
        } else if builtin_splat {
            // `splat(x)`: the vector `<N x T>` with `x` in each lane. It is a built-in, because its
            // type depends on where its value goes: `let v : <4 x f32> = splat(x)`.
            let target = explicit_generic_args
                .first()
                .cloned()
                .or_else(|| self.expected_type.clone());
            match (target, arg_types) {
                (Some(Type::Simd(e, n)), [Type::Scalar(a)]) if *a == e => Some(Type::Simd(e, n)),
                (Some(Type::Simd(e, n)), [other]) => {
                    if !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3004,
                            format!(
                                "Type mismatch in splat: {} has lanes of {e}, and the value is \
                                 {other}",
                                Type::Simd(e.clone(), n)
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                        );
                    }
                    Some(Type::Simd(e, n))
                }
                _ if self.speculating => Some(Type::Unknown),
                _ => {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3004,
                        "splat(x) takes one value and needs to know its vector type: write it where \
                         a vector type is known, as in `let v : <4 x f32> = splat(x)`"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span)),
                    );
                    Some(Type::Unknown)
                }
            }
        } else if resolved_name == "abort" {
            // Terminating the program is SAFE: it ends the process rather than violating any
            // memory-safety property (the reason `std::process::abort` needs no `unsafe` in
            // Rust). So it is a builtin here, not an `extern` -- routing it through an FFI
            // declaration would drag in E5001 for a construct that earns none of it.
            if !args.is_empty() {
                self.errors
                    .push("Function 'abort' expects no arguments".to_string());
            }
            Some(crate::syntax::never_ty())
        } else if resolved_name == "panic" {
            // `abort()` with a message. The message is a C string, so it can be a parameter that
            // a caller filled in, as `expect(msg)` needs, not only a literal.
            // `give_panic_its_place` added the file and the line of the call, or of a `Caller`.
            let c_string = Type::Pointer(Box::new(Type::Scalar(ElementType::I8)), None, false);
            let has_place = args.len() == 3
                && arg_types[1] == c_string
                && arg_types[2] == Type::Scalar(ElementType::I32);
            if !has_place {
                self.errors.push(
                    "Function 'panic' expects a message, and can take a Caller after it"
                        .to_string(),
                );
            } else if arg_types[0] != c_string {
                self.errors.push(format!(
                    "Function 'panic' expects a string message, got {}",
                    arg_types[0]
                ));
            }
            Some(crate::syntax::never_ty())
        } else if resolved_name == "print" {
            if args.len() != 1 {
                self.errors
                    .push("Function 'print' expects 1 argument".to_string());
            }
            self.check_print_operand_is_visible(arg_types.first(), call_span);
            Some(Type::Struct("void".into(), None))
        } else if resolved_name == "printf" || resolved_name == "vx_internal_printf" {
            if args.is_empty() {
                self.errors
                    .push("Function 'printf' expects at least 1 argument".to_string());
            }
            Some(Type::Scalar(ElementType::I32))
        } else if resolved_name == "Some" || resolved_name == "Option::Some" {
            if args.len() != 1 {
                self.errors
                    .push(format!("Function '{}' expects 1 argument", resolved_name));
            }
            // A `let` with an `Option<T>` annotation names the type to write in its own error.
            let names_option = |t: &Type| match t {
                Type::GenericInstance(base, _) => {
                    matches!(&**base, Type::Struct(n, _) | Type::Enum(n, _) if n.as_ref() == "Option")
                }
                Type::Struct(n, _) | Type::Enum(n, _) => n.as_ref() == "Option",
                _ => false,
            };
            if self.expected_type.as_ref().is_some_and(names_option) || self.speculating {
                return Some(Type::Struct("Option".into(), None));
            }
            let at = Some(crate::diagnostic::SourceSpan::from_ast_span(&call_span));
            if self.env.enums.contains_key("Option") {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E2002,
                    "`Some(value)` does not name its enum. Write `Option::Some(value)`".to_string(),
                    at,
                );
            } else {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E2003,
                    format!("Unknown enum Option.{}", self.missing_import_hint("Option")),
                    at,
                );
            }
            Some(Type::Unknown)
        } else if resolved_name == "matmul_into" {
            // `dst = &a @ &b` rebinds dst to a fresh allocation, so a view over
            // a caller's buffer is left untouched -- and a model's
            // `matmul(xout, ...)` exists to fill exactly such a buffer. This
            // writes in place instead, and allocates nothing.
            if args.len() != 3 {
                self.errors
                    .push("Function 'matmul_into' expects (&mut dst, &a, &b)".to_string());
            }
            match arg_types.first() {
                Some(Type::Borrow { is_mut: true, .. }) => {}
                _ => {
                    if !self.speculating {
                        self.errors.push(
                            "matmul_into writes its first argument, which must be a mutable borrow (&mut dst)"
                                .to_string(),
                        );
                    }
                }
            }
            // A view over a caller's buffer has run-time extents, and filling exactly such a buffer is
            // what this exists for -- so the operands need to be tensors, not statically shaped
            // ones (Vx#399).
            for t in arg_types.iter().take(3) {
                if Self::tensor_operand_elem(t).is_none() && !self.speculating {
                    self.errors.push(format!(
                        "Function 'matmul_into' expects tensors, got {:?}",
                        t
                    ));
                }
            }
            // `void` is spelled as a struct name in this type system.
            Some(Type::Struct("void".into(), None))
        } else if let Some(rank) = crate::syntax::expr::tensor_view_rank(resolved_name) {
            // A rank-1 or rank-2 tensor over memory it does not own, with no copy (#336).
            // The element type comes from the pointer, so the view cannot
            // reinterpret f32 storage as f64 by accident.
            //
            // Unsafe because nothing checks that the extents describe the
            // memory truthfully -- the same claim `*mut T` indexing already
            // makes, and the reason the view exists is to wrap foreign buffers.
            let form = if rank == 1 {
                "(ptr, len)"
            } else {
                "(ptr, rows, cols)"
            };
            if args.len() != rank + 1 {
                self.errors
                    .push(format!("Function '{resolved_name}' expects {form}"));
            }
            if self.unsafe_is_missing() {
                self.errors
                    .push("Viewing raw memory as a tensor requires an unsafe block".to_string());
            }
            let elem = match arg_types.first() {
                Some(Type::Pointer(inner, _, _)) => match inner.as_ref() {
                    Type::Scalar(e) => Some(e.clone()),
                    _ => None,
                },
                _ => None,
            };
            // A view of device memory is in device memory.
            let place = match arg_types.first() {
                Some(Type::Pointer(_, place, _)) => place.clone(),
                _ => None,
            };
            match elem {
                // The extents are ordinary arguments, so the same rule the constructor gets
                // applies: a view whose extents evaluate at compile time is statically
                // shaped, and one over run-time extents has `?` there (Vx#399).
                Some(e) => {
                    let dims = match args.get(1..rank + 1) {
                        Some(ext) => ext
                            .iter()
                            .map(|a| {
                                if self.eval_with_known_values(a).is_some() {
                                    Dim::Static(a.clone())
                                } else {
                                    Dim::Dyn(None)
                                }
                            })
                            .collect(),
                        None => vec![Dim::Dyn(None); rank],
                    };
                    Some(Type::Tensor(e, dims, place))
                }
                None => {
                    if !self.speculating {
                        self.errors.push(format!(
                            "Function '{resolved_name}' expects a pointer to a scalar, got {:?}",
                            arg_types.first()
                        ));
                    }
                    Some(Type::Unknown)
                }
            }
        } else if resolved_name == "barrier" {
            // Block-level synchronization inside a spawn region (Vx#379): all threads of a
            // block reach it before any proceeds. Serial execution already provides that
            // ordering, so on the host path it is a no-op; the device pipeline rewrites it to
            // `gpu.barrier`. Takes nothing, returns nothing worth keeping.
            if !args.is_empty() {
                self.errors
                    .push("Function 'barrier' takes no arguments".to_string());
            }
            Some(Type::Scalar(ElementType::I32))
        } else {
            None
        }
    }

    /// The index of the type in `types` that is more specific than each of the others. `Pair<i32>`
    /// is more specific than `Pair<T>`: `Pair<T>` matches each `Pair<i32>`, and `Pair<i32>` does
    /// not match each `Pair<T>`. `None` when no type is, as for `Two<T, i32>` and `Two<i32, T>`,
    /// or for one type written twice. A bound does not make a type more specific.
    fn most_specific_type(&mut self, types: &[&Type]) -> Option<usize> {
        'candidates: for (i, candidate) in types.iter().enumerate() {
            for (j, other) in types.iter().enumerate() {
                if i == j {
                    continue;
                }
                // In a match, only a type parameter of the first type stands for a type.
                let other_matches_it = self.unify_types(other, candidate, &mut HashMap::new());
                let it_matches_other = self.unify_types(candidate, other, &mut HashMap::new());
                if !other_matches_it || it_matches_other {
                    continue 'candidates;
                }
            }
            return Some(i);
        }
        None
    }

    /// Resolve `base_ty`'s method `method` by walking every impl block (unifying the receiver,
    /// peeling references), filling `mapping` with the deduced impl-level generic bindings. Returns
    /// the matching method + its impl block, or `None`. In debug builds also asserts the frozen
    /// registry's `ModuleInterface` resolves the same concrete `(receiver GID, method)` — the #219
    /// keep-green parity gate. Split out of `check_methodcall_expr` (R4, #279).
    pub(crate) fn resolve_method_in_impls(
        &mut self,
        base_ty: &Type,
        method: &crate::symbol::Symbol,
        mapping: &mut std::collections::HashMap<crate::symbol::Symbol, Type>,
    ) -> Option<(Function, decl::ImplBlock)> {
        let mut check_ty = base_ty.clone();
        while let Type::Borrow { inner, .. } | Type::Pointer(inner, _, _) | Type::Ref(inner, _) =
            &check_ty
        {
            check_ty = *inner.clone();
        }

        // Every impl block the receiver unifies with that has the method, with the mapping
        // that unification produced. An inherent method shadows a trait's, as in Rust; two
        // traits' is refused rather than chosen, because the blocks live in a hash map and
        // which body a call reached used to change from one run of the compiler to the next.
        let mut inherent: Vec<(Function, &'a decl::ImplBlock, HashMap<_, _>)> = Vec::new();
        let mut from_traits: Vec<(
            crate::symbol::Symbol,
            Function,
            decl::ImplBlock,
            HashMap<_, _>,
        )> = Vec::new();
        for (trait_key, impl_blocks) in self.env.impls.iter() {
            for ib in impl_blocks {
                let mut candidate_mapping = HashMap::new();
                if !self.impl_applies(ib, &check_ty, &mut candidate_mapping) {
                    continue;
                }
                let Some(m) = ib.methods.iter().find(|m| m.name == *method) else {
                    continue;
                };
                if trait_key.as_ref() == "_inherent" {
                    // A file that is read twice gives each of its impls twice.
                    if !inherent.iter().any(|(_, seen, _)| same_impl(seen, ib)) {
                        inherent.push((m.clone(), *ib, candidate_mapping));
                    }
                } else {
                    from_traits.push((
                        trait_key.clone(),
                        m.clone(),
                        (*ib).clone(),
                        candidate_mapping,
                    ));
                }
            }
        }
        let found_method = if !inherent.is_empty() {
            // The call uses the impl for the most specific type, whatever the order of the
            // impls. When no impl is for the most specific type, the call is an error.
            let targets: Vec<&Type> = inherent.iter().map(|(_, ib, _)| &ib.target_type).collect();
            if let Some(winner) = self.most_specific_type(&targets) {
                let (m, ib, chosen_mapping) = inherent.swap_remove(winner);
                *mapping = chosen_mapping;
                Some((m, ib.clone()))
            } else {
                if !self.speculating {
                    // The impl table is a hash map. Sorted, the message is the same each time.
                    let mut tied: Vec<&decl::ImplBlock> =
                        inherent.iter().map(|(_, ib, _)| *ib).collect();
                    tied.sort_by_key(|ib| {
                        let span = ib.place.span;
                        (ib.place.file.clone(), span.line, span.column)
                    });
                    let tied: Vec<String> = tied.into_iter().map(impl_header_and_place).collect();
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3035,
                        format!(
                            "Method '{}' on '{}' is defined by more than one impl ({}). No impl \
                             is for a more specific type than the others. Give the method a \
                             different name in each impl",
                            method,
                            check_ty,
                            tied.join(", ")
                        ),
                        None,
                    );
                }
                mapping.clear();
                None
            }
        } else if from_traits.len() > 1 {
            if !self.speculating {
                let mut names: Vec<String> = from_traits
                    .iter()
                    .map(|(t, _, ib, _)| impl_display(t, ib))
                    .collect();
                names.sort();
                let mut traits: Vec<&str> =
                    from_traits.iter().map(|(t, _, _, _)| t.as_ref()).collect();
                traits.sort();
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3035,
                    format!(
                        "Method '{}' on '{}' is defined by more than one impl ({}); name the \
                         trait to choose one, as in '{}::{}(..)'",
                        method,
                        check_ty,
                        names.join(", "),
                        traits[0],
                        method
                    ),
                    None,
                );
            }
            mapping.clear();
            None
        } else if let Some((_, m, ib, chosen_mapping)) = from_traits.pop() {
            *mapping = chosen_mapping;
            Some((m, ib))
        } else {
            mapping.clear();
            None
        };

        // Dual-run parity gate for the stdlib<->compiler decoupling (#219): when the AST
        // impl-walk above resolves a method on a *concrete* receiver via a non-generic impl,
        // the registry-backed `ModuleInterface` must resolve the same `(receiver GID, method)`.
        // This proves the frozen registry is a sufficient oracle at real resolution sites --
        // the keep-green gate before imported-symbol resolution stops consulting the borrowed
        // AST env. Generic impls and non-nominal / generic receivers are outside the registry
        // method table's scope (#218), so they are skipped rather than asserted. The gate only
        // runs when a frozen registry is actually in use: an *empty* method table means this
        // compilation never built one (the sequential driver / legacy AST-only harnesses use
        // `GlobalSession::new`), so there is nothing to dual-run against.
        #[cfg(debug_assertions)]
        if let Some((ref m, ref ib)) = found_method {
            if !self.worker.global.registry.methods.is_empty()
                && ib.generics.is_empty()
                && m.generics.is_empty()
            {
                let mut recv = base_ty.clone();
                while let Type::Borrow { inner, .. }
                | Type::Pointer(inner, _, _)
                | Type::Ref(inner, _) = &recv
                {
                    recv = (**inner).clone();
                }
                let recv_gid = match &recv {
                    Type::Scalar(ElementType::Generic(_)) => None,
                    Type::Scalar(e) => Some(crate::hir::flatten::scalar_gid(e)),
                    Type::Struct(_, Some(id)) | Type::Enum(_, Some(id)) => Some(*id),
                    _ => None,
                };
                if let Some(gid) = recv_gid {
                    let mi: &dyn crate::registry::ModuleInterface = &*self.worker.global.registry;
                    debug_assert!(
                        mi.resolve_method(gid, &m.name).is_some(),
                        "ModuleInterface missing a method the AST resolved: {}.{}",
                        recv.mangle(),
                        m.name
                    );
                }
            }
        }
        found_method
    }

    /// Summarize a checked instance. Its method calls are calls by name by now, so the summary
    /// follows each one through the summary of the instance it calls. A call through a trait
    /// bound reads only the clauses of the trait, so `infer_frees` is false for an instance that
    /// can be a method of a trait impl.
    fn summarize_instance(&mut self, inst: &Function, infer_frees: bool) {
        let prov = {
            let instances = &self.mono.return_provenances;
            let functions = &self.env.return_provenances;
            let callee = |name: &str| instances.get(name).or_else(|| functions.get(name)).copied();
            let not_kept = |name: &str| self.not_kept_by(name);
            crate::hir::provenance::compute_return_provenance_with(
                inst,
                &self.env.decls,
                &callee,
                &not_kept,
            )
        };
        self.mono.return_provenances.insert(inst.name.clone(), prov);
        // The walk of the checked body follows each call, so it proves more `!keeps` bits than
        // the walk of the syntax could.
        let inferred = {
            let instances = &self.mono.return_provenances;
            let functions = &self.env.return_provenances;
            let callee = |name: &str| instances.get(name).or_else(|| functions.get(name)).copied();
            let not_kept = |name: &str| self.not_kept_by(name);
            crate::hir::check::borrow_clauses::inferred_not_kept(
                inst,
                &self.env.decls,
                &callee,
                &not_kept,
            )
        };
        let not_kept = crate::hir::check::borrow_clauses::not_kept_params(inst) | inferred;
        if not_kept != 0 {
            self.mono.not_kept.insert(inst.name.clone(), not_kept);
        }
        let clauses = crate::hir::check::pointer_clauses::frees_clause_params;
        let inferred = if infer_frees {
            let callee = |name: &str| self.frees_callee(name);
            crate::hir::frees::inferred_not_freed(inst, &self.env.decls, &callee)
                & !clauses(&inst.params, &inst.ensures)
        } else {
            0
        };
        let written =
            crate::hir::check::pointer_clauses::not_freed_params(&inst.params, &inst.ensures);
        if written | inferred != 0 {
            self.mono
                .not_freed
                .insert(inst.name.clone(), written | inferred);
        }
    }

    /// Names a generic function's body by the function's name and where the body starts. Two
    /// generic methods can share a name, such as two types' `new`, but not a body.
    fn generic_body_key(template: &Function) -> String {
        format!(
            "{}@{:?}",
            template.name,
            template.body.first().map(|s| s.span())
        )
    }

    /// Checks one instance of the generic function `template`. Every instance checks the same
    /// body, so a warning an earlier instance already gave is not given again.
    fn check_instance(
        &mut self,
        template: &Function,
        inst: &mut Function,
        type_args: &HashMap<crate::symbol::Symbol, Type>,
    ) {
        let start = self.errors.len();
        let type_args = (type_args.values())
            .map(|t| impl_type_name(without_refs(t)))
            .collect();
        self.mono.instance_type_args.push(type_args);
        self.check_function(inst);
        self.mono.instance_type_args.pop();
        let given = self
            .mono
            .warnings_given
            .entry(Self::generic_body_key(template))
            .or_default();
        self.errors.drop_warnings_already_given(start, given);
        if let Some(kept) = &mut self.kept_from_probe {
            kept.extend(self.errors.inner.drain(start..));
        }
    }

    /// `generic_method` of `ib`, instantiated at `mapping` for the receiver type `base_ty`,
    /// type-checked and registered unless it already is. Returns it, renamed to its mangled
    /// name, and that name.
    pub(crate) fn instantiate_impl_method(
        &mut self,
        generic_method: &Function,
        mapping: &std::collections::HashMap<crate::symbol::Symbol, Type>,
        base_ty: &Type,
        ib: &decl::ImplBlock,
    ) -> Option<(Function, String)> {
        // The method gets the parameters of its impl block, then its own, in the order that
        // they are written. The name of the instance lists the type arguments in that order.
        let mut modified_func = generic_method.clone();
        let declared: Vec<decl::GenericParam> = ib
            .generics
            .iter()
            .chain(&generic_method.generics)
            .cloned()
            .collect();
        modified_func.generics = instance_generics(&declared, mapping);
        let mut method_func =
            self.instantiate_function(&modified_func, mapping, &std::collections::HashMap::new())?;

        // The name the definition was minted under: receiver, then the trait and its arguments
        // when the method came from a trait impl. Shared with the definition site, so a call and
        // the body it resolves to cannot drift apart.
        let mangled_name = crate::syntax::types::mangle_method(
            base_ty,
            ib.trait_name.as_ref(),
            &ib.trait_args,
            method_func.name.as_ref(),
        );

        method_func.name = mangled_name.clone().into();

        let mangled_sym = crate::symbol::Symbol::from(mangled_name.as_str());
        let mut receiver = base_ty;
        while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = receiver {
            receiver = inner;
        }
        self.mono.method_display_names.insert(
            mangled_sym.clone(),
            format!("{receiver}::{}", generic_method.name),
        );
        if !self.env.functions.contains_key(&*mangled_name)
            && !self
                .mono
                .functions
                .iter()
                .any(|(f, _)| f.name == mangled_sym)
            && self.mono.being_checked.insert(mangled_sym.clone())
        {
            // Type check the instantiated method
            let mut func_to_check = method_func.clone();
            let saved_edge = self.seam.lowering_edge.take();
            // The body's own `let`s overwrite it, and the caller's `let` still needs it.
            let saved_target = std::mem::take(&mut self.current_assignment_target);
            self.check_instance(generic_method, &mut func_to_check, mapping);
            self.current_assignment_target = saved_target;
            self.seam.lowering_edge = saved_edge;
            self.mono.being_checked.remove(&mangled_sym);
            self.summarize_instance(&func_to_check, ib.trait_name.is_none());
            self.mono.functions.push((func_to_check, 0)); // 0 will fall back to caller_module_idx
        }
        Some((method_func, mangled_name))
    }

    /// Instantiate the resolved generic method, register + type-check the monomorphized function,
    /// and build the `FunctionCall` node the method call rewrites to (prepending the receiver,
    /// borrowed to match a `&self`/`&mut self` first parameter). Probes the synthesized call
    /// speculatively (R3) to recover its return type without double-reporting. Returns `(return
    /// type, replacement node)`; the caller performs the `*expr = …` rewrite. Split out of
    /// `check_methodcall_expr` (R4, #279).
    #[allow(clippy::too_many_arguments)]
    fn instantiate_method_call_rewrite(
        &mut self,
        generic_method: Function,
        mut mapping: std::collections::HashMap<crate::symbol::Symbol, Type>,
        base_ty: &Type,
        ib: &decl::ImplBlock,
        obj: &Expr,
        args: &[Expr],
        checked_arg_types: &[Type],
        consume: bool,
        span: Span,
    ) -> (Type, Expr) {
        // Infer method-level generics from argument types. Reuse the types from the
        // single check above: re-checking here would re-consume linear args (a closure
        // struct passed to `.map`) and yield `Unknown`, defeating the deduction.
        for (i, arg_ty) in checked_arg_types.iter().enumerate() {
            if i + 1 < generic_method.params.len() {
                let expected_param = &generic_method.params[i + 1].1;
                self.unify_types(expected_param, arg_ty, &mut mapping);
            }
        }
        // A method parameter only the return type names, `collect<B>`, from what the call is
        // assigned to, as a generic function's is.
        if let Some(expected) = self.expected_type.clone() {
            self.unify_types(&generic_method.return_type, &expected, &mut mapping);
        }
        let params: Vec<&Type> = generic_method.params.iter().map(|(_, t)| t).collect();
        self.resolve_projections_for(
            generic_method.name.as_ref(),
            &params,
            &generic_method.return_type,
            &mut mapping,
            None,
        );

        let Some((method_func, mangled_name)) =
            self.instantiate_impl_method(&generic_method, &mapping, base_ty, ib)
        else {
            return (Type::Unknown, obj.clone());
        };

        // Rewrite AST from MethodCall to FunctionCall
        let mut call_args = vec![];
        if let Some(first_param) = method_func.params.first() {
            let param_is_ref =
                matches!(first_param.1, Type::Borrow { .. } | Type::Pointer(_, _, _));
            let is_mut = match &first_param.1 {
                Type::Borrow { is_mut: m, .. } => *m,
                Type::Pointer(_, _, m) => *m,
                _ => false,
            };

            let obj_is_ref = matches!(base_ty, Type::Borrow { .. } | Type::Pointer(_, _, _));
            if param_is_ref && is_mut {
                let method = generic_method.name.to_string();
                let through_shared = if obj_is_ref {
                    matches!(base_ty, Type::Borrow { is_mut: false, .. })
                } else {
                    // `t[2].scale(..)` with `t : &Tensor<..>`.
                    self.shared_reference_in_named_place(obj).is_some()
                };
                if !obj_is_ref {
                    // Through a shared reference, a `mut` variable would not help.
                    let read_only = (!through_shared)
                        .then(|| self.read_only_root(obj).cloned())
                        .flatten();
                    if let Some(root) = read_only {
                        let what = format!("`{method}`, which takes `&mut self`, cannot change it");
                        self.report_read_only(&root, &what, &span);
                    }
                    let change = format!("`{method}` takes `&mut self`, so it can change");
                    self.check_field_change(obj, &change);
                    let what = format!("`{method}` takes `&mut self`, and this calls it on");
                    self.check_const_pointer_change(obj, &what);
                }
                if through_shared && !self.speculating {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4006,
                        format!(
                            "`{method}` takes `&mut self`, and this calls it through a shared \
                             reference (`&`), which only allows reading"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                    );
                }
            }

            if param_is_ref && !obj_is_ref {
                call_args.push(Expr::Borrow(BorrowExpr {
                    expr: Box::new((*obj).clone()),
                    is_mut,
                    span: Span::default(),
                }));
            } else if !param_is_ref && obj_is_ref {
                // `self` by value, called through a reference or a raw pointer: `r.f()` is
                // `f(*r)`.
                call_args.push(Expr::Dereference(DereferenceExpr::new(
                    Box::new((*obj).clone()),
                    span,
                )));
            } else {
                call_args.push((*obj).clone());
            }
        } else {
            call_args.push((*obj).clone());
        }

        for a in args.iter() {
            call_args.push(a.clone());
        }

        // The arguments after the receiver, against the instance's parameters. The call below
        // is only probed speculatively, which reports nothing, so this is where they are asked.
        let params: Vec<Type> = method_func
            .params
            .iter()
            .skip(1)
            .map(|(_, t)| t.clone())
            .collect();
        let callee = format!("{}::{}", base_ty, generic_method.name);
        self.check_call_args(
            &callee,
            &params,
            &mut call_args[1..],
            checked_arg_types,
            &span,
        );

        let mut func_call = Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: None,
            name: crate::symbol::Symbol::from(mangled_name.as_str()),
            local: None,
            type_args: None,
            args: call_args,
            span,
            by_the_compiler: false,
        });
        // Probe the synthesized call *speculatively* to recover its return type without
        // emitting diagnostics or committing borrow/move side effects: the method-call
        // node is only now being rewritten into this call, so a second (real) check
        // would double-report. This is the sole site that turns `speculating` on; the
        // "fresh check" entry points (`check_expr_type`, `check_block`) force it back off
        // for independent subtrees. Replaces the old `silent = true` argument (#279 R3).
        let saved_speculating = self.speculating;
        self.speculating = true;
        self.method_call_written = Some((generic_method.name.clone(), span));
        let ret_ty = self.check_expr_type_flag(&mut func_call, consume);
        self.method_call_written = None;
        self.speculating = saved_speculating;
        // A call to a comptime method has to fold. The probe tried with diagnostics off, so
        // try again here, where a call that cannot fold is reported.
        let comptime_callee = matches!(&func_call, Expr::FunctionCall(call)
            if self.callee_body(call.name.as_ref()).is_some_and(Self::is_comptime_fn));
        if comptime_callee {
            self.fold_comptime_fn_call(&mut func_call, &span);
        }
        // A method calling itself is not registered until its body is checked, so the probe
        // cannot find it. Its signature says what it returns.
        let ret_ty =
            if ret_ty == Type::Unknown && self.mono.being_checked.contains(mangled_name.as_str()) {
                method_func.return_type.clone()
            } else {
                ret_ty
            };
        (ret_ty, func_call)
    }

    /// `r.f()` for a method `f` that takes `self` by value passes `*r`. A reference cannot give
    /// away a value that is not `Copy` (E4008).
    /// Whether `place` is an index, `a[i]`, or reaches one through fields, `a[i].f`.
    fn indexes_into(place: &Expr) -> bool {
        match place {
            Expr::IndexAccess(_) => true,
            Expr::MemberAccess(m) => Self::indexes_into(&m.base),
            _ => false,
        }
    }

    /// Whether `method`, called on `receiver`, takes `&mut self`. It looks at the receiver's type
    /// without checking the receiver, so the checker can still change how the receiver is read.
    fn method_takes_mut_self(&mut self, receiver: &Expr, method: &crate::symbol::Symbol) -> bool {
        let ty = match self.operand_type_without_diagnostics(receiver) {
            Type::Borrow { inner, .. } => *inner,
            ty => ty,
        };
        let prev = std::mem::replace(&mut self.speculating, true);
        let found = self.resolve_method_in_impls(&ty, method, &mut HashMap::new());
        self.speculating = prev;
        matches!(
            found.as_ref().and_then(|(m, _)| m.params.first()),
            Some((_, Type::Borrow { is_mut: true, .. }))
        )
    }

    fn check_receiver_taken_through(&mut self, base_ty: &Type, method: &str, span: &Span) {
        match base_ty {
            Type::Borrow { inner, .. } if inner.is_linear() && !self.is_copy(inner) => {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E4008,
                    format!(
                        "`{method}` takes `self` by value, so this call moves a value of type \
                         `{inner}` out from behind a reference, which does not own it. Call \
                         `{method}` on the value itself, or on a clone of it"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            Type::Pointer(inner, _, _) => self.refuse_move_through_raw_pointer(inner, true, span),
            _ => {}
        }
    }

    pub(crate) fn check_methodcall_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        match expr {
            Expr::MethodCall(MethodCallExpr {
                base: obj,
                method_name: _method,
                type_args: _,
                args,
                span: method_span,
            }) => {
                let method_span = *method_span;
                self.strip_tensor_deref(obj);
                // Taking the address of a tensor does not read it, so `on_gpu.as_ptr()` is
                // allowed from host code even though a host read of `on_gpu` is not. The
                // pointer it gives carries the tensor's placement, and reading through that
                // is checked where the read happens.
                let takes_an_address = matches!(_method.as_ref(), "as_ptr" | "as_mut_ptr");
                if takes_an_address && !self.speculating {
                    self.drops_note_raw_pointer(obj);
                }
                let prev_allow = self.allow_cross_topology;
                if takes_an_address {
                    self.allow_cross_topology = true;
                }
                // Found before the check rewrites `v[i]` into a call: the variable that
                // changes if the method changes its receiver.
                let receiver_root = self.changed_root(obj).cloned();
                // A call that gives the receiver runs as in a `let`, so it moves what it takes:
                // `r.unwrap().len()` moves `r`.
                let receiver_is_a_call = matches!(&**obj, Expr::MethodCall(_));
                // Found before the check too: the place that the call uses after its arguments.
                let receiver_place = Self::place_used_after_arguments(obj);
                // `v[i].grow(..)`, where `grow` takes `&mut self`, changes the element. So the
                // receiver goes through `index_mut`, as `&mut v[i]` does.
                if Self::indexes_into(obj) && self.method_takes_mut_self(obj, _method) {
                    self.index_through_index_mut(obj);
                }
                let before_operands = if args.is_empty() && !receiver_is_a_call {
                    None
                } else {
                    self.borrows_before_the_operands()
                };
                // The arguments run after the receiver, and the call uses the receiver and the
                // values of its arguments after its arguments run.
                let arg_names = if args.is_empty() || self.speculating {
                    Vec::new()
                } else {
                    self.holders_in_each(args)
                };
                let mut held_names = self
                    .holders_in_each(std::slice::from_ref(&**obj))
                    .pop()
                    .filter(|_| !arg_names.is_empty())
                    .unwrap_or_default();
                let operands = !arg_names.is_empty()
                    && self.start_the_operands(arg_names.iter().flatten().cloned().collect());
                let mut base_ty = self.check_expr_type_flag(obj, receiver_is_a_call);
                self.allow_cross_topology = prev_allow;
                self.warn_wait_in_drop(&base_ty, _method, &method_span);

                // Pre-infer closure argument types for specific intrinsics before type-checking them
                let mut reduce_init_ty = None;
                let tensor_ty = match &base_ty {
                    Type::Borrow { inner, .. } => inner.as_ref(),
                    ty => ty,
                };
                // `v.map(|x| ..)` on a vector: `x` has the lane type.
                if let Type::Simd(el_ty, _) = tensor_ty {
                    if _method.as_ref() == "map" && args.len() == 1 {
                        if let Expr::Closure(c) = &mut args[0] {
                            if c.params.len() == 1 && c.params[0].1 == Type::Unknown {
                                c.params[0].1 = Type::Scalar(el_ty.clone());
                            }
                        }
                    }
                }
                if let Type::Tensor(el_ty, _, _) = tensor_ty {
                    if _method.as_ref() == "map" && args.len() == 1 {
                        if let Expr::Closure(c) = &mut args[0] {
                            if c.params.len() == 1 && c.params[0].1 == Type::Unknown {
                                c.params[0].1 = Type::Scalar(el_ty.clone());
                            }
                        }
                    }
                    // `t.reduce(init, |acc, x| ..)`: the running value and each element both
                    // have the element type, and a bare literal `init` takes it too.
                    if _method.as_ref() == "reduce" && args.len() == 2 {
                        if let Expr::Closure(c) = &mut args[1] {
                            for (_, ty) in c.params.iter_mut() {
                                if *ty == Type::Unknown {
                                    *ty = Type::Scalar(el_ty.clone());
                                }
                            }
                        }
                        reduce_init_ty = Some(Type::Scalar(el_ty.clone()));
                    }
                }

                // Check each argument once, keeping its type. A linear arg (e.g. a closure
                // struct passed to `.map`) is consumed by this pass, so re-checking it later for
                // generic deduction would see it moved and yield `Unknown` — reuse these instead.
                let mut borrowed_snapshots = HashMap::new();
                for operand in std::iter::once(&**obj).chain(args.iter()) {
                    if let Some((base, _)) = self.arg_reborrow_var(operand) {
                        borrowed_snapshots
                            .entry(base.clone())
                            .or_insert_with(|| self.borrow.snapshot_base(&base));
                    }
                }
                let errors_before_args = self.errors.inner.len();
                let moved_before_args = self.moved_marks_before_arguments(receiver_place.as_ref());
                let receiver = match &base_ty {
                    Type::Borrow { inner, .. } => &**inner,
                    ty => ty,
                };
                let of_a_struct = matches!(receiver, Type::Struct(..) | Type::GenericInstance(..));
                let mut checked_arg_types: Vec<Type> = Vec::with_capacity(args.len());
                let mut kept_by_arguments = Vec::new();
                let held = !args.is_empty()
                    && self.hold_for_the_arguments(
                        receiver_place.as_ref(),
                        false,
                        before_operands.as_ref(),
                    );
                let operand_borrows = !args.is_empty() && self.start_operand_borrows();
                // `v[0].add(grow(&mut v))` must not compile: `grow` could free the element.
                let receiver_hold = !args.is_empty()
                    && self.borrow_the_receiver_for_the_arguments(
                        receiver_place.as_ref(),
                        &base_ty,
                        _method.as_ref(),
                    );
                for (i, arg) in args.iter_mut().enumerate() {
                    if i > 0 {
                        self.hold_the_borrows_of_the_operands(held, before_operands.as_ref());
                    }
                    let result_before = self.borrows_of_the_result_before(arg);
                    self.next_operand(
                        operands,
                        Self::used_after_operand(&held_names, &arg_names, i),
                    );
                    // `reduce`'s start value gets an expected type here, and so does a
                    // `splat(x)` given to a method of a vector: the vector's type. Every other
                    // argument keeps the one it inherits.
                    let splat_ty = (is_bare_splat(arg) && matches!(receiver, Type::Simd(..)))
                        .then(|| receiver.clone());
                    let before_arg = (self.current_assignment_target.holder().is_some()
                        && !self.speculating)
                        .then(|| (self.borrow.snapshot(), self.loop_log_mark()));
                    let expected = reduce_init_ty.clone().filter(|_| i == 0).or(splat_ty);
                    let ty = self.check_operand(operand_borrows, arg, |c, arg| match expected {
                        // A method of a struct is written in Vx, as a function is.
                        None if of_a_struct => {
                            c.check_whole_value(arg, |c, e| c.check_expr_type(e))
                        }
                        None => c.check_expr_type(arg),
                        Some(init_ty) => {
                            let prev = c.expected_type.replace(init_ty);
                            let ty = c.check_expr_type(arg);
                            c.expected_type = prev;
                            ty
                        }
                    });
                    if let (Some((before, mark)), Some(target)) =
                        (&before_arg, self.current_assignment_target.holder())
                    {
                        if !self.type_can_hold_reference(&ty) {
                            self.forget_new_borrows_of_tracked(&target, before, mark);
                        }
                    }
                    self.hold_the_value(arg, &ty, arg_names.get(i), &mut held_names);
                    if let Some(gave) = self.borrows_the_argument_gave_the_result(result_before) {
                        kept_by_arguments.push((i, gave));
                    }
                    checked_arg_types.push(ty);
                }
                self.end_the_receiver_borrow(receiver_hold);
                self.end_operand_borrows(operand_borrows);
                self.release_the_arguments(held);
                self.end_the_operands(operands);
                self.refuse_a_move_of_the_receiver(
                    receiver_place.as_ref(),
                    moved_before_args,
                    errors_before_args,
                    false,
                );

                if let Type::Module(ref path, ref exports) = base_ty {
                    if let Some(exported_ty) = exports.get(_method) {
                        let prefix = TypeChecker::mangle_path(path);
                        let mangled_name = format!("{}_{}", prefix, _method);
                        self.record_call_edge(&mangled_name, &method_span);
                        let func_call = Expr::FunctionCall(FunctionCallExpr {
                            owner_type_args: None,
                            name: crate::symbol::Symbol::from(mangled_name.as_str()),
                            local: None,
                            type_args: None,
                            args: args.clone(),
                            span: Span::default(),
                            by_the_compiler: false,
                        });
                        *expr = func_call;
                        return exported_ty.clone();
                    } else {
                        self.errors.push(format!(
                            "Module '{}' does not export function '{}'",
                            path, _method
                        ));
                        return Type::Unknown;
                    }
                }

                // `t.extent(i)`: the run-time extent of dimension `i`, an i32. Rewritten to the
                // indexed-member form both lowerings carry, under a member name no source can
                // spell, so a written `.shape` is refused while this is not.
                if _method.as_ref() == "extent" {
                    if let Some((_, dims, _)) = Self::as_tensor_operand(&base_ty) {
                        let rank = dims.len();
                        let index = match args.as_slice() {
                            [Expr::Number(n)] => n.value.as_ref().parse::<usize>().ok(),
                            _ => None,
                        };
                        let Some(i) = index else {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3025,
                                "`extent(i)` takes one literal dimension index".to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&method_span)),
                            );
                            return Type::Scalar(ElementType::I32);
                        };
                        if i >= rank {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3025,
                                format!(
                                    "`extent({i})` is out of range: the tensor has rank {rank}"
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&method_span)),
                            );
                            return Type::Scalar(ElementType::I32);
                        }
                        let index = args[0].clone();
                        *expr = Expr::IndexAccess(IndexAccessExpr::new(
                            Box::new(Expr::MemberAccess(MemberAccessExpr::new(
                                obj.clone(),
                                crate::symbol::Symbol::from("$extent"),
                                method_span,
                            ))),
                            Box::new(index),
                            method_span,
                        ));
                        return Type::Scalar(ElementType::I32);
                    }
                }

                // `t.len()`: the extent of the outermost axis, the same read as `t.extent(0)`,
                // so `for i in 0..t.len() { t[i] }` visits exactly the positions `t[i]` accepts.
                // Typed `i32` like `extent` and like `Vec::len`. A rank-0 tensor holds one value
                // and has no axis to count, so it is refused rather than answered.
                if _method.as_ref() == "len" {
                    // A `Distinct` tensor has the length of its tensor.
                    let counted = match &base_ty {
                        Type::Borrow { inner, .. } => inner.as_ref(),
                        t => t,
                    };
                    let counted = match counted {
                        Type::Distinct(t) | Type::DisjointRanges(t) => t.as_ref(),
                        _ => &base_ty,
                    };
                    if let Some((_, dims, _)) = Self::as_tensor_operand(counted) {
                        if !args.is_empty() {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3025,
                                "`len()` takes no arguments; `extent(i)` reads one axis"
                                    .to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&method_span)),
                            );
                            return Type::Scalar(ElementType::I32);
                        }
                        if dims.is_empty() {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3025,
                                "`len()` on a rank-0 tensor: a scalar has no outermost axis to count"
                                    .to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&method_span)),
                            );
                            return Type::Scalar(ElementType::I32);
                        }
                        *expr = Expr::IndexAccess(IndexAccessExpr::new(
                            Box::new(Expr::MemberAccess(MemberAccessExpr::new(
                                obj.clone(),
                                crate::symbol::Symbol::from("$extent"),
                                method_span,
                            ))),
                            Box::new(Expr::Number(NumberExpr::new(
                                "0".to_string(),
                                None,
                                method_span,
                            ))),
                            method_span,
                        ));
                        return Type::Scalar(ElementType::I32);
                    }
                }

                // A placement query no comparison folded: nothing at run time holds a
                // placement, so it has no value here.
                if _method.as_ref() == "topology"
                    && matches!(base_ty, Type::Pinned(..) | Type::Tensor(..))
                {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3026,
                        "a placement query is decided at compile time: compare `.topology()` \
                         with `Some(Topology::..)` or `None`"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&method_span)),
                    );
                }
                if matches!(_method.as_ref(), "reshape" | "transpose") {
                    self.check_not_a_broadcast(obj, &base_ty, &format!("`{_method}`"));
                }
                if let Some((ty, replace_with_obj)) =
                    self.resolve_intrinsic_method(&base_ty, _method, args, &method_span)
                {
                    if replace_with_obj {
                        *expr = *obj.clone();
                    }
                    return ty;
                }

                // Dynamic Method Resolution
                let mut mapping = HashMap::new();
                let errors_before = self.errors.error_count();
                let found_method = self.resolve_method_in_impls(&base_ty, _method, &mut mapping);
                // Two impls that tie for the call get E3035, and no second error.
                let tie_reported = self.errors.error_count() > errors_before;
                if let Some((generic_method, ib)) = found_method {
                    let shown = format!("{}::{}", impl_type_name(&ib.target_type), _method);
                    match &ib.trait_name {
                        None => self.refuse_a_private_function(
                            &shown,
                            _method.as_ref(),
                            &FunctionPlace::of(&generic_method),
                            &method_span,
                        ),
                        Some(t) => {
                            self.refuse_a_private_trait_method(&shown, t, &method_span);
                            let how = ImplUse::Method(&shown);
                            self.refuse_a_pkg_impl(&ib, &base_ty, how, &method_span);
                        }
                    }
                    self.refuse_pkg_impls_for_impl_bounds(&ib, &mapping, &shown, &method_span);
                    let after_self: Vec<Type> = generic_method
                        .params
                        .iter()
                        .skip(1)
                        .map(|(_, t)| t.clone())
                        .collect();
                    if self.fill_caller_arg(&after_self, args, &method_span) {
                        let last = args.last_mut().expect("the filled argument");
                        checked_arg_types.push(self.check_expr_type(last));
                    }
                    // An `unsafe fn` method needs an unsafe context at its call, exactly as a
                    // free function does. Only the resolution differs, so the rule is repeated
                    // here rather than shared: a method never reaches `env.functions`.
                    if generic_method.is_unsafe && self.unsafe_is_missing() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E5001,
                            format!(
                                "Call to unsafe method '{}' is unsafe and requires unsafe \
                                 function or block",
                                _method
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&method_span)),
                        );
                    }
                    // The receiver counts as the first borrowed argument when `self` is a reference.
                    let mut borrows = std::iter::once(&**obj)
                        .chain(args.iter())
                        .zip(generic_method.params.iter())
                        .filter_map(|(operand, (_, param_ty))| match param_ty {
                            Type::Borrow { is_mut, .. } => self
                                .arg_reborrow_var(operand)
                                .map(|(base, path)| (base, path, *is_mut)),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let held = std::iter::once(&**obj)
                        .chain(args.iter())
                        .zip(generic_method.params.iter())
                        .filter_map(|(operand, (_, param_ty))| match operand {
                            Expr::Identifier(id)
                                if !Self::is_ref_type(param_ty)
                                    && self.result_can_hold_reference(param_ty) =>
                            {
                                Some(self.holder_of_use(id))
                            }
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    self.copies_out_of_the_receiver(
                        obj,
                        args,
                        &generic_method.params,
                        &checked_arg_types,
                        &borrowed_snapshots,
                        &mut borrows,
                    );
                    Self::add_held_borrows(&mut borrows, &held, &borrowed_snapshots);
                    self.check_overlapping_borrows(
                        &borrows,
                        &borrowed_snapshots,
                        errors_before_args,
                        &method_span,
                        "call",
                    );
                    // `w.peek()` passes `&w`, which the rewrite adds and checks only
                    // speculatively, so it is checked here, as a written `&w` argument would be.
                    // Through a reference variable `p`, the place is `*p`, and its borrows are
                    // recorded on `p`. A borrow written as the receiver, `(&mut v).push(x)`, was
                    // checked as the receiver was.
                    let receiver_borrow = match generic_method.params.first() {
                        Some((_, Type::Borrow { is_mut, .. }))
                            if !matches!(base_ty, Type::Pointer(..))
                                && !matches!(**obj, Expr::Borrow(_)) =>
                        {
                            self.arg_reborrow_var(obj)
                                .map(|(base, path)| (base, path, *is_mut))
                        }
                        _ => None,
                    };
                    // A method that takes `&mut self` changes a receiver that is not a reference.
                    let takes_mut_self = matches!(
                        generic_method.params.first(),
                        Some((
                            _,
                            Type::Borrow { is_mut: true, .. } | Type::Pointer(_, _, true)
                        ))
                    );
                    if takes_mut_self && !matches!(base_ty, Type::Borrow { .. } | Type::Pointer(..))
                    {
                        if let Some(root) = &receiver_root {
                            self.note_changed(root);
                        }
                    }
                    if takes_mut_self {
                        self.note_a_change_to(obj);
                    }
                    // `x.drop()` would run `drop`, and `x` would be dropped again when its owner
                    // gives it up, as in Rust.
                    if ib.trait_name.as_deref() == Some("Drop")
                        && _method.as_ref() == "drop"
                        && !self.speculating
                    {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4012,
                            "`drop` is called for you when a value is dropped, and cannot be \
                             called by hand. To drop a value early, write `drop(x)` (from \
                             `core::mem`)",
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&method_span)),
                        );
                    }
                    // A method that takes `self` by value moves its receiver: `w.into_iter()`.
                    let self_by_value = generic_method.params.first().is_some_and(|(_, t)| {
                        !matches!(t, Type::Borrow { .. } | Type::Pointer(..))
                    });
                    // Through a reference or a raw pointer, the call takes `*r`, as `f(*r)` does.
                    if self_by_value && !self.speculating {
                        self.check_receiver_taken_through(&base_ty, _method, &method_span);
                    }
                    // The method reads or changes the value that a raw pointer points at, as
                    // `p.field` does.
                    if matches!(base_ty, Type::Pointer(..)) && !self.speculating {
                        let what = format!("Calling `{_method}` through a raw pointer");
                        self.require_unsafe_raw_access(&what, &method_span);
                    }
                    // Where the result may point. The receiver is argument 0.
                    let summary = self.env.method_provenance_of(&ib, _method.as_ref());
                    if consume
                        && self_by_value
                        && !matches!(base_ty, Type::Borrow { .. } | Type::Pointer(..))
                        && base_ty.is_linear()
                        && !self.is_copy(&base_ty)
                    {
                        match &**obj {
                            Expr::Identifier(id)
                                if !self.refuse_move_behind_ref(id, &id.name, &id.span) =>
                            {
                                self.consume_use(id);
                            }
                            // `p.a.take()` moves `p.a` out of `p`, as `take(p.a)` does.
                            Expr::MemberAccess(_) => self.move_field_out(obj, &base_ty),
                            _ => {}
                        }
                    }
                    let method_params = generic_method.params.clone();
                    // The receiver is the first operand.
                    let operands: Vec<&Expr> = std::iter::once(&**obj).chain(args.iter()).collect();
                    let param_tys: Vec<Type> =
                        method_params.iter().map(|(_, t)| t.clone()).collect();
                    self.check_broadcasts_passed(_method.as_ref(), &param_tys, &operands);
                    let (ret_ty, func_call) = self.instantiate_method_call_rewrite(
                        generic_method,
                        mapping,
                        &base_ty,
                        &ib,
                        obj,
                        args.as_slice(),
                        &checked_arg_types,
                        consume,
                        method_span,
                    );
                    // A result that cannot hold a reference, such as a number or a struct of
                    // owned fields, ends the borrows its arguments made, as for a function
                    // call: `let same = a.compare(&b)` leaves `b` free to assign.
                    let holds_no_reference =
                        !matches!(&ret_ty, Type::Scalar(ElementType::Generic(_)))
                            && !self.type_can_hold_reference(&ret_ty);
                    if holds_no_reference && !self.speculating {
                        if let Some(before) = &before_operands {
                            let bases: Vec<crate::hir::borrow_cx::BorrowedVar> =
                                self.borrow.snapshot().into_keys().collect();
                            for base in bases {
                                let prev: &[BorrowRecord] =
                                    before.get(&base).map(Vec::as_slice).unwrap_or(&[]);
                                self.borrow.retain_present(
                                    &base,
                                    prev,
                                    self.current_assignment_target.holder().as_ref(),
                                );
                            }
                        }
                    }
                    // A returned reference keeps the receiver borrowed while it is used.
                    let holds_ref =
                        !Self::is_ref_type(&ret_ty) && self.result_can_hold_reference(&ret_ty);
                    let returns_ref = matches!(ret_ty, Type::Borrow { .. }) || holds_ref;
                    // The summary of the checked instance follows the calls in its body, which
                    // the summary of the generic method cannot.
                    let summary = match &func_call {
                        Expr::FunctionCall(fc) => {
                            match self.mono.return_provenances.get(&fc.name) {
                                Some(p)
                                    if *p != crate::hir::provenance::ReturnProvenance::AnyParam =>
                                {
                                    *p
                                }
                                _ => summary,
                            }
                        }
                        _ => crate::hir::provenance::ReturnProvenance::AnyParam,
                    };
                    let keeps_borrow = returns_ref && summary.includes(0);
                    if let Some((base, path, is_mut)) = receiver_borrow {
                        self.track_reference_arg_borrow(
                            &base,
                            path,
                            is_mut,
                            Self::is_mut_ref(&ret_ty) || (holds_ref && is_mut),
                            keeps_borrow,
                            &method_span,
                        );
                    }
                    // The result may point where a reference that the receiver holds points:
                    // after `let x = it.next()`, `x` holds the borrow of the vector that `it`
                    // holds. After `let r = m.get_mut()` with `m : &mut S`, `r` holds every
                    // borrow `m` holds.
                    if returns_ref && summary.holds(0) && !self.speculating {
                        if let Some((receiver, _)) = self.arg_reborrow_var(obj) {
                            self.copy_borrows_to_call_result(&as_holder(&receiver));
                        }
                    }
                    if returns_ref && !self.speculating {
                        self.commit_method_arg_borrows(
                            obj,
                            args,
                            &method_params,
                            &summary,
                            &borrowed_snapshots,
                            &kept_by_arguments,
                            (Self::is_mut_ref(&ret_ty), holds_ref),
                            &method_span,
                        );
                    }
                    // The rewritten call is checked only speculatively, so its `requires` is
                    // proved here.
                    if let Expr::FunctionCall(fc) = &func_call {
                        self.check_call_requires(
                            fc.name.as_ref(),
                            _method.as_ref(),
                            &fc.args,
                            &method_span,
                        );
                    }
                    *expr = func_call;
                    return ret_ty;
                }

                // Fallback for hardcoded mock methods
                if matches!(
                    _method.as_ref(),
                    "to_device"
                        | "to_device_relaxed"
                        | "to_sram"
                        | "to_sram_relaxed"
                        | "to_gpu"
                        | "to_gpu_relaxed"
                ) {
                    // Device-placement transfers. The `_relaxed` variants are the escape
                    // hatch that omits the synchronizing release / DMA-completion wait.
                    // Read before reassigning `*expr`, since `_method` borrows from it.
                    let m = _method.as_ref();
                    let is_relaxed = m.ends_with("_relaxed");
                    let target_mem = if m.starts_with("to_sram") {
                        MemorySpace::LocalSRAM // accelerator-core scratchpad
                    } else if m.starts_with("to_gpu") {
                        MemorySpace::GpuHbm // discrete-GPU device memory (NVPTX side)
                    } else {
                        MemorySpace::NPUHBM // to_device: default NPU[0]
                    };
                    *expr = Expr::Transfer(TransferExpr {
                        expr: obj.clone(),
                        space: target_mem,
                        device: None,
                        cost: None,
                        lowering: None,
                        is_async: false,
                        shared: false,
                        read_only_source: false,
                        source_borrowed_for_call: false,
                        route_index: None,
                        span: method_span,
                    });
                    // Mark it so the per-seam obligation in `check_transfer_expr` sends
                    // published payloads to TOP (a stale read).
                    self.seam.pending_relaxed = is_relaxed;
                    return self.check_transfer_expr(expr, consume);
                } else if _method.as_ref() == "to_host" {
                    let target_mem = MemorySpace::CPUDRAM;
                    base_ty = Type::Pinned(Box::new(base_ty), Topology::CPU);
                    *expr = Expr::Transfer(TransferExpr {
                        expr: obj.clone(),
                        space: target_mem,
                        device: None,
                        cost: None,
                        lowering: None,
                        is_async: false,
                        shared: false,
                        read_only_source: false,
                        source_borrowed_for_call: false,
                        route_index: None,
                        span: Span::default(),
                    });
                } else if _method.as_ref() == "as_ptr" || **_method == *"as_mut_ptr" {
                    let is_mut = _method.as_ref() == "as_mut_ptr";
                    // A tensor's `as_ptr()` is a pointer to its first element, placed where the
                    // tensor is: `Tensor<f32, [4], Memory::GPU_HBM>` gives
                    // `*const f32 in Memory::GPU_HBM`. Taking the address does not read the
                    // shape, so both tensor spellings answer here (Vx#399), and a borrowed
                    // tensor answers the same as the tensor.
                    let element_pointer =
                        |is_mut: bool, el: &ElementType, place: &Option<Placement>| {
                            Type::Pointer(Box::new(Type::Scalar(el.clone())), place.clone(), is_mut)
                        };
                    match &base_ty {
                        Type::Tensor(el, _, place) => {
                            // The tensor can be written through the pointer, so it changes.
                            if is_mut {
                                if let Some(root) = &receiver_root {
                                    self.note_changed(root);
                                }
                                self.note_a_change_to(obj);
                            }
                            base_ty = element_pointer(is_mut, el, place);
                        }
                        Type::Borrow {
                            inner,
                            mem_space: mem,
                            is_mut: mutability,
                            ..
                        } => {
                            if is_mut && !mutability {
                                self.errors.push(
                                    "Cannot get mutable pointer from immutable borrow".to_string(),
                                );
                            }
                            base_ty = match inner.as_ref() {
                                Type::Tensor(el, _, place) => element_pointer(is_mut, el, place),
                                _ => {
                                    let place = mem
                                        .as_ref()
                                        .map(|m| crate::syntax::Placement::at(m.clone()));
                                    Type::Pointer(inner.clone(), place, is_mut)
                                }
                            };
                        }
                        Type::Pointer(_, _, _) => {
                            self.errors.push("Already a pointer".to_string());
                        }
                        // The token of a `transfer_async`: the address that its copy fills. The
                        // copy may still run, so the token gives no `as_mut_ptr`.
                        token
                            if !is_mut
                                && matches!(
                                    crate::syntax::types::transfer_token_inner(token),
                                    Some(Type::Tensor(..))
                                ) =>
                        {
                            let Some(Type::Tensor(el, _, place)) =
                                crate::syntax::types::transfer_token_inner(token)
                            else {
                                unreachable!("matched above")
                            };
                            base_ty = element_pointer(false, el, place);
                        }
                        _ => {
                            self.errors
                                .push(format!("Cannot call {} on {}", _method, base_ty));
                            // The call gives no pointer, and no value of the type of its base.
                            base_ty = Type::Unknown;
                        }
                    }
                } else if _method.as_ref() == "len" {
                    match &base_ty {
                        // A tensor's `len()` was rewritten to `extent(0)` above, so only a
                        // borrow or pointer of something else still lands here.
                        Type::Borrow { .. } | Type::Pointer(_, _, _) => {
                            base_ty = Type::Scalar(ElementType::I64);
                        }
                        _ => {
                            self.errors.push(format!("Cannot call len on {}", base_ty));
                        }
                    }
                } else {
                    // A method that is not found might have changed its receiver; assume so,
                    // so the error does not also bring a warning that its `mut` is not needed.
                    if let Some(root) = &receiver_root {
                        self.note_changed(root);
                    }
                    if _method.as_ref() == "is_standard_error" {
                        // `print_s!` and `println_s!` call it on their first argument.
                        if !self.speculating {
                            self.errors.push(format!(
                                "the first argument of `print_s!` or `println_s!` is the right to \
                                 print: a `Stdout` or a `Stderr` from `root`, or a reference to \
                                 one. Its type is `{base_ty}`"
                            ));
                        }
                        base_ty = Type::Scalar(ElementType::Bool);
                    } else if !self.speculating && !tie_reported {
                        self.errors.push(format!(
                            "Method '{}' not found on type {}",
                            _method, base_ty
                        ));
                    }
                }
                base_ty
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// Resolve a callee's `(param types, return type)` for the reborrow analysis (#243, #268). The
    /// return type's *reference shape* (is it a reference? which parameters are references?) is all
    /// the reborrow decision needs; the summary (`return_provenance_of`) supplies which parameter
    /// the return derives from, defaulting to `AnyParam` where unknown.
    ///
    /// **Generics resolve to their declared signature** without instantiation: params/return may
    /// carry type variables, but `&T`/`&mut T` are still references, so a reborrow through a generic
    /// callee (bc9 through a generic, #268) is tracked conservatively instead of leaking untracked.
    /// A generic returning a non-reference has a non-reference declared return, so nothing persists —
    /// no false positive. Only genuinely unresolvable callees (closures resolved via other rules,
    /// `dyn`, intrinsics) still return `None`.
    ///
    /// **Function-pointer / closure *values*** (a parameter or local of `fn(..)->..` type, #268)
    /// carry their signature in their type, so a reborrow through `f(m)` is tracked even though which
    /// function `f` holds is unknown — the aliasing depends only on the signature. Checked first so a
    /// shadowing local wins over a same-named global function.
    /// Can a call's result, of type `ret`, hold a reference to one of the call's arguments? A
    /// type parameter or an unknown type says yes to `type_can_hold_reference`, which would keep
    /// every argument of `fn id<T>(x : &T) -> T` borrowed, so neither counts here.
    pub(crate) fn result_can_hold_reference(&self, ret: &Type) -> bool {
        !matches!(ret, Type::Generic(..) | Type::Unknown) && self.type_can_hold_reference(ret)
    }

    pub(crate) fn resolve_callee_ref_signature(
        &self,
        callee: &IdentifierExpr,
    ) -> Option<(Vec<Type>, Type)> {
        let resolved_name = callee.name.as_ref();
        if let Some((Type::Function(params, ret, _) | Type::Closure(params, ret), _)) =
            self.lookup_local(callee)
        {
            return Some((params.clone(), (**ret).clone()));
        }
        // A closure *value* (`f` typed `Closure_N`): resolve its generated `Closure_N_call` and drop
        // the synthetic environment parameter (the leading `skip(1)`), so its reference arguments
        // line up with the call's arguments. Without this, a reborrow through a closure (`let r =
        // f(m); insert(m, ..)`) was tracked by nothing — the escape rule caught the unsound case only
        // incidentally, and over-rejected the sound one (#269).
        let closure_call: Option<String> = match self.lookup_local(callee) {
            Some((Type::Struct(sname, _), _)) if sname.starts_with("Closure_") => {
                Some(format!("{}_call", sname))
            }
            _ => None,
        };
        if let Some(call_name) = closure_call {
            if let Some(f) = self
                .mono
                .functions
                .iter()
                .find(|f| f.0.name.as_ref() == call_name)
            {
                return Some((
                    f.0.params.iter().skip(1).map(|(_, t)| t.clone()).collect(),
                    f.0.return_type.clone(),
                ));
            }
            if let Some(f) = self.env.syntax_functions.get(call_name.as_str()) {
                return Some((
                    f.params.iter().skip(1).map(|(_, t)| t.clone()).collect(),
                    f.return_type.clone(),
                ));
            }
        }
        if let Some(f) = self
            .mono
            .functions
            .iter()
            .find(|f| f.0.name.as_ref() == resolved_name)
        {
            return Some((
                f.0.params.iter().map(|(_, t)| t.clone()).collect(),
                f.0.return_type.clone(),
            ));
        }
        if let Some(f) = self.env.syntax_functions.get(resolved_name) {
            if f.generics.is_empty() {
                return Some((
                    f.params.iter().map(|(_, t)| t.clone()).collect(),
                    f.return_type.clone(),
                ));
            }
        }
        // Generic callee: its declared signature (the name may carry explicit type args, e.g.
        // `pass<i32>`, so strip them to the base name the generic table is keyed by).
        let base = resolved_name.split('<').next().unwrap_or(resolved_name);
        if let Some((gf, _)) = self.env.generic_functions.get(base) {
            return Some((
                gf.params.iter().map(|(_, t)| t.clone()).collect(),
                gf.return_type.clone(),
            ));
        }
        // `Type::method(..)`: the method's declared signature, found the way
        // `check_static_method_call` finds it. Before its first instance exists, nothing else
        // knows it, and a reference the call returns would keep no borrow.
        if let Some(sig) = self.static_method_signature(resolved_name) {
            return Some(sig);
        }
        // A function from an `extern` block. Without its signature, none of the borrows its
        // arguments make would end when the call returns.
        if let Some(ext) = self
            .env
            .externs
            .iter()
            .find(|e| e.name.as_ref() == resolved_name)
        {
            return Some((
                ext.params.iter().map(|(_, t)| t.clone()).collect(),
                ext.return_type.clone(),
            ));
        }
        // An *imported* callee resolved from a merged `.vxlib` interface (#219 flip, phase 2) has no
        // AST in this compile, so it is absent from the env tables above — but its signature lives in
        // the frozen registry's `fn_sigs`. Resolving it there is what lets the borrow checker
        // reborrow-track (and, via `ret_prov`, provenance-refine) a cross-module reference call.
        // Checked last so a local definition always shadows a same-named import.
        if let Some(sig) = self
            .worker
            .global
            .registry
            .fn_sigs
            .get(&crate::symbol::Symbol::from(resolved_name))
        {
            return Some((sig.params.clone(), sig.ret_ty.clone()));
        }
        None
    }

    /// The declared signature of `Type::method`: the inherent impl's method, or the one trait
    /// impl that has it. `None` when two traits' impls have it, since only the arguments can
    /// choose between them.
    fn static_method_signature(&self, name: &str) -> Option<(Vec<Type>, Type)> {
        let (ty, method) = name.split_once("::")?;
        let ty = ty.split('<').next().unwrap_or(ty);
        let mut from_traits = Vec::new();
        for (trait_key, impl_blocks) in self.env.impls.iter() {
            for ib in impl_blocks {
                let target = match &ib.target_type {
                    Type::Struct(n, _) | Type::Enum(n, _) | Type::Generic(n, _) => n.as_ref(),
                    Type::GenericInstance(inner, _) => match &**inner {
                        Type::Struct(n, _) | Type::Enum(n, _) => n.as_ref(),
                        _ => continue,
                    },
                    _ => continue,
                };
                if target != ty {
                    continue;
                }
                let Some(m) = ib.methods.iter().find(|m| m.name.as_ref() == method) else {
                    continue;
                };
                let sig = (
                    m.params.iter().map(|(_, t)| t.clone()).collect(),
                    m.return_type.clone(),
                );
                if trait_key.as_ref() == "_inherent" {
                    return Some(sig);
                }
                from_traits.push(sig);
            }
        }
        if from_traits.len() == 1 {
            from_traits.pop()
        } else {
            None
        }
    }

    /// `t.reshape([d0, d1, ..])`, optionally with `PadMode::Pad` or `PadMode::Trim`. Every
    /// error here is E3047. After one, the call's type is the shape it asked for when that is
    /// known, and `Unknown` otherwise, so a `let` that names the same shape does not report a
    /// second mismatch.
    fn check_reshape(&mut self, base_ty: &Type, args: &[Expr], span: &crate::syntax::Span) -> Type {
        let Type::Tensor(el_ty, dims, top) = base_ty else {
            unreachable!("reshape is only checked on a tensor");
        };
        let error = |s: &mut Self, msg: String| {
            s.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3047,
                msg,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        };
        if args.is_empty() || args.len() > 2 {
            error(
                self,
                "reshape takes the new shape, and optionally PadMode::Pad or PadMode::Trim"
                    .to_string(),
            );
            return Type::Unknown;
        }

        // `None` is an exact reshape; otherwise "Pad" or "Trim".
        let mut mode_name = None;
        if let Some(mode) = args.get(1) {
            match mode {
                Expr::EnumVariant(EnumVariantExpr {
                    enum_name,
                    variant_name,
                    ..
                }) if enum_name.as_ref() == "PadMode"
                    && matches!(variant_name.as_ref(), "Pad" | "Trim") =>
                {
                    mode_name = Some(variant_name.as_ref().to_string())
                }
                _ => error(
                    self,
                    "the second argument of reshape must be PadMode::Pad or PadMode::Trim"
                        .to_string(),
                ),
            }
        }

        let Expr::Array(ArrayExpr {
            elements: new_dims, ..
        }) = &args[0]
        else {
            error(
                self,
                "reshape takes the new shape as an array of sizes, such as [4, 4]".to_string(),
            );
            return Type::Unknown;
        };
        let target = Type::Tensor(
            el_ty.clone(),
            new_dims.iter().cloned().map(Dim::Static).collect(),
            top.clone(),
        );

        let empty_env = HashMap::new();
        let count = |s: &mut Self, sizes: Vec<Option<&Expr>>| -> Option<f64> {
            let mut n = 1.0;
            for e in sizes {
                n *= e
                    .and_then(|e| s.eval_expr(e, &empty_env))
                    .and_then(|v| v.as_f64())?;
            }
            Some(n)
        };
        let Some(src_elements) = count(self, dims.iter().map(|d| d.as_static()).collect()) else {
            error(
                self,
                format!(
                    "reshape needs a tensor whose sizes are known while compiling, not {base_ty}"
                ),
            );
            return target;
        };
        let Some(target_elements) = count(self, new_dims.iter().map(Some).collect()) else {
            error(
                self,
                "reshape needs a new shape whose sizes are known while compiling".to_string(),
            );
            return Type::Unknown;
        };

        // Without `Pad` a reshape is a view of the source's buffer, so it can keep fewer elements
        // but never add any. `Pad` copies into a new buffer, which can be larger.
        let counts = format!("{base_ty} has {src_elements}, the new shape has {target_elements}");
        let msg = if mode_name.as_deref() == Some("Pad") && top.is_some() {
            Some(format!(
                "PadMode::Pad of a tensor placed in a memory space is not supported yet: \
                 {base_ty}"
            ))
        } else if (src_elements - target_elements).abs() <= 1e-6 {
            None
        } else {
            match (mode_name.as_deref(), target_elements > src_elements) {
                (None, _) => Some(format!(
                    "reshape cannot change the number of elements: {counts}"
                )),
                (Some("Trim"), true) => Some(format!(
                    "PadMode::Trim keeps the first elements, so it cannot make a larger tensor: \
                     {counts}"
                )),
                (Some("Pad"), false) => Some(format!(
                    "PadMode::Pad cannot make a smaller tensor: {counts}; use PadMode::Trim to \
                     keep the first elements"
                )),
                (Some("Pad"), true) | (Some("Trim"), false) => None,
                (Some(other), _) => unreachable!("reshape mode {other} was refused above"),
            }
        };
        if let Some(msg) = msg {
            error(self, msg);
        }
        target
    }

    /// `t.pad([d0, d1, ..])`: a new tensor of that shape, with `t` at the start of every axis
    /// and zeros after it. Every error here is E3047, like `reshape`'s.
    fn check_pad(&mut self, base_ty: &Type, args: &[Expr], span: &crate::syntax::Span) -> Type {
        let Type::Tensor(el_ty, dims, top) = base_ty else {
            unreachable!("pad is only checked on a tensor");
        };
        let error = |s: &mut Self, msg: String| {
            s.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3047,
                msg,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        };
        let [Expr::Array(ArrayExpr {
            elements: new_dims, ..
        })] = args
        else {
            error(
                self,
                "pad takes the new shape as an array of sizes, such as [4, 4]".to_string(),
            );
            return Type::Unknown;
        };
        let target = Type::Tensor(
            el_ty.clone(),
            new_dims.iter().cloned().map(Dim::Static).collect(),
            top.clone(),
        );
        if top.is_some() {
            error(
                self,
                format!("pad of a tensor placed in a memory space is not supported yet: {base_ty}"),
            );
            return target;
        }
        if new_dims.len() != dims.len() {
            error(
                self,
                format!(
                    "pad keeps the number of axes: {base_ty} has {}, the new shape has {}",
                    dims.len(),
                    new_dims.len()
                ),
            );
            return target;
        }
        let empty_env = HashMap::new();
        for (axis, (old, new)) in dims.iter().zip(new_dims).enumerate() {
            let old = old
                .as_static()
                .and_then(|e| self.eval_expr(e, &empty_env))
                .and_then(|v| v.as_f64());
            let new = self.eval_expr(new, &empty_env).and_then(|v| v.as_f64());
            let Some(old) = old else {
                error(
                    self,
                    format!(
                        "pad needs a tensor whose sizes are known while compiling, not {base_ty}"
                    ),
                );
                return target;
            };
            let Some(new) = new else {
                error(
                    self,
                    "pad needs a new shape whose sizes are known while compiling".to_string(),
                );
                return target;
            };
            if new < old {
                error(
                    self,
                    format!(
                        "pad cannot make an axis smaller: axis {axis} of {base_ty} has {old}, \
                         the new shape has {new}"
                    ),
                );
            }
        }
        target
    }

    /// `t.broadcast([d0, d1, ..])`: a view of `t` with the new shape, as in NumPy. The extents
    /// line up from the right, and a missing leading extent counts as 1. Each extent of `t` is 1,
    /// which repeats, or the new extent. A `?` extent of `t` is checked when the program runs.
    /// Every error here is E3047, like `reshape`'s.
    fn check_broadcast(
        &mut self,
        base_ty: &Type,
        args: &[Expr],
        span: &crate::syntax::Span,
    ) -> Type {
        let Type::Tensor(el_ty, dims, top) = base_ty else {
            unreachable!("broadcast is only checked on a tensor");
        };
        let error = |s: &mut Self, msg: String| {
            s.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3047,
                msg,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        };
        let [Expr::Array(ArrayExpr {
            elements: new_dims, ..
        })] = args
        else {
            error(
                self,
                "broadcast takes the new shape as an array of sizes, such as [3, 4]".to_string(),
            );
            return Type::Unknown;
        };
        let target = Type::Tensor(
            el_ty.clone(),
            new_dims.iter().cloned().map(Dim::Static).collect(),
            top.clone(),
        );
        if new_dims.len() < dims.len() {
            error(
                self,
                format!(
                    "broadcast cannot remove an axis: {base_ty} has {}, the new shape has {}",
                    dims.len(),
                    new_dims.len()
                ),
            );
            return target;
        }
        let empty_env = HashMap::new();
        let mut new_extents = Vec::new();
        for new in new_dims {
            match self.eval_expr(new, &empty_env).and_then(|v| v.as_f64()) {
                Some(n) if n >= 1.0 => new_extents.push(n),
                _ => {
                    error(
                        self,
                        "broadcast needs a new shape of sizes of at least 1, known while \
                         compiling"
                            .to_string(),
                    );
                    return target;
                }
            }
        }
        // Line up from the right: the last axis of `t` with the last axis of the new shape.
        let skipped = new_dims.len() - dims.len();
        for (axis, old) in dims.iter().enumerate() {
            let new = new_extents[skipped + axis];
            let old = old
                .as_static()
                .and_then(|e| self.eval_expr(e, &empty_env))
                .and_then(|v| v.as_f64());
            if let Some(old) = old.filter(|old| *old != 1.0 && *old != new) {
                error(
                    self,
                    format!(
                        "broadcast repeats only an extent of 1: axis {axis} of {base_ty} has \
                         {old}, and the new shape has {new} there"
                    ),
                );
            }
        }
        target
    }

    /// The element type of `t.map(f)` or `v.map(f)`: what `f` returns for one element of type
    /// `el`. `f` is a closure, or the name of a function with one parameter of type `el`. A local
    /// variable that holds a function is refused: the code generators call `f` by its name.
    fn check_map_function(&mut self, arg: &mut Expr, el: &ElementType) -> ElementType {
        let named = match &*arg {
            Expr::Identifier(id) if self.lookup_local(id).is_none() => Some(id.name.clone()),
            _ => None,
        };
        let arg_ty = self.check_expr_type(arg);
        let returns = match (&arg_ty, named) {
            (Type::Struct(name, _), _) if name.starts_with("Closure_") => self
                .mono
                .closure_signatures
                .get(name)
                .map(|(_, ret)| ret.clone()),
            (Type::Function(params, ret, unsafe_fn), Some(name)) => {
                if *unsafe_fn {
                    self.errors
                        .push(format!("map cannot call `{name}`, which is an `unsafe fn`"));
                    None
                } else if params.as_slice() != [Type::Scalar(el.clone())] {
                    let shown: Vec<String> = params.iter().map(|p| p.to_string()).collect();
                    self.errors.push(format!(
                        "map calls its function with one {el}, but `{name}` takes ({})",
                        shown.join(", ")
                    ));
                    None
                } else {
                    Some((**ret).clone())
                }
            }
            _ => {
                self.errors.push(format!(
                    "map takes a closure or the name of a function, got {arg_ty}"
                ));
                None
            }
        };
        // The result has the receiver's shape and the function's result type.
        match returns {
            Some(Type::Scalar(e)) => e,
            None | Some(Type::Unknown) => el.clone(),
            Some(ret) => {
                self.errors.push(format!(
                    "map builds its result from what its function returns, so the function \
                     must return a number or a bool, not {ret}"
                ));
                el.clone()
            }
        }
    }

    pub(crate) fn resolve_intrinsic_method(
        &mut self,
        base_ty: &Type,
        _method: &str,
        args: &mut [Expr],
        span: &crate::syntax::Span,
    ) -> Option<(Type, bool)> {
        // `a.reduce(..)` with `a : &Tensor<..>` reads the tensor it points to, and
        // `a.reshape(..)` and `a.broadcast(..)` are views of it.
        if let Type::Borrow { inner, .. } = base_ty {
            let through = (_method == "reduce" && args.len() == 2)
                || _method == "reshape"
                || _method == "broadcast";
            if through && matches!(**inner, Type::Tensor(..)) {
                return self.resolve_intrinsic_method(inner, _method, args, span);
            }
        }
        if let Type::Pinned(_inner, _top) = base_ty {
            if _method == "topology" {
                if !args.is_empty() {
                    self.errors
                        .push("topology requires 0 arguments".to_string());
                }
                return Some((Type::Struct("Option".into(), None), false));
            }
        }
        // `v.map(f)` on a vector: a vector with as many lanes, each `f` of the lane.
        if let (Type::Simd(el_ty, lanes), "map") = (base_ty, _method) {
            let [arg] = args else {
                self.errors
                    .push("map takes one argument: a closure or a function".to_string());
                return Some((base_ty.clone(), false));
            };
            let elem = self.check_map_function(arg, el_ty);
            return Some((Type::Simd(elem, *lanes), false));
        }

        if let Type::Tensor(el_ty, dims, top) = base_ty {
            if _method == "topology" {
                if !args.is_empty() {
                    self.errors
                        .push("topology requires 0 arguments".to_string());
                }
                return Some((Type::Struct("Option".into(), None), false));
            } else if _method == "clone" {
                if !args.is_empty() {
                    self.errors.push("clone takes no arguments".to_string());
                }
                return Some((
                    Type::Tensor(el_ty.clone(), dims.clone(), top.clone()),
                    false,
                ));
            } else if _method == "reshape" {
                return Some((self.check_reshape(base_ty, args, span), false));
            } else if _method == "pad" {
                return Some((self.check_pad(base_ty, args, span), false));
            } else if _method == "broadcast" {
                return Some((self.check_broadcast(base_ty, args, span), false));
            } else if _method == "iter" {
                if !args.is_empty() {
                    self.errors.push("iter requires 0 arguments".to_string());
                }
                return Some((base_ty.clone(), true));
            } else if _method == "map" {
                let [arg] = args else {
                    self.errors
                        .push("map takes one argument: a closure or a function".to_string());
                    return Some((base_ty.clone(), false));
                };
                let elem = self.check_map_function(arg, el_ty);
                return Some((Type::Tensor(elem, dims.clone(), top.clone()), false));
            } else if _method == "reduce" && args.len() == 2 {
                // The one-argument form is `Iterator::reduce`, which `t.iter()` (rewritten to `t`)
                // also reaches; only this two-argument form is the tensor operation.
                let el_ty = Type::Scalar(el_ty.clone());
                let init_ty = self.check_expr_expecting(&mut args[0], Some(el_ty.clone()), false);
                if init_ty != Type::Unknown && !self.is_assignable(&el_ty, &init_ty) {
                    self.errors.push(format!(
                        "reduce starts from a value of the element type {el_ty}, got {init_ty}"
                    ));
                }
                let closure_ty = self.check_expr_type(&mut args[1]);
                match &closure_ty {
                    Type::Struct(name, _) if name.starts_with("Closure_") => {
                        let returns = self
                            .mono
                            .closure_signatures
                            .get(name)
                            .map(|(params, ret)| (params.len(), ret.clone()));
                        if let Some((count, ret)) = returns {
                            if count != 2 || (ret != Type::Unknown && ret != el_ty) {
                                self.errors.push(format!(
                                    "reduce combines two values of type {el_ty} into one: its \
                                     closure takes |acc, x| and returns {el_ty}"
                                ));
                            }
                        }
                    }
                    _ => self
                        .errors
                        .push(format!("reduce expects a closure, got {closure_ty}")),
                }
                return Some((el_ty, false));
            } else if _method == "transpose" {
                if args.len() != 1 {
                    self.errors.push(
                        "transpose requires exactly 1 argument (an array of permutation indices)"
                            .to_string(),
                    );
                    return Some((base_ty.clone(), false));
                }
                if let Expr::Array(ArrayExpr {
                    elements: perm,
                    span: _,
                }) = &args[0]
                {
                    let empty_env = HashMap::new();
                    let mut new_dims = vec![
                        Dim::Static(Expr::Number(NumberExpr {
                            written: None,
                            value: "0".into(),
                            ty: Some(ElementType::I32),
                            span: Span::default()
                        }));
                        dims.len()
                    ];
                    if perm.len() != dims.len() {
                        self.errors.push(
                            "transpose permutation map length must match tensor rank".to_string(),
                        );
                        return Some((base_ty.clone(), false));
                    }
                    let mut seen = vec![false; dims.len()];
                    for (i, p) in perm.iter().enumerate() {
                        if let Some(v) = self.eval_expr(p, &empty_env).and_then(|v| v.as_f64()) {
                            let v = v as usize;
                            if v >= dims.len() {
                                self.errors
                                    .push("transpose index out of bounds".to_string());
                                return Some((base_ty.clone(), false));
                            }
                            if seen[v] {
                                self.errors.push(
                                    "transpose permutation map must not contain duplicates"
                                        .to_string(),
                                );
                                return Some((base_ty.clone(), false));
                            }
                            seen[v] = true;
                            new_dims[i] = dims[v].clone();
                        } else {
                            self.errors.push(
                                "Cannot statically evaluate transpose permutation index"
                                    .to_string(),
                            );
                            return Some((base_ty.clone(), false));
                        }
                    }
                    return Some((Type::Tensor(el_ty.clone(), new_dims, top.clone()), false));
                } else {
                    self.errors
                        .push("transpose requires an array of permutation indices".to_string());
                    return Some((base_ty.clone(), false));
                }
            }
        }
        None
    }
}

/// The file and package of a function, and which files can call it.
pub(crate) struct FunctionPlace {
    pub file: Option<crate::symbol::Symbol>,
    pub package: Option<crate::symbol::Symbol>,
    pub visibility: Visibility,
}

impl FunctionPlace {
    fn of(f: &crate::syntax::Function) -> Self {
        Self {
            file: f.file.clone(),
            package: f.package.clone(),
            visibility: f.visibility,
        }
    }
}

/// How code uses an impl, for the error E5009.
pub(crate) enum ImplUse<'s> {
    /// A call of the method `Type::method`.
    Method(&'s str),
    /// A call of the generic function `name`, with a bound that the impl satisfies.
    Bound(&'s str),
}

/// `ty` without its `&` and `&mut`.
pub(crate) fn without_refs(mut ty: &Type) -> &Type {
    while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = ty {
        ty = inner;
    }
    ty
}

/// The name of the type of an impl block, with no type arguments: `Vec` for `impl<T> Vec<T>`.
pub(crate) fn impl_type_name(ty: &Type) -> String {
    match ty {
        Type::Struct(name, _) | Type::Enum(name, _) => name.to_string(),
        Type::GenericInstance(base, _) => impl_type_name(base),
        other => other.to_string(),
    }
}

/// The module that defines a common standard type, for the error that asks for its import.
fn standard_type_module(type_name: &str) -> Option<&'static str> {
    match type_name {
        "Option" => Some("core::option"),
        "Result" => Some("core::result"),
        "Vec" => Some("std::vec"),
        "String" => Some("std::string"),
        _ => None,
    }
}

/// The parameters of an instance: each name of `declared` that `mapping` binds, in the order that
/// `declared` lists them and once, then any other name of `mapping`, sorted. The name of the
/// instance lists its type arguments in this order, so it must not depend on a `HashMap`.
fn instance_generics(
    declared: &[decl::GenericParam],
    mapping: &std::collections::HashMap<crate::symbol::Symbol, Type>,
) -> Vec<decl::GenericParam> {
    let mut names: Vec<crate::symbol::Symbol> = Vec::new();
    for g in declared {
        let name = crate::symbol::Symbol::from(g.name());
        if mapping.contains_key(&name) && !names.contains(&name) {
            names.push(name);
        }
    }
    let mut rest: Vec<crate::symbol::Symbol> = mapping
        .keys()
        .filter(|k| !names.contains(k))
        .cloned()
        .collect();
    rest.sort();
    names.extend(rest);
    names
        .into_iter()
        .map(|name| decl::GenericParam::Type {
            name,
            bounds: Vec::new(),
        })
        .collect()
}

#[cfg(test)]
mod path_separator_tests {
    use super::top_level_path_sep;

    #[test]
    fn return_arrows_do_not_close_generic_arguments() {
        for receiver in [
            "Vec<|| -> void>",
            "Vec<|| -> Vec<i32>>",
            "Vec<|| -> || -> void>",
            "Vec<Vec<|| -> void>>",
            "Vec<|| -> core::option::Option<i32>>",
        ] {
            assert_eq!(top_level_path_sep(receiver), None, "{receiver}");
            let call = format!("{receiver}::new");
            assert_eq!(top_level_path_sep(&call), Some(receiver.len()), "{call}");
        }
    }

    #[test]
    fn finds_only_the_first_separator_outside_generic_arguments() {
        assert_eq!(top_level_path_sep("Vec<i32>::new"), Some(8));
        assert_eq!(top_level_path_sep("Vec<core::option::Option<i32>>"), None);
        assert_eq!(
            top_level_path_sep("std::vec::Vec<|| -> void>::new"),
            Some(3)
        );
        assert_eq!(top_level_path_sep("new"), None);
    }
}

#[cfg(test)]
mod impl_choice_tests {
    use super::same_for_impl_choice;
    use crate::gid::TypeId;
    use crate::syntax::Type;

    fn named(name: &str, id: Option<TypeId>) -> Type {
        Type::Struct(name.into(), id)
    }

    fn reference(inner: Type, region_id: usize) -> Type {
        Type::Borrow {
            inner: Box::new(inner),
            mem_space: None,
            is_mut: false,
            region_id,
        }
    }

    /// A `-j` compile gives the parameter an ID, and a struct literal has none.
    #[test]
    fn a_struct_with_an_id_on_one_side_only_is_the_same() {
        let id = Some(TypeId::new(1, 2, 0, 0));
        assert!(same_for_impl_choice(&named("F", id), &named("F", None)));
        assert!(same_for_impl_choice(&named("F", None), &named("F", id)));
        assert!(!same_for_impl_choice(&named("F", id), &named("G", None)));
    }

    /// Two structs with one name, declared in two modules, have two IDs.
    #[test]
    fn two_structs_with_one_name_and_two_ids_are_not_the_same() {
        let a = Some(TypeId::new(1, 2, 0, 0));
        let b = Some(TypeId::new(3, 4, 0, 0));
        assert!(!same_for_impl_choice(&named("F", a), &named("F", b)));
    }

    /// `From<&F>` has a reference with any region, and `&f` has the region of `f`.
    #[test]
    fn the_region_of_a_reference_does_not_count() {
        let param = reference(named("F", None), 4095);
        assert!(same_for_impl_choice(
            &param,
            &reference(named("F", None), 2)
        ));
        assert!(!same_for_impl_choice(
            &param,
            &reference(named("G", None), 2)
        ));
        let Type::Borrow { inner, .. } = &param else {
            unreachable!()
        };
        let mutable = Type::Borrow {
            inner: inner.clone(),
            mem_space: None,
            is_mut: true,
            region_id: 2,
        };
        assert!(!same_for_impl_choice(&param, &mutable));
    }

    /// The ID rule also holds for a struct inside a generic struct.
    #[test]
    fn a_struct_inside_a_generic_struct_follows_the_same_rule() {
        let id = Some(TypeId::new(1, 2, 0, 0));
        let wrapped =
            |inner: Type| Type::GenericInstance(Box::new(named("Wrap", None)), vec![inner]);
        assert!(same_for_impl_choice(
            &wrapped(named("F", id)),
            &wrapped(named("F", None))
        ));
        assert!(!same_for_impl_choice(
            &wrapped(named("F", id)),
            &wrapped(named("G", None))
        ));
    }
}
