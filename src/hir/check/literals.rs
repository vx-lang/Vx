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
use crate::hir::expr::expected_numeric_elem;
use std::collections::HashMap;

impl<'a> TypeChecker<'a> {
    /// A bare name that is not a declared nominal is a generic parameter still in scope, not a
    /// struct: `Option<T>::Some(v: T)` has to match its own `Generic("T")` payload (#242).
    /// `void` is built in, so it is never declared, and stays `void`.
    fn as_scoped_generic(&self, ty: Type) -> Type {
        match ty {
            Type::Struct(name, None)
                if !self.env.structs.contains_key(&name)
                    && !self.env.enums.contains_key(&name)
                    && !crate::syntax::is_void_ty(&Type::Struct(name.clone(), None)) =>
            {
                Type::Generic(name, None)
            }
            other => other,
        }
    }

    /// `f32::sqrt` with no payload, where `f32` is a number type and not an enum: the method
    /// `sqrt` of `f32` as a function value, as in Rust. The expression becomes the name of the
    /// method's instance, `f32$sqrt`, which a call or `t.map(..)` uses as any function name.
    fn method_of_a_number_as_a_value(&mut self, expr: &mut Expr) -> Option<Type> {
        let Expr::EnumVariant(ev) = &*expr else {
            return None;
        };
        if ev.payload.is_some()
            || ev.type_args.as_ref().is_some_and(|args| !args.is_empty())
            || self.env.enums.contains_key(ev.enum_name.as_ref())
        {
            return None;
        }
        let elem: ElementType = ev.enum_name.parse().ok()?;
        let (method, span) = (ev.variant_name.clone(), ev.span);
        let receiver = Type::Scalar(elem);
        let mut mapping = HashMap::new();
        let Some((generic_method, ib)) =
            self.resolve_method_in_impls(&receiver, &method, &mut mapping)
        else {
            if !self.speculating {
                self.errors
                    .push(format!("`{receiver}` has no method `{method}`"));
            }
            return Some(Type::Unknown);
        };
        let (instance, name) =
            self.instantiate_impl_method(&generic_method, &mapping, &receiver, &ib)?;
        let params = instance.params.iter().map(|(_, t)| t.clone()).collect();
        *expr = Expr::Identifier(IdentifierExpr::new(name.as_str().into(), span));
        Some(Type::Function(
            params,
            Box::new(instance.return_type.clone()),
            instance.is_unsafe,
        ))
    }

    pub(crate) fn check_enumvariant_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        if let Some(ty) = self.method_of_a_number_as_a_value(expr) {
            return ty;
        }
        match expr {
            Expr::EnumVariant(EnumVariantExpr {
                enum_name,
                type_args,
                variant_name: variant,
                payload,
                span,
            }) => {
                assert!(
                    !enum_name.contains('<'),
                    "the enum value `{enum_name}::{variant}` has its type arguments in its name"
                );
                let args = type_args.get_or_insert_with(Vec::new);
                for arg in args.iter_mut() {
                    *arg = self.as_scoped_generic(arg.clone());
                }
                let actual_enum_name = enum_name.as_ref();

                if let Some(enum_decl) = self.env.enums.get(actual_enum_name) {
                    if let Some((_, expected_payload)) =
                        enum_decl.variants.iter().find(|(n, _)| n == variant)
                    {
                        // `Result<void, E>::Ok()`: a payload whose type is `void` here takes no
                        // argument, as Rust's `Ok(())` holds nothing.
                        let void_payload = expected_payload.as_ref().is_some_and(|exp_types| {
                            let mut mapping = HashMap::new();
                            let ty_args = args.as_slice();
                            for (param, ty_arg) in enum_decl.generics.iter().zip(ty_args.iter()) {
                                mapping.insert(param.name().into(), ty_arg.clone());
                            }
                            exp_types.len() == 1
                                && crate::syntax::is_void_ty(&exp_types[0].substitute(&mapping))
                        });
                        if void_payload && payload.as_ref().is_none_or(|p| p.is_empty()) {
                            // Nothing to check.
                        } else if let Some(expr_payload) = payload {
                            if let Some(exp_types) = expected_payload {
                                if expr_payload.len() != exp_types.len() {
                                    if !self.speculating {
                                        self.errors.error_with_code(
                                            crate::diagnostic::DiagnosticCode::E3009,
                                            format!(
                                                "Enum variant {}::{} expects {} value{}, got {}",
                                                actual_enum_name,
                                                variant,
                                                exp_types.len(),
                                                if exp_types.len() == 1 { "" } else { "s" },
                                                expr_payload.len()
                                            ),
                                            Some(crate::diagnostic::SourceSpan::from_ast_span(
                                                span,
                                            )),
                                        );
                                    }
                                } else {
                                    let mut mapping = HashMap::new();
                                    let ty_args = args.as_slice();
                                    for (param, ty_arg) in
                                        enum_decl.generics.iter().zip(ty_args.iter())
                                    {
                                        mapping.insert(param.name().into(), ty_arg.clone());
                                    }

                                    for (i, expr) in expr_payload.iter_mut().enumerate() {
                                        // An untyped literal takes the payload's type:
                                        // `Pair<i32, f64>::Of(1, 2.5)` holds an `f64`.
                                        let expected_ty = exp_types[i].substitute(&mapping);
                                        let generic = matches!(
                                            expected_ty,
                                            Type::Generic(..)
                                                | Type::Scalar(ElementType::Generic(_))
                                        );
                                        let expr_ty = self.check_whole_value(expr, |c, e| {
                                            if generic {
                                                c.check_expr_type_flag(e, consume)
                                            } else {
                                                c.check_expr_expecting(
                                                    e,
                                                    Some(expected_ty.clone()),
                                                    consume,
                                                )
                                            }
                                        });
                                        let expr_ty = self
                                            .closure_literal_as_value(expr, &expected_ty)
                                            .unwrap_or(expr_ty);

                                        let part = format!(
                                            "the payload of `{actual_enum_name}::{variant}`"
                                        );

                                        self.check_view_stored(&part, expr, &expr_ty);

                                        self.check_broadcast_goes_to(expr, &expr_ty, &part);
                                        if self.current_assignment_target.collects_borrows() {
                                            let holder = self.current_assignment_target.borrower();
                                            let stored_ty =
                                                Self::stored_part_type(&expected_ty, &expr_ty);
                                            self.hold_borrows_of_stored_value_to(
                                                holder.as_deref(),
                                                expr,
                                                stored_ty,
                                            );
                                            self.refuse_a_mut_copy_into_a_pending_let(
                                                holder.as_deref(),
                                                expr,
                                                stored_ty,
                                            );
                                        }
                                        if Self::is_located_tensor_payload(&expected_ty) {
                                            if !self.speculating {
                                                self.errors.error_with_code(
                                                    crate::diagnostic::DiagnosticCode::E3021,
                                                    format!(
                                                        "payload argument {} of {}::{} is {}. An \
                                                         enum variant cannot carry a `Pinned` or \
                                                         `Ref` tensor yet",
                                                        i + 1,
                                                        actual_enum_name,
                                                        variant,
                                                        Self::short_type_name(&expected_ty)
                                                    ),
                                                    Some(
                                                        crate::diagnostic::SourceSpan::from_ast_span(
                                                            span,
                                                        ),
                                                    ),
                                                );
                                            }
                                            continue;
                                        }
                                        if !self.is_assignable(&expected_ty, &expr_ty)
                                            && !matches!(&expected_ty, Type::Generic(_, _))
                                            && !self.speculating
                                        {
                                            self.errors.error_with_code(
                                                crate::diagnostic::DiagnosticCode::E3008,
                                                format!("Type mismatch in payload argument {} for {}::{}: expected {}, got {}", i + 1, actual_enum_name, variant, expected_ty, expr_ty),
                                                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                                            );
                                        }
                                    }
                                }
                            } else if !self.speculating {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3009,
                                    format!(
                                        "Enum variant {}::{} does not take a payload",
                                        actual_enum_name, variant
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                                );
                            }
                        } else if expected_payload.is_some() && !self.speculating {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3009,
                                format!(
                                    "Enum variant {}::{} expects a payload",
                                    actual_enum_name, variant
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                            );
                        }
                    } else if !self.speculating {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E2004,
                            format!(
                                "Enum {} does not have variant {}",
                                actual_enum_name, variant
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                } else if !self.speculating {
                    let poisoned = self.worker.global.registry.poisoned_reason(enum_name)
                        == Some(crate::registry::PoisonKind::EnumVariant);
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E2003,
                        if poisoned {
                            crate::registry::ambiguous_import_message("Enum", enum_name)
                        } else {
                            // The enum as the program wrote it, such as `Maybe<i32>`.
                            let written = if args.is_empty() {
                                enum_name.to_string()
                            } else {
                                Type::GenericInstance(
                                    Box::new(Type::Struct(enum_name.clone(), None)),
                                    args.clone(),
                                )
                                .to_string()
                            };
                            let hint = self.missing_import_hint(enum_name);
                            if hint.is_empty() {
                                format!("Unknown enum {}", written)
                            } else {
                                format!("Unknown enum {}.{}", written, hint)
                            }
                        },
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }

                if args.is_empty() {
                    Type::Enum(actual_enum_name.into(), None)
                } else {
                    // Generic annotations use `Struct` for a nominal base, including enum declarations.
                    Type::GenericInstance(
                        Box::new(Type::Struct(actual_enum_name.into(), None)),
                        args.clone(),
                    )
                }
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// Type an untyped numeric literal (#240). An unsuffixed literal reaches the checker with
    /// `ty: None`; it adopts the *expected* scalar type of its context when that is a compatible
    /// numeric type (integer literal → integer type, float literal → float type), and otherwise
    /// falls back to the spelling-based default. The inferred type is written back onto the node so
    /// every downstream consumer — the flat lowerer and the AST codegen alike — sees the concrete
    /// type. A suffixed literal already carries its type and is returned unchanged.
    pub(crate) fn check_number_literal(&mut self, n: &mut NumberExpr) -> Type {
        if let Some(el) = &n.ty {
            return Type::Scalar(el.clone());
        }
        let expected = self
            .expected_type
            .as_ref()
            .and_then(|t| expected_numeric_elem(t, &n.value));
        let elem = expected
            .clone()
            .unwrap_or_else(|| crate::parser::expr::default_number_elem(&n.value));
        // Past the largest `i64`, the default is an `i128`, which no code generator supports.
        // The literal stays untyped, so `check_integer_literals_fit` refuses it, unless a call
        // gives it a type first.
        if expected.is_none() && elem == ElementType::I128 {
            return Type::Scalar(elem);
        }
        n.ty = Some(elem.clone());
        Type::Scalar(elem)
    }

    /// A note for a type error on a variable whose `let` has no type and starts from a bare
    /// number literal, when `wanted` is a number of the same kind. The literal took its default
    /// type, and the fix is to write the type on the `let`.
    pub(crate) fn literal_default_note(
        &self,
        e: &Expr,
        got: &Type,
        wanted: &Type,
    ) -> Option<String> {
        let Expr::Identifier(id) = e else {
            return None;
        };
        let (Type::Scalar(g), Type::Scalar(w)) = (got, wanted) else {
            return None;
        };
        let is_int = |t: &ElementType| *t != ElementType::Bool && t.int_bits().is_some();
        let same_kind = (g.is_float() && w.is_float()) || (is_int(g) && is_int(w));
        let local = self.local_of_use(id)?;
        let from_a_literal = self.literal_typed_lets.iter().any(|s| s.contains(&local));
        (same_kind && from_a_literal).then(|| {
            format!(
                "`{0}` is {g} because its `let` has no type and starts from a literal; write \
                 `let {0} : {w} = ...`",
                id.name
            )
        })
    }

    /// E3045 for each integer literal in `body` that its type cannot hold. Without it, the
    /// code generators kept the low bits, so `let x : i32 = 3000000000` held -1294967296.
    ///
    /// It runs once the body is checked, because a literal can change type after it is first
    /// checked: a literal argument takes the type of its parameter only when the call is
    /// resolved. A literal under a `-` is read with it, so `-128` fits an `i8`, though `128`
    /// does not. A `usize` never has its top bit set, which is what lets its arithmetic be
    /// marked as never wrapping. A literal that is still untyped is past the largest `i64`,
    /// and nothing gave it a type.
    pub(crate) fn check_integer_literals_fit(&mut self, body: &[Statement]) {
        // The value to test, the literal as written for the message, its type, and where it is.
        let mut found: Vec<(String, String, Option<ElementType>, Span)> = Vec::new();
        let mut negated: std::collections::HashSet<*const NumberExpr> = Default::default();
        let written = |n: &NumberExpr| n.written.as_ref().map_or(&n.value, |w| &w.text).to_string();
        crate::syntax::visit_exprs(body, &mut |e| match e {
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => {
                if let Expr::Number(n) = &*u.expr {
                    negated.insert(n as *const NumberExpr);
                    // `-` on a `usize` has its own error, E3030.
                    if n.ty != Some(ElementType::USize) {
                        let value = format!("-{}", n.value);
                        found.push((value, format!("-{}", written(n)), n.ty.clone(), u.span));
                    }
                }
            }
            Expr::Number(n) if !negated.contains(&(n as *const NumberExpr)) => {
                let at = n.written.as_ref().map_or(n.span, |w| w.span);
                found.push((n.value.to_string(), written(n), n.ty.clone(), at));
            }
            _ => {}
        });
        for (value, text, ty, span) in found {
            let integer = match &ty {
                Some(ty) => ty.accepts_integer_literal(&value).is_some(),
                None => !crate::parser::expr::is_float_literal_spelling(&value),
            };
            // Both code generators hold an integer constant in 64 bits. They build a constant of
            // a wider type from 64-bit parts, so it fits whenever its type holds it.
            let magnitude = value.trim_start_matches('-');
            let too_wide = integer
                && match ty {
                    Some(ref t) if t.int_bits().is_some_and(|bits| bits > 64) => false,
                    _ => magnitude.parse::<u64>().is_err(),
                };
            let mut notes = Vec::new();
            let message = match &ty {
                Some(ty) if ty.accepts_integer_literal(&value) == Some(false) => {
                    if *ty == ElementType::USize {
                        format!(
                            "{text} does not fit `usize`, which holds 0 up to {}",
                            i64::MAX
                        )
                    } else {
                        format!("{text} does not fit `{ty}`")
                    }
                }
                _ if too_wide => {
                    notes.push(
                        "give it a type that holds it, such as `i128`, `u128`, `i256` or `u256`"
                            .to_string(),
                    );
                    format!(
                        "{text} needs more than 64 bits, and an integer literal with no type is \
                         at most an `i64`"
                    )
                }
                Some(_) => continue,
                None if !integer || value.parse::<i64>().is_ok() => continue,
                None => {
                    notes.push(
                        "an integer literal with no suffix is at most an `i64`, unless the code \
                         around it gives it a type"
                            .to_string(),
                    );
                    if !value.starts_with('-') {
                        notes.push(format!("write `{text}u64` for a `u64`"));
                    }
                    format!(
                        "{text} does not fit `i64`, which holds {} up to {}",
                        i64::MIN,
                        i64::MAX
                    )
                }
            };
            // A literal the compiler made has no position.
            let at = (span != Span::default())
                .then(|| crate::diagnostic::SourceSpan::from_ast_span(&span));
            let diagnostic =
                self.errors
                    .error_with_code(crate::diagnostic::DiagnosticCode::E3045, message, at);
            for message in notes {
                diagnostic.notes.push(crate::diagnostic::Note {
                    message: message.into(),
                    span: None,
                });
            }
        }
    }

    /// The tensor an operand denotes, seen through the wrappers that do not
    /// change what it is: a borrow, a pointer, a placement, a reference.
    ///
    /// `&a @ &b` is the non-consuming spelling of `a @ b` -- both are matmuls
    /// over the same two tensors, and one reads its operands where the other
    /// moves them (#335). The wrappers are peeled in a loop rather than once,
    /// so a borrow of a placed tensor (`&Ref<Tensor<f32, [?, ?]>, Memory::GPU_HBM>`,
    /// which is what a resident weight is) resolves too.
    pub(crate) fn as_tensor_operand(
        t: &Type,
    ) -> Option<(&ElementType, &Vec<crate::syntax::Dim>, &Option<Placement>)> {
        let mut inner = t;
        loop {
            match inner {
                Type::Tensor(elem, dims, top) => return Some((elem, dims, top)),
                Type::Borrow { inner: i, .. }
                | Type::Pointer(i, _, _)
                | Type::Pinned(i, _)
                | Type::Ref(i, _) => inner = i.as_ref(),
                _ => return None,
            }
        }
    }

    /// A note for a mismatch between two tensors of different rank: no cast changes a rank,
    /// and the Debug rendering of the two types buries the one number that differs.
    pub(crate) fn rank_note(expected: &Type, got: &Type) -> String {
        match (
            Self::as_tensor_operand(expected),
            Self::as_tensor_operand(got),
        ) {
            (Some((_, ed, _)), Some((_, gd, _))) if ed.len() != gd.len() => format!(
                "; rank {} does not match rank {}, and rank is static",
                gd.len(),
                ed.len()
            ),
            _ => String::new(),
        }
    }

    /// A note when a `const` dimension in a parameter met a `?` in the argument, or a variable
    /// with no fixed value: the name stands for a compile-time extent, and the argument has
    /// none in that position.
    pub(crate) fn const_extent_note(&self, param: &Type, arg: &Type) -> String {
        let (Some((_, pd, _)), Some((_, ad, _))) =
            (Self::as_tensor_operand(param), Self::as_tensor_operand(arg))
        else {
            return String::new();
        };
        for (i, (p, a)) in pd.iter().zip(ad.iter()).enumerate() {
            if let (
                crate::syntax::Dim::Static(crate::syntax::Expr::Identifier(id)),
                crate::syntax::Dim::Dyn(None),
            ) = (p, a)
            {
                return format!(
                    "; '{}' is a compile-time extent, but dimension {i} of the argument has a \
                     run-time extent",
                    id.name
                );
            }
            if let (
                crate::syntax::Dim::Static(crate::syntax::Expr::Identifier(id)),
                crate::syntax::Dim::Static(e @ crate::syntax::Expr::Identifier(var)),
            ) = (p, a)
            {
                if self.extent_of_a_named_dimension(e, var).is_none() {
                    return format!(
                        "; '{}' needs a compile-time extent, but dimension {i} of the argument \
                         is the variable '{}'. Only a variable that is not `mut`, that has a \
                         known value and that no later `let` hides gives one",
                        id.name, var.name
                    );
                }
            }
        }
        String::new()
    }

    /// A note when a dimension name shared by two parameters met two different extents. The
    /// useful message names the conflict rather than one argument, so it says which argument
    /// bound the name and what this one asked for instead.
    pub(crate) fn dim_conflict_note(
        param: &Type,
        arg: &Type,
        mapping: &HashMap<crate::symbol::Symbol, Type>,
        bound_by: &HashMap<crate::symbol::Symbol, usize>,
        arg_index: usize,
    ) -> String {
        let (Some((_, pd, _)), Some((_, ad, _))) =
            (Self::as_tensor_operand(param), Self::as_tensor_operand(arg))
        else {
            return String::new();
        };
        for (p, a) in pd.iter().zip(ad.iter()) {
            let crate::syntax::Dim::Static(crate::syntax::Expr::Identifier(id)) = p else {
                continue;
            };
            let Some(bound) = mapping.get(&id.name).and_then(Self::extent_of) else {
                continue;
            };
            // What this argument puts in that position: an extent, or another dimension name.
            let actual = match a {
                crate::syntax::Dim::Static(crate::syntax::Expr::Number(n)) => n.value.clone(),
                crate::syntax::Dim::Static(crate::syntax::Expr::Identifier(id2)) => {
                    id2.name.clone()
                }
                _ => continue,
            };
            if bound == actual.as_ref() {
                continue;
            }
            let bound_where = match bound_by.get(&id.name) {
                Some(earlier) => format!("argument {earlier}"),
                None => "an explicit generic argument".to_string(),
            };
            return format!(
                "; '{}' is bound to {bound} by {bound_where}, but argument {arg_index} has \
                 extent {actual}",
                id.name
            );
        }
        String::new()
    }

    /// The element type of any tensor operand, static or dynamic, under the checker-level
    /// wrappers. `as_tensor_operand` answers only for a statically shaped tensor, because it
    /// hands back the dimensions; a caller that needs to know *whether* it has a tensor, or only
    /// what it is made of, asks here and accepts run-time extents too (Vx#399).
    pub(crate) fn tensor_operand_elem(t: &Type) -> Option<&ElementType> {
        let mut inner = t;
        loop {
            match inner {
                Type::Tensor(elem, _, _) => return Some(elem),
                Type::Borrow { inner: i, .. }
                | Type::Pointer(i, _, _)
                | Type::Pinned(i, _)
                | Type::Ref(i, _) => inner = i.as_ref(),
                _ => return None,
            }
        }
    }

    /// A rank-1 f32 tensor slice, as produced by `q[i]` (S1).
    ///
    /// The rank is part of the question. Every contract downstream of this reads the slice with
    /// a single-index `vector.load`, so a higher-rank tensor answered `true` here reaches codegen
    /// as an op MLIR rejects, with no diagnostic of its own to explain it.
    pub(crate) fn is_f32_slice(t: &Type) -> bool {
        let inner = match t {
            Type::Borrow { inner, .. }
            | Type::Pointer(inner, _, _)
            | Type::Pinned(inner, _)
            | Type::Ref(inner, _) => inner.as_ref(),
            other => other,
        };
        matches!(inner, Type::Tensor(ElementType::F32, dims, _) if dims.len() == 1)
    }

    /// A rank-1 f16/bf16 tensor slice. A reduction over it (`dot`, `sum`, `max`, `min`) gives
    /// f32. Elementwise arithmetic gives f32 only when the other operand has another type.
    pub(crate) fn is_half_slice(t: &Type) -> bool {
        let inner = match t {
            Type::Borrow { inner, .. }
            | Type::Pointer(inner, _, _)
            | Type::Pinned(inner, _)
            | Type::Ref(inner, _) => inner.as_ref(),
            other => other,
        };
        matches!(
            inner,
            Type::Tensor(ElementType::F16 | ElementType::BF16, dims, _) if dims.len() == 1
        )
    }

    /// Whether a payload type is a tensor that `Pinned` or `Ref` gives a location. The drop of
    /// such a payload does not know where the tensor lives.
    fn is_located_tensor_payload(t: &Type) -> bool {
        match t {
            Type::Pinned(inner, _) | Type::Ref(inner, _) => matches!(**inner, Type::Tensor(..)),
            Type::Verified(inner) | Type::Distinct(inner) | Type::DisjointRanges(inner) => {
                Self::is_located_tensor_payload(inner)
            }
            _ => false,
        }
    }

    /// A short human name for a type, for diagnostics that only need to say what KIND of thing
    /// the programmer wrote. The `{:?}` rendering used elsewhere prints the whole AST of every
    /// dimension expression, which buries the one word the reader needs.
    pub(crate) fn short_type_name(t: &Type) -> String {
        match t {
            Type::Scalar(e) => format!("a scalar {e:?}"),
            // A placed tensor says where it is, the same as the `Pinned` arm below --
            // they are two spellings of one fact, and a diagnostic that named it for
            // only one of them lost the detail as soon as `transfer` started
            // producing the other.
            Type::Tensor(e, _, Some(p)) => format!(
                "a tensor of {e:?} placed on Topology::{}",
                p.topology.display_name()
            ),
            Type::Tensor(e, _, _) => format!("a tensor of {e:?}"),
            Type::Pinned(inner, top) => format!(
                "{} placed on Topology::{}",
                Self::short_type_name(inner),
                top.display_name()
            ),
            Type::Ref(inner, mem) => {
                format!("{} in Memory::{}", Self::short_type_name(inner), mem.name())
            }
            Type::Struct(name, _) => format!("a struct {name}"),
            other => format!("{other:?}"),
        }
    }

    pub(crate) fn check_array_expr(&mut self, expr: &mut Expr) -> Type {
        match expr {
            Expr::Array(ArrayExpr { elements, span }) => {
                // The array's element type is its first element's — an integer array literal
                // (`[10, 20, 30]`) is `Tensor<i32, [?, ?]>`, not `Tensor<f32, [?, ?]>` (#240). Later elements are
                // checked expecting that type, so untyped literals adopt it.
                let span = *span;
                // An array literal lowers to `tensor.from_elements`, so its elements have to be
                // scalars. A non-scalar first element used to leave `elem_ty` at its `f32`
                // default and report `Tensor<f32, [?, ?]>` for something that is nothing of the sort,
                // and codegen then died building `tensor<Nx tensor<...>>` — an internal error on
                // a two-line program, where the checker had the type in its hand all along
                // (Vx#354). Empty has no element type to report at all.
                if elements.is_empty() {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3018,
                        "an empty array literal has no element type; annotate the binding or \
                         give it at least one element"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                    );
                    return Type::Unknown;
                }
                // A NESTED literal is how a multi-dimensional initializer is written
                // (`Tensor<f32>([[1.0, 2.0], [3.0, 4.0]])`), and those rows are consumed as a
                // shape by `initializer_shape` rather than lowered through
                // `tensor.from_elements`. So the restriction is on non-scalar VALUES -- a
                // tensor variable -- not on nested literals, which stay legal.
                let nested = matches!(elements.first(), Some(Expr::Array(_)));
                // The element type comes from the first element that is not a bare number
                // literal, so `[1.0, d]` takes `d`'s type. That element is checked first.
                let lead = if nested {
                    0
                } else {
                    elements
                        .iter()
                        .position(|e| !crate::hir::expr::is_untyped_numeric_literal(e))
                        .unwrap_or(0)
                };
                let order = std::iter::once(lead).chain((0..elements.len()).filter(|&i| i != lead));
                // An annotation such as `Tensor<f64, [2]>` gives the literals their element type.
                let wanted = match &self.expected_type {
                    Some(Type::Tensor(e, dims, _)) if nested && dims.len() > 1 => {
                        Some(Type::Tensor(e.clone(), dims[1..].to_vec(), None))
                    }
                    Some(Type::Tensor(e, _, _)) if !nested => Some(Type::Scalar(e.clone())),
                    _ => None,
                };
                let mut elem_ty = ElementType::F32;
                let mut first_row = Type::Unknown;
                for i in order {
                    let el = &mut elements[i];
                    if i == lead {
                        let prev = std::mem::replace(&mut self.expected_type, wanted.clone());
                        let first = self.check_expr_type(el);
                        self.expected_type = prev;
                        first_row = first.clone();
                        match (first, nested) {
                            (Type::Scalar(e), false) => elem_ty = e,
                            // A nested row reports `Tensor<e, [?, ?]>`; the initializer's element type
                            // is that inner `e`, which is also more accurate than the `f32`
                            // default this arm used to fall through to.
                            (Type::Tensor(e, _, _), true) => elem_ty = e,
                            (other, _) => {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3018,
                                    format!(
                                        "an array literal's elements must be scalars, but this \
                                         one holds {}; an array of tensors has no lowering \
                                         (`tensor.from_elements` takes scalar elements)",
                                        Self::short_type_name(&other)
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                                );
                                return Type::Unknown;
                            }
                        }
                    } else if nested {
                        // Every row of a nested initializer must itself be a literal row: a
                        // mixed `[[1.0], x]` has no shape, and letting it through would put the
                        // ragged case back on codegen.
                        if !matches!(el, Expr::Array(_)) {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3018,
                                "a nested array literal's rows must all be literals; this one \
                                 mixes a row with something else"
                                    .to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                            );
                            return Type::Unknown;
                        }
                        // Later rows take the first row's type, so their literals adopt its
                        // element type. A row of another length or type has no place in the shape.
                        let row = self.check_expr_expecting(el, Some(first_row.clone()), true);
                        if row != Type::Unknown && row != first_row {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E3018,
                                format!(
                                    "the rows of a nested array literal must all have the same \
                                     type; the first row is {first_row}, but this one is {row}"
                                ),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&el.span())),
                            );
                            return Type::Unknown;
                        }
                    } else {
                        let ty = self.check_expr_expecting(
                            el,
                            Some(Type::Scalar(elem_ty.clone())),
                            true,
                        );
                        if let Type::Scalar(e) = &ty {
                            if *e != elem_ty {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3018,
                                    format!(
                                        "this array literal's elements are {elem_ty}, but one is {e}; \
                                         convert it with `as {elem_ty}`"
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&el.span())),
                                );
                            }
                        }
                    }
                }
                // A literal knows its shape: `[1, 2, 3]` is `Tensor<i32, [3]>`, and
                // `[[1, 2], [3, 4]]` is `Tensor<i32, [2, 2]>`.
                let nested = elements.iter().any(|el| matches!(el, Expr::Array(_)));
                let shape = if nested {
                    ArrayExpr::new(elements.clone(), span).initializer_shape()
                } else {
                    Some(vec![elements.len()])
                };
                let Some(shape) = shape else {
                    return Type::Unknown;
                };
                let dims = shape
                    .iter()
                    .map(|n| {
                        crate::syntax::Dim::Static(Expr::Number(
                            crate::syntax::expr::NumberExpr::new(
                                n.to_string(),
                                Some(ElementType::I32),
                                // No span: spans take part in comparing types.
                                crate::syntax::Span::default(),
                            ),
                        ))
                    })
                    .collect();
                Type::Tensor(elem_ty, dims, None)
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    pub(crate) fn check_structinit_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        match expr {
            Expr::StructInit(StructInitExpr {
                name,
                type_args,
                fields,
                type_id,
                made_by_the_compiler,
                span: literal_span,
            }) => {
                let literal_span = *literal_span;
                let tuple = name
                    .strip_prefix("Tuple")
                    .is_some_and(|n| n.parse::<usize>().is_ok());
                assert!(
                    !name.contains('<'),
                    "the struct literal `{name}` has its type arguments in its name"
                );
                let base_name = name.clone();
                let mut generic_args: Vec<Type> = type_args
                    .iter()
                    .map(|t| self.resolve_parsed_type(t.clone()))
                    .collect();
                // The struct as the program wrote it, `Pair<i64>`, for the messages.
                let written_name: crate::symbol::Symbol = if type_args.is_empty() {
                    name.clone()
                } else {
                    Type::GenericInstance(
                        Box::new(Type::Struct(name.clone(), None)),
                        type_args.clone(),
                    )
                    .to_string()
                    .into()
                };
                if !*made_by_the_compiler {
                    self.check_struct_literal_module(base_name.as_ref(), &literal_span);
                    self.check_struct_literal_levels(base_name.as_ref(), &literal_span);
                }

                // Attach the struct's resolved GID so downstream consumers (the flat-HIR lowerer)
                // reach its registry layout without re-resolving the name (#199). Resolved through the
                // registry-backed `ModuleInterface` -- the AST-free import oracle -- rather than a
                // borrowed-AST side map (#219). A generic instance's monomorph has a distinct identity,
                // so its GID is left `None` here; so is the empty-registry path (the sequential driver /
                // legacy AST harnesses), where only the AST codegen runs and never reads this field.
                let resolved_gid = if generic_args.is_empty() {
                    let mi: &dyn crate::registry::ModuleInterface = &*self.worker.global.registry;
                    mi.resolve_unique_nominal(&base_name)
                } else {
                    None
                };
                *type_id = resolved_gid;

                // The struct's generic parameter names + declared field types: a local AST struct (or
                // a generated one) first, else an *imported* struct from the frozen registry's
                // `structs` table (#219) — so constructing an imported struct type-checks with no AST.
                // A local definition shadows a same-named import.
                #[allow(clippy::type_complexity)]
                let struct_info: Option<(
                    Vec<String>,
                    Vec<(crate::symbol::Symbol, Type)>,
                )> = self
                    .env
                    .structs
                    .get(base_name.as_ref())
                    .map(|s| {
                        (
                            s.generics.iter().map(|g| g.name().to_string()).collect(),
                            s.fields.clone(),
                        )
                    })
                    .or_else(|| {
                        self.mono
                            .generated_structs
                            .iter()
                            .find(|s| s.name == base_name)
                            .map(|s| {
                                (
                                    s.generics.iter().map(|g| g.name().to_string()).collect(),
                                    s.fields.clone(),
                                )
                            })
                    })
                    .or_else(|| {
                        // GID-keyed since #291: resolve the base name to its unique GID (the
                        // instance-annotation `resolved_gid` when it was computed, else a fresh
                        // bare-name resolution for a generic instance's base). An ambiguous name
                        // declines to "unknown struct" rather than picking an arbitrary module's.
                        let reg = &self.worker.global.registry;
                        let gid =
                            resolved_gid.or_else(|| reg.resolve_unique_nominal(&base_name))?;
                        reg.structs.get(&gid).map(|sf| {
                            (
                                sf.generics.iter().map(|g| g.to_string()).collect(),
                                sf.fields.clone(),
                            )
                        })
                    });

                if let Some((generic_names, struct_fields)) = struct_info {
                    // `Pair { a : 1i64, b : true }` with no type arguments written: they come from
                    // what the literal is expected to be, else from its field values, as in Rust.
                    // The fields are checked for real below, so the probe here is speculative.
                    if generic_args.is_empty() && !generic_names.is_empty() {
                        let mut inferred: HashMap<crate::symbol::Symbol, Type> = HashMap::new();
                        if let Some(Type::GenericInstance(b, a)) = self.expected_type.clone() {
                            if matches!(*b, Type::Struct(ref n, _) if *n == base_name)
                                && a.len() == generic_names.len()
                            {
                                for (g, t) in generic_names.iter().zip(a) {
                                    inferred.insert(g.as_str().into(), t);
                                }
                            }
                        }
                        if inferred.len() < generic_names.len() {
                            let saved = self.speculating;
                            self.speculating = true;
                            for (f_name, f_ty) in &struct_fields {
                                if let Some((_, f_expr)) = fields.iter().find(|(n, _)| n == f_name)
                                {
                                    let mut probe = f_expr.clone();
                                    let actual = self.check_expr_type_flag(&mut probe, false);
                                    self.unify_types(f_ty, &actual, &mut inferred);
                                }
                            }
                            self.speculating = saved;
                        }
                        if generic_names
                            .iter()
                            .all(|g| inferred.contains_key(g.as_str()))
                        {
                            generic_args = generic_names
                                .iter()
                                .map(|g| inferred[g.as_str()].clone())
                                .collect();
                            *type_args = generic_args.iter().map(const_extent).collect();
                            *type_id = None;
                        }
                    }
                    let mut mapping = std::collections::HashMap::new();
                    for (i, param) in generic_names.iter().enumerate() {
                        if i < generic_args.len() {
                            mapping.insert(param.as_str().into(), generic_args[i].clone());
                        }
                    }

                    // The parts of one literal are alive together, as the arguments of a call
                    // are. So two of them must not borrow one place when one borrow is `&mut`.
                    let check_overlap = !self.speculating;
                    let errors_before_fields = self.errors.inner.len();
                    let mut snapshots = HashMap::new();
                    if check_overlap {
                        for (_, f_expr) in fields.iter() {
                            if let Some((base, _)) = self.arg_reborrow_var(f_expr) {
                                let records = self.borrow.snapshot_base(&base);
                                snapshots.entry(base).or_insert(records);
                            }
                        }
                    }
                    let mut borrows = Vec::new();
                    let mut held = Vec::new();

                    // The fields run in the order the source writes them, so they are checked in
                    // that order. That order must also be the declaration order (E3062).
                    let mut previous: Option<usize> = None;
                    let operand_borrows =
                        check_overlap && fields.len() > 1 && self.start_operand_borrows();
                    for (f_name, f_expr) in fields.iter_mut() {
                        let Some(index) = struct_fields.iter().position(|(n, _)| n == f_name)
                        else {
                            if !self.speculating {
                                self.errors.push(format!(
                                    "Struct '{}' has no field '{}'",
                                    written_name, f_name
                                ));
                            }
                            self.check_expr_type_flag(f_expr, consume); // evaluate to find errors
                            continue;
                        };
                        if let Some(prev) = previous.filter(|&p| index < p) {
                            if !self.speculating {
                                let order: Vec<&str> =
                                    struct_fields.iter().map(|(n, _)| n.as_ref()).collect();
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3062,
                                    format!(
                                        "the field `{f_name}` comes after `{}`, but \
                                         `{base_name}` declares `{f_name}` first. Write the \
                                         fields in the order of the declaration: {}",
                                        struct_fields[prev].0,
                                        order.join(", ")
                                    ),
                                    // At the field's value, or at the struct literal when the
                                    // value has no place.
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(
                                        &Some(f_expr.span())
                                            .filter(|s| s.line > 0)
                                            .unwrap_or(literal_span),
                                    )),
                                );
                            }
                        }
                        previous = Some(previous.map_or(index, |p| p.max(index)));
                        let expected_type = &struct_fields[index].1.substitute(&mapping);
                        // `&mut a` stored as a raw pointer keeps no borrow of `a`.
                        if Self::is_raw_pointer(expected_type) {
                            self.borrow.drops.note_raw_pointer();
                        }
                        // The field's type is the expected type of what initializes it, so
                        // `Counter { n : 0 }` writes a `u64` zero into a `u64` field rather than
                        // an `i32` one the field then refuses.
                        let operand = self.start_operand(operand_borrows, f_expr);
                        let f_type = self.check_whole_value(f_expr, |c, e| {
                            c.check_expr_expecting(e, Some(expected_type.clone()), consume)
                        });
                        let f_type = self
                            .closure_literal_as_value(f_expr, expected_type)
                            .unwrap_or(f_type);
                        self.check_view_stored(&format!("the field `{f_name}`"), f_expr, &f_type);
                        let part = if tuple {
                            "a tuple".to_string()
                        } else {
                            format!("the field `{f_name}`")
                        };
                        self.check_broadcast_goes_to(f_expr, &f_type, &part);
                        if check_overlap {
                            let part_ty = match expected_type {
                                Type::Borrow { .. } => expected_type,
                                _ => &f_type,
                            };
                            match part_ty {
                                Type::Borrow { is_mut, .. } => {
                                    if let Some((base, path)) = self.arg_reborrow_var(f_expr) {
                                        borrows.push((base, path, *is_mut));
                                    }
                                }
                                ty if self.result_can_hold_reference(ty) => {
                                    if let Expr::Identifier(id) = f_expr {
                                        held.push(self.holder_of_use(id));
                                    }
                                }
                                _ => {}
                            }
                        }
                        if self.current_assignment_target.collects_borrows() {
                            let holder = self.current_assignment_target.borrower();
                            let stored_ty = Self::stored_part_type(expected_type, &f_type);
                            self.hold_borrows_of_stored_value_to(
                                holder.as_deref(),
                                f_expr,
                                stored_ty,
                            );
                            self.refuse_a_mut_copy_into_a_pending_let(
                                holder.as_deref(),
                                f_expr,
                                stored_ty,
                            );
                        }
                        self.end_operand(operand);
                        if f_type != Type::Unknown
                            && !self.is_assignable(expected_type, &f_type)
                            && !self.speculating
                        {
                            self.errors.push(format!(
                                "Type mismatch in struct initialization for field '{}'. Expected {}, got {}",
                                f_name, expected_type, f_type
                            ));
                        }
                    }
                    self.end_operand_borrows(operand_borrows);
                    if check_overlap {
                        Self::add_held_borrows(&mut borrows, &held, &snapshots);
                        let what = if base_name.as_ref().starts_with("Tuple") {
                            "tuple"
                        } else {
                            "struct literal"
                        };
                        self.check_overlapping_borrows(
                            &borrows,
                            &snapshots,
                            errors_before_fields,
                            &literal_span,
                            what,
                        );
                    }
                    for (expected_name, _) in &struct_fields {
                        if !fields.iter().any(|(n, _)| n == expected_name) && !self.speculating {
                            self.errors.push(format!(
                                "Missing field '{}' in initialization of struct '{}'",
                                expected_name, written_name
                            ));
                        }
                    }
                } else {
                    if !self.speculating {
                        // Distinguish "no such struct" from "two imported modules both define it":
                        // the latter used to resolve by coin flip before the bare name learned to
                        // decline, and "unknown" would send the user hunting the wrong bug (#291).
                        if self.worker.global.registry.is_ambiguous_nominal(&base_name) {
                            self.errors.push(crate::registry::ambiguous_import_message(
                                "Struct",
                                &written_name,
                            ));
                        } else {
                            self.errors
                                .push(format!("Unknown struct {} (expr.rs:2175)", written_name));
                        }
                    }
                    for (_, f_expr) in fields.iter_mut() {
                        self.check_expr_type_flag(f_expr, consume);
                    }
                }

                if !generic_args.is_empty() {
                    Type::GenericInstance(Box::new(Type::Struct(base_name, None)), generic_args)
                } else {
                    // The *returned* type keeps GID `None` (as before) so struct type-identity
                    // comparisons are unchanged; the resolved GID rides on the `type_id` field for
                    // the flat-HIR lowerer to consume (#199).
                    Type::Struct(base_name, None)
                }
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    pub(crate) fn check_vecmacro_expr(&mut self, expr: &mut Expr) -> Type {
        match expr {
            Expr::VecMacro(VecMacroExpr { elements, span }) => {
                let mut element_type = Type::Scalar(ElementType::I32); // Default
                if !elements.is_empty() {
                    let mut first = elements[0].clone();
                    element_type = self.check_expr_type(&mut first);
                }

                let var_name = format!("_vec_macro_tmp_{}", self.next_id);
                self.next_id += 1;
                // The `let` and each use of the vector get the ID of a new variable.
                let local = self.new_local(&var_name, crate::syntax::LocalKind::Let);
                let use_at = |span: Span| IdentifierExpr {
                    local: Some(local),
                    ..IdentifierExpr::new(var_name.clone().into(), span)
                };

                let new_call = Expr::FunctionCall(FunctionCallExpr::new(
                    format!("Vec<{}>::new", element_type).into(),
                    None,
                    vec![],
                    *span,
                ));

                let decl = Statement::LetDecl(LetDeclStmt {
                    local: Some(local),
                    ..LetDeclStmt::new(var_name.clone(), true, None, new_call, *span)
                });

                let mut stmts = vec![decl];

                for el in elements.clone() {
                    let push_call = Expr::MethodCall(MethodCallExpr::new(
                        Box::new(Expr::Borrow(BorrowExpr {
                            expr: Box::new(Expr::Identifier(use_at(Span::default()))),
                            is_mut: true,
                            span: Span::default(),
                        })),
                        "push".to_string().into(),
                        None,
                        vec![el],
                        *span,
                    ));
                    stmts.push(Statement::ExprStmt(ExprStmtStmt::new(
                        push_call, true, *span,
                    )));
                }

                let ret_expr = Expr::Identifier(use_at(*span));

                let block = Expr::UnsafeBlock(UnsafeBlockExpr {
                    generated: true,
                    ..UnsafeBlockExpr::new(stmts, Some(Box::new(ret_expr)), *span)
                });

                *expr = block;
                self.check_expr_type(expr)
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }
}

/// The argument of a `const` parameter that unification found from a tensor extent: it spells
/// the extent `4` as `Generic("4")`. A literal keeps it as the constant `4`, as the parser reads
/// `Grid<4>`.
fn const_extent(ty: &Type) -> Type {
    match ty {
        Type::Generic(name, None)
            if !name.is_empty() && name.chars().all(|c| c.is_ascii_digit()) =>
        {
            Type::Const(crate::syntax::ConstArg::new(Expr::Number(
                crate::syntax::NumberExpr::new(
                    name.to_string(),
                    None,
                    crate::syntax::Span::default(),
                ),
            )))
        }
        other => other.clone(),
    }
}
