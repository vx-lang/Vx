//===- vector_lanes.rs - Vx Compiler --------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//! The facts about the lanes of a vector. The prover knows a lane `v[k]` as a number, so a value
//! `c = a + b` of vectors gives the fact `c[k] == a[k] + b[k]` for each lane `k`.

use crate::syntax::{
    AsCastExpr, BinaryOpExpr, Expr, IndexAccessExpr, NumberExpr, RelationalOp, RelationalOpExpr,
    Span, Type, UnaryOp, UnaryOpExpr,
};

/// The read `place[k]` of lane `k`.
fn lane_read(place: &Expr, k: usize) -> Expr {
    Expr::IndexAccess(IndexAccessExpr::new(
        Box::new(place.clone()),
        Box::new(Expr::Number(NumberExpr {
            value: k.to_string().into(),
            ty: None,
            span: Span::default(),
            written: None,
        })),
        Span::default(),
    ))
}

impl crate::hir::TypeChecker<'_> {
    /// The facts `place[k] == ..` for each lane `k` of `value`, a vector of the type `ty`. A lane
    /// that the prover cannot read gives no fact. Empty when `ty` is not a vector.
    pub(crate) fn facts_about_the_lanes(&self, place: &Expr, ty: &Type, value: &Expr) -> Vec<Expr> {
        let Type::Simd(_, lanes) = ty else {
            return Vec::new();
        };
        (0..*lanes)
            .filter_map(|k| {
                let lane = self.lane_of(value, k)?;
                let fact = Expr::RelationalOp(RelationalOpExpr {
                    lhs: Box::new(lane_read(place, k)),
                    op: RelationalOp::Eq,
                    rhs: Box::new(lane),
                    span: Span::default(),
                    operand_ty: None,
                });
                crate::hir::prover::is_modelled(&fact).then_some(fact)
            })
            .collect()
    }

    /// Lane `k` of the vector `value`, as a number, or `None` when the prover cannot read it. An
    /// operation on vectors works on each lane, and a scalar beside a vector, as the count of a
    /// shift, is the same in each lane.
    fn lane_of(&self, value: &Expr, k: usize) -> Option<Expr> {
        match crate::syntax::bare_unsafe_value(value) {
            id @ Expr::Identifier(i) => match self.lookup_local(i) {
                Some((Type::Simd(_, lanes), _)) if k < *lanes => Some(lane_read(id, k)),
                _ => None,
            },
            Expr::BinaryOp(b) => {
                let side = |e: &Expr| match self.is_a_vector(e) {
                    true => self.lane_of(e, k),
                    false => Some(e.clone()),
                };
                Some(Expr::BinaryOp(BinaryOpExpr {
                    lhs: Box::new(side(&b.lhs)?),
                    op: b.op.clone(),
                    rhs: Box::new(side(&b.rhs)?),
                    span: b.span,
                    operand_ty: b.operand_ty.clone(),
                }))
            }
            // The prover reads `!` as the `not` of a `bool`, so `!v` of a vector gives no fact.
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => Some(Expr::UnaryOp(UnaryOpExpr::new(
                u.op.clone(),
                Box::new(self.lane_of(&u.expr, k)?),
                u.span,
            ))),
            // `v as i32` casts each lane. The cast names the type of a lane.
            Expr::AsCast(c) => {
                let Some(Type::Simd(from, _)) = &c.source_ty else {
                    return None;
                };
                let Type::Scalar(_) = &c.target_ty else {
                    return None;
                };
                Some(Expr::AsCast(AsCastExpr {
                    expr: Box::new(self.lane_of(&c.expr, k)?),
                    target_ty: c.target_ty.clone(),
                    source_ty: Some(Type::Scalar(from.clone())),
                    span: c.span,
                }))
            }
            Expr::FunctionCall(call) if self.is_the_builtin_splat(value) => {
                Some(call.args[0].clone())
            }
            _ => None,
        }
    }

    /// Whether `e` is a vector: a vector variable, `splat(x)`, or an operation or a cast of one.
    fn is_a_vector(&self, e: &Expr) -> bool {
        match crate::syntax::bare_unsafe_value(e) {
            Expr::Identifier(i) => {
                matches!(self.lookup_local(i), Some((Type::Simd(..), _)))
            }
            Expr::BinaryOp(b) => self.is_a_vector(&b.lhs) || self.is_a_vector(&b.rhs),
            Expr::UnaryOp(u) => self.is_a_vector(&u.expr),
            Expr::AsCast(c) => matches!(c.source_ty, Some(Type::Simd(..))),
            e @ Expr::FunctionCall(_) => self.is_the_builtin_splat(e),
            _ => false,
        }
    }

    /// Whether `e` is a call of the built-in `splat`, which no function or variable of the
    /// program hides. A call through a variable has the ID of that variable.
    fn is_the_builtin_splat(&self, e: &Expr) -> bool {
        let Expr::FunctionCall(call) = crate::syntax::bare_unsafe_value(e) else {
            return false;
        };
        call.name.as_ref() == "splat"
            && call.args.len() == 1
            && call.local.is_none()
            && !self.env.functions.contains_key("splat")
            && !self.env.generic_functions.contains_key("splat")
    }
}
