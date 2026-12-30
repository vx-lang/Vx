//===- raw_pointer_reads.rs - Vx Compiler ----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A read through a raw pointer, for the prover. After `let p = u.as_mut_ptr();`, the pointer
// facts know that `p` points at the element 0 of the tensor or the `Vec` `u`, until an event can
// move the elements of `u`. While they know it, the prover reads `*p` as `u[0]` and `p[i]` as
// `u[i]`, and after `let q = p.add(k);`, it reads `q[i]` as `u[k + i]`. A write to `u` then
// changes the facts about the read, as it changes each fact about `u`.
//
// A fact keeps no other read through a raw pointer, such as `p[0]` of a pointer parameter or
// `h.p[0]` of a field. A write through a `&mut` or through another pointer can change that
// memory, and no name in the fact would change with it.
//
//===----------------------------------------------------------------------===//

use crate::hir::env::TypeChecker;
use crate::syntax::{
    BinaryOp, BinaryOpExpr, Expr, IndexAccessExpr, LogicalOp, LogicalOpExpr, NumberExpr, Span,
    Type, UnaryOp, UnaryOpExpr,
};

/// A part of a fact after `TypeChecker::weaken` left out the reads through raw pointers.
enum Part {
    /// The part is this value whatever the reads give.
    Always(bool),
    Expr(Box<Expr>),
}

impl TypeChecker<'_> {
    /// `fact` with each part that reads through a raw pointer left out, as `(n > 3) || k` for
    /// `(n > 3 && p[0] == 5) || k`. The fact only gets weaker, so it stays true.
    pub(crate) fn without_reads_through_raw_pointers(&self, fact: &Expr) -> Expr {
        match self.weaken(fact, true) {
            Part::Expr(e) => *e,
            Part::Always(true) => crate::hir::check::raw::no_fact(),
            Part::Always(false) => unreachable!("a fact gets only weaker"),
        }
    }

    /// `e` with each part that reads through a raw pointer replaced, so that `e` gets weaker when
    /// `positive`, and stronger under an odd number of `!`.
    fn weaken(&self, e: &Expr, positive: bool) -> Part {
        match e {
            Expr::LogicalOp(l) => {
                let and = l.op == LogicalOp::And;
                match (self.weaken(&l.lhs, positive), self.weaken(&l.rhs, positive)) {
                    // `true` for `&&` and `false` for `||` leave the other side.
                    (Part::Always(b), other) | (other, Part::Always(b)) if b == and => other,
                    // `false` for `&&` and `true` for `||` decide the value.
                    (Part::Always(b), _) | (_, Part::Always(b)) => Part::Always(b),
                    (Part::Expr(lhs), Part::Expr(rhs)) => {
                        Part::Expr(Box::new(Expr::LogicalOp(LogicalOpExpr {
                            lhs,
                            op: l.op.clone(),
                            rhs,
                            span: l.span,
                        })))
                    }
                }
            }
            Expr::UnaryOp(u) if u.op == UnaryOp::Not => match self.weaken(&u.expr, !positive) {
                Part::Always(b) => Part::Always(!b),
                Part::Expr(inner) => Part::Expr(Box::new(Expr::UnaryOp(UnaryOpExpr {
                    op: UnaryOp::Not,
                    expr: inner,
                    span: u.span,
                }))),
            },
            e if self.reads_through_a_raw_pointer(e) => Part::Always(positive),
            e => Part::Expr(Box::new(e.clone())),
        }
    }

    /// Reads `*p` and `p[i]` in `e` as elements of the tensor or the `Vec` that `p` points into.
    pub(crate) fn read_through_raw_pointers(&self, e: &mut Expr) {
        crate::syntax::visit_expr_mut_pruned(e, &mut |e| {
            if let Some(element) = self.element_that_a_raw_pointer_reads(e) {
                *e = element;
            }
            true
        });
    }

    /// The element `u[o + i]` that the read `e`, `*p` or `p[i]`, reads, when the raw pointer
    /// variable `p` points at the element `o` of the tensor or the `Vec` `u`. The type of the
    /// elements of `p` must be the type of the elements of `u`, and a tensor must have one
    /// dimension.
    fn element_that_a_raw_pointer_reads(&self, e: &Expr) -> Option<Expr> {
        let (pointer, index, span) = match e {
            Expr::Dereference(d) => (&*d.expr, None, d.span),
            Expr::IndexAccess(i) => (&*i.base, Some(&*i.index), i.span),
            _ => return None,
        };
        // A name with no ID is no variable here, such as a name that a closure declares.
        let Expr::Identifier(p) = pointer else {
            return None;
        };
        p.local?;
        let Some(Type::Pointer(pointee, ..)) = self.type_of_local(p) else {
            return None;
        };
        let (u, offset) = self.elements_a_pointer_points_into(p)?;
        let u = u.as_use();
        u.local?;
        let element = match self.type_of_local(&u)? {
            Type::Tensor(e, dims, _) if dims.len() == 1 => Type::Scalar(e.clone()),
            ty if self.is_the_vec_type_of_std(ty) => match ty.nominal_with_args() {
                Some((_, [t])) => t.clone(),
                _ => return None,
            },
            _ => return None,
        };
        if **pointee != element {
            return None;
        }
        let at = (offset.iter().cloned().chain(index.cloned())).reduce(|a, b| {
            Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(a),
                op: BinaryOp::Add,
                rhs: Box::new(b),
                span: Span::default(),
                operand_ty: None,
            })
        });
        let at = at.unwrap_or_else(|| Expr::Number(NumberExpr::new("0".to_string(), None, span)));
        Some(Expr::IndexAccess(IndexAccessExpr::new(
            Box::new(Expr::Identifier(u)),
            Box::new(at),
            span,
        )))
    }

    /// Whether `e` reads through a raw pointer, as `*p` and `p[i]` do.
    pub(crate) fn reads_through_a_raw_pointer(&self, e: &Expr) -> bool {
        let mut reads = false;
        crate::syntax::visit_expr(e, &mut |e| {
            let pointer = match e {
                Expr::Dereference(d) => &*d.expr,
                Expr::IndexAccess(i) => &*i.base,
                _ => return,
            };
            let ty = match pointer {
                Expr::Identifier(id) if id.local.is_none() => None,
                Expr::Identifier(id) => self.type_of_local(id).cloned(),
                _ => Some(self.check_expr_type_probe(pointer)),
            };
            reads |= matches!(ty, Some(Type::Pointer(..)));
        });
        reads
    }
}
