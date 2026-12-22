//===- bits.rs - Vx Compiler -------------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The facts of a proof as bit-vector terms, for a goal that linear integer terms cannot express:
// one with `|`, `^`, a `&` that does not keep only the low bits, or a shift by a value that is not
// a constant. Such a goal gets a query with the logic QF_BV, and each fact that has a bit-vector
// form. A fact with no such form is left out of that query.
//
//===----------------------------------------------------------------------===//

use super::{
    arithmetic_context_type, cast_int_types, int_type, integer_literal, is_bool_literal,
    is_division, kind_name, rename, renumbering, static_sort, IntTypeOf, Sort,
};
use crate::syntax::*;
use num_bigint::{BigInt, BigUint};
use std::collections::BTreeMap;

/// The sort of a term: a condition, or an integer of a type.
#[derive(Clone, Debug, PartialEq)]
enum Kind {
    Bool,
    Int(ElementType),
}

/// The bit-vector forms of the facts of a proof.
#[derive(Clone, Default)]
pub(super) struct BitFacts {
    /// The sort of each name: `None` for a condition, or its integer type.
    names: BTreeMap<String, Option<ElementType>>,
    assertions: Vec<String>,
    /// How many names of unknown values the facts have.
    undefined: usize,
}

impl BitFacts {
    /// Adds the bit-vector form of the condition `e`, or says why it has none.
    pub(super) fn add(&mut self, e: &Expr, type_of: IntTypeOf) -> Result<(), String> {
        let mut lower = Lower {
            names: self.names.clone(),
            undefined: self.undefined,
            type_of,
        };
        let (text, kind) = lower.term(e, None, true)?;
        if kind != Kind::Bool {
            return Err("a number where a condition is expected".to_string());
        }
        self.names = lower.names;
        self.undefined = lower.undefined;
        self.assertions.push(text);
        Ok(())
    }

    /// The declarations and the assertions of the query, with the numbered names numbered again,
    /// as `SmtProver::script_body` does.
    pub(super) fn body(&self) -> String {
        let declared = self.names.keys().cloned().collect();
        let names = renumbering(&declared, &self.assertions);
        let mut declarations: Vec<(String, &Option<ElementType>)> = self
            .names
            .iter()
            .map(|(n, sort)| (names.get(n).cloned().unwrap_or_else(|| n.clone()), sort))
            .collect();
        declarations.sort_by(|a, b| a.0.cmp(&b.0));
        let mut body = String::new();
        for (name, sort) in declarations {
            match sort {
                None => body.push_str(&format!("(declare-const {name} Bool)\n")),
                Some(ty) => {
                    body.push_str(&format!(
                        "(declare-const {name} (_ BitVec {}))\n",
                        width(ty)
                    ));
                    // A usize holds 0 to i64::MAX, so its top bit is 0.
                    if *ty == ElementType::USize {
                        body.push_str(&format!("(assert (= ((_ extract 63 63) {name}) #b0))\n"));
                    }
                }
            }
        }
        for assertion in &self.assertions {
            body.push_str(&format!("(assert {})\n", rename(assertion, &names)));
        }
        body
    }
}

/// The number of bits of a value of the integer type `ty`.
fn width(ty: &ElementType) -> u32 {
    ty.int_bits().expect("the width of an integer type")
}

/// Whether `ty` is an integer type, and not `bool`.
fn is_integer(ty: &ElementType) -> bool {
    ty.int_bits().is_some() && *ty != ElementType::Bool
}

/// The bit-vector constant of `value` in the type `ty`, in two's complement.
fn constant(value: &BigInt, ty: &ElementType) -> String {
    let w = width(ty);
    let modulus = BigInt::from(1) << w;
    let bits = ((value % &modulus) + &modulus) % &modulus;
    format!("(_ bv{bits} {w})")
}

/// The name of a place, `|x|`, `|p.x|` or `|a[3]|`, as `SmtProver::lower_expr` writes it.
fn place_name(e: &Expr) -> Option<String> {
    let bare = |e: &Expr| place_name(e).map(|n| n.replace('|', ""));
    match e {
        Expr::Identifier(id) if !is_bool_literal(&id.name) && id.name.as_ref() != "_" => {
            Some(format!("|{}|", id.name.replace('.', "_").replace('|', "")))
        }
        Expr::MemberAccess(m) => Some(format!("|{}.{}|", bare(&m.base)?, m.member)),
        Expr::IndexAccess(i) => {
            let index = match &*i.index {
                Expr::Number(n) if n.value.bytes().all(|b| b.is_ascii_digit()) => {
                    n.value.to_string()
                }
                index => bare(index)?,
            };
            Some(format!("|{}[{index}]|", bare(&i.base)?))
        }
        _ => None,
    }
}

/// One lowering of a condition. It changes the facts only when the whole condition lowers.
struct Lower<'a> {
    names: BTreeMap<String, Option<ElementType>>,
    undefined: usize,
    type_of: IntTypeOf<'a>,
}

impl Lower<'_> {
    /// Declares `name` with the sort of `kind`.
    fn name(&mut self, name: String, kind: Kind) -> Result<String, String> {
        let sort = match kind {
            Kind::Bool => None,
            Kind::Int(ty) => Some(ty),
        };
        match self.names.get(&name) {
            Some(old) if *old != sort => Err(format!("`{name}`, which has two types")),
            _ => {
                self.names.insert(name.clone(), sort);
                Ok(name)
            }
        }
    }

    /// A new name for a value that this prover does not model. The value comes from an operation
    /// that stops the program, or from a shift by the width or more. It has no facts.
    fn undefined(&mut self, ty: &ElementType) -> Result<String, String> {
        let name = format!("|bits.undefined.{}|", self.undefined);
        self.undefined += 1;
        self.name(name, Kind::Int(ty.clone()))
    }

    /// The integer term of `e`, of the type `ty`.
    fn int(&mut self, e: &Expr, ty: &ElementType) -> Result<String, String> {
        match self.term(e, Some(ty.clone()), false)? {
            (text, Kind::Int(t)) if t == *ty => Ok(text),
            (_, Kind::Int(t)) => Err(format!("a `{t:?}` value where a `{ty:?}` is expected")),
            (_, Kind::Bool) => Err("a condition where a number is expected".to_string()),
        }
    }

    /// The term of `e`. `expected` is the integer type that the place of `e` gives a number, and
    /// `condition` says that the place needs a condition.
    fn term(
        &mut self,
        e: &Expr,
        expected: Option<ElementType>,
        condition: bool,
    ) -> Result<(String, Kind), String> {
        let type_of = self.type_of;
        match e {
            Expr::Number(n) => {
                let ty =
                    n.ty.clone()
                        .or(expected)
                        .filter(is_integer)
                        .ok_or("a number whose integer type is not known")?;
                let value: BigInt = n.value.parse().map_err(|_| "a float number".to_string())?;
                Ok((constant(&value, &ty), Kind::Int(ty)))
            }
            Expr::Identifier(id) if is_bool_literal(&id.name) => {
                Ok((id.name.to_string(), Kind::Bool))
            }
            Expr::Identifier(_) | Expr::MemberAccess(_) | Expr::IndexAccess(_) => {
                let name = place_name(e).ok_or("a place that has no name")?;
                // A name with no type of its own, such as `$call_0` for the result of a call,
                // takes the type of its place: the cast to the return type of the callee.
                let kind = match (type_of(e), expected) {
                    (Some((ty, _)), _) if is_integer(&ty) => Kind::Int(ty),
                    _ if condition => Kind::Bool,
                    (_, Some(ty)) if is_integer(&ty) => Kind::Int(ty),
                    _ => return Err("a name whose integer type is not known".to_string()),
                };
                Ok((self.name(name, kind.clone())?, kind))
            }
            Expr::BinaryOp(b) => {
                let ty = if is_division(&b.op) {
                    int_type(e, type_of)
                } else {
                    b.operand_ty
                        .clone()
                        .or_else(|| arithmetic_context_type(e, type_of))
                        .or(expected)
                };
                let ty = ty
                    .filter(is_integer)
                    .ok_or("an operation whose integer type is not known")?;
                let lhs = self.int(&b.lhs, &ty)?;
                let usize = ty == ElementType::USize;
                if b.op == BinaryOp::Rem && ty.is_unsigned_int() {
                    // The remainder by a positive power of two keeps the low bits.
                    let divisor = integer_literal(&b.rhs)
                        .and_then(|n| BigUint::parse_bytes(n.as_bytes(), 10))
                        .filter(|n| {
                            n.count_ones() == 1
                                && n.bits() <= u64::from(width(&ty) - u32::from(usize))
                        })
                        .ok_or("a remainder without a power of two as divisor")?;
                    if int_type(&b.rhs, type_of).is_some_and(|rhs_ty| rhs_ty != ty) {
                        return Err("a remainder with two operand types".to_string());
                    }
                    let mask = constant(&(BigInt::from(divisor) - 1u32), &ty);
                    return Ok((format!("(bvand {lhs} {mask})"), Kind::Int(ty)));
                }
                let rhs = self.int(&b.rhs, &ty)?;
                let text = match b.op {
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul if !usize => {
                        let op = match b.op {
                            BinaryOp::Add => "bvadd",
                            BinaryOp::Sub => "bvsub",
                            _ => "bvmul",
                        };
                        format!("({op} {lhs} {rhs})")
                    }
                    // A usize holds 0 to i64::MAX, and the program stops when a sum leaves that
                    // range. Then the sum has no value.
                    BinaryOp::Add => {
                        let undefined = self.undefined(&ty)?;
                        format!(
                            "(let ((sum (bvadd {lhs} {rhs}))) \
                             (ite (= ((_ extract 63 63) sum) #b1) {undefined} sum))"
                        )
                    }
                    BinaryOp::Sub => {
                        let undefined = self.undefined(&ty)?;
                        format!("(ite (bvult {lhs} {rhs}) {undefined} (bvsub {lhs} {rhs}))")
                    }
                    BinaryOp::BitAnd => format!("(bvand {lhs} {rhs})"),
                    BinaryOp::BitOr => format!("(bvor {lhs} {rhs})"),
                    BinaryOp::BitXor => format!("(bvxor {lhs} {rhs})"),
                    // The program takes the count modulo the width. Here a count of the width
                    // or more gives an unknown value. A negative count is a large unsigned
                    // number, so the same test covers it.
                    BinaryOp::Shl | BinaryOp::Shr if !(usize && b.op == BinaryOp::Shl) => {
                        let op = match (&b.op, ty.is_signed_int()) {
                            (BinaryOp::Shl, _) => "bvshl",
                            (_, true) => "bvashr",
                            _ => "bvlshr",
                        };
                        let w = width(&ty);
                        let undefined = self.undefined(&ty)?;
                        format!("(ite (bvult {rhs} (_ bv{w} {w})) ({op} {lhs} {rhs}) {undefined})")
                    }
                    _ => return Err(format!("the `{:?}` operator on `{ty:?}`", b.op)),
                };
                Ok((text, Kind::Int(ty)))
            }
            Expr::RelationalOp(r) => {
                let side = r
                    .operand_ty
                    .clone()
                    .or_else(|| arithmetic_context_type(&r.lhs, type_of))
                    .or_else(|| arithmetic_context_type(&r.rhs, type_of));
                if side.as_ref().is_some_and(|t| t.is_float()) {
                    return Err("a comparison of floats".to_string());
                }
                let conditions = static_sort(&r.lhs, type_of) == Some(Sort::Bool)
                    || static_sort(&r.rhs, type_of) == Some(Sort::Bool);
                let (lhs, lk) = self.term(&r.lhs, side.clone(), conditions)?;
                let (rhs, rk) = self.term(&r.rhs, side, conditions)?;
                if lk != rk {
                    return Err("a comparison of two sorts".to_string());
                }
                let signed = matches!(&lk, Kind::Int(t) if t.is_signed_int());
                let op = match (&r.op, &lk) {
                    (RelationalOp::Eq, _) => "=",
                    (RelationalOp::NotEq, _) => "distinct",
                    (_, Kind::Bool) => return Err("an order of conditions".to_string()),
                    (RelationalOp::Lt, _) if signed => "bvslt",
                    (RelationalOp::Le, _) if signed => "bvsle",
                    (RelationalOp::Gt, _) if signed => "bvsgt",
                    (RelationalOp::Ge, _) if signed => "bvsge",
                    (RelationalOp::Lt, _) => "bvult",
                    (RelationalOp::Le, _) => "bvule",
                    (RelationalOp::Gt, _) => "bvugt",
                    (RelationalOp::Ge, _) => "bvuge",
                };
                Ok((format!("({op} {lhs} {rhs})"), Kind::Bool))
            }
            Expr::LogicalOp(l) => {
                let op = match l.op {
                    LogicalOp::And => "and",
                    LogicalOp::Or => "or",
                };
                let (lhs, lk) = self.term(&l.lhs, None, true)?;
                let (rhs, rk) = self.term(&l.rhs, None, true)?;
                if lk != Kind::Bool || rk != Kind::Bool {
                    return Err("a number where a condition is expected".to_string());
                }
                Ok((format!("({op} {lhs} {rhs})"), Kind::Bool))
            }
            Expr::UnaryOp(u) => match u.op {
                UnaryOp::Not => match self.term(&u.expr, None, true)? {
                    (inner, Kind::Bool) => Ok((format!("(not {inner})"), Kind::Bool)),
                    _ => Err("a number where a condition is expected".to_string()),
                },
                UnaryOp::Neg => {
                    let ty = int_type(&u.expr, type_of)
                        .or(expected)
                        .filter(is_integer)
                        .ok_or("a negation whose integer type is not known")?;
                    if let Expr::Number(n) = &*u.expr {
                        let value: BigInt =
                            n.value.parse().map_err(|_| "a float number".to_string())?;
                        return Ok((constant(&-value, &ty), Kind::Int(ty)));
                    }
                    if ty == ElementType::USize {
                        return Err("a negated usize".to_string());
                    }
                    let inner = self.int(&u.expr, &ty)?;
                    Ok((format!("(bvneg {inner})"), Kind::Int(ty)))
                }
                UnaryOp::Try => Err("the `?` operator".to_string()),
            },
            Expr::AsCast(c) => {
                let (from, to) = cast_int_types(c, type_of)
                    .ok_or("a cast whose integer source or destination type is not known")?;
                if to == ElementType::USize && from != ElementType::USize {
                    return Err("a cast to usize in a bit-vector query".to_string());
                }
                let value = self.int(&c.expr, &from)?;
                let (wf, wt) = (width(&from), width(&to));
                let text = if wt > wf {
                    let extend = if from.is_signed_int() {
                        "sign_extend"
                    } else {
                        "zero_extend"
                    };
                    format!("((_ {extend} {}) {value})", wt - wf)
                } else if wt < wf {
                    format!("((_ extract {} 0) {value})", wt - 1)
                } else {
                    value
                };
                Ok((text, Kind::Int(to)))
            }
            _ => Err(format!("a `{}` expression", kind_name(e))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_negative_constant_has_the_bits_of_twos_complement() {
        assert_eq!(constant(&BigInt::from(-1), &ElementType::I8), "(_ bv255 8)");
        assert_eq!(
            constant(&BigInt::from(-128), &ElementType::I8),
            "(_ bv128 8)"
        );
        assert_eq!(constant(&BigInt::from(5), &ElementType::U32), "(_ bv5 32)");
    }

    /// The bit-vector form of `(x as to) == y`, where `x` has the type `from` and `y` has `to`.
    fn cast_fact(from: ElementType, to: ElementType) -> String {
        let name = |n: &str| Expr::Identifier(IdentifierExpr::new(n.into(), Span::default()));
        let cast = Expr::AsCast(AsCastExpr {
            expr: Box::new(name("x")),
            target_ty: Type::Scalar(to.clone()),
            source_ty: Some(Type::Scalar(from.clone())),
            span: Span::default(),
        });
        let fact = Expr::RelationalOp(RelationalOpExpr::new(
            Box::new(cast),
            RelationalOp::Eq,
            Box::new(name("y")),
            Span::default(),
        ));
        let type_of = move |e: &Expr| match e {
            Expr::Identifier(id) if &*id.name == "x" => Some((from.clone(), true)),
            Expr::Identifier(_) => Some((to.clone(), true)),
            _ => None,
        };
        let mut facts = BitFacts::default();
        facts
            .add(&fact, &type_of)
            .expect("a fact with a bit-vector form");
        facts.assertions.pop().expect("one assertion")
    }

    #[test]
    fn a_cast_extends_by_the_sign_of_its_source_and_keeps_the_low_bits() {
        use ElementType::*;
        assert_eq!(cast_fact(I8, I32), "(= ((_ sign_extend 24) |x|) |y|)");
        assert_eq!(cast_fact(U8, I32), "(= ((_ zero_extend 24) |x|) |y|)");
        assert_eq!(cast_fact(I32, U8), "(= ((_ extract 7 0) |x|) |y|)");
        assert_eq!(cast_fact(I32, U32), "(= |x| |y|)");
    }

    #[test]
    fn a_query_writes_each_checked_sum_once() {
        let span = Span::default();
        let x = Expr::Identifier(IdentifierExpr::new("x".into(), span));
        let mut sum = x.clone();
        let additions = 12;
        for _ in 0..additions {
            sum = Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(sum),
                op: BinaryOp::Add,
                rhs: Box::new(x.clone()),
                span,
                operand_ty: Some(ElementType::USize),
            });
        }
        let condition = Expr::RelationalOp(RelationalOpExpr {
            lhs: Box::new(sum),
            op: RelationalOp::Eq,
            rhs: Box::new(x),
            span,
            operand_ty: Some(ElementType::USize),
        });
        let mut facts = BitFacts::default();
        facts
            .add(&condition, &|_| Some((ElementType::USize, true)))
            .unwrap();
        assert_eq!(facts.body().matches("(bvadd ").count(), additions);
    }
}
