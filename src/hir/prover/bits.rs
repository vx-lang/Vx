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
// form. A fact with no such form, such as one with `/`, is left out of that query.
//
//===----------------------------------------------------------------------===//

use super::{
    arithmetic_context_type, cast_int_types, int_type, is_bool_literal, is_division, kind_name,
    rename, renumbering, static_sort, IntTypeOf, Sort,
};
use crate::syntax::*;
use num_bigint::BigInt;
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
    /// Each name of `names`, in the order the facts added it, so that a rollback can remove it.
    added_names: Vec<String>,
    assertions: Vec<String>,
    /// How many names of unknown values the facts have.
    undefined: usize,
}

/// The size of a `BitFacts` at one moment. `BitFacts::rollback` goes back to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BitCheckpoint {
    assertions_len: usize,
    added_names_len: usize,
    undefined: usize,
}

impl BitFacts {
    pub(super) fn checkpoint(&self) -> BitCheckpoint {
        BitCheckpoint {
            assertions_len: self.assertions.len(),
            added_names_len: self.added_names.len(),
            undefined: self.undefined,
        }
    }

    /// Removes each assertion and name added after `cp`.
    pub(super) fn rollback(&mut self, cp: BitCheckpoint) {
        assert!(
            cp.assertions_len <= self.assertions.len()
                && cp.added_names_len <= self.added_names.len(),
            "a rollback of the bit-vector facts to a later checkpoint"
        );
        self.assertions.truncate(cp.assertions_len);
        for name in self.added_names.drain(cp.added_names_len..) {
            self.names.remove(&name);
        }
        self.undefined = cp.undefined;
    }

    /// Adds the bit-vector form of the condition `e`, or says why it has none. The facts do not
    /// change when `e` has no bit-vector form.
    pub(super) fn add(&mut self, e: &Expr, type_of: IntTypeOf) -> Result<(), String> {
        let cp = self.checkpoint();
        let lowered = Lower {
            facts: self,
            type_of,
        }
        .term(e, None, true);
        let why = match lowered {
            Ok((text, Kind::Bool)) => {
                self.assertions.push(text);
                return Ok(());
            }
            Ok(_) => "a number where a condition is expected".to_string(),
            Err(why) => why,
        };
        self.rollback(cp);
        Err(why)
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

/// One lowering of a condition. It adds names to the facts as it goes. `BitFacts::add` removes
/// them again when the whole condition does not lower.
struct Lower<'a> {
    facts: &'a mut BitFacts,
    type_of: IntTypeOf<'a>,
}

impl Lower<'_> {
    /// Declares `name` with the sort of `kind`.
    fn name(&mut self, name: String, kind: Kind) -> Result<String, String> {
        let sort = match kind {
            Kind::Bool => None,
            Kind::Int(ty) => Some(ty),
        };
        match self.facts.names.get(&name) {
            Some(old) if *old != sort => Err(format!("`{name}`, which has two types")),
            Some(_) => Ok(name),
            None => {
                self.facts.names.insert(name.clone(), sort);
                self.facts.added_names.push(name.clone());
                Ok(name)
            }
        }
    }

    /// A new name for a value that this prover does not model. The value comes from an operation
    /// that stops the program, or from a shift by the width or more. It has no facts.
    fn undefined(&mut self, ty: &ElementType) -> Result<String, String> {
        let name = format!("|bits.undefined.{}|", self.facts.undefined);
        self.facts.undefined += 1;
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
                let w = width(&ty);
                if w <= 128 {
                    if let Ok(v) = n.value.parse::<u128>() {
                        let bits = if w == 128 { v } else { v & ((1u128 << w) - 1) };
                        return Ok((format!("(_ bv{bits} {w})"), Kind::Int(ty)));
                    }
                }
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
                let rhs = self.int(&b.rhs, &ty)?;
                let usize = ty == ElementType::USize;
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
                        let sum = format!("(bvadd {lhs} {rhs})");
                        let undefined = self.undefined(&ty)?;
                        format!("(ite (= ((_ extract 63 63) {sum}) #b1) {undefined} {sum})")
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

    fn name(n: &str) -> Expr {
        Expr::Identifier(IdentifierExpr::new(n.into(), Span::default()))
    }

    fn binary(lhs: Expr, op: BinaryOp, rhs: Expr) -> Expr {
        Expr::BinaryOp(BinaryOpExpr::new(
            Box::new(lhs),
            op,
            Box::new(rhs),
            Span::default(),
        ))
    }

    fn compare(lhs: Expr, op: RelationalOp, rhs: Expr) -> Expr {
        Expr::RelationalOp(RelationalOpExpr::new(
            Box::new(lhs),
            op,
            Box::new(rhs),
            Span::default(),
        ))
    }

    fn i32_names(e: &Expr) -> Option<(ElementType, bool)> {
        match e {
            Expr::Identifier(_) => Some((ElementType::I32, true)),
            _ => None,
        }
    }

    /// Everything a `BitFacts` holds, to compare two of them.
    fn state(facts: &BitFacts) -> (String, Vec<String>, usize) {
        (facts.body(), facts.added_names.clone(), facts.undefined)
    }

    /// A condition that fails to lower after it names `a` and `b` and makes an unknown value
    /// leaves the facts as they were.
    #[test]
    fn a_condition_with_no_bit_vector_form_changes_no_fact() {
        let mut facts = BitFacts::default();
        let shift = binary(name("x"), BinaryOp::Shl, name("y"));
        facts
            .add(&compare(shift, RelationalOp::Gt, name("z")), &i32_names)
            .expect("a shift has a bit-vector form");
        let before = state(&facts);

        // `a << b` names `a` and `b` and makes an unknown value. Then `/` has no bit-vector form.
        let shift = binary(name("a"), BinaryOp::Shl, name("b"));
        let failing = binary(shift, BinaryOp::Div, name("c"));
        let fact = compare(failing, RelationalOp::Eq, name("d"));
        assert!(facts.add(&fact, &i32_names).is_err());
        assert_eq!(state(&facts), before, "after a condition with no form");

        // A number where a condition is expected also has no form.
        let number = binary(name("e"), BinaryOp::BitOr, name("f"));
        assert!(facts.add(&number, &i32_names).is_err());
        assert_eq!(state(&facts), before, "after a number as a condition");
    }

    /// A rollback to a checkpoint gives back each name, assertion and count of unknown values.
    #[test]
    fn a_rollback_gives_back_the_facts_of_its_checkpoint() {
        let mut facts = BitFacts::default();
        let fact = |a: &str, b: &str, c: &str| {
            let shift = binary(name(a), BinaryOp::Shl, name(b));
            compare(shift, RelationalOp::Lt, name(c))
        };
        facts.add(&fact("x", "y", "z"), &i32_names).unwrap();
        let cp = facts.checkpoint();
        let before = state(&facts);

        // A name the facts had before the checkpoint stays after the rollback.
        facts.add(&fact("x", "p", "q"), &i32_names).unwrap();
        facts.add(&fact("r", "y", "s"), &i32_names).unwrap();
        assert_ne!(state(&facts), before);
        facts.rollback(cp);
        assert_eq!(state(&facts), before);
        assert_eq!(facts.checkpoint(), cp);
        assert!(facts.names.contains_key("|x|") && !facts.names.contains_key("|p|"));
    }

    /// Small and wide integer literals produce the same bit-vector constants as two's complement.
    #[test]
    fn numeric_literals_lower_to_two_complement_bit_vectors() {
        let mut facts = BitFacts::default();
        let num = |value: &str, ty: ElementType| {
            Expr::Number(NumberExpr::new(value.into(), Some(ty), Span::default()))
        };
        let u8_eq = compare(name("x"), RelationalOp::Eq, num("257", ElementType::U8));
        let type_of = |e: &Expr| match e {
            Expr::Identifier(id) if id.name.as_ref() == "x" => Some((ElementType::U8, true)),
            Expr::Identifier(id) if id.name.as_ref() == "y" => Some((ElementType::U128, true)),
            Expr::Identifier(id) if id.name.as_ref() == "z" => Some((ElementType::U256, true)),
            _ => None,
        };
        facts.add(&u8_eq, &type_of).unwrap();
        assert_eq!(facts.assertions.last().unwrap(), "(= |x| (_ bv1 8))");

        let u128_max = u128::MAX.to_string();
        let u128_eq = compare(
            name("y"),
            RelationalOp::Eq,
            num(&u128_max, ElementType::U128),
        );
        facts.add(&u128_eq, &type_of).unwrap();
        assert_eq!(
            facts.assertions.last().unwrap().as_str(),
            format!("(= |y| (_ bv{u128_max} 128))")
        );

        let u256_big = "340282366920938463463374607431768211456"; // 2^128
        let u256_eq = compare(
            name("z"),
            RelationalOp::Eq,
            num(u256_big, ElementType::U256),
        );
        facts.add(&u256_eq, &type_of).unwrap();
        assert_eq!(
            facts.assertions.last().unwrap().as_str(),
            format!("(= |z| (_ bv{u256_big} 256))")
        );
    }
}
