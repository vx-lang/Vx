//===- element_op.rs - Vx Compiler ----------------------------------------===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! One table of the MLIR operations for the operators on numbers. Both code generators ask it,
//! for a scalar, a lane of a vector and an element of a tensor, so they cannot choose different
//! operations for one operator.
//!
//! The table also decides the checks of `/` and `%`. The pass `vx-check-integer-division` puts a
//! check of a zero divisor before each `arith.divsi`, `arith.divui`, `arith.remsi` and
//! `arith.remui`, and a check of `MIN / -1` before the signed ones. So the operation that this
//! table gives decides which checks the program gets.

use crate::syntax::ElementType;

/// How a number type computes. An integer's sign decides `/`, `%`, `>>` and the comparisons. A
/// `bool` and a `usize` compute as unsigned integers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NumberKind {
    Float,
    Signed,
    Unsigned,
}

impl NumberKind {
    pub fn of(e: &ElementType) -> Self {
        if e.is_float() {
            NumberKind::Float
        } else if e.is_signed_int() {
            NumberKind::Signed
        } else {
            NumberKind::Unsigned
        }
    }

    /// The kind from the two facts that the legacy code generator keeps about a value.
    pub fn from_flags(is_float: bool, is_unsigned: bool) -> Self {
        match (is_float, is_unsigned) {
            (true, _) => NumberKind::Float,
            (false, true) => NumberKind::Unsigned,
            (false, false) => NumberKind::Signed,
        }
    }
}

/// An arithmetic, bitwise or shift operator on two numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Operator {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

/// The operations for one operator on one kind of number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ElementOp {
    /// The `arith` operation on two numbers, such as `arith.divui`. A vector and the body of a
    /// `linalg.generic` use it too.
    pub arith: &'static str,
    /// The named `linalg` operation on two whole tensors, such as `linalg.div_unsigned`. Only
    /// `+`, `-`, `*` and `/` have one.
    pub linalg: Option<&'static str>,
}

/// The operations for `op` on numbers of kind `kind`. `None` for a bitwise operator or a shift
/// on floats, which the checker refuses (E3030).
pub fn element_op(op: Operator, kind: NumberKind) -> Option<ElementOp> {
    use NumberKind::{Float, Signed, Unsigned};
    use Operator::*;
    let (arith, linalg) = match (op, kind) {
        (Add, Float) => ("arith.addf", Some("linalg.add")),
        (Add, _) => ("arith.addi", Some("linalg.add")),
        (Sub, Float) => ("arith.subf", Some("linalg.sub")),
        (Sub, _) => ("arith.subi", Some("linalg.sub")),
        (Mul, Float) => ("arith.mulf", Some("linalg.mul")),
        (Mul, _) => ("arith.muli", Some("linalg.mul")),
        (Div, Float) => ("arith.divf", Some("linalg.div")),
        // `linalg.div` divides integers with their sign.
        (Div, Signed) => ("arith.divsi", Some("linalg.div")),
        (Div, Unsigned) => ("arith.divui", Some("linalg.div_unsigned")),
        (Rem, Float) => ("arith.remf", None),
        (Rem, Signed) => ("arith.remsi", None),
        (Rem, Unsigned) => ("arith.remui", None),
        // Bit patterns: the sign does not change them.
        (BitAnd | BitOr | BitXor | Shl | Shr, Float) => return None,
        (BitAnd, _) => ("arith.andi", None),
        (BitOr, _) => ("arith.ori", None),
        (BitXor, _) => ("arith.xori", None),
        (Shl, _) => ("arith.shli", None),
        // Arithmetic for a signed operand, which copies the sign bit, and logical for an
        // unsigned one.
        (Shr, Signed) => ("arith.shrsi", None),
        (Shr, Unsigned) => ("arith.shrui", None),
    };
    Some(ElementOp { arith, linalg })
}

/// A comparison of two numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Relation {
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

/// The MLIR operation for one comparison on one kind of number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Comparison {
    /// `arith.cmpf` or `arith.cmpi`.
    pub op: &'static str,
    /// The predicate as MLIR text writes it, such as `ult`.
    pub predicate: &'static str,
    /// The predicate as the attribute of the operation holds it.
    pub code: i64,
}

/// The comparison `rel` on numbers of kind `kind`. Floats use the ordered predicates, except
/// `!=`: it is the negation of `==`, so it holds when either side is a NaN, which is `une`.
pub fn comparison(rel: Relation, kind: NumberKind) -> Comparison {
    use melior::dialect::arith::{CmpfPredicate as F, CmpiPredicate as I};
    use NumberKind::{Float, Signed, Unsigned};
    use Relation::*;
    let (predicate, code) = match (kind, rel) {
        (Float, Eq) => ("oeq", F::Oeq as i64),
        (Float, Ne) => ("une", F::Une as i64),
        (Float, Lt) => ("olt", F::Olt as i64),
        (Float, Gt) => ("ogt", F::Ogt as i64),
        (Float, Le) => ("ole", F::Ole as i64),
        (Float, Ge) => ("oge", F::Oge as i64),
        (_, Eq) => ("eq", I::Eq as i64),
        (_, Ne) => ("ne", I::Ne as i64),
        (Signed, Lt) => ("slt", I::Slt as i64),
        (Signed, Gt) => ("sgt", I::Sgt as i64),
        (Signed, Le) => ("sle", I::Sle as i64),
        (Signed, Ge) => ("sge", I::Sge as i64),
        (Unsigned, Lt) => ("ult", I::Ult as i64),
        (Unsigned, Gt) => ("ugt", I::Ugt as i64),
        (Unsigned, Le) => ("ule", I::Ule as i64),
        (Unsigned, Ge) => ("uge", I::Uge as i64),
    };
    let op = if kind == Float {
        "arith.cmpf"
    } else {
        "arith.cmpi"
    };
    Comparison {
        op,
        predicate,
        code,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sign_of_an_integer_chooses_division_and_the_right_shift() {
        let op = |o, k| element_op(o, k).expect("an operation");
        assert_eq!(op(Operator::Div, NumberKind::Signed).arith, "arith.divsi");
        assert_eq!(op(Operator::Div, NumberKind::Unsigned).arith, "arith.divui");
        assert_eq!(
            op(Operator::Div, NumberKind::Unsigned).linalg,
            Some("linalg.div_unsigned")
        );
        assert_eq!(op(Operator::Rem, NumberKind::Unsigned).arith, "arith.remui");
        assert_eq!(op(Operator::Shr, NumberKind::Signed).arith, "arith.shrsi");
        assert_eq!(op(Operator::Shr, NumberKind::Unsigned).arith, "arith.shrui");
    }

    #[test]
    fn a_bitwise_operator_has_no_float_form() {
        assert_eq!(element_op(Operator::BitAnd, NumberKind::Float), None);
        assert_eq!(element_op(Operator::Shl, NumberKind::Float), None);
        assert_eq!(
            element_op(Operator::BitXor, NumberKind::Unsigned).map(|o| o.arith),
            Some("arith.xori")
        );
    }

    #[test]
    fn a_float_not_equal_holds_for_a_nan() {
        let c = comparison(Relation::Ne, NumberKind::Float);
        assert_eq!((c.op, c.predicate), ("arith.cmpf", "une"));
        let c = comparison(Relation::Lt, NumberKind::Unsigned);
        assert_eq!((c.op, c.predicate), ("arith.cmpi", "ult"));
    }

    #[test]
    fn a_bool_and_a_usize_compute_as_unsigned_integers() {
        assert_eq!(NumberKind::of(&ElementType::Bool), NumberKind::Unsigned);
        assert_eq!(NumberKind::of(&ElementType::USize), NumberKind::Unsigned);
        assert_eq!(NumberKind::of(&ElementType::I8), NumberKind::Signed);
        assert_eq!(NumberKind::of(&ElementType::BF16), NumberKind::Float);
    }
}
