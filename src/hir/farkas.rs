//===- farkas.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A checker of Farkas certificates, which show that linear bounds over the rationals have no
// solution. The simplex of std::algo::simplex gives one for each `unsat` answer. vxc checks it
// here, so a bug in the solver cannot make vxc accept a false fact. The design is in
// docs/discussions/a_solver_written_in_vx_that_replaces_z3.md, section 2.5.
//
// A certificate gives a positive weight to each of some facts. Write each fact as `e <= 0` or
// `e < 0`: `sum - b` for an upper bound, and `b - sum` for a lower bound. The weighted sum of the
// `e` must have no variables, so it is a number `c`. The facts then say `c <= 0`, or `c < 0` when
// a strict fact is in the sum. When `c` is above zero, or zero with a strict fact, that is false.
//
//===----------------------------------------------------------------------===//

use std::collections::BTreeMap;

/// A fraction in lowest terms with a positive denominator. The parts are `i128`, and each
/// operation fails when a part does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    num: i128,
    den: i128,
}

impl Rational {
    /// `num / den` in lowest terms, or `None` when `den` is 0 or a part does not fit.
    pub fn new(num: i128, den: i128) -> Option<Rational> {
        if den == 0 || num == i128::MIN || den == i128::MIN {
            return None;
        }
        let g = gcd(num, den);
        let (num, den) = (num / g, den / g);
        if den < 0 {
            Some(Rational {
                num: -num,
                den: -den,
            })
        } else {
            Some(Rational { num, den })
        }
    }

    /// The integer `n`.
    pub fn integer(n: i64) -> Rational {
        Rational {
            num: n as i128,
            den: 1,
        }
    }

    pub fn is_zero(self) -> bool {
        self.num == 0
    }

    pub fn is_positive(self) -> bool {
        self.num > 0
    }

    fn checked_add(self, other: Rational) -> Option<Rational> {
        let a = self.num.checked_mul(other.den)?;
        let b = other.num.checked_mul(self.den)?;
        Rational::new(a.checked_add(b)?, self.den.checked_mul(other.den)?)
    }

    fn checked_mul(self, other: Rational) -> Option<Rational> {
        Rational::new(
            self.num.checked_mul(other.num)?,
            self.den.checked_mul(other.den)?,
        )
    }

    fn negate(self) -> Rational {
        // The parts are never i128::MIN, so the negation fits.
        Rational {
            num: -self.num,
            den: self.den,
        }
    }
}

// The greatest common divisor, which is positive. Neither number is i128::MIN.
fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// How the sum of a fact compares with its bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    Le,
    Lt,
    Ge,
    Gt,
    Eq,
}

/// The fact `sum relation bound`, where the sum has one term `coefficient * x_var` for each pair.
#[derive(Clone, Debug)]
pub struct Fact {
    pub terms: Vec<(usize, Rational)>,
    pub relation: Relation,
    pub bound: Rational,
}

/// The side of a fact that a certificate uses: `sum <= bound` (or `<`) or `sum >= bound` (or `>`).
/// An equality has both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Upper,
    Lower,
}

/// One fact of a certificate, by its place in the list of facts, with its side and weight.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub fact: usize,
    pub side: Side,
    pub weight: Rational,
}

/// Why a certificate is not valid.
#[derive(Debug, PartialEq, Eq)]
pub enum CheckError {
    /// The certificate has no facts.
    Empty,
    /// Entry `entry` names no fact.
    UnknownFact { entry: usize },
    /// Entry `entry` uses the upper side of a `>=` or `>` fact, or the lower side of a `<=` or
    /// `<` fact.
    WrongSide { entry: usize },
    /// The weight of entry `entry` is zero or below zero.
    WeightNotPositive { entry: usize },
    /// The weighted sum still has variable `var`.
    VariableLeft { var: usize },
    /// The weighted sum says `c <= 0` for a `c` that is zero or below zero, or `c < 0` for a `c`
    /// below zero. That is not a contradiction.
    NotAContradiction,
    /// A number of the sum does not fit in an `i128` fraction. The certificate may be valid, but
    /// this checker cannot tell.
    TooLarge,
}

/// Checks that `certificate` shows that `facts` have no solution.
pub fn check(facts: &[Fact], certificate: &[Entry]) -> Result<(), CheckError> {
    if certificate.is_empty() {
        return Err(CheckError::Empty);
    }
    let mut sums: BTreeMap<usize, Rational> = BTreeMap::new();
    let mut constant = Rational::integer(0);
    let mut strict = false;
    for (i, entry) in certificate.iter().enumerate() {
        let fact = facts
            .get(entry.fact)
            .ok_or(CheckError::UnknownFact { entry: i })?;
        let side_ok = match fact.relation {
            Relation::Le | Relation::Lt => entry.side == Side::Upper,
            Relation::Ge | Relation::Gt => entry.side == Side::Lower,
            Relation::Eq => true,
        };
        if !side_ok {
            return Err(CheckError::WrongSide { entry: i });
        }
        if !entry.weight.is_positive() {
            return Err(CheckError::WeightNotPositive { entry: i });
        }
        if matches!(fact.relation, Relation::Lt | Relation::Gt) {
            strict = true;
        }
        // Upper: sum - bound <= 0. Lower: bound - sum <= 0.
        let w = match entry.side {
            Side::Upper => entry.weight,
            Side::Lower => entry.weight.negate(),
        };
        for &(var, a) in &fact.terms {
            let term = w.checked_mul(a).ok_or(CheckError::TooLarge)?;
            let sum = sums.entry(var).or_insert(Rational::integer(0));
            *sum = sum.checked_add(term).ok_or(CheckError::TooLarge)?;
        }
        let part = w
            .checked_mul(fact.bound.negate())
            .ok_or(CheckError::TooLarge)?;
        constant = constant.checked_add(part).ok_or(CheckError::TooLarge)?;
    }
    if let Some((&var, _)) = sums.iter().find(|(_, s)| !s.is_zero()) {
        return Err(CheckError::VariableLeft { var });
    }
    if constant.is_positive() || (constant.is_zero() && strict) {
        Ok(())
    } else {
        Err(CheckError::NotAContradiction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64) -> Rational {
        Rational::integer(n)
    }

    fn fact(terms: &[(usize, i64)], relation: Relation, bound: i64) -> Fact {
        Fact {
            terms: terms.iter().map(|&(v, a)| (v, q(a))).collect(),
            relation,
            bound: q(bound),
        }
    }

    fn entry(fact: usize, side: Side, weight: i64) -> Entry {
        Entry {
            fact,
            side,
            weight: q(weight),
        }
    }

    // The bakery of docs/solver/simplex.md: bread is variable 0 and cake is variable 1.
    // 2 bread + 3 cake <= 12, bread >= 2 and cake >= 3.
    fn bakery() -> Vec<Fact> {
        vec![
            fact(&[(0, 2), (1, 3)], Relation::Le, 12),
            fact(&[(0, 1)], Relation::Ge, 2),
            fact(&[(1, 1)], Relation::Ge, 3),
        ]
    }

    fn bakery_certificate() -> Vec<Entry> {
        vec![
            entry(0, Side::Upper, 1),
            entry(1, Side::Lower, 2),
            entry(2, Side::Lower, 3),
        ]
    }

    #[test]
    fn the_certificate_of_the_simplex_page_is_valid() {
        // (2 bread + 3 cake - 12) + 2 (2 - bread) + 3 (3 - cake) = 1, and 1 <= 0 is false.
        assert_eq!(check(&bakery(), &bakery_certificate()), Ok(()));
    }

    #[test]
    fn a_wrong_weight_leaves_a_variable() {
        let mut c = bakery_certificate();
        c[1].weight = q(1);
        assert_eq!(
            check(&bakery(), &c),
            Err(CheckError::VariableLeft { var: 0 })
        );
    }

    #[test]
    fn a_sum_that_is_true_is_not_a_contradiction() {
        // With 15 kg of flour, the sum is -2 <= 0, which is true.
        let mut facts = bakery();
        facts[0].bound = q(15);
        assert_eq!(
            check(&facts, &bakery_certificate()),
            Err(CheckError::NotAContradiction)
        );
    }

    #[test]
    fn a_sum_of_zero_needs_a_strict_fact() {
        // x <= 1 and x >= 1 sum to 0 <= 0, which is true. With x < 1, the sum is 0 < 0.
        let mut facts = vec![
            fact(&[(0, 1)], Relation::Le, 1),
            fact(&[(0, 1)], Relation::Ge, 1),
        ];
        let c = vec![entry(0, Side::Upper, 1), entry(1, Side::Lower, 1)];
        assert_eq!(check(&facts, &c), Err(CheckError::NotAContradiction));
        facts[0].relation = Relation::Lt;
        assert_eq!(check(&facts, &c), Ok(()));
    }

    #[test]
    fn the_strict_certificate_of_the_simplex_test_is_valid() {
        // The "fourth" answer of tests/backend/pass/std_algo_simplex.vx, with x, y and z as
        // variables 0, 1 and 2: x + y <= 4, x - y >= 1, z > 0 and 2y - z = 3 sum to 0 < 0.
        let facts = vec![
            fact(&[(0, 1), (1, 1)], Relation::Le, 4),
            fact(&[(0, 1), (1, -1)], Relation::Ge, 1),
            fact(&[(2, 1)], Relation::Gt, 0),
            fact(&[(1, 2), (2, -1)], Relation::Eq, 3),
        ];
        let c = vec![
            entry(1, Side::Lower, 1),
            entry(0, Side::Upper, 1),
            entry(2, Side::Lower, 1),
            entry(3, Side::Lower, 1),
        ];
        assert_eq!(check(&facts, &c), Ok(()));
    }

    #[test]
    fn an_equality_has_both_sides() {
        // x = 2 as an upper bound, and x >= 3.
        let facts = vec![
            fact(&[(0, 1)], Relation::Eq, 2),
            fact(&[(0, 1)], Relation::Ge, 3),
        ];
        let c = vec![entry(0, Side::Upper, 1), entry(1, Side::Lower, 1)];
        assert_eq!(check(&facts, &c), Ok(()));
        // x = 4 as a lower bound, and x <= 3.
        let facts = vec![
            fact(&[(0, 1)], Relation::Eq, 4),
            fact(&[(0, 1)], Relation::Le, 3),
        ];
        let c = vec![entry(0, Side::Lower, 1), entry(1, Side::Upper, 1)];
        assert_eq!(check(&facts, &c), Ok(()));
    }

    #[test]
    fn an_inequality_has_one_side() {
        let mut c = bakery_certificate();
        c[0].side = Side::Lower;
        assert_eq!(
            check(&bakery(), &c),
            Err(CheckError::WrongSide { entry: 0 })
        );
        let mut c = bakery_certificate();
        c[2].side = Side::Upper;
        assert_eq!(
            check(&bakery(), &c),
            Err(CheckError::WrongSide { entry: 2 })
        );
    }

    #[test]
    fn a_weight_must_be_positive() {
        // With a negative weight, any two facts on one variable would "contradict".
        let facts = vec![
            fact(&[(0, 1)], Relation::Le, 5),
            fact(&[(0, 1)], Relation::Le, 3),
        ];
        let c = vec![entry(0, Side::Upper, 1), entry(1, Side::Upper, -1)];
        assert_eq!(
            check(&facts, &c),
            Err(CheckError::WeightNotPositive { entry: 1 })
        );
        let mut c = bakery_certificate();
        c[0].weight = q(0);
        assert_eq!(
            check(&bakery(), &c),
            Err(CheckError::WeightNotPositive { entry: 0 })
        );
    }

    #[test]
    fn an_entry_must_name_a_fact() {
        let mut c = bakery_certificate();
        c[2].fact = 3;
        assert_eq!(
            check(&bakery(), &c),
            Err(CheckError::UnknownFact { entry: 2 })
        );
    }

    #[test]
    fn an_empty_certificate_is_not_valid() {
        assert_eq!(check(&bakery(), &[]), Err(CheckError::Empty));
    }

    #[test]
    fn fractions_cancel_exactly() {
        // x/3 + y/6 <= 1/2 and 2x + y >= 4: 6 (x/3 + y/6 - 1/2) + (4 - 2x - y) = 1.
        let facts = vec![
            Fact {
                terms: vec![
                    (0, Rational::new(1, 3).unwrap()),
                    (1, Rational::new(1, 6).unwrap()),
                ],
                relation: Relation::Le,
                bound: Rational::new(1, 2).unwrap(),
            },
            fact(&[(0, 2), (1, 1)], Relation::Ge, 4),
        ];
        let c = vec![entry(0, Side::Upper, 6), entry(1, Side::Lower, 1)];
        assert_eq!(check(&facts, &c), Ok(()));
    }

    #[test]
    fn a_number_too_large_is_reported() {
        let big = Rational::new(i128::MAX / 2, 1).unwrap();
        let facts = vec![
            Fact {
                terms: vec![(0, big)],
                relation: Relation::Le,
                bound: q(0),
            },
            fact(&[(0, 1)], Relation::Ge, 1),
        ];
        let c = vec![entry(0, Side::Upper, 4), entry(1, Side::Lower, 1)];
        assert_eq!(check(&facts, &c), Err(CheckError::TooLarge));
    }

    #[test]
    fn a_sum_too_large_is_reported() {
        // x <= 2^100 / 3^20 and x >= 1 / 5^40. The sum of the two numbers needs 2^100 * 5^40,
        // about 2^193.
        let facts = vec![
            Fact {
                terms: vec![(0, q(1))],
                relation: Relation::Le,
                bound: Rational::new(1 << 100, 3i128.pow(20)).unwrap(),
            },
            Fact {
                terms: vec![(0, q(1))],
                relation: Relation::Ge,
                bound: Rational::new(1, 5i128.pow(40)).unwrap(),
            },
        ];
        let c = vec![entry(0, Side::Upper, 1), entry(1, Side::Lower, 1)];
        assert_eq!(check(&facts, &c), Err(CheckError::TooLarge));
    }

    #[test]
    fn a_fraction_is_in_lowest_terms_with_a_positive_denominator() {
        assert_eq!(Rational::new(2, -4), Rational::new(-1, 2));
        assert_eq!(Rational::new(0, -5), Some(q(0)));
        assert_eq!(Rational::new(1, 0), None);
        assert_eq!(Rational::new(i128::MIN, 1), None);
    }
}
