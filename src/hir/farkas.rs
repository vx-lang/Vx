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
// When some variables are integers, a certificate is a tree. Each split node divides the values
// into two cases, and each leaf is a Farkas certificate for the case of its path. A sum over
// integer variables takes only multiples of the GCD of its coefficients, so the bound of a fact on
// it is rounded to such a multiple: `x < 3` is `x <= 2`, and `2x + 4y <= 3` is `2x + 4y <= 2`.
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

    pub fn is_integer(self) -> bool {
        self.den == 1
    }

    // The largest integer at most `self`. The parts are never i128::MIN, so it fits.
    fn floor(self) -> Rational {
        Rational {
            num: self.num.div_euclid(self.den),
            den: 1,
        }
    }

    // The smallest integer at least `self`.
    fn ceil(self) -> Rational {
        self.negate().floor().negate()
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

/// Checks that `certificate` shows that `facts` have no solution over the rationals.
pub fn check(facts: &[Fact], certificate: &[Entry]) -> Result<(), CheckError> {
    check_leaf(facts, &[], &[], certificate)
}

// Whether `terms` takes only integer values: each coefficient is an integer, and `integer` says
// that each variable is an integer.
fn integer_sum(terms: &[(usize, Rational)], integer: &[bool]) -> bool {
    terms
        .iter()
        .all(|&(var, a)| a.is_integer() && integer.get(var) == Some(&true))
}

// The largest `g` for which `a / g` is an integer for each coefficient `a` of `terms`, or 1 when
// each coefficient is zero. `None` when it does not fit.
fn coefficient_gcd(terms: &[(usize, Rational)]) -> Option<Rational> {
    let mut num = 0;
    let mut den = 1;
    for &(_, a) in terms.iter().filter(|(_, a)| !a.is_zero()) {
        num = if num == 0 {
            a.num.abs()
        } else {
            gcd(num, a.num)
        };
        den = (den / gcd(den, a.den)).checked_mul(a.den)?;
    }
    if num == 0 {
        return Some(Rational::integer(1));
    }
    Rational::new(num, den)
}

// The bound of `side` of `fact`, and whether it is strict. A sum over integer variables takes only
// multiples of `g`, the GCD of its coefficients. So its bound is rounded to such a multiple, and
// it is not strict: `sum < b` is `sum <= g * (ceil(b / g) - 1)`, and `sum <= b` is
// `sum <= g * floor(b / g)`.
fn side_bound(fact: &Fact, side: Side, integer: &[bool]) -> Result<(Rational, bool), CheckError> {
    let strict = matches!(fact.relation, Relation::Lt | Relation::Gt);
    if !fact
        .terms
        .iter()
        .all(|&(var, _)| integer.get(var) == Some(&true))
    {
        return Ok((fact.bound, strict));
    }
    let rounded = || {
        let g = coefficient_gcd(&fact.terms)?;
        let b = fact.bound.checked_mul(Rational::new(g.den, g.num)?)?;
        let n = match (side, strict) {
            (Side::Upper, true) => b.ceil().checked_add(Rational::integer(-1))?,
            (Side::Upper, false) => b.floor(),
            (Side::Lower, true) => b.floor().checked_add(Rational::integer(1))?,
            (Side::Lower, false) => b.ceil(),
        };
        n.checked_mul(g)
    };
    Ok((rounded().ok_or(CheckError::TooLarge)?, false))
}

// Checks one Farkas certificate. Entry `fact` names `facts[fact]`, or `path[fact - facts.len()]`
// after the facts. Each variable that `integer` marks takes only integer values.
fn check_leaf(
    facts: &[Fact],
    path: &[Fact],
    integer: &[bool],
    certificate: &[Entry],
) -> Result<(), CheckError> {
    if certificate.is_empty() {
        return Err(CheckError::Empty);
    }
    let mut sums: BTreeMap<usize, Rational> = BTreeMap::new();
    let mut constant = Rational::integer(0);
    let mut strict = false;
    for (i, entry) in certificate.iter().enumerate() {
        let fact = match entry.fact.checked_sub(facts.len()) {
            None => &facts[entry.fact],
            Some(k) => path.get(k).ok_or(CheckError::UnknownFact { entry: i })?,
        };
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
        let (bound, strict_side) = side_bound(fact, entry.side, integer)?;
        strict |= strict_side;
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
        let part = w.checked_mul(bound.negate()).ok_or(CheckError::TooLarge)?;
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

/// One node of a tree certificate. Node 0 is the root.
#[derive(Clone, Debug)]
pub enum Node {
    /// A Farkas certificate for the case of the path from the root to this leaf. An entry names a
    /// fact by its place in the list of facts. After the facts, it can name the bound that each
    /// split on the path adds, root first: the bound of the root is fact `facts.len()`.
    Leaf(Vec<Entry>),
    /// A split on `sum = terms` at `bound`. Child `below` adds `sum <= bound`. Child `above` adds
    /// `sum >= bound + 1` when `integer`, else `sum > bound`. An integer split needs an integer
    /// `bound` and a sum that takes only integer values, so that one of the two always holds.
    Split {
        terms: Vec<(usize, Rational)>,
        bound: Rational,
        integer: bool,
        below: usize,
        above: usize,
    },
}

/// Why a tree certificate is not valid.
#[derive(Debug, PartialEq, Eq)]
pub enum TreeError {
    /// The tree has no nodes.
    Empty,
    /// A child of split node `node` is not in the tree, is the root, or is the child of another
    /// split too.
    NotATree { node: usize },
    /// Split node `node` is an integer split, but its bound is not an integer, or its sum can
    /// take a value that is not an integer.
    NotAnIntegerSplit { node: usize },
    /// The bound `bound + 1` of split node `node` does not fit in an `i128` fraction.
    TooLarge { node: usize },
    /// The Farkas certificate of leaf `node` is not valid.
    Leaf { node: usize, error: CheckError },
}

/// Checks that `tree` shows that `facts` have no solution in which each variable that `integer`
/// marks has an integer value. A variable past the end of `integer` is not an integer.
pub fn check_tree(facts: &[Fact], integer: &[bool], tree: &[Node]) -> Result<(), TreeError> {
    if tree.is_empty() {
        return Err(TreeError::Empty);
    }
    let mut reached = vec![false; tree.len()];
    reached[0] = true;
    // Depth first, without recursion, so that a deep tree cannot overflow the stack. Each entry is
    // a node, the number of splits above it, and the bound that its parent adds.
    let mut stack: Vec<(usize, usize, Option<Fact>)> = vec![(0, 0, None)];
    let mut path: Vec<Fact> = Vec::new();
    while let Some((n, depth, added)) = stack.pop() {
        path.truncate(depth.saturating_sub(1));
        path.extend(added);
        match &tree[n] {
            Node::Leaf(certificate) => check_leaf(facts, &path, integer, certificate)
                .map_err(|error| TreeError::Leaf { node: n, error })?,
            Node::Split {
                terms,
                bound,
                integer: integer_split,
                below,
                above,
            } => {
                if *integer_split && !(bound.is_integer() && integer_sum(terms, integer)) {
                    return Err(TreeError::NotAnIntegerSplit { node: n });
                }
                for &child in [below, above] {
                    if child >= tree.len() || reached[child] {
                        return Err(TreeError::NotATree { node: n });
                    }
                    reached[child] = true;
                }
                let upper = Fact {
                    terms: terms.clone(),
                    relation: Relation::Le,
                    bound: *bound,
                };
                let lower = if *integer_split {
                    Fact {
                        terms: terms.clone(),
                        relation: Relation::Ge,
                        bound: bound
                            .checked_add(Rational::integer(1))
                            .ok_or(TreeError::TooLarge { node: n })?,
                    }
                } else {
                    Fact {
                        terms: terms.clone(),
                        relation: Relation::Gt,
                        bound: *bound,
                    }
                };
                stack.push((*above, depth + 1, Some(lower)));
                stack.push((*below, depth + 1, Some(upper)));
            }
        }
    }
    Ok(())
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

    #[test]
    fn floor_and_ceil_round_toward_the_right_side() {
        let r = |n, d| Rational::new(n, d).unwrap();
        assert_eq!((r(5, 2).floor(), r(5, 2).ceil()), (q(2), q(3)));
        assert_eq!((r(-5, 2).floor(), r(-5, 2).ceil()), (q(-3), q(-2)));
        assert_eq!((q(4).floor(), q(4).ceil()), (q(4), q(4)));
    }

    fn half() -> Rational {
        Rational::new(1, 2).unwrap()
    }

    fn split(terms: &[(usize, i64)], bound: i64, below: usize, above: usize) -> Node {
        Node::Split {
            terms: terms.iter().map(|&(v, a)| (v, q(a))).collect(),
            bound: q(bound),
            integer: true,
            below,
            above,
        }
    }

    // 2x <= 1 and 2x >= 1, with x an integer. It is the "half" case of
    // tests/backend/pass/std_algo_simplex_integers.vx, whose output gives this tree. Fact 2 is the
    // bound of the split on the path of a leaf.
    fn two_x_is_one() -> Vec<Fact> {
        vec![
            fact(&[(0, 2)], Relation::Le, 1),
            fact(&[(0, 2)], Relation::Ge, 1),
        ]
    }

    fn two_x_is_one_tree() -> Vec<Node> {
        let half_weight = |fact, side| Entry {
            fact,
            side,
            weight: half(),
        };
        vec![
            split(&[(0, 1)], 0, 1, 2),
            // x <= 0: (x - 0) + (1 - 2x) / 2 = 1/2.
            Node::Leaf(vec![entry(2, Side::Upper, 1), half_weight(1, Side::Lower)]),
            // x >= 1: (1 - x) + (2x - 1) / 2 = 1/2.
            Node::Leaf(vec![entry(2, Side::Lower, 1), half_weight(0, Side::Upper)]),
        ]
    }

    #[test]
    fn the_tree_of_two_x_equals_one_is_valid() {
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &two_x_is_one_tree()),
            Ok(())
        );
    }

    #[test]
    fn an_integer_split_needs_an_integer_sum_and_bound() {
        // Over the rationals, x = 1/2 is a solution, so the split must not hold.
        assert_eq!(
            check_tree(&two_x_is_one(), &[false], &two_x_is_one_tree()),
            Err(TreeError::NotAnIntegerSplit { node: 0 })
        );
        assert_eq!(
            check_tree(&two_x_is_one(), &[], &two_x_is_one_tree()),
            Err(TreeError::NotAnIntegerSplit { node: 0 })
        );
        let mut tree = two_x_is_one_tree();
        if let Node::Split { bound, .. } = &mut tree[0] {
            *bound = half();
        }
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &tree),
            Err(TreeError::NotAnIntegerSplit { node: 0 })
        );
        let mut tree = two_x_is_one_tree();
        if let Node::Split { terms, .. } = &mut tree[0] {
            terms[0].1 = half();
        }
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &tree),
            Err(TreeError::NotAnIntegerSplit { node: 0 })
        );
    }

    #[test]
    fn a_leaf_names_only_the_bounds_on_its_path() {
        // The path of leaf 1 has one split, so fact 3 does not exist there.
        let mut tree = two_x_is_one_tree();
        if let Node::Leaf(c) = &mut tree[1] {
            c[0].fact = 3;
        }
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &tree),
            Err(TreeError::Leaf {
                node: 1,
                error: CheckError::UnknownFact { entry: 0 }
            })
        );
    }

    #[test]
    fn a_leaf_uses_the_bound_of_its_own_child() {
        // Leaf 1 is under `x <= 0`, and leaf 2 under `x >= 1`.
        let mut tree = two_x_is_one_tree();
        if let Node::Leaf(c) = &mut tree[1] {
            c[0].side = Side::Lower;
        }
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &tree),
            Err(TreeError::Leaf {
                node: 1,
                error: CheckError::WrongSide { entry: 0 }
            })
        );
        let mut tree = two_x_is_one_tree();
        if let Node::Leaf(c) = &mut tree[2] {
            c[0].side = Side::Upper;
        }
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &tree),
            Err(TreeError::Leaf {
                node: 2,
                error: CheckError::WrongSide { entry: 0 }
            })
        );
    }

    #[test]
    fn a_wrong_leaf_is_reported_with_its_node() {
        let mut tree = two_x_is_one_tree();
        if let Node::Leaf(c) = &mut tree[2] {
            c[1].weight = q(1);
        }
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &tree),
            Err(TreeError::Leaf {
                node: 2,
                error: CheckError::VariableLeft { var: 0 }
            })
        );
    }

    #[test]
    fn a_child_must_be_a_new_node_of_the_tree() {
        for (below, above) in [(1, 5), (1, 1), (0, 2)] {
            let mut tree = two_x_is_one_tree();
            tree[0] = split(&[(0, 1)], 0, below, above);
            assert_eq!(
                check_tree(&two_x_is_one(), &[true], &tree),
                Err(TreeError::NotATree { node: 0 }),
                "children {below} and {above}"
            );
        }
    }

    #[test]
    fn an_empty_tree_is_not_valid() {
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &[]),
            Err(TreeError::Empty)
        );
    }

    #[test]
    fn a_split_bound_too_large_is_reported() {
        let mut tree = two_x_is_one_tree();
        if let Node::Split { bound, .. } = &mut tree[0] {
            *bound = Rational::new(i128::MAX, 1).unwrap();
        }
        assert_eq!(
            check_tree(&two_x_is_one(), &[true], &tree),
            Err(TreeError::TooLarge { node: 0 })
        );
    }

    #[test]
    fn a_bound_on_an_integer_sum_is_rounded() {
        // x <= 5/2 and x >= 5/2 are x <= 2 and x >= 3 on an integer: (x - 2) + (3 - x) = 1.
        let five_halves = Rational::new(5, 2).unwrap();
        let facts = vec![
            Fact {
                terms: vec![(0, q(1))],
                relation: Relation::Le,
                bound: five_halves,
            },
            Fact {
                terms: vec![(0, q(1))],
                relation: Relation::Ge,
                bound: five_halves,
            },
        ];
        let leaf = vec![Node::Leaf(vec![
            entry(0, Side::Upper, 1),
            entry(1, Side::Lower, 1),
        ])];
        assert_eq!(check_tree(&facts, &[true], &leaf), Ok(()));
        // Over the rationals, x = 5/2 is a solution.
        assert_eq!(
            check_tree(&facts, &[false], &leaf),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
    }

    #[test]
    fn a_strict_bound_on_an_integer_sum_is_rounded() {
        // x > 1 and x < 2 are x >= 2 and x <= 1 on an integer: (x - 1) + (2 - x) = 1.
        let facts = vec![
            fact(&[(0, 1)], Relation::Gt, 1),
            fact(&[(0, 1)], Relation::Lt, 2),
        ];
        let leaf = vec![Node::Leaf(vec![
            entry(1, Side::Upper, 1),
            entry(0, Side::Lower, 1),
        ])];
        assert_eq!(check_tree(&facts, &[true], &leaf), Ok(()));
        // Over the rationals, x = 3/2 is a solution.
        assert_eq!(
            check_tree(&facts, &[false], &leaf),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
    }

    #[test]
    fn a_strict_bound_between_two_integers_is_rounded() {
        // x < 5/2 is x <= 2, and x > 1/2 is x >= 1, on an integer.
        let r = |n, d| Rational::new(n, d).unwrap();
        let x = |relation, bound| Fact {
            terms: vec![(0, q(1))],
            relation,
            bound,
        };
        let leaf = |upper, lower| {
            vec![Node::Leaf(vec![
                entry(upper, Side::Upper, 1),
                entry(lower, Side::Lower, 1),
            ])]
        };
        let below = vec![
            x(Relation::Lt, r(5, 2)),
            x(Relation::Ge, q(3)),
            x(Relation::Ge, q(2)),
        ];
        // (x - 2) + (3 - x) = 1. With x >= 2, x = 2 is a solution.
        assert_eq!(check_tree(&below, &[true], &leaf(0, 1)), Ok(()));
        assert_eq!(
            check_tree(&below, &[true], &leaf(0, 2)),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
        let above = vec![
            x(Relation::Gt, r(1, 2)),
            x(Relation::Le, q(0)),
            x(Relation::Le, q(1)),
        ];
        // (1 - x) + (x - 0) = 1. With x <= 1, x = 1 is a solution.
        assert_eq!(check_tree(&above, &[true], &leaf(1, 0)), Ok(()));
        assert_eq!(
            check_tree(&above, &[true], &leaf(2, 0)),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
    }

    #[test]
    fn a_rounded_bound_is_not_strict() {
        // x < 2 and x >= 1 are x <= 1 and x >= 1 on an integer, and x = 1 is a solution. The sum
        // (x - 1) + (1 - x) = 0 is no contradiction, because no bound in it is strict any more.
        let facts = vec![
            fact(&[(0, 1)], Relation::Lt, 2),
            fact(&[(0, 1)], Relation::Ge, 1),
        ];
        let leaf = vec![Node::Leaf(vec![
            entry(0, Side::Upper, 1),
            entry(1, Side::Lower, 1),
        ])];
        assert_eq!(
            check_tree(&facts, &[true], &leaf),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
    }

    #[test]
    fn a_sum_with_a_fraction_is_rounded_to_a_multiple_of_the_fraction() {
        // On an integer x, x / 2 takes only multiples of 1/2. So x / 2 = 1/4 is x / 2 <= 0 and
        // x / 2 >= 1/2: (x/2 - 0) + (1/2 - x/2) = 1/2.
        let quarter = Rational::new(1, 4).unwrap();
        let facts = vec![
            Fact {
                terms: vec![(0, half())],
                relation: Relation::Le,
                bound: quarter,
            },
            Fact {
                terms: vec![(0, half())],
                relation: Relation::Ge,
                bound: quarter,
            },
        ];
        let leaf = vec![Node::Leaf(vec![
            entry(0, Side::Upper, 1),
            entry(1, Side::Lower, 1),
        ])];
        assert_eq!(check_tree(&facts, &[true], &leaf), Ok(()));
        // Over the rationals, x = 1/2 is a solution.
        assert_eq!(
            check_tree(&facts, &[false], &leaf),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
    }

    // `sum relation bound` for a sum over integer variables 0 and 1 with integer coefficients.
    fn two_terms(a: i64, b: i64, relation: Relation, bound: i64) -> Fact {
        fact(&[(0, a), (1, b)], relation, bound)
    }

    // The leaf `upper + lower`, with weight 1 for each.
    fn upper_and_lower(upper: usize, lower: usize) -> Vec<Node> {
        vec![Node::Leaf(vec![
            entry(upper, Side::Upper, 1),
            entry(lower, Side::Lower, 1),
        ])]
    }

    #[test]
    fn a_bound_is_rounded_to_a_multiple_of_the_gcd() {
        // 2x + 4y is even. So 2x + 4y <= 3 is 2x + 4y <= 2, and 2x + 4y >= 3 is 2x + 4y >= 4:
        // (2x + 4y - 2) + (4 - 2x - 4y) = 2.
        let facts = vec![
            two_terms(2, 4, Relation::Le, 3),
            two_terms(2, 4, Relation::Ge, 3),
        ];
        assert_eq!(
            check_tree(&facts, &[true, true], &upper_and_lower(0, 1)),
            Ok(())
        );
        // With y not an integer, x = 0 and y = 3/4 is a solution.
        assert_eq!(
            check_tree(&facts, &[true, false], &upper_and_lower(0, 1)),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
        // 2x <= 5 is 2x <= 4, and x = 2 keeps it: (2x - 4) + 2 (2 - x) = 0.
        let five = vec![
            fact(&[(0, 2)], Relation::Le, 5),
            fact(&[(0, 1)], Relation::Ge, 2),
        ];
        let leaf = vec![Node::Leaf(vec![
            entry(0, Side::Upper, 1),
            entry(1, Side::Lower, 2),
        ])];
        assert_eq!(
            check_tree(&five, &[true], &leaf),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
        // 2x + 3y can be 3, with x = 0 and y = 1.
        let odd = vec![
            two_terms(2, 3, Relation::Le, 3),
            two_terms(2, 3, Relation::Ge, 3),
        ];
        assert_eq!(
            check_tree(&odd, &[true, true], &upper_and_lower(0, 1)),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
    }

    #[test]
    fn a_strict_bound_is_rounded_to_a_multiple_of_the_gcd() {
        // 6x - 3y < 3 is 6x - 3y <= 0, and 6x - 3y > 0 is 6x - 3y >= 3.
        let facts = vec![
            two_terms(6, -3, Relation::Lt, 3),
            two_terms(6, -3, Relation::Gt, 0),
            two_terms(6, -3, Relation::Ge, 2),
            two_terms(6, -3, Relation::Le, 4),
        ];
        assert_eq!(
            check_tree(&facts, &[true, true], &upper_and_lower(0, 1)),
            Ok(())
        );
        // 6x - 3y >= 2 is 6x - 3y >= 3, and 6x - 3y = 3 keeps 6x - 3y <= 4.
        assert_eq!(
            check_tree(&facts, &[true, true], &upper_and_lower(3, 2)),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
        // 6x - 3y <= 4 is 6x - 3y <= 3, and 6x - 3y = 3 keeps 6x - 3y > 0.
        assert_eq!(
            check_tree(&facts, &[true, true], &upper_and_lower(3, 1)),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::NotAContradiction
            })
        );
    }

    #[test]
    fn the_gcd_of_fractions_is_a_fraction() {
        let r = |n, d| Rational::new(n, d).unwrap();
        let gcd_of = |coefficients: &[Rational]| {
            let terms: Vec<(usize, Rational)> = coefficients.iter().map(|&a| (0, a)).collect();
            coefficient_gcd(&terms)
        };
        assert_eq!(gcd_of(&[q(4), q(-6)]), Some(q(2)));
        assert_eq!(gcd_of(&[q(-4), q(6)]), Some(q(2)));
        assert_eq!(gcd_of(&[q(-4)]), Some(q(4)));
        assert_eq!(gcd_of(&[r(2, 3), r(4, 9)]), Some(r(2, 9)));
        assert_eq!(gcd_of(&[r(1, 2), q(0), r(1, 3)]), Some(r(1, 6)));
        assert_eq!(gcd_of(&[q(0)]), Some(q(1)));
        assert_eq!(gcd_of(&[]), Some(q(1)));
        assert_eq!(gcd_of(&[r(1, 1 << 100), r(1, (1 << 100) + 1)]), None);
    }

    #[test]
    fn a_rounded_bound_too_large_is_reported() {
        // ceil(-(2^127 - 1)) - 1 is -2^127, which no fraction here can hold.
        let facts = vec![Fact {
            terms: vec![(0, q(1))],
            relation: Relation::Lt,
            bound: Rational::new(-i128::MAX, 1).unwrap(),
        }];
        let leaf = vec![Node::Leaf(vec![entry(0, Side::Upper, 1)])];
        assert_eq!(
            check_tree(&facts, &[true], &leaf),
            Err(TreeError::Leaf {
                node: 0,
                error: CheckError::TooLarge
            })
        );
    }

    #[test]
    fn a_rational_split_adds_a_strict_bound() {
        // x <= 1/2 and x >= 1. A split at 1/2 needs no integers. Under x <= 1/2, x >= 1 gives
        // (x - 1/2) + (1 - x) = 1/2. Under x > 1/2, the fact x <= 1/2 gives 0 < 0.
        let facts = vec![
            Fact {
                terms: vec![(0, q(1))],
                relation: Relation::Le,
                bound: half(),
            },
            fact(&[(0, 1)], Relation::Ge, 1),
        ];
        let tree = |integer| {
            vec![
                Node::Split {
                    terms: vec![(0, q(1))],
                    bound: half(),
                    integer,
                    below: 1,
                    above: 2,
                },
                Node::Leaf(vec![entry(2, Side::Upper, 1), entry(1, Side::Lower, 1)]),
                Node::Leaf(vec![entry(2, Side::Lower, 1), entry(0, Side::Upper, 1)]),
            ]
        };
        assert_eq!(check_tree(&facts, &[], &tree(false)), Ok(()));
        assert_eq!(
            check_tree(&facts, &[true], &tree(true)),
            Err(TreeError::NotAnIntegerSplit { node: 0 })
        );
    }

    #[test]
    fn a_deep_tree_does_not_overflow_the_stack() {
        // x <= -1 and x >= 0. Each split has a leaf below it and the next split above it, and
        // each leaf shows the contradiction of the two facts.
        let facts = vec![
            fact(&[(0, 1)], Relation::Le, -1),
            fact(&[(0, 1)], Relation::Ge, 0),
        ];
        let leaf = || Node::Leaf(vec![entry(0, Side::Upper, 1), entry(1, Side::Lower, 1)]);
        let depth = 200_000;
        let mut tree = Vec::new();
        for d in 0..depth {
            let at = 2 * d;
            tree.push(split(&[(0, 1)], d as i64, at + 1, at + 2));
            tree.push(leaf());
        }
        tree.push(leaf());
        assert_eq!(check_tree(&facts, &[true], &tree), Ok(()));
    }
}
