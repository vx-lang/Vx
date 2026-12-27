//===- ranges.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//! Before a query goes to the solver: each wrap of an integer operation, and each check of a
//! `usize` operation, whose operand the facts keep in range is replaced by the operand. An index
//! such as `16 * c + 5` wraps in the query, and the solver spends most of its steps on such wraps,
//! though `c` is below 16. A fact that bounds a name, such as `(< |c| 16)`, gives its range.
//!
//! The ranges hold in each model of the facts, so a model of the facts is a model of the new
//! facts too. So the new facts have no model only when the facts have none: a proof stays sound.

use std::collections::HashMap;

/// A range of integers: `None` for no bound at that end.
type Range = (Option<i128>, Option<i128>);

const ANY: Range = (None, None);

/// A term of the query: a name or a number, or a list of terms. Equal terms are one node.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Node {
    Atom(String),
    List(Vec<usize>),
}

#[derive(Default)]
struct Terms {
    nodes: Vec<Node>,
    index: HashMap<Node, usize>,
}

impl Terms {
    fn add(&mut self, node: Node) -> usize {
        if let Some(&at) = self.index.get(&node) {
            return at;
        }
        self.nodes.push(node.clone());
        self.index.insert(node, self.nodes.len() - 1);
        self.nodes.len() - 1
    }

    /// The term of the SMT text `text`, or `None` when its parentheses do not match.
    fn parse(&mut self, text: &str) -> Option<usize> {
        let bytes = text.as_bytes();
        let mut stack: Vec<Vec<usize>> = Vec::new();
        let mut done = None;
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'(' => {
                    stack.push(Vec::new());
                    i += 1;
                }
                b')' => {
                    let items = stack.pop()?;
                    let at = self.add(Node::List(items));
                    match stack.last_mut() {
                        Some(top) => top.push(at),
                        None => done = Some(at),
                    }
                    i += 1;
                }
                c if c.is_ascii_whitespace() => i += 1,
                _ => {
                    let start = i;
                    if bytes[i] == b'|' {
                        i += 1 + text[i + 1..].find('|')? + 1;
                    } else {
                        while i < bytes.len()
                            && !bytes[i].is_ascii_whitespace()
                            && bytes[i] != b'('
                            && bytes[i] != b')'
                        {
                            i += 1;
                        }
                    }
                    let at = self.add(Node::Atom(text[start..i].to_string()));
                    match stack.last_mut() {
                        Some(top) => top.push(at),
                        None => done = Some(at),
                    }
                }
            }
        }
        if stack.is_empty() {
            done
        } else {
            None
        }
    }

    fn text(&self, at: usize, out: &mut String) {
        match &self.nodes[at] {
            Node::Atom(a) => out.push_str(a),
            Node::List(items) => {
                out.push('(');
                for (k, item) in items.iter().enumerate() {
                    if k > 0 {
                        out.push(' ');
                    }
                    self.text(*item, out);
                }
                out.push(')');
            }
        }
    }

    fn atom(&self, at: usize) -> Option<&str> {
        match &self.nodes[at] {
            Node::Atom(a) => Some(a),
            Node::List(_) => None,
        }
    }

    fn list(&self, at: usize) -> Option<&[usize]> {
        match &self.nodes[at] {
            Node::List(items) => Some(items),
            Node::Atom(_) => None,
        }
    }

    /// The value of a number, such as `5`, `(- 5)` or `(- 9223372036854775808 1)`.
    fn number(&self, at: usize) -> Option<i128> {
        if let Some(a) = self.atom(at) {
            return a.parse().ok();
        }
        let items = self.list(at)?;
        match items {
            [minus, x] if self.atom(*minus) == Some("-") => self.number(*x)?.checked_neg(),
            [minus, x, y] if self.atom(*minus) == Some("-") => {
                self.number(*x)?.checked_sub(self.number(*y)?)
            }
            _ => None,
        }
    }

    /// `X` and `K` of a wrap `(- (mod (+ X K) M) K)` with `M == 2 * K`.
    fn wrap(&self, at: usize) -> Option<(usize, i128)> {
        let [minus, m, k] = self.list(at)? else {
            return None;
        };
        if self.atom(*minus) != Some("-") {
            return None;
        }
        let [op, sum, modulus] = self.list(*m)? else {
            return None;
        };
        let [plus, x, k2] = self.list(*sum)? else {
            return None;
        };
        if self.atom(*op) != Some("mod") || self.atom(*plus) != Some("+") || k2 != k {
            return None;
        }
        let k = self.number(*k)?;
        (self.number(*modulus)? == k.checked_mul(2)?).then_some((*x, k))
    }

    /// `X` and `hi` of a check `(ite (<= 0 X hi) X undefined)`.
    fn check(&self, at: usize) -> Option<(usize, i128)> {
        let [ite, cond, x, _] = self.list(at)? else {
            return None;
        };
        if self.atom(*ite) != Some("ite") {
            return None;
        }
        let [le, zero, x2, hi] = self.list(*cond)? else {
            return None;
        };
        if self.atom(*le) != Some("<=") || self.number(*zero) != Some(0) || x2 != x {
            return None;
        }
        Some((*x, self.number(*hi)?))
    }
}

fn add(a: Range, b: Range) -> Range {
    let end = |x: Option<i128>, y: Option<i128>| x?.checked_add(y?);
    (end(a.0, b.0), end(a.1, b.1))
}

fn negate(a: Range) -> Range {
    (
        a.1.and_then(i128::checked_neg),
        a.0.and_then(i128::checked_neg),
    )
}

fn multiply(a: Range, b: Range) -> Range {
    let (Some(a0), Some(a1), Some(b0), Some(b1)) = (a.0, a.1, b.0, b.1) else {
        return ANY;
    };
    let products = [
        a0.checked_mul(b0),
        a0.checked_mul(b1),
        a1.checked_mul(b0),
        a1.checked_mul(b1),
    ];
    if products.iter().any(Option::is_none) {
        return ANY;
    }
    let products = products.map(Option::unwrap);
    (
        products.iter().min().copied(),
        products.iter().max().copied(),
    )
}

fn meet(a: Range, b: Range) -> Range {
    let lo = match (a.0, b.0) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, y) => x.or(y),
    };
    let hi = match (a.1, b.1) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    };
    (lo, hi)
}

struct Bounds<'t> {
    terms: &'t Terms,
    names: HashMap<usize, Range>,
    memo: HashMap<usize, Range>,
}

impl Bounds<'_> {
    /// The range of the term at `at`, from the ranges of its names.
    fn of(&mut self, at: usize) -> Range {
        if let Some(r) = self.memo.get(&at) {
            return *r;
        }
        let r = self.compute(at);
        self.memo.insert(at, r);
        r
    }

    fn compute(&mut self, at: usize) -> Range {
        if let Some(n) = self.terms.number(at) {
            return (Some(n), Some(n));
        }
        if self.terms.atom(at).is_some() {
            return self.names.get(&at).copied().unwrap_or(ANY);
        }
        if let Some((x, k)) = self.terms.wrap(at) {
            let r = self.of(x);
            return match r {
                (Some(lo), Some(hi)) if -k <= lo && hi < k => r,
                _ => (Some(-k), Some(k - 1)),
            };
        }
        // A check whose operand stays in range is its operand, as `simplify` makes it.
        if let Some((x, hi)) = self.terms.check(at) {
            let r = self.of(x);
            if matches!(r, (Some(lo), Some(h)) if 0 <= lo && h <= hi) {
                return r;
            }
        }
        let items = self
            .terms
            .list(at)
            .expect("a term that is not an atom is a list")
            .to_vec();
        let Some(op) = items
            .first()
            .and_then(|o| self.terms.atom(*o))
            .map(str::to_string)
        else {
            return ANY;
        };
        let args = &items[1..];
        match (op.as_str(), args) {
            ("+", _) => args.iter().fold((Some(0), Some(0)), |r, a| {
                let a = self.of(*a);
                add(r, a)
            }),
            ("-", [x]) => negate(self.of(*x)),
            ("-", [x, rest @ ..]) => {
                let mut r = self.of(*x);
                for y in rest {
                    r = add(r, negate(self.of(*y)));
                }
                r
            }
            ("*", [x, rest @ ..]) => {
                let mut r = self.of(*x);
                for y in rest {
                    r = multiply(r, self.of(*y));
                }
                r
            }
            ("mod", [_, m]) => match self.terms.number(*m) {
                Some(m) if m > 0 => (Some(0), Some(m - 1)),
                _ => ANY,
            },
            ("ite", [_, x, y]) => {
                let (a, b) = (self.of(*x), self.of(*y));
                let lo = a.0.zip(b.0).map(|(p, q)| p.min(q));
                let hi = a.1.zip(b.1).map(|(p, q)| p.max(q));
                (lo, hi)
            }
            _ => ANY,
        }
    }

    /// Narrows the range of the name at `name` to `range`. Whether it changed.
    fn narrow(&mut self, name: usize, range: Range) -> bool {
        if self.terms.number(name).is_some() || self.terms.atom(name).is_none() {
            return false;
        }
        let old = self.names.get(&name).copied().unwrap_or(ANY);
        let new = meet(old, range);
        if new == old {
            return false;
        }
        self.names.insert(name, new);
        true
    }

    /// The bounds that one fact gives its names. Whether one changed.
    fn learn(&mut self, fact: usize) -> bool {
        let Some(items) = self.terms.list(fact).map(<[usize]>::to_vec) else {
            return false;
        };
        let Some(op) = items
            .first()
            .and_then(|o| self.terms.atom(*o))
            .map(str::to_string)
        else {
            return false;
        };
        match (op.as_str(), &items[1..]) {
            ("=", [x, y]) => {
                let (rx, ry) = (self.of(*x), self.of(*y));
                let a = self.narrow(*x, ry);
                let b = self.narrow(*y, rx);
                a || b
            }
            // `(<= a b c)`: a range of `b`.
            ("<=", [a, b, c]) => {
                let (lo, hi) = (self.of(*a).0, self.of(*c).1);
                self.narrow(*b, (lo, hi))
            }
            (op @ ("<=" | "<" | ">=" | ">"), [a, b]) => {
                let (small, big) = if op.starts_with('<') {
                    (*a, *b)
                } else {
                    (*b, *a)
                };
                let gap = if op.len() == 1 { 1 } else { 0 };
                let (rs, rb) = (self.of(small), self.of(big));
                let hi = rb.1.and_then(|h| h.checked_sub(gap));
                let lo = rs.0.and_then(|l| l.checked_add(gap));
                let mut changed = self.narrow(small, (None, hi));
                changed |= self.narrow(big, (lo, None));
                // `(<= (+ g (* 2 h)) 16)`: each name of the sum is at most the bound less the
                // least value of the rest.
                if let (Some(sum), Some(hi)) = (self.terms.list(small).map(<[usize]>::to_vec), hi) {
                    if sum.first().and_then(|o| self.terms.atom(*o)) == Some("+") {
                        for (k, part) in sum[1..].iter().enumerate() {
                            let rest = sum[1..].iter().enumerate().filter(|(j, _)| *j != k).fold(
                                (Some(0), Some(0)),
                                |r, (_, p)| {
                                    let p = self.of(*p);
                                    add(r, p)
                                },
                            );
                            let Some(most) = rest.0.and_then(|lo| hi.checked_sub(lo)) else {
                                continue;
                            };
                            changed |= self.bound_a_part(*part, most);
                        }
                    }
                }
                changed
            }
            _ => false,
        }
    }

    /// `part <= most`, for a part `x` or `(* k x)` of a sum with `k > 0`.
    fn bound_a_part(&mut self, part: usize, most: i128) -> bool {
        let terms = self.terms;
        if terms.atom(part).is_some() {
            return self.narrow(part, (None, Some(most)));
        }
        let Some(&[times, k, x]) = terms.list(part) else {
            return false;
        };
        match (terms.atom(times), terms.number(k)) {
            (Some("*"), Some(k)) if k > 0 => self.narrow(x, (None, Some(most.div_euclid(k)))),
            _ => false,
        }
    }
}

/// The conjuncts of the fact at `at`: `a`, `b` and `c` of `(and a (and b c))`.
fn conjuncts(terms: &Terms, at: usize, out: &mut Vec<usize>) {
    if let Some(items) = terms.list(at) {
        if items.first().and_then(|o| terms.atom(*o)) == Some("and") {
            for item in &items[1..] {
                conjuncts(terms, *item, out);
            }
            return;
        }
    }
    out.push(at);
}

/// `assertions` with each wrap and each `usize` check that stays in range replaced by its operand.
/// `declared` gives the range of each name whose type the query asserts, such as
/// `(|c|, -2147483648, 2147483647)`. An assertion whose text cannot be read stays as it is.
pub(crate) fn without_wraps_that_stay_in_range(
    assertions: &[String],
    declared: &[(String, i128, i128)],
) -> Vec<String> {
    let mut terms = Terms::default();
    let roots: Vec<Option<usize>> = assertions.iter().map(|a| terms.parse(a)).collect();
    let mut facts = Vec::new();
    for root in roots.iter().flatten() {
        conjuncts(&terms, *root, &mut facts);
    }
    let declared: Vec<(usize, Range)> = declared
        .iter()
        .map(|(name, lo, hi)| (terms.add(Node::Atom(name.clone())), (Some(*lo), Some(*hi))))
        .collect();
    let mut bounds = Bounds {
        terms: &terms,
        names: HashMap::new(),
        memo: HashMap::new(),
    };
    for (name, range) in declared {
        bounds.narrow(name, range);
    }
    // A few rounds: a bound can come from the bound of another name.
    for _ in 0..4 {
        bounds.memo.clear();
        let mut changed = false;
        for fact in &facts {
            changed |= bounds.learn(*fact);
        }
        if !changed {
            break;
        }
    }
    bounds.memo.clear();
    let mut rewritten: HashMap<usize, usize> = HashMap::new();
    let mut out = Vec::with_capacity(assertions.len());
    // The new terms, from the old ones: a wrap or a check that stays in range is its operand.
    let mut new_terms = Terms::default();
    for (text, root) in assertions.iter().zip(&roots) {
        let Some(root) = root else {
            out.push(text.clone());
            continue;
        };
        let at = simplify(&terms, &mut bounds, &mut new_terms, &mut rewritten, *root);
        let mut s = String::new();
        new_terms.text(at, &mut s);
        out.push(s);
    }
    out
}

/// The term at `at` in `out`, with each wrap and each check that stays in range as its operand.
fn simplify(
    terms: &Terms,
    bounds: &mut Bounds<'_>,
    out: &mut Terms,
    done: &mut HashMap<usize, usize>,
    at: usize,
) -> usize {
    if let Some(&n) = done.get(&at) {
        return n;
    }
    let operand = if let Some((x, k)) = terms.wrap(at) {
        let r = bounds.of(x);
        matches!(r, (Some(lo), Some(hi)) if -k <= lo && hi < k).then_some(x)
    } else if let Some((x, hi)) = terms.check(at) {
        let r = bounds.of(x);
        matches!(r, (Some(lo), Some(h)) if 0 <= lo && h <= hi).then_some(x)
    } else {
        None
    };
    let new = match operand {
        Some(x) => simplify(terms, bounds, out, done, x),
        None => match &terms.nodes[at] {
            Node::Atom(a) => out.add(Node::Atom(a.clone())),
            Node::List(items) => {
                let items = items.clone();
                let items = items
                    .iter()
                    .map(|i| simplify(terms, bounds, out, done, *i))
                    .collect();
                out.add(Node::List(items))
            }
        },
    };
    done.insert(at, new);
    new
}
