//===- smt_check.rs - Vx Compiler ----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A checker for the answers of std::algo::smt, for bit-vector queries (QF_BV) and for integer
// queries (QF_LIA and QF_NIA). vxc reads the same SMT-LIB commands that it sends to the solver:
//
// - For `sat`, it evaluates each assertion with the values that `get-value` gave.
// - For `unsat`, it makes the clauses of the assertions itself. Each lemma of the simplex in
//   `get-proof` must follow from its certificate, a tree of Farkas certificates that
//   src/hir/farkas.rs checks. Each product lemma must be the clause of a tangent plane of a
//   product, or the clause that makes two products equal when their sums are equal up to their
//   signs. Each congruence lemma must be the clause that makes two applications of one function
//   equal when their arguments are equal. Then the LRAT proof of `get-proof` must refute the
//   clauses and the lemmas.
//
// So a bug in the solver can make a check fail, but it cannot make vxc accept a false answer. The
// translation follows the rules at the top of stdlib/std/algo/smt.vx, so that the clauses and
// their numbers are the ones the proof names. Section 2.5 of
// docs/discussions/a_solver_written_in_vx_that_replaces_z3.md gives the design.
//
//===----------------------------------------------------------------------===//

use std::collections::HashMap;

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::hir::farkas;
use crate::hir::lrat;

/// An operator of a term, after the reader wrote each derived operator with these ones.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Op {
    /// A declared name. The number is its place in `Query::names`.
    Name(usize),
    Bool(bool),
    /// A bit-vector constant, lowest bit first.
    Bits(Vec<bool>),
    Not,
    And,
    Or,
    Xor,
    Implies,
    Eq,
    Ite,
    BvNot,
    BvAnd,
    BvOr,
    BvXor,
    BvNeg,
    BvAdd,
    BvSub,
    BvMul,
    /// A shift of the first argument by the second, an unsigned count: to the left, to the right
    /// with zeros, and to the right with copies of the top bit. A count of the width or more
    /// gives only zeros, or only copies of the top bit for `bvashr`.
    BvShl,
    BvLshr,
    BvAshr,
    BvUlt,
    BvSlt,
    /// The first argument gives the high bits.
    Concat,
    /// Bits `lo` to `hi` of the argument.
    Extract {
        hi: u32,
        lo: u32,
    },
    ZeroExtend(u32),
    SignExtend(u32),
    Repeat(u32),
    /// The count is below the width.
    RotateLeft(u32),
    RotateRight(u32),
    BvComp,
    /// An Int constant.
    Num(BigInt),
    /// `a + b` of two Ints.
    Add,
    Neg,
    /// The constant of the first argument times the second argument.
    Mul,
    /// `a * b` of two Ints. Neither is a constant.
    Prod,
    /// `(mod a d)` and `(div a d)` of two Ints.
    Mod,
    Div,
    /// `a <= b` and `a < b` of two Ints.
    Le,
    Lt,
    /// A declared function with `params` Int parameters and an Int value.
    Function {
        name: String,
        params: usize,
    },
    /// An application of the function of the term with this number, with Int arguments.
    Apply(usize),
}

/// The width of an Int term. A Bool has the width 0, and a bit-vector the number of its bits.
const INT: u32 = u32::MAX;

/// Whether a term of width `w` is a bit-vector.
fn is_bit_vector(w: u32) -> bool {
    w != 0 && w != INT
}

#[derive(Clone, Debug)]
struct Term {
    op: Op,
    /// 0 for a Bool, and INT for an Int.
    width: u32,
    args: Vec<usize>,
}

/// The assertions in scope after a list of commands.
#[derive(Debug, Default)]
pub struct Query {
    terms: Vec<Term>,
    /// The declared names in scope, and the term of each.
    names: Vec<(String, usize)>,
    assertions: Vec<usize>,
}

/// A value from `get-value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    /// The bits of a bit-vector, lowest first, or one bit for a Bool.
    Bits(Vec<bool>),
    Int(BigInt),
}

/// The value of each name, from `get-value`.
pub type Model = HashMap<String, Value>;

#[derive(Clone, Debug, PartialEq)]
enum Sexp<'a> {
    Atom(&'a str),
    List(Vec<Sexp<'a>>),
}

/// Splits `text` into s-expressions. A quoted symbol `|a b|` becomes the atom `a b`, and a string
/// keeps its quotes.
fn parse_sexps(text: &str) -> Result<Vec<Sexp<'_>>, String> {
    let bytes = text.as_bytes();
    let mut stack: Vec<Vec<Sexp<'_>>> = vec![Vec::new()];
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b';' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'(' => {
                stack.push(Vec::new());
                i += 1;
            }
            b')' => {
                let list = stack.pop().ok_or("a ) has no (")?;
                stack
                    .last_mut()
                    .ok_or("a ) has no (")?
                    .push(Sexp::List(list));
                i += 1;
            }
            b'|' | b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() && bytes[i] != b {
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err("a quoted symbol or a string does not end".into());
                }
                let inner = if b == b'|' {
                    &text[start + 1..i]
                } else {
                    &text[start..=i]
                };
                stack.last_mut().unwrap().push(Sexp::Atom(inner));
                i += 1;
            }
            _ => {
                let start = i;
                while i < bytes.len() && !b" \t\n\r();|\"".contains(&bytes[i]) {
                    i += 1;
                }
                stack.last_mut().unwrap().push(Sexp::Atom(&text[start..i]));
            }
        }
    }
    if stack.len() != 1 {
        return Err("a ( has no closing )".into());
    }
    Ok(stack.pop().unwrap())
}

fn atom<'a>(s: &Sexp<'a>) -> Result<&'a str, String> {
    match s {
        Sexp::Atom(a) => Ok(a),
        Sexp::List(_) => Err("expected a symbol".into()),
    }
}

fn number(s: &Sexp<'_>) -> Result<u32, String> {
    let a = atom(s)?;
    a.parse::<u32>()
        .map_err(|_| format!("expected a number, not {a}"))
}

fn sort(s: &Sexp<'_>) -> Result<u32, String> {
    match s {
        Sexp::Atom(a) if *a == "Bool" => Ok(0),
        Sexp::Atom(a) if *a == "Int" => Ok(INT),
        Sexp::List(l) if l.len() == 3 && l[0] == Sexp::Atom("_") => {
            if atom(&l[1])? != "BitVec" {
                return Err("unknown sort".into());
            }
            let w = number(&l[2])?;
            if w == 0 {
                return Err("a bit-vector needs at least one bit".into());
            }
            Ok(w)
        }
        _ => Err("unknown sort".into()),
    }
}

/// The bits of `#b...`, `#x...`, lowest first.
fn literal_bits(a: &str) -> Result<Vec<bool>, String> {
    let mut bits = Vec::new();
    if let Some(digits) = a.strip_prefix("#b") {
        for c in digits.bytes().rev() {
            match c {
                b'0' => bits.push(false),
                b'1' => bits.push(true),
                _ => return Err(format!("not a binary literal: {a}")),
            }
        }
    } else if let Some(digits) = a.strip_prefix("#x") {
        for c in digits.chars().rev() {
            let d = c
                .to_digit(16)
                .ok_or_else(|| format!("not a hex literal: {a}"))?;
            for k in 0..4 {
                bits.push((d >> k) & 1 == 1);
            }
        }
    } else {
        return Err(format!("unknown literal {a}"));
    }
    if bits.is_empty() {
        return Err(format!("unknown literal {a}"));
    }
    Ok(bits)
}

/// The decimal number `digits` in `w` bits, lowest first: bits = bits * 10 + digit, mod 2^w.
fn decimal_bits(digits: &str, w: u32) -> Result<Vec<bool>, String> {
    let mut bits = vec![false; w as usize];
    if digits.is_empty() {
        return Err("a bv literal needs a decimal number".into());
    }
    for c in digits.bytes() {
        if !c.is_ascii_digit() {
            return Err("a bv literal needs a decimal number".into());
        }
        let mut carry = (c - b'0') as u32;
        for bit in bits.iter_mut() {
            let v = (*bit as u32) * 10 + carry;
            *bit = v % 2 == 1;
            carry = v / 2;
        }
    }
    Ok(bits)
}

impl Query {
    /// Reads the commands of `text`, with their `push` and `pop`, and keeps the assertions in scope
    /// at the end. `check-sat`, `get-value`, `get-proof`, `echo`, `set-info` and `set-option` do not
    /// change the assertions, so this skips them.
    pub fn parse(text: &str) -> Result<Query, String> {
        let mut q = Query::default();
        let mut symbols: FxHashMap<&str, usize> = FxHashMap::default();
        // For each scope: the symbols it bound, and the lengths of `names` and `assertions`.
        let mut scopes: Vec<(Vec<&str>, usize, usize)> = vec![(Vec::new(), 0, 0)];
        for cmd in parse_sexps(text)? {
            let Sexp::List(c) = cmd else {
                return Err("a command must start with (".into());
            };
            let Some(head) = c.first() else {
                return Err("an empty command".into());
            };
            match atom(head)? {
                "declare-const" | "declare-fun" => {
                    let (name, params, s) = match (atom(head)?, c.len(), c.get(2)) {
                        ("declare-const", 3, _) => (atom(&c[1])?, &[][..], &c[2]),
                        ("declare-fun", 4, Some(Sexp::List(params))) => {
                            (atom(&c[1])?, params.as_slice(), &c[3])
                        }
                        _ => return Err("a declaration needs a name and a sort".into()),
                    };
                    if symbols.contains_key(name) {
                        return Err(format!("already declared: {name}"));
                    }
                    let w = sort(s)?;
                    let t = if params.is_empty() {
                        let t = q.add(Op::Name(q.names.len()), w, vec![]);
                        q.names.push((name.to_string(), t));
                        t
                    } else {
                        for p in params {
                            if sort(p)? != INT {
                                return Err("a function needs Int parameters".into());
                            }
                        }
                        if w != INT {
                            return Err("a function needs an Int value".into());
                        }
                        let op = Op::Function {
                            name: name.to_string(),
                            params: params.len(),
                        };
                        q.add(op, INT, vec![])
                    };
                    symbols.insert(name, t);
                    scopes.last_mut().unwrap().0.push(name);
                }
                "define-fun" => {
                    if c.len() != 5 || c[2] != Sexp::List(Vec::new()) {
                        return Err("define-fun with parameters is not supported".into());
                    }
                    let name = atom(&c[1])?;
                    if symbols.contains_key(name) {
                        return Err(format!("already declared: {name}"));
                    }
                    let w = sort(&c[3])?;
                    let t = q.term(&c[4], &mut symbols)?;
                    if q.terms[t].width != w {
                        return Err("the term does not have the sort of the definition".into());
                    }
                    symbols.insert(name, t);
                    scopes.last_mut().unwrap().0.push(name);
                }
                "assert" => {
                    if c.len() != 2 {
                        return Err("assert needs one term".into());
                    }
                    let t = q.term(&c[1], &mut symbols)?;
                    if q.terms[t].width != 0 {
                        return Err("assert needs a Bool".into());
                    }
                    q.assertions.push(t);
                }
                "push" | "pop" => {
                    let n = if c.len() > 1 { number(&c[1])? } else { 1 };
                    for _ in 0..n {
                        if atom(head)? == "push" {
                            scopes.push((Vec::new(), q.names.len(), q.assertions.len()));
                        } else {
                            if scopes.len() == 1 {
                                return Err("pop of more scopes than push made".into());
                            }
                            let (bound, names, assertions) = scopes.pop().unwrap();
                            for s in bound {
                                symbols.remove(s);
                            }
                            q.names.truncate(names);
                            q.assertions.truncate(assertions);
                        }
                    }
                }
                "set-logic" => {
                    if c.len() != 2
                        || !matches!(
                            atom(&c[1])?,
                            "QF_BV" | "QF_LIA" | "QF_NIA" | "QF_UFLIA" | "QF_UFNIA"
                        )
                    {
                        return Err("only the logics QF_BV, QF_LIA, QF_NIA, QF_UFLIA and \
                                    QF_UFNIA are supported"
                            .into());
                    }
                }
                "check-sat" | "get-value" | "get-proof" | "echo" | "set-info" | "set-option"
                | "exit" => {}
                other => return Err(format!("unknown command {other}")),
            }
        }
        Ok(q)
    }

    /// The declared names in scope, oldest first. A `sat` answer needs a value for each.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.names.iter().map(|(n, _)| n.as_str())
    }

    /// The terms of a `get-value` after a `sat` answer, as SMT-LIB text: each declared name in
    /// scope, oldest first, and then each application of a function in the assertions, in the
    /// order of its term. `check_values` needs the answer in this order.
    pub fn value_terms(&self) -> Vec<String> {
        let names = self.names.iter().map(|(n, _)| format!("|{n}|"));
        let applications = self.applications().into_iter().map(|(_, text)| text);
        names.chain(applications).collect()
    }

    /// The applications of functions in the assertions in scope, with the text of each, in the
    /// order of their terms. The arguments of an application come before it. Of two applications
    /// with the same text, only the first is in the list.
    fn applications(&self) -> Vec<(usize, String)> {
        let mut texts = FxHashSet::default();
        self.application_terms()
            .into_iter()
            .map(|t| (t, self.text(t)))
            .filter(|(_, text)| texts.insert(text.clone()))
            .collect()
    }

    /// The terms of the applications of functions in the assertions in scope, in order.
    fn application_terms(&self) -> Vec<usize> {
        let mut seen = FxHashSet::default();
        let mut stack = self.assertions.clone();
        let mut out = Vec::new();
        while let Some(t) = stack.pop() {
            if seen.insert(t) {
                if matches!(self.terms[t].op, Op::Apply(_)) {
                    out.push(t);
                }
                stack.extend(&self.terms[t].args);
            }
        }
        out.sort_unstable();
        out
    }

    /// The SMT-LIB text of term `t`, with each name in bars.
    fn text(&self, t: usize) -> String {
        let term = &self.terms[t];
        let args: Vec<String> = term.args.iter().map(|&a| self.text(a)).collect();
        let call = |op: &str| format!("({op} {})", args.join(" "));
        match &term.op {
            Op::Name(i) => format!("|{}|", self.names[*i].0),
            Op::Bool(b) => b.to_string(),
            Op::Bits(bits) => {
                let digits: String = bits
                    .iter()
                    .rev()
                    .map(|&b| if b { '1' } else { '0' })
                    .collect();
                format!("#b{digits}")
            }
            Op::Num(v) if v.is_negative() => format!("(- {})", -v),
            Op::Num(v) => v.to_string(),
            Op::Function { name, .. } => format!("|{name}|"),
            Op::Apply(f) => call(&self.text(*f)),
            Op::Not => call("not"),
            Op::And => call("and"),
            Op::Or => call("or"),
            Op::Xor => call("xor"),
            Op::Implies => call("=>"),
            Op::Eq => call("="),
            Op::Ite => call("ite"),
            Op::BvNot => call("bvnot"),
            Op::BvAnd => call("bvand"),
            Op::BvOr => call("bvor"),
            Op::BvXor => call("bvxor"),
            Op::BvNeg => call("bvneg"),
            Op::BvAdd => call("bvadd"),
            Op::BvSub => call("bvsub"),
            Op::BvMul => call("bvmul"),
            Op::BvShl => call("bvshl"),
            Op::BvLshr => call("bvlshr"),
            Op::BvAshr => call("bvashr"),
            Op::BvUlt => call("bvult"),
            Op::BvSlt => call("bvslt"),
            Op::Concat => call("concat"),
            Op::Extract { hi, lo } => call(&format!("(_ extract {hi} {lo})")),
            Op::ZeroExtend(k) => call(&format!("(_ zero_extend {k})")),
            Op::SignExtend(k) => call(&format!("(_ sign_extend {k})")),
            Op::Repeat(k) => call(&format!("(_ repeat {k})")),
            Op::RotateLeft(k) => call(&format!("(_ rotate_left {k})")),
            Op::RotateRight(k) => call(&format!("(_ rotate_right {k})")),
            Op::BvComp => call("bvcomp"),
            Op::Add => call("+"),
            Op::Neg => call("-"),
            Op::Mul | Op::Prod => call("*"),
            Op::Mod => call("mod"),
            Op::Div => call("div"),
            Op::Le => call("<="),
            Op::Lt => call("<"),
        }
    }

    fn add(&mut self, op: Op, width: u32, args: Vec<usize>) -> usize {
        self.terms.push(Term { op, width, args });
        self.terms.len() - 1
    }

    fn width(&self, t: usize) -> u32 {
        self.terms[t].width
    }

    /// Reads a term. `symbols` gives the term of each name in scope.
    fn term<'a>(
        &mut self,
        s: &Sexp<'a>,
        symbols: &mut FxHashMap<&'a str, usize>,
    ) -> Result<usize, String> {
        let l = match s {
            Sexp::Atom(a) => {
                if a.starts_with('#') {
                    let bits = literal_bits(a)?;
                    let w = bits.len() as u32;
                    return Ok(self.add(Op::Bits(bits), w, vec![]));
                }
                if a.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
                    if !a.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(format!("not an integer: {a}"));
                    }
                    let v = a.parse::<BigInt>().expect("a numeral has only digits");
                    return Ok(self.num_term(v));
                }
                if *a == "true" || *a == "false" {
                    return Ok(self.add(Op::Bool(*a == "true"), 0, vec![]));
                }
                let t = symbols
                    .get(*a)
                    .copied()
                    .ok_or_else(|| format!("unknown name {a}"))?;
                if matches!(self.terms[t].op, Op::Function { .. }) {
                    return Err(format!("a function needs arguments: {a}"));
                }
                return Ok(t);
            }
            Sexp::List(l) => l,
        };
        let Some(head) = l.first() else {
            return Err("an empty term".into());
        };
        if let Sexp::List(index) = head {
            // `((_ extract 7 0) x)`
            if index.len() < 3 || atom(&index[0])? != "_" {
                return Err("unknown indexed operator".into());
            }
            let name = atom(&index[1])?;
            let p = number(&index[2])?;
            let q = if name == "extract" {
                if index.len() != 4 {
                    return Err("extract needs two numbers".into());
                }
                number(&index[3])?
            } else {
                0
            };
            if l.len() != 2 {
                return Err("wrong number of arguments".into());
            }
            let a = self.term(&l[1], symbols)?;
            self.need_bit_vector(a)?;
            let w = self.width(a);
            let (op, width) = match name {
                "extract" => {
                    if p >= w || q > p {
                        return Err("extract needs width > i >= j".into());
                    }
                    (Op::Extract { hi: p, lo: q }, p - q + 1)
                }
                "zero_extend" => (Op::ZeroExtend(p), w + p),
                "sign_extend" => (Op::SignExtend(p), w + p),
                "repeat" => {
                    if p < 1 {
                        return Err("repeat needs a count of at least 1".into());
                    }
                    (Op::Repeat(p), w * p)
                }
                "rotate_left" => (Op::RotateLeft(p % w), w),
                "rotate_right" => (Op::RotateRight(p % w), w),
                _ => return Err(format!("unknown operator {name}")),
            };
            return Ok(self.add(op, width, vec![a]));
        }
        let head = atom(head)?;
        if head == "_" {
            // `(_ bvN w)`
            if l.len() != 3 {
                return Err("unknown indexed term".into());
            }
            let n = atom(&l[1])?;
            let digits = n
                .strip_prefix("bv")
                .ok_or_else(|| format!("unknown indexed term {n}"))?;
            let w = number(&l[2])?;
            if w == 0 {
                return Err("a bit-vector needs at least one bit".into());
            }
            let bits = decimal_bits(digits, w)?;
            return Ok(self.add(Op::Bits(bits), w, vec![]));
        }
        if head == "let" {
            if l.len() != 3 {
                return Err("let needs bindings and a body".into());
            }
            let Sexp::List(binds) = &l[1] else {
                return Err("expected (".into());
            };
            // Each value is read before any name of the `let` is in scope.
            let mut values = Vec::new();
            for b in binds {
                let Sexp::List(pair) = b else {
                    return Err("expected (".into());
                };
                if pair.len() != 2 {
                    return Err("a binding needs a name and a term".into());
                }
                values.push((atom(&pair[0])?, self.term(&pair[1], symbols)?));
            }
            let mut old = Vec::new();
            for &(name, t) in &values {
                old.push((name, symbols.insert(name, t)));
            }
            let body = self.term(&l[2], symbols);
            for (name, before) in old.into_iter().rev() {
                match before {
                    Some(t) => symbols.insert(name, t),
                    None => symbols.remove(name),
                };
            }
            return body;
        }
        let mut args = Vec::new();
        for a in &l[1..] {
            args.push(self.term(a, symbols)?);
        }
        // A declared function comes before an operator of the same name, as in the solver.
        if let Some(&f) = symbols.get(head) {
            if let Op::Function { params, .. } = self.terms[f].op {
                Self::exactly(&args, params)?;
                self.all_have_width(&args, INT)?;
                return Ok(self.add(Op::Apply(f), INT, args));
            }
        }
        self.apply(head, &args)
    }

    fn all_have_width(&self, args: &[usize], w: u32) -> Result<(), String> {
        if args.iter().any(|&a| self.width(a) != w) {
            return Err("an argument has the wrong sort".into());
        }
        Ok(())
    }

    /// Checks that there are at least `n` arguments, each a bit-vector of the width of the first.
    fn bit_vectors(&self, args: &[usize], n: usize) -> Result<u32, String> {
        if args.len() < n {
            return Err("wrong number of arguments".into());
        }
        self.need_bit_vector(args[0])?;
        let w = self.width(args[0]);
        self.all_have_width(args, w)?;
        Ok(w)
    }

    fn need_bit_vector(&self, t: usize) -> Result<(), String> {
        match self.width(t) {
            0 => Err("an argument is a Bool, not a bit-vector".into()),
            INT => Err("an argument is an Int, not a bit-vector".into()),
            _ => Ok(()),
        }
    }

    /// The value of the Int constant `t`, or None when `t` is not one.
    fn num(&self, t: usize) -> Option<&BigInt> {
        match &self.terms[t].op {
            Op::Num(v) => Some(v),
            _ => None,
        }
    }

    fn num_term(&mut self, v: BigInt) -> usize {
        self.add(Op::Num(v), INT, vec![])
    }

    fn bool_term(&mut self, b: bool) -> usize {
        self.add(Op::Bool(b), 0, vec![])
    }

    // The Int terms fold constants as `Session::add_term` and the functions after it do.

    fn add_term(&mut self, a: usize, b: usize) -> usize {
        if let (Some(x), Some(y)) = (self.num(a), self.num(b)) {
            return self.num_term(x + y);
        }
        self.add(Op::Add, INT, vec![a, b])
    }

    fn neg_term(&mut self, a: usize) -> usize {
        if let Some(x) = self.num(a) {
            return self.num_term(-x);
        }
        self.add(Op::Neg, INT, vec![a])
    }

    /// `a * b`. A constant becomes the first argument.
    fn mul_term(&mut self, a: usize, b: usize) -> usize {
        match (self.num(a), self.num(b)) {
            (Some(x), Some(y)) => self.num_term(x * y),
            (Some(_), None) => self.add(Op::Mul, INT, vec![a, b]),
            (None, Some(_)) => self.add(Op::Mul, INT, vec![b, a]),
            (None, None) => self.add(Op::Prod, INT, vec![a, b]),
        }
    }

    /// `a <= b`, or `a < b` when `strict`, of two Ints.
    fn compare_term(&mut self, a: usize, b: usize, strict: bool) -> usize {
        if let (Some(x), Some(y)) = (self.num(a), self.num(b)) {
            let holds = if strict { x < y } else { x <= y };
            return self.bool_term(holds);
        }
        let op = if strict { Op::Lt } else { Op::Le };
        self.add(op, 0, vec![a, b])
    }

    /// `a = b` of two terms of the same sort.
    fn eq_term(&mut self, a: usize, b: usize) -> usize {
        if let (Some(x), Some(y)) = (self.num(a), self.num(b)) {
            let same = x == y;
            return self.bool_term(same);
        }
        self.add(Op::Eq, 0, vec![a, b])
    }

    fn exactly(args: &[usize], n: usize) -> Result<(), String> {
        if args.len() != n {
            return Err("wrong number of arguments".into());
        }
        Ok(())
    }

    /// The term `op` of `args`, written with the core operators as `Session::apply` writes it.
    fn apply(&mut self, op: &str, args: &[usize]) -> Result<usize, String> {
        let n = args.len();
        match op {
            "not" => {
                Self::exactly(args, 1)?;
                self.all_have_width(args, 0)?;
                Ok(self.add(Op::Not, 0, vec![args[0]]))
            }
            "and" | "or" | "xor" => {
                // One argument is that argument, as in z3. seam.rs sends `(or a)` for one buffer.
                if n < 1 {
                    return Err("wrong number of arguments".into());
                }
                self.all_have_width(args, 0)?;
                let o = match op {
                    "and" => Op::And,
                    "or" => Op::Or,
                    _ => Op::Xor,
                };
                let mut r = args[0];
                for &a in &args[1..] {
                    r = self.add(o.clone(), 0, vec![r, a]);
                }
                Ok(r)
            }
            "=>" => {
                if n < 2 {
                    return Err("wrong number of arguments".into());
                }
                self.all_have_width(args, 0)?;
                let mut r = args[n - 1];
                for &a in args[..n - 1].iter().rev() {
                    r = self.add(Op::Implies, 0, vec![a, r]);
                }
                Ok(r)
            }
            "=" | "distinct" => {
                if n < 2 {
                    return Err("wrong number of arguments".into());
                }
                self.all_have_width(args, self.width(args[0]))?;
                if op == "=" {
                    let mut r = self.eq_term(args[0], args[1]);
                    for i in 2..n {
                        let e = self.eq_term(args[i - 1], args[i]);
                        r = self.add(Op::And, 0, vec![r, e]);
                    }
                    return Ok(r);
                }
                let mut r = None;
                for i in 0..n {
                    for j in i + 1..n {
                        let e = self.eq_term(args[i], args[j]);
                        let d = self.add(Op::Not, 0, vec![e]);
                        r = Some(match r {
                            None => d,
                            Some(r) => self.add(Op::And, 0, vec![r, d]),
                        });
                    }
                }
                Ok(r.unwrap())
            }
            "ite" => {
                Self::exactly(args, 3)?;
                if self.width(args[0]) != 0 || self.width(args[1]) != self.width(args[2]) {
                    return Err("an argument has the wrong sort".into());
                }
                let w = self.width(args[1]);
                if w == INT {
                    if let Op::Bool(c) = self.terms[args[0]].op {
                        return Ok(if c { args[1] } else { args[2] });
                    }
                }
                Ok(self.add(Op::Ite, w, args.to_vec()))
            }
            "+" | "-" | "*" => {
                if n < 1 || (op == "*" && n < 2) {
                    return Err("wrong number of arguments".into());
                }
                self.all_have_width(args, INT)?;
                if op == "-" && n == 1 {
                    return Ok(self.neg_term(args[0]));
                }
                let mut r = args[0];
                for &b in &args[1..] {
                    r = match op {
                        "+" => self.add_term(r, b),
                        "-" => {
                            let nb = self.neg_term(b);
                            self.add_term(r, nb)
                        }
                        _ => self.mul_term(r, b),
                    };
                }
                Ok(r)
            }
            "<=" | "<" | ">=" | ">" => {
                if n < 2 {
                    return Err("wrong number of arguments".into());
                }
                self.all_have_width(args, INT)?;
                // `(<= a b c)` is `(and (<= a b) (<= b c))`.
                let mut r = None;
                for i in 1..n {
                    let (a, b) = (args[i - 1], args[i]);
                    let c = match op {
                        "<=" => self.compare_term(a, b, false),
                        "<" => self.compare_term(a, b, true),
                        ">=" => self.compare_term(b, a, false),
                        _ => self.compare_term(b, a, true),
                    };
                    r = Some(match r {
                        None => c,
                        Some(r) => self.add(Op::And, 0, vec![r, c]),
                    });
                }
                Ok(r.unwrap())
            }
            "mod" | "div" => {
                Self::exactly(args, 2)?;
                self.all_have_width(args, INT)?;
                let (a, k) = (args[0], args[1]);
                if let (Some(av), Some(kv)) = (self.num(a), self.num(k)) {
                    if !kv.is_zero() {
                        let (q, r) = div_mod_euclid(av, kv);
                        return Ok(self.num_term(if op == "mod" { r } else { q }));
                    }
                }
                let o = if op == "mod" { Op::Mod } else { Op::Div };
                Ok(self.add(o, INT, vec![a, k]))
            }
            "bvnot" | "bvneg" => {
                Self::exactly(args, 1)?;
                let w = self.bit_vectors(args, 1)?;
                let o = if op == "bvnot" { Op::BvNot } else { Op::BvNeg };
                Ok(self.add(o, w, vec![args[0]]))
            }
            "bvand" | "bvor" | "bvxor" | "bvadd" | "bvsub" | "bvmul" => {
                let w = self.bit_vectors(args, 2)?;
                let o = match op {
                    "bvand" => Op::BvAnd,
                    "bvor" => Op::BvOr,
                    "bvxor" => Op::BvXor,
                    "bvadd" => Op::BvAdd,
                    "bvsub" => Op::BvSub,
                    _ => Op::BvMul,
                };
                let mut r = args[0];
                for &a in &args[1..] {
                    r = self.add(o.clone(), w, vec![r, a]);
                }
                Ok(r)
            }
            "bvnand" | "bvnor" | "bvxnor" => {
                Self::exactly(args, 2)?;
                let w = self.bit_vectors(args, 2)?;
                let o = match op {
                    "bvnand" => Op::BvAnd,
                    "bvnor" => Op::BvOr,
                    _ => Op::BvXor,
                };
                let r = self.add(o, w, args.to_vec());
                Ok(self.add(Op::BvNot, w, vec![r]))
            }
            "bvcomp" => {
                Self::exactly(args, 2)?;
                self.bit_vectors(args, 2)?;
                Ok(self.add(Op::BvComp, 1, args.to_vec()))
            }
            "bvshl" | "bvlshr" | "bvashr" => {
                Self::exactly(args, 2)?;
                let w = self.bit_vectors(args, 2)?;
                let o = match op {
                    "bvshl" => Op::BvShl,
                    "bvlshr" => Op::BvLshr,
                    _ => Op::BvAshr,
                };
                Ok(self.add(o, w, args.to_vec()))
            }
            "bvult" | "bvule" | "bvugt" | "bvuge" | "bvslt" | "bvsle" | "bvsgt" | "bvsge" => {
                Self::exactly(args, 2)?;
                self.bit_vectors(args, 2)?;
                let less = if op.starts_with("bvu") {
                    Op::BvUlt
                } else {
                    Op::BvSlt
                };
                let (a, b) = (args[0], args[1]);
                // `a <= b` is `!(b < a)`, `a > b` is `b < a`, and `a >= b` is `!(a < b)`.
                Ok(match &op[3..] {
                    "lt" => self.add(less, 0, vec![a, b]),
                    "gt" => self.add(less, 0, vec![b, a]),
                    "le" => {
                        let r = self.add(less, 0, vec![b, a]);
                        self.add(Op::Not, 0, vec![r])
                    }
                    _ => {
                        let r = self.add(less, 0, vec![a, b]);
                        self.add(Op::Not, 0, vec![r])
                    }
                })
            }
            "concat" => {
                if n < 2 {
                    return Err("wrong number of arguments".into());
                }
                for &a in args {
                    self.need_bit_vector(a)?;
                }
                let mut r = args[0];
                for &b in &args[1..] {
                    let w = self.width(r) + self.width(b);
                    r = self.add(Op::Concat, w, vec![r, b]);
                }
                Ok(r)
            }
            _ => Err(format!("unknown operator {op}")),
        }
    }

    /// The clauses of the assertions, numbered as `std::algo::smt` numbers them: clause `i` of the
    /// result has the LRAT id `i + 1`.
    pub fn clauses(&self) -> Vec<Vec<i32>> {
        self.translate().clauses
    }

    /// Makes the clauses of the assertions, with the atoms and the variables of the simplex.
    fn translate(&self) -> Blaster {
        let mut conjuncts = Vec::new();
        for &a in &self.assertions {
            self.conjuncts(a, &mut conjuncts);
        }
        let mut fixed: Vec<Option<Vec<i32>>> = vec![None; self.names.len()];
        let mut defs: Vec<Option<usize>> = vec![None; self.names.len()];
        let fixes: Vec<bool> = conjuncts
            .iter()
            .map(|&c| self.try_fix(c, &mut fixed) || self.try_define(c, &mut defs))
            .collect();
        let mut b = Blaster {
            clauses: vec![vec![TRUE]],
            vars: 1,
            ands: FxHashMap::default(),
            xors: FxHashMap::default(),
            memo: vec![None; self.terms.len()],
            fixed,
            defs,
            name_var: vec![None; self.names.len()],
            sums: vec![None; self.terms.len()],
            lia: Vec::new(),
            rows: FxHashMap::default(),
            atoms: Vec::new(),
            atom_table: FxHashMap::default(),
            atom_of: FxHashMap::default(),
            quotients: FxHashMap::default(),
            divisions: FxHashMap::default(),
            products: FxHashMap::default(),
            product_of: FxHashMap::default(),
            applications: FxHashMap::default(),
            application_of: FxHashMap::default(),
            ites: FxHashMap::default(),
        };
        for (&c, fixes) in conjuncts.iter().zip(fixes) {
            if !fixes {
                let mut lits = Vec::new();
                b.disjuncts(self, c, false, &mut lits);
                b.clauses.push(lits);
            }
        }
        b
    }

    /// The conjuncts of `t`: its two sides when it is an `and`, left first, else `t`.
    fn conjuncts(&self, t: usize, out: &mut Vec<usize>) {
        if self.terms[t].op == Op::And {
            self.conjuncts(self.terms[t].args[0], out);
            self.conjuncts(self.terms[t].args[1], out);
        } else {
            out.push(t);
        }
    }

    /// The literals of the constant term `t`, lowest bit first, or None when `t` is not one.
    fn constant_literals(&self, t: usize) -> Option<Vec<i32>> {
        let lit = |b: bool| if b { TRUE } else { FALSE };
        match &self.terms[t].op {
            Op::Bool(b) => Some(vec![lit(*b)]),
            Op::Bits(bits) => Some(bits.iter().map(|&b| lit(b)).collect()),
            _ => None,
        }
    }

    /// Whether conjunct `t` fixes a name, by the rules at the top of stdlib/std/algo/smt.vx: `(= x
    /// c)`, `(= c x)`, a Bool name `x`, or `(not x)`. Only the first such conjunct of a name fixes it.
    fn try_fix(&self, t: usize, fixed: &mut [Option<Vec<i32>>]) -> bool {
        let term = &self.terms[t];
        let name_of = |u: usize| match self.terms[u].op {
            Op::Name(i) => Some(i),
            _ => None,
        };
        let (name, value) = match &term.op {
            Op::Name(i) if term.width == 0 => (*i, vec![TRUE]),
            Op::Not => match name_of(term.args[0]) {
                Some(i) => (i, vec![FALSE]),
                None => return false,
            },
            Op::Eq => {
                let (a, b) = (term.args[0], term.args[1]);
                match (name_of(a), self.constant_literals(b)) {
                    (Some(i), Some(v)) => (i, v),
                    _ => match (self.constant_literals(a), name_of(b)) {
                        (Some(v), Some(i)) => (i, v),
                        _ => return false,
                    },
                }
            }
            _ => return false,
        };
        if fixed[name].is_some() {
            return false;
        }
        fixed[name] = Some(value);
        true
    }

    /// Whether conjunct `t` defines an Int name, by the rules at the top of stdlib/std/algo/smt.vx:
    /// `(= x t)` or `(= t x)`, `x` first, with a name `x` that has no definition yet, and a term `t`
    /// that does not mention `x`, also through the definitions of the names in `t`.
    fn try_define(&self, t: usize, defs: &mut [Option<usize>]) -> bool {
        let term = &self.terms[t];
        if term.op != Op::Eq || self.width(term.args[0]) != INT {
            return false;
        }
        let (a, b) = (term.args[0], term.args[1]);
        self.define(a, b, defs) || self.define(b, a, defs)
    }

    /// Defines the name of term `name` as the term `t`, when it has no definition yet and `t` does
    /// not mention it.
    fn define(&self, name: usize, t: usize, defs: &mut [Option<usize>]) -> bool {
        let Op::Name(n) = self.terms[name].op else {
            return false;
        };
        if defs[n].is_some() || self.mentions(t, n, defs) {
            return false;
        }
        defs[n] = Some(t);
        true
    }

    /// Whether term `t` mentions the name `n`, also through the definitions `defs`.
    fn mentions(&self, t: usize, n: usize, defs: &[Option<usize>]) -> bool {
        let mut seen = FxHashSet::default();
        let mut stack = vec![t];
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            match self.terms[u].op {
                Op::Name(m) if m == n => return true,
                Op::Name(m) => stack.extend(defs[m]),
                _ => stack.extend(&self.terms[u].args),
            }
        }
        false
    }

    /// Whether each assertion holds with the values `model`. Each name of the assertions needs a
    /// value of its sort.
    pub fn holds(&self, model: &Model) -> Result<bool, String> {
        self.holds_with(model, &mut Memo::new(self.terms.len()))
    }

    /// `holds`, with the values of the applications of functions in `memo`.
    fn holds_with(&self, model: &Model, memo: &mut Memo) -> Result<bool, String> {
        for &a in &self.assertions {
            if !self.eval(a, model, memo)?[0] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Gives each application of the assertions its value from `values`, in the order of
    /// `applications`. Two applications of one function with equal arguments need equal values.
    fn apply_values(&self, values: &[Value], model: &Model, memo: &mut Memo) -> Result<(), String> {
        let applications = self.applications();
        if values.len() != applications.len() {
            return Err(format!(
                "expected values for {} applications of functions, not {}",
                applications.len(),
                values.len()
            ));
        }
        for ((t, text), value) in applications.iter().zip(values) {
            let t = *t;
            let Value::Int(v) = value else {
                return Err(format!("the value of {text} is not an Int"));
            };
            let Op::Apply(f) = self.terms[t].op else {
                unreachable!("applications gives applications only");
            };
            let mut args = Vec::new();
            for &a in &self.terms[t].args {
                args.push(self.eval_int(a, model, memo)?);
            }
            match memo.functions.entry((f, args)) {
                std::collections::hash_map::Entry::Occupied(e) if e.get() != v => {
                    return Err(format!(
                        "two applications of {} with equal arguments have two values",
                        self.text(f)
                    ));
                }
                std::collections::hash_map::Entry::Occupied(_) => {}
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(v.clone());
                }
            }
        }
        Ok(())
    }

    /// The value of the Int term `t`.
    fn eval_int(&self, t: usize, model: &Model, memo: &mut Memo) -> Result<BigInt, String> {
        if let Some(v) = &memo.ints[t] {
            return Ok(v.clone());
        }
        let term = &self.terms[t];
        assert_eq!(term.width, INT, "eval_int of a term that is not an Int");
        let int = |memo: &mut Memo, i: usize| self.eval_int(term.args[i], model, memo);
        let v = match &term.op {
            Op::Name(i) => {
                let (name, _) = &self.names[*i];
                match model.get(name) {
                    Some(Value::Int(v)) => v.clone(),
                    Some(Value::Bits(_)) => {
                        return Err(format!("the value of {name} is not an Int"))
                    }
                    None => return Err(format!("the model has no value for {name}")),
                }
            }
            Op::Num(v) => v.clone(),
            Op::Add => int(memo, 0)? + int(memo, 1)?,
            Op::Neg => -int(memo, 0)?,
            Op::Mul | Op::Prod => int(memo, 0)? * int(memo, 1)?,
            Op::Mod | Op::Div => {
                let k = int(memo, 1)?;
                // SMT-LIB gives no value to a division by 0, so no model can show that it holds.
                if k.is_zero() {
                    return Err("a div or mod by 0 has no value".into());
                }
                let (q, r) = div_mod_euclid(&int(memo, 0)?, &k);
                if term.op == Op::Mod {
                    r
                } else {
                    q
                }
            }
            Op::Ite => {
                if self.eval(term.args[0], model, memo)?[0] {
                    int(memo, 1)?
                } else {
                    int(memo, 2)?
                }
            }
            Op::Apply(f) => {
                let mut args = Vec::new();
                for i in 0..term.args.len() {
                    args.push(int(memo, i)?);
                }
                match memo.functions.get(&(*f, args)) {
                    Some(v) => v.clone(),
                    None => return Err(format!("the model has no value for {}", self.text(t))),
                }
            }
            other => unreachable!("{other:?} is not an Int term"),
        };
        memo.ints[t] = Some(v.clone());
        Ok(v)
    }

    /// The value of the Bool or bit-vector term `t`, lowest bit first.
    fn eval(&self, t: usize, model: &Model, memo: &mut Memo) -> Result<Vec<bool>, String> {
        if let Some(v) = &memo.bits[t] {
            return Ok(v.clone());
        }
        let term = &self.terms[t];
        assert_ne!(term.width, INT, "eval of an Int term");
        // A comparison of Ints, or an `=` of Ints.
        let ints = matches!(term.op, Op::Le | Op::Lt)
            || (term.op == Op::Eq && self.terms[term.args[0]].width == INT);
        if ints {
            let x = self.eval_int(term.args[0], model, memo)?;
            let y = self.eval_int(term.args[1], model, memo)?;
            let v = vec![match term.op {
                Op::Le => x <= y,
                Op::Lt => x < y,
                _ => x == y,
            }];
            memo.bits[t] = Some(v.clone());
            return Ok(v);
        }
        let mut a = Vec::new();
        for &x in &term.args {
            a.push(self.eval(x, model, memo)?);
        }
        let w = term.width as usize;
        let v = match &term.op {
            Op::Name(i) => {
                let (name, _) = &self.names[*i];
                let v = match model.get(name) {
                    Some(Value::Bits(v)) => v,
                    Some(Value::Int(_)) => return Err(format!("the value of {name} is an Int")),
                    None => return Err(format!("the model has no value for {name}")),
                };
                if v.len() != w.max(1) {
                    return Err(format!("the value of {name} has the wrong width"));
                }
                v.clone()
            }
            Op::Bool(b) => vec![*b],
            Op::Bits(bits) => bits.clone(),
            Op::Not => vec![!a[0][0]],
            Op::And => vec![a[0][0] && a[1][0]],
            Op::Or => vec![a[0][0] || a[1][0]],
            Op::Xor => vec![a[0][0] != a[1][0]],
            Op::Implies => vec![!a[0][0] || a[1][0]],
            Op::Eq => vec![a[0] == a[1]],
            Op::Ite => {
                if a[0][0] {
                    a[1].clone()
                } else {
                    a[2].clone()
                }
            }
            Op::BvNot => a[0].iter().map(|b| !b).collect(),
            Op::BvAnd => a[0].iter().zip(&a[1]).map(|(x, y)| *x && *y).collect(),
            Op::BvOr => a[0].iter().zip(&a[1]).map(|(x, y)| *x || *y).collect(),
            Op::BvXor => a[0].iter().zip(&a[1]).map(|(x, y)| x != y).collect(),
            Op::BvNeg => add(&vec![false; w], &not(&a[0]), true),
            Op::BvAdd => add(&a[0], &a[1], false),
            Op::BvSub => add(&a[0], &not(&a[1]), true),
            Op::BvMul => {
                let mut acc = vec![false; w];
                for i in 0..w {
                    if a[1][i] {
                        let mut row = vec![false; w];
                        row[i..w].copy_from_slice(&a[0][..w - i]);
                        acc = add(&acc, &row, false);
                    }
                }
                acc
            }
            Op::BvShl | Op::BvLshr | Op::BvAshr => shift(&a[0], &a[1], &term.op),
            Op::BvUlt => vec![unsigned_less(&a[0], &a[1])],
            Op::BvSlt => {
                let top = a[0].len() - 1;
                vec![match (a[0][top], a[1][top]) {
                    (true, false) => true,
                    (false, true) => false,
                    _ => unsigned_less(&a[0], &a[1]),
                }]
            }
            Op::Concat => {
                let mut v = a[1].clone();
                v.extend_from_slice(&a[0]);
                v
            }
            Op::Extract { hi, lo } => a[0][*lo as usize..=*hi as usize].to_vec(),
            Op::ZeroExtend(k) => {
                let mut v = a[0].clone();
                v.extend(std::iter::repeat_n(false, *k as usize));
                v
            }
            Op::SignExtend(k) => {
                let mut v = a[0].clone();
                let top = *v.last().unwrap();
                v.extend(std::iter::repeat_n(top, *k as usize));
                v
            }
            Op::Repeat(k) => a[0].repeat(*k as usize),
            Op::RotateLeft(k) => (0..w).map(|i| a[0][(i + w - *k as usize) % w]).collect(),
            Op::RotateRight(k) => (0..w).map(|i| a[0][(i + *k as usize) % w]).collect(),
            Op::BvComp => vec![a[0] == a[1]],
            Op::Num(_)
            | Op::Add
            | Op::Neg
            | Op::Mul
            | Op::Prod
            | Op::Mod
            | Op::Div
            | Op::Le
            | Op::Lt
            | Op::Function { .. }
            | Op::Apply(_) => {
                unreachable!("an Int term returned above")
            }
        };
        memo.bits[t] = Some(v.clone());
        Ok(v)
    }
}

/// The values of the terms that `Query::eval` and `Query::eval_int` found, and the value of each
/// function for each list of argument values that a `sat` answer gave.
struct Memo {
    bits: Vec<Option<Vec<bool>>>,
    ints: Vec<Option<BigInt>>,
    functions: FxHashMap<(usize, Vec<BigInt>), BigInt>,
}

impl Memo {
    fn new(terms: usize) -> Memo {
        Memo {
            bits: vec![None; terms],
            ints: vec![None; terms],
            functions: FxHashMap::default(),
        }
    }
}

fn not(x: &[bool]) -> Vec<bool> {
    x.iter().map(|b| !b).collect()
}

/// `x + y + carry`, in the width of `x`.
fn add(x: &[bool], y: &[bool], carry: bool) -> Vec<bool> {
    let mut c = carry;
    let mut out = Vec::with_capacity(x.len());
    for (a, b) in x.iter().zip(y) {
        out.push(a ^ b ^ c);
        c = (a & b) | (c & (a ^ b));
    }
    out
}

/// `x < y` as unsigned numbers: the highest bit where they differ decides.
fn unsigned_less(x: &[bool], y: &[bool]) -> bool {
    for i in (0..x.len()).rev() {
        if x[i] != y[i] {
            return y[i];
        }
    }
    false
}

/// `x` shifted by `s`, an unsigned count, with the SMT-LIB value of `bvshl`, `bvlshr` or `bvashr`.
/// A count of the width or more moves every bit of `x` out.
fn shift(x: &[bool], s: &[bool], op: &Op) -> Vec<bool> {
    let w = x.len();
    let fill = *op == Op::BvAshr && x[w - 1];
    // The count, but at most `w`.
    let mut count = 0usize;
    for (j, &bit) in s.iter().enumerate() {
        if bit {
            count = if j >= 32 {
                w
            } else {
                (count + (1usize << j)).min(w)
            };
        }
    }
    (0..w)
        .map(|i| match op {
            Op::BvShl => i >= count && x[i - count],
            _ if i + count < w => x[i + count],
            _ => fill,
        })
        .collect()
}

/// The literals of variable 1, which is always true.
const TRUE: i32 = 1;
const FALSE: i32 = -1;

/// The bit-blaster of `Query::clauses`. Each method follows the method of the same name in
/// stdlib/std/algo/smt.vx, so the two make the same clauses in the same order.
struct Blaster {
    clauses: Vec<Vec<i32>>,
    vars: i32,
    ands: FxHashMap<(i32, i32), i32>,
    xors: FxHashMap<(i32, i32), i32>,
    memo: Vec<Option<Vec<i32>>>,
    /// For each name that a conjunct fixed: the literals of its constant.
    fixed: Vec<Option<Vec<i32>>>,
    /// The variable of the simplex of each Int name, once the translation meets it.
    name_var: Vec<Option<usize>>,
    /// The term that defines each Int name, or None. A defined name has the sum of its term.
    defs: Vec<Option<usize>>,
    /// The sum of each Int term, once the translation meets it.
    sums: Vec<Option<Sum>>,
    /// The variables of the simplex, from 0: None for an integer variable, else the terms of a
    /// row over integer variables.
    lia: Vec<Option<Vec<(usize, BigInt)>>>,
    /// The row of each sum with more than one term, or with a coefficient other than 1.
    rows: FxHashMap<Vec<(usize, BigInt)>, usize>,
    atoms: Vec<Atom>,
    /// The atom of each fact `terms <= bound`.
    atom_table: FxHashMap<(Vec<(usize, BigInt)>, BigInt), usize>,
    /// The atom of each Boolean variable that is an atom.
    atom_of: FxHashMap<i32, usize>,
    /// The variable `q` of `(div t k)`, by the sum `t` and `k`. The `r` of `(mod t k)` is `q + 1`.
    quotients: FxHashMap<(Sum, BigInt), usize>,
    /// The variable `q` of `(div t d)`, by the sums `t` and `d`, for a `d` with variables.
    divisions: FxHashMap<(Sum, Sum), usize>,
    /// The variable `p` of each product, by its two sums.
    products: FxHashMap<(Sum, Sum), usize>,
    /// The two sums of each product, by its variable `p`.
    product_of: FxHashMap<usize, (Sum, Sum)>,
    /// The variable of each application, by its function and the sums of its arguments.
    applications: FxHashMap<(usize, Vec<Sum>), usize>,
    /// The function and the sums of the arguments of each application, by its variable.
    application_of: FxHashMap<usize, (usize, Vec<Sum>)>,
    /// The sum of each Int `ite`, by the literal of its condition and its two sums.
    ites: FxHashMap<(i32, Sum, Sum), Sum>,
}

/// A sum of integer variables of the simplex plus a constant. The variables are in order, and no
/// coefficient is 0.
/// The order of `Ord` is the order of the two sums in the key of a product: the terms one by one, a
/// sum that is the start of the other first, and then the constants.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Sum {
    terms: Vec<(usize, BigInt)>,
    constant: BigInt,
}

/// The sum of variable `v` alone.
fn var_sum(v: usize) -> Sum {
    Sum {
        terms: vec![(v, BigInt::one())],
        constant: BigInt::zero(),
    }
}

/// `ka * a + kb * b`, as `Session::combine` makes it.
fn combine(a: &Sum, ka: &BigInt, b: Option<(&Sum, &BigInt)>) -> Sum {
    let mut constant = &a.constant * ka;
    let (b_terms, kb): (&[(usize, BigInt)], BigInt) = match b {
        Some((b, kb)) => {
            constant += &b.constant * kb;
            (&b.terms, kb.clone())
        }
        None => (&[], BigInt::zero()),
    };
    let mut terms = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.terms.len() || j < b_terms.len() {
        let va = a.terms.get(i).map_or(usize::MAX, |t| t.0);
        let vb = b_terms.get(j).map_or(usize::MAX, |t| t.0);
        let (v, x) = if va < vb {
            i += 1;
            (va, &a.terms[i - 1].1 * ka)
        } else if vb < va {
            j += 1;
            (vb, &b_terms[j - 1].1 * &kb)
        } else {
            i += 1;
            j += 1;
            (va, &a.terms[i - 1].1 * ka + &b_terms[j - 1].1 * &kb)
        };
        if !x.is_zero() {
            terms.push((v, x));
        }
    }
    Sum { terms, constant }
}

/// The quotient and the remainder of `a` by `k`, with `0 <= r < |k|`, as `div` and `mod` of
/// SMT-LIB. `k` is not 0.
fn div_mod_euclid(a: &BigInt, k: &BigInt) -> (BigInt, BigInt) {
    let r = a.mod_floor(&k.abs());
    let q = (a - &r) / k;
    (q, r)
}

/// An atom: its Boolean variable is true when `terms <= bound`. The terms are over integer
/// variables of the simplex, and their GCD is 1.
#[derive(Debug)]
struct Atom {
    var: i32,
    terms: Vec<(usize, BigInt)>,
    bound: BigInt,
}

impl Blaster {
    fn new_var(&mut self) -> i32 {
        self.vars += 1;
        self.vars
    }

    fn and_gate(&mut self, a: i32, b: i32) -> i32 {
        if a == FALSE || b == FALSE || a == -b {
            return FALSE;
        }
        if a == TRUE || a == b {
            return b;
        }
        if b == TRUE {
            return a;
        }
        let (x, y) = (a.min(b), a.max(b));
        if let Some(&v) = self.ands.get(&(x, y)) {
            return v;
        }
        let v = self.new_var();
        self.clauses.push(vec![-v, x]);
        self.clauses.push(vec![-v, y]);
        self.clauses.push(vec![v, -x, -y]);
        self.ands.insert((x, y), v);
        v
    }

    fn or_gate(&mut self, a: i32, b: i32) -> i32 {
        -self.and_gate(-a, -b)
    }

    fn xor_gate(&mut self, a: i32, b: i32) -> i32 {
        if a == FALSE {
            return b;
        }
        if b == FALSE {
            return a;
        }
        if a == TRUE {
            return -b;
        }
        if b == TRUE {
            return -a;
        }
        if a == b {
            return FALSE;
        }
        if a == -b {
            return TRUE;
        }
        let negated = (a < 0) != (b < 0);
        let (va, vb) = (a.abs(), b.abs());
        let (x, y) = (va.min(vb), va.max(vb));
        let v = match self.xors.get(&(x, y)) {
            Some(&v) => v,
            None => {
                let v = self.new_var();
                self.clauses.push(vec![-v, x, y]);
                self.clauses.push(vec![-v, -x, -y]);
                self.clauses.push(vec![v, -x, y]);
                self.clauses.push(vec![v, x, -y]);
                self.xors.insert((x, y), v);
                v
            }
        };
        if negated {
            -v
        } else {
            v
        }
    }

    fn ite_gate(&mut self, c: i32, t: i32, e: i32) -> i32 {
        if c == TRUE || t == e {
            return t;
        }
        if c == FALSE {
            return e;
        }
        let x = self.and_gate(c, t);
        let y = self.and_gate(-c, e);
        self.or_gate(x, y)
    }

    /// `x` shifted by the count `s`, with the gates of the rule for shifts at the top of
    /// stdlib/std/algo/smt.vx: one stage for each `j` with `2^j < w`, then the `ite` gates of `big`.
    fn shift_bits(&mut self, x: &[i32], s: &[i32], op: &Op) -> Vec<i32> {
        let w = x.len();
        let fill = if *op == Op::BvAshr { x[w - 1] } else { FALSE };
        let mut stage = x.to_vec();
        let mut j = 0;
        while (1usize << j) < w {
            let d = 1usize << j;
            let mut next = Vec::with_capacity(w);
            for i in 0..w {
                let moved = match op {
                    Op::BvShl if i >= d => stage[i - d],
                    Op::BvLshr | Op::BvAshr if i + d < w => stage[i + d],
                    _ => fill,
                };
                next.push(self.ite_gate(s[j], moved, stage[i]));
            }
            stage = next;
            j += 1;
        }
        let mut big = FALSE;
        for &bit in &s[j..] {
            big = self.or_gate(big, bit);
        }
        stage
            .iter()
            .map(|&kept| self.ite_gate(big, fill, kept))
            .collect()
    }

    fn add_bits(&mut self, x: &[i32], y: &[i32], carry_in: i32) -> Vec<i32> {
        let w = x.len();
        let mut out = Vec::with_capacity(w);
        let mut carry = carry_in;
        for i in 0..w {
            let t = self.xor_gate(x[i], y[i]);
            out.push(self.xor_gate(t, carry));
            if i + 1 < w {
                let g = self.and_gate(x[i], y[i]);
                let p = self.and_gate(t, carry);
                carry = self.or_gate(g, p);
            }
        }
        out
    }

    fn less_bits(&mut self, x: &[i32], y: &[i32]) -> i32 {
        let mut less = FALSE;
        for i in 0..x.len() {
            let d = self.xor_gate(x[i], y[i]);
            let l = self.and_gate(-x[i], y[i]);
            let m = self.and_gate(-d, less);
            less = self.or_gate(l, m);
        }
        less
    }

    fn equal_bits(&mut self, x: &[i32], y: &[i32]) -> i32 {
        let mut r = TRUE;
        for i in 0..x.len() {
            let d = self.xor_gate(x[i], y[i]);
            r = self.and_gate(r, -d);
        }
        r
    }

    fn new_int_var(&mut self) -> usize {
        self.lia.push(None);
        self.lia.len() - 1
    }

    /// The sum of Int term `t`, as `Session::linear` makes it.
    fn linear(&mut self, q: &Query, t: usize) -> Sum {
        if let Some(s) = &self.sums[t] {
            return s.clone();
        }
        let term = &q.terms[t];
        let one = BigInt::one();
        let s = match &term.op {
            Op::Num(c) => Sum {
                terms: Vec::new(),
                constant: c.clone(),
            },
            Op::Name(i) => match (self.defs[*i], self.name_var[*i]) {
                (Some(d), _) => self.linear(q, d),
                (None, Some(v)) => var_sum(v),
                (None, None) => {
                    let v = self.new_int_var();
                    self.name_var[*i] = Some(v);
                    var_sum(v)
                }
            },
            Op::Add => {
                let a = self.linear(q, term.args[0]);
                let b = self.linear(q, term.args[1]);
                combine(&a, &one, Some((&b, &one)))
            }
            Op::Neg => {
                let a = self.linear(q, term.args[0]);
                combine(&a, &-one, None)
            }
            Op::Mul => {
                let c = q
                    .num(term.args[0])
                    .expect("a product has its constant first");
                let b = self.linear(q, term.args[1]);
                combine(&b, c, None)
            }
            Op::Prod => {
                let a = self.linear(q, term.args[0]);
                let b = self.linear(q, term.args[1]);
                if a.terms.is_empty() {
                    combine(&b, &a.constant, None)
                } else if b.terms.is_empty() {
                    combine(&a, &b.constant, None)
                } else {
                    var_sum(self.product(a, b))
                }
            }
            Op::Mod | Op::Div => {
                let quotient = match q.num(term.args[1]) {
                    Some(k) => {
                        let a = self.linear(q, term.args[0]);
                        self.quotient(&a, k)
                    }
                    None => {
                        let a = self.linear(q, term.args[0]);
                        let d = self.linear(q, term.args[1]);
                        if d.terms.is_empty() {
                            self.quotient(&a, &d.constant)
                        } else {
                            self.quotient_by_sum(a, d)
                        }
                    }
                };
                var_sum(if term.op == Op::Div {
                    quotient
                } else {
                    quotient + 1
                })
            }
            Op::Ite => self.int_ite(q, t),
            Op::Apply(f) => {
                let sums: Vec<Sum> = term.args.iter().map(|&a| self.linear(q, a)).collect();
                var_sum(self.application(*f, sums))
            }
            _ => unreachable!("Blaster::linear: term {t} is not an Int term"),
        };
        self.sums[t] = Some(s.clone());
        s
    }

    /// The variable `q` of `(div t k)` for the sum `a` of `t`, as `Session::quotient` makes it.
    fn quotient(&mut self, a: &Sum, k: &BigInt) -> usize {
        let key = (a.clone(), k.clone());
        if let Some(&q) = self.quotients.get(&key) {
            return q;
        }
        let q = self.new_int_var();
        let r = self.new_int_var();
        self.quotients.insert(key, q);
        if k.is_zero() {
            return q;
        }
        let one = BigInt::one();
        let minus_one = -&one;
        let kq_r = combine(&var_sum(q), k, Some((&var_sum(r), &one)));
        let rest = combine(a, &one, Some((&kq_r, &minus_one)));
        let at_most = self.le_literal(&rest, &BigInt::zero());
        self.clauses.push(vec![at_most]);
        let below = self.le_literal(&rest, &minus_one);
        self.clauses.push(vec![-below]);
        let negative = self.le_literal(&var_sum(r), &minus_one);
        self.clauses.push(vec![-negative]);
        let most = k.abs() - &one;
        let small = self.le_literal(&var_sum(r), &most);
        self.clauses.push(vec![small]);
        // `q` is 0 when `t` is from 0 to `|k| - 1`.
        let below_zero = self.le_literal(a, &minus_one);
        let in_range = self.le_literal(a, &most);
        let q_most = self.le_literal(&var_sum(q), &BigInt::zero());
        self.clauses.push(vec![below_zero, -in_range, q_most]);
        let q_below = self.le_literal(&var_sum(q), &minus_one);
        self.clauses.push(vec![below_zero, -in_range, -q_below]);
        q
    }

    /// The variable `p` of the product of the sums `a` and `b`, as `Session::product` makes it. A
    /// new product keeps `a` and `b` in this order.
    fn product(&mut self, a: Sum, b: Sum) -> usize {
        let swap = b < a;
        let key = if swap { (b, a) } else { (a, b) };
        if let Some(&p) = self.products.get(&key) {
            return p;
        }
        let p = self.new_int_var();
        self.products.insert(key.clone(), p);
        let (first, second) = key;
        let sums = if swap {
            (second, first)
        } else {
            (first, second)
        };
        self.product_of.insert(p, sums);
        p
    }

    /// The variable of the application of the function `f` to the sums `sums`, as
    /// `Session::application_var` makes it.
    fn application(&mut self, f: usize, sums: Vec<Sum>) -> usize {
        let key = (f, sums);
        if let Some(&v) = self.applications.get(&key) {
            return v;
        }
        let v = self.new_int_var();
        self.applications.insert(key.clone(), v);
        self.application_of.insert(v, key);
        v
    }

    /// The clause of the congruence lemma of form `form`, 1 or 2, of the applications with the
    /// variables `p` and `q`, as `Session::add_congruence` makes it. Makes the atoms that the
    /// solver made for it.
    fn congruence_clause(&mut self, p: usize, q: usize, form: u8) -> Result<Vec<i32>, LemmaError> {
        let of = |b: &Self, var: usize| {
            b.application_of
                .get(&var)
                .cloned()
                .ok_or(LemmaError::NotAnApplication { var })
        };
        let (f, a) = of(self, p)?;
        let (g, b) = of(self, q)?;
        if f != g {
            return Err(LemmaError::NotOneFunction { p, q });
        }
        let one = BigInt::one();
        let minus_one = -&one;
        let zero = BigInt::zero();
        let mut lits = Vec::new();
        for (x, y) in a.iter().zip(&b) {
            let d = combine(x, &one, Some((y, &minus_one)));
            lits.push(self.le_literal(&d, &minus_one));
            lits.push(-self.le_literal(&d, &zero));
        }
        // `p` is `q` when each `d` is 0.
        let g = combine(&var_sum(p), &one, Some((&var_sum(q), &minus_one)));
        lits.push(if form == 1 {
            self.le_literal(&g, &zero)
        } else {
            -self.le_literal(&g, &minus_one)
        });
        Ok(lits.into_iter().filter(|&l| l != FALSE).collect())
    }

    /// The variable `q` of `(div t d)` for the sums `a` of `t` and `d`, as
    /// `Session::quotient_by_sum` makes it.
    fn quotient_by_sum(&mut self, a: Sum, d: Sum) -> usize {
        let key = (a, d);
        if let Some(&q) = self.divisions.get(&key) {
            return q;
        }
        let q = self.new_int_var();
        let r = self.new_int_var();
        self.divisions.insert(key.clone(), q);
        let (a, d) = key;
        let p = self.product(d.clone(), var_sum(q));
        let one = BigInt::one();
        let minus_one = -&one;
        let zero = BigInt::zero();
        let not_negative = -self.le_literal(&d, &minus_one);
        let not_positive = self.le_literal(&d, &zero);
        let p_r = combine(&var_sum(p), &one, Some((&var_sum(r), &one)));
        let rest = combine(&a, &one, Some((&p_r, &minus_one)));
        let at_most = self.le_literal(&rest, &zero);
        self.clauses.push(vec![not_negative, at_most]);
        self.clauses.push(vec![not_positive, at_most]);
        let under = self.le_literal(&rest, &minus_one);
        self.clauses.push(vec![not_negative, -under]);
        self.clauses.push(vec![not_positive, -under]);
        let negative = self.le_literal(&var_sum(r), &minus_one);
        self.clauses.push(vec![not_negative, -negative]);
        self.clauses.push(vec![not_positive, -negative]);
        let r_minus_d = combine(&var_sum(r), &one, Some((&d, &minus_one)));
        let small = self.le_literal(&r_minus_d, &minus_one);
        self.clauses.push(vec![not_positive, small]);
        let r_plus_d = combine(&var_sum(r), &one, Some((&d, &one)));
        let small_too = self.le_literal(&r_plus_d, &minus_one);
        self.clauses.push(vec![not_negative, small_too]);
        q
    }

    /// The clause of the product lemma of form `form`, from 1 to 4, of the product with the
    /// variable `p` at the point `(s, t)`, as `Session::add_tangent` makes it. Makes the atoms
    /// that the solver made for it.
    fn tangent_clause(
        &mut self,
        p: usize,
        s: &BigInt,
        t: &BigInt,
        form: u8,
    ) -> Result<Vec<i32>, LemmaError> {
        let (a, b) = self
            .product_of
            .get(&p)
            .cloned()
            .ok_or(LemmaError::NotAProduct { var: p })?;
        let one = BigInt::one();
        let p_ta = combine(&var_sum(p), &one, Some((&a, &-t)));
        let e = combine(&p_ta, &one, Some((&b, &-s)));
        let c = -(s * t);
        let la = if form == 1 || form == 3 {
            self.le_literal(&a, &(s - &one))
        } else {
            -self.le_literal(&a, s)
        };
        let lb = if form == 1 || form == 4 {
            self.le_literal(&b, &(t - &one))
        } else {
            -self.le_literal(&b, t)
        };
        let le = if form <= 2 {
            -self.le_literal(&e, &(&c - &one))
        } else {
            self.le_literal(&e, &c)
        };
        Ok(vec![la, lb, le])
    }

    /// The clause of the equality lemma of form `form`, 1 or 2, of the products with the variables
    /// `p` and `q`, with the swap `swap` and the signs `u` and `v`, as `Session::add_equality`
    /// makes it. Makes the atoms that the solver made for it.
    fn equal_clause(
        &mut self,
        p: usize,
        q: usize,
        swap: bool,
        u: i32,
        v: i32,
        form: u8,
    ) -> Result<Vec<i32>, LemmaError> {
        let sums = |b: &Self, var: usize| {
            b.product_of
                .get(&var)
                .cloned()
                .ok_or(LemmaError::NotAProduct { var })
        };
        let (a, b) = sums(self, p)?;
        let (c, e) = sums(self, q)?;
        let (x, y) = if swap { (e, c) } else { (c, e) };
        let one = BigInt::one();
        let minus_one = -&one;
        let zero = BigInt::zero();
        // `p` is `a * b`, and `q` is `x * y`. So when `a` is `u * x` and `b` is `v * y`, `p` is
        // `u * v * q`.
        let d = combine(&a, &one, Some((&x, &BigInt::from(-u))));
        let f = combine(&b, &one, Some((&y, &BigInt::from(-v))));
        let g = combine(
            &var_sum(p),
            &one,
            Some((&var_sum(q), &BigInt::from(-u * v))),
        );
        let lits = [
            self.le_literal(&d, &minus_one),
            -self.le_literal(&d, &zero),
            self.le_literal(&f, &minus_one),
            -self.le_literal(&f, &zero),
            if form == 1 {
                self.le_literal(&g, &zero)
            } else {
                -self.le_literal(&g, &minus_one)
            },
        ];
        Ok(lits.into_iter().filter(|&l| l != FALSE).collect())
    }

    /// The sum of the Int term `(ite c a b)` at `t`, as `Session::int_ite` makes it.
    fn int_ite(&mut self, q: &Query, t: usize) -> Sum {
        let args = &q.terms[t].args;
        let c = self.blast(q, args[0])[0];
        let sa = self.linear(q, args[1]);
        let sb = self.linear(q, args[2]);
        if c == TRUE {
            return sa;
        }
        if c == FALSE {
            return sb;
        }
        let key = (c, sa, sb);
        if let Some(s) = self.ites.get(&key) {
            return s.clone();
        }
        let (c, sa, sb) = key.clone();
        let one = BigInt::one();
        let minus_one = -&one;
        let zero = BigInt::zero();
        let sv = var_sum(self.new_int_var());
        self.ites.insert(key, sv.clone());
        let da = combine(&sv, &one, Some((&sa, &minus_one)));
        let db = combine(&sv, &one, Some((&sb, &minus_one)));
        let a_most = self.le_literal(&da, &zero);
        self.clauses.push(vec![-c, a_most]);
        let a_below = self.le_literal(&da, &minus_one);
        self.clauses.push(vec![-c, -a_below]);
        let b_most = self.le_literal(&db, &zero);
        self.clauses.push(vec![c, b_most]);
        let b_below = self.le_literal(&db, &minus_one);
        self.clauses.push(vec![c, -b_below]);
        sv
    }

    /// The literal of the Int comparison `t`, as `Session::compare` makes it.
    fn compare(&mut self, q: &Query, t: usize) -> i32 {
        let term = &q.terms[t];
        let a = self.linear(q, term.args[0]);
        let b = self.linear(q, term.args[1]);
        let one = BigInt::one();
        let minus_one = -&one;
        let zero = BigInt::zero();
        let d = combine(&a, &one, Some((&b, &minus_one)));
        match term.op {
            Op::Le => self.le_literal(&d, &zero),
            Op::Lt => self.le_literal(&d, &minus_one),
            _ => {
                let most = self.le_literal(&d, &zero);
                let below = self.le_literal(&d, &minus_one);
                self.and_gate(most, -below)
            }
        }
    }

    /// The literal of `s <= rhs`, as `Session::le_literal` makes it.
    fn le_literal(&mut self, s: &Sum, rhs: &BigInt) -> i32 {
        let bound = rhs - &s.constant;
        if s.terms.is_empty() {
            return if bound.is_negative() { FALSE } else { TRUE };
        }
        let g = s.terms.iter().fold(BigInt::zero(), |g, (_, c)| g.gcd(c));
        let flip = s.terms[0].1.is_negative();
        let terms: Vec<(usize, BigInt)> = s
            .terms
            .iter()
            .map(|(v, c)| {
                let c = c / &g;
                (*v, if flip { -c } else { c })
            })
            .collect();
        // `g > 0`, so this rounds down.
        let b = bound.div_floor(&g);
        if !flip {
            return self.atom_literal(terms, b);
        }
        -self.atom_literal(terms, -b - 1)
    }

    /// The Boolean variable of the atom `terms <= bound`, as `Session::atom_literal` makes it.
    fn atom_literal(&mut self, terms: Vec<(usize, BigInt)>, bound: BigInt) -> i32 {
        let key = (terms, bound);
        if let Some(&a) = self.atom_table.get(&key) {
            return self.atoms[a].var;
        }
        let (terms, bound) = key;
        self.row(&terms);
        let var = self.new_var();
        self.atom_table
            .insert((terms.clone(), bound.clone()), self.atoms.len());
        self.atom_of.insert(var, self.atoms.len());
        self.atoms.push(Atom { var, terms, bound });
        var
    }

    /// The variable of the simplex for the sum `terms`, as `Session::row` makes it.
    fn row(&mut self, terms: &[(usize, BigInt)]) -> usize {
        if terms.len() == 1 && terms[0].1.is_one() {
            return terms[0].0;
        }
        if let Some(&r) = self.rows.get(terms) {
            return r;
        }
        self.lia.push(Some(terms.to_vec()));
        let r = self.lia.len() - 1;
        self.rows.insert(terms.to_vec(), r);
        r
    }

    /// Adds the literals of the disjuncts of `t` to `lits`, or of `(not t)` when `neg` is true, by
    /// the rules at the top of stdlib/std/algo/smt.vx.
    fn disjuncts(&mut self, q: &Query, t: usize, neg: bool, lits: &mut Vec<i32>) {
        let term = &q.terms[t];
        match (&term.op, neg) {
            (Op::Not, _) => self.disjuncts(q, term.args[0], !neg, lits),
            (Op::Or, false) => {
                self.disjuncts(q, term.args[0], false, lits);
                self.disjuncts(q, term.args[1], false, lits);
            }
            (Op::Implies, false) => {
                self.disjuncts(q, term.args[0], true, lits);
                self.disjuncts(q, term.args[1], false, lits);
            }
            (Op::And, true) => {
                self.disjuncts(q, term.args[0], true, lits);
                self.disjuncts(q, term.args[1], true, lits);
            }
            (Op::Eq, true) if is_bit_vector(q.terms[term.args[0]].width) => {
                let x = self.blast(q, term.args[0]);
                let y = self.blast(q, term.args[1]);
                for i in 0..x.len() {
                    lits.push(self.xor_gate(x[i], y[i]));
                }
            }
            _ => {
                let l = self.blast(q, t)[0];
                lits.push(if neg { -l } else { l });
            }
        }
    }

    /// The bits of term `t`, lowest first. A Bool has one bit.
    fn blast(&mut self, q: &Query, t: usize) -> Vec<i32> {
        if let Some(bits) = &self.memo[t] {
            return bits.clone();
        }
        let term = &q.terms[t];
        if matches!(term.op, Op::Le | Op::Lt)
            || (term.op == Op::Eq && q.terms[term.args[0]].width == INT)
        {
            let l = self.compare(q, t);
            self.memo[t] = Some(vec![l]);
            return vec![l];
        }
        assert!(
            term.width != INT,
            "Blaster::blast: the Int term {t} has no bits"
        );
        // The arguments first, left to right.
        let a: Vec<Vec<i32>> = term.args.iter().map(|&x| self.blast(q, x)).collect();
        let w = term.width as usize;
        let out: Vec<i32> = match &term.op {
            Op::Name(i) => match &self.fixed[*i] {
                Some(bits) => bits.clone(),
                None => (0..w.max(1)).map(|_| self.new_var()).collect(),
            },
            Op::Bool(b) => vec![if *b { TRUE } else { FALSE }],
            Op::Bits(bits) => bits.iter().map(|&b| if b { TRUE } else { FALSE }).collect(),
            Op::Not => vec![-a[0][0]],
            Op::And => vec![self.and_gate(a[0][0], a[1][0])],
            Op::Or => vec![self.or_gate(a[0][0], a[1][0])],
            Op::Xor => vec![self.xor_gate(a[0][0], a[1][0])],
            Op::Implies => vec![self.or_gate(-a[0][0], a[1][0])],
            Op::Eq => {
                if q.terms[term.args[0]].width == 0 {
                    vec![-self.xor_gate(a[0][0], a[1][0])]
                } else {
                    vec![self.equal_bits(&a[0], &a[1])]
                }
            }
            Op::Ite => (0..a[1].len())
                .map(|i| self.ite_gate(a[0][0], a[1][i], a[2][i]))
                .collect(),
            Op::BvNot => a[0].iter().map(|l| -l).collect(),
            Op::BvAnd => (0..w).map(|i| self.and_gate(a[0][i], a[1][i])).collect(),
            Op::BvOr => (0..w).map(|i| self.or_gate(a[0][i], a[1][i])).collect(),
            Op::BvXor => (0..w).map(|i| self.xor_gate(a[0][i], a[1][i])).collect(),
            Op::BvNeg => {
                let inverse: Vec<i32> = a[0].iter().map(|l| -l).collect();
                self.add_bits(&vec![FALSE; w], &inverse, TRUE)
            }
            Op::BvAdd => self.add_bits(&a[0], &a[1], FALSE),
            Op::BvSub => {
                let inverse: Vec<i32> = a[1].iter().map(|l| -l).collect();
                self.add_bits(&a[0], &inverse, TRUE)
            }
            Op::BvMul => {
                let mut out = vec![FALSE; w];
                for i in 0..w {
                    let b = a[1][i];
                    if b == FALSE {
                        continue;
                    }
                    let mut row = Vec::with_capacity(w);
                    for j in 0..w {
                        row.push(if j < i {
                            FALSE
                        } else {
                            self.and_gate(b, a[0][j - i])
                        });
                    }
                    out = self.add_bits(&out, &row, FALSE);
                }
                out
            }
            Op::BvShl | Op::BvLshr | Op::BvAshr => self.shift_bits(&a[0], &a[1], &term.op),
            Op::BvUlt => vec![self.less_bits(&a[0], &a[1])],
            Op::BvSlt => {
                // As signed numbers, the top bit counts below zero: flip it and compare unsigned.
                let (mut x, mut y) = (a[0].clone(), a[1].clone());
                let n = x.len();
                x[n - 1] = -x[n - 1];
                y[n - 1] = -y[n - 1];
                vec![self.less_bits(&x, &y)]
            }
            Op::Concat => {
                let mut v = a[1].clone();
                v.extend_from_slice(&a[0]);
                v
            }
            Op::Extract { hi, lo } => a[0][*lo as usize..=*hi as usize].to_vec(),
            Op::ZeroExtend(k) => {
                let mut v = a[0].clone();
                v.extend(std::iter::repeat_n(FALSE, *k as usize));
                v
            }
            Op::SignExtend(k) => {
                let mut v = a[0].clone();
                let top = *v.last().unwrap();
                v.extend(std::iter::repeat_n(top, *k as usize));
                v
            }
            Op::Repeat(k) => a[0].repeat(*k as usize),
            Op::RotateLeft(k) => (0..w).map(|i| a[0][(i + w - *k as usize) % w]).collect(),
            Op::RotateRight(k) => (0..w).map(|i| a[0][(i + *k as usize) % w]).collect(),
            Op::BvComp => vec![self.equal_bits(&a[0], &a[1])],
            Op::Num(_)
            | Op::Add
            | Op::Neg
            | Op::Mul
            | Op::Prod
            | Op::Mod
            | Op::Div
            | Op::Le
            | Op::Lt
            | Op::Function { .. }
            | Op::Apply(_) => {
                unreachable!("an Int term or comparison returned above")
            }
        };
        self.memo[t] = Some(out.clone());
        out
    }
}

/// Reads the answer of `get-value`: `((name value) ...)`, with values such as `#x2a`, `#b101`,
/// `true`, `false`, `42` and `(- 42)`.
/// A value of `get-value` for an application of a function is in `application_values`, not here.
pub fn parse_values(text: &str) -> Result<Model, String> {
    let mut model = Model::new();
    for (term, value) in value_pairs(text)? {
        if let Sexp::Atom(name) = term {
            model.insert(name.to_string(), value);
        }
    }
    Ok(model)
}

/// The values of the applications of functions in the answer of `get-value`, in order.
fn application_values(text: &str) -> Result<Vec<Value>, String> {
    Ok(value_pairs(text)?
        .into_iter()
        .filter(|(term, _)| matches!(term, Sexp::List(_)))
        .map(|(_, value)| value)
        .collect())
}

/// The terms and the values of the answer of `get-value`, in order.
fn value_pairs(text: &str) -> Result<Vec<(Sexp<'_>, Value)>, String> {
    let mut out = Vec::new();
    for s in parse_sexps(text)? {
        let Sexp::List(pairs) = s else {
            return Err("expected ((name value) ...)".into());
        };
        for p in pairs {
            let Sexp::List(mut pair) = p else {
                return Err("expected (name value)".into());
            };
            if pair.len() != 2 {
                return Err("expected (name value)".into());
            }
            let value = match &pair[1] {
                Sexp::List(minus) => match minus.as_slice() {
                    [Sexp::Atom("-"), Sexp::Atom(digits)] => Value::Int(-natural(digits)?),
                    _ => return Err("expected a value".into()),
                },
                Sexp::Atom("true") => Value::Bits(vec![true]),
                Sexp::Atom("false") => Value::Bits(vec![false]),
                Sexp::Atom(a) if a.starts_with('#') => Value::Bits(literal_bits(a)?),
                Sexp::Atom(digits) => Value::Int(natural(digits)?),
            };
            out.push((pair.swap_remove(0), value));
        }
    }
    Ok(out)
}

/// The number of `digits`, decimal digits only.
fn natural(digits: &str) -> Result<BigInt, String> {
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("not a number: {digits}"));
    }
    Ok(digits.parse().expect("decimal digits are a number"))
}

/// Why vxc did not accept an answer of the solver.
#[derive(Debug, PartialEq, Eq)]
pub enum Rejected {
    /// The commands do not fit the subset of SMT-LIB that the checker reads.
    Query(String),
    /// The values do not fit the format of `get-value`, or a name has no value.
    Values(String),
    /// An assertion is false with the values of a `sat` answer.
    False,
    /// A lemma of the proof does not fit its text format.
    LemmaFormat(String),
    /// Lemma `id` of the proof does not follow from its certificate.
    Lemma { id: usize, error: LemmaError },
    /// The LRAT steps of the proof do not fit the LRAT text format.
    ProofFormat(lrat::FormatError),
    /// The LRAT steps do not show that the clauses of the assertions and the lemmas have no
    /// solution.
    Proof(lrat::CheckError),
}

/// Why a lemma does not follow from its certificate.
#[derive(Debug, PartialEq, Eq)]
pub enum LemmaError {
    /// The lemma does not have the next id. The lemmas follow the clauses of the assertions, in
    /// order.
    WrongId { expected: usize },
    /// A leaf names `literal`, whose variable is not an atom.
    NotAnAtom { literal: i32 },
    /// A leaf uses the bound of `literal`, but the lemma does not have the negation of `literal`.
    NotInLemma { literal: i32 },
    /// A leaf names the bound of node `node`, which is not a split on the path to the leaf.
    NotOnPath { node: usize },
    /// A split names variable `var`, which the simplex does not have.
    UnknownVariable { var: usize },
    /// The tree of certificates is not valid.
    Tree(farkas::TreeError),
    /// A product lemma names variable `var`, which is not the variable of a product.
    NotAProduct { var: usize },
    /// The literals of a product lemma are not `expected`, the clause of its form at its point.
    NotTheTangent { expected: Vec<i32> },
    /// The literals of an equality lemma are not `expected`, the clause of its form for its two
    /// products, swap and signs.
    NotTheEquality { expected: Vec<i32> },
    /// A congruence lemma names variable `var`, which is not the variable of an application.
    NotAnApplication { var: usize },
    /// A congruence lemma names the applications with the variables `p` and `q` of two functions.
    NotOneFunction { p: usize, q: usize },
    /// The literals of a congruence lemma are not `expected`, the clause of its form for its two
    /// applications.
    NotTheCongruence { expected: Vec<i32> },
}

/// A lemma of `get-proof`: a clause from the simplex, with the tree of certificates that shows
/// why it holds.
#[derive(Debug)]
struct Lemma {
    id: usize,
    clause: Vec<i32>,
    nodes: Vec<CertNode>,
}

/// A clause of `get-proof` after the clauses of the assertions.
#[derive(Debug)]
enum ProofLemma {
    /// `(lemma <id> <literals> <nodes>)`, a lemma of the simplex.
    Simplex(Lemma),
    /// `(product <id> <literals> (tangent <p> <s> <t> <form>))`: the product lemma of form `form`
    /// of the product with the variable `p` at the point `(s, t)`.
    Product {
        id: usize,
        clause: Vec<i32>,
        p: usize,
        s: BigInt,
        t: BigInt,
        form: u8,
    },
    /// `(product <id> <literals> (equal <p> <q> <w> <u> <v> <form>))`: the equality lemma of form
    /// `form` of the products with the variables `p` and `q`, with the swap `w` and the signs `u`
    /// and `v`.
    Equal {
        id: usize,
        clause: Vec<i32>,
        p: usize,
        q: usize,
        swap: bool,
        u: i32,
        v: i32,
        form: u8,
    },
    /// `(congruence <id> <literals> (apply <p> <q> <form>))`: the congruence lemma of form `form`
    /// of the applications with the variables `p` and `q`.
    Congruence {
        id: usize,
        clause: Vec<i32>,
        p: usize,
        q: usize,
        form: u8,
    },
}

impl ProofLemma {
    fn id(&self) -> usize {
        match self {
            ProofLemma::Simplex(l) => l.id,
            ProofLemma::Product { id, .. }
            | ProofLemma::Equal { id, .. }
            | ProofLemma::Congruence { id, .. } => *id,
        }
    }

    fn clause(&self) -> &[i32] {
        match self {
            ProofLemma::Simplex(l) => &l.clause,
            ProofLemma::Product { clause, .. }
            | ProofLemma::Equal { clause, .. }
            | ProofLemma::Congruence { clause, .. } => clause,
        }
    }
}

/// A node of the tree of a lemma, as `Session::write_lemma` writes it.
#[derive(Debug)]
enum CertNode {
    /// `(leaf (<weight> <bound>) ...)`.
    Leaf(Vec<(farkas::Rational, LeafBound)>),
    /// `(split <bound> int|cut <below> <above> (<coefficient> <variable>) ...)`, over the
    /// variables of the simplex.
    Split {
        bound: farkas::Rational,
        integer: bool,
        below: usize,
        above: usize,
        terms: Vec<(farkas::Rational, usize)>,
    },
}

/// A bound in a leaf.
#[derive(Debug)]
enum LeafBound {
    /// The bound of an atom: `terms <= bound` for a positive literal, and `terms >= bound + 1`
    /// for a negative one.
    Atom(i32),
    /// The bound that split node `n` adds on the path to the leaf.
    Split(usize),
}

/// Reads the number `-7`, `3` or `-1/2`.
fn parse_rational(s: &Sexp<'_>) -> Result<farkas::Rational, String> {
    let a = atom(s)?;
    let bad = || format!("not a number: {a}");
    let (num, den) = a.split_once('/').unwrap_or((a, "1"));
    let digits = num.strip_prefix('-').unwrap_or(num);
    if digits.is_empty()
        || !digits.bytes().all(|b| b.is_ascii_digit())
        || den.is_empty()
        || !den.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(bad());
    }
    let den: BigInt = den.parse().map_err(|_| bad())?;
    if den.is_zero() {
        return Err(bad());
    }
    Ok(farkas::Rational::new(num.parse().map_err(|_| bad())?, den))
}

fn parse_index(s: &Sexp<'_>) -> Result<usize, String> {
    let a = atom(s)?;
    a.parse::<usize>()
        .map_err(|_| format!("expected a number, not {a}"))
}

fn parse_literal(s: &Sexp<'_>) -> Result<i32, String> {
    let a = atom(s)?;
    match a.parse::<i32>() {
        Ok(l) if l != 0 && l != i32::MIN => Ok(l),
        _ => Err(format!("not a literal: {a}")),
    }
}

/// Reads an integer such as `-7`.
fn parse_integer(s: &Sexp<'_>) -> Result<BigInt, String> {
    let a = atom(s)?;
    let digits = a.strip_prefix('-').unwrap_or(a);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("not an integer: {a}"));
    }
    a.parse().map_err(|_| format!("not an integer: {a}"))
}

/// Reads one `(product <id> <literals> (tangent <p> <s> <t> <form>))`, or one
/// `(product <id> <literals> (equal <p> <q> <w> <u> <v> <form>))`.
fn parse_product(l: &[Sexp<'_>]) -> Result<ProofLemma, String> {
    let id = parse_index(l.get(1).ok_or("expected (product <id>")?)?;
    let mut clause = Vec::new();
    let mut i = 2;
    while let Some(lit @ Sexp::Atom(_)) = l.get(i) {
        clause.push(parse_literal(lit)?);
        i += 1;
    }
    let (Some(Sexp::List(t)), None) = (l.get(i), l.get(i + 1)) else {
        return Err(format!("product lemma {id} needs one (tangent or (equal"));
    };
    if let [Sexp::Atom("equal"), p, q, w, u, v, form] = t.as_slice() {
        let sign = |s: &Sexp<'_>| match atom(s)? {
            "1" => Ok(1),
            "-1" => Ok(-1),
            other => Err(format!("equality lemma {id}: no sign {other}")),
        };
        return Ok(ProofLemma::Equal {
            id,
            clause,
            p: parse_index(p)?,
            q: parse_index(q)?,
            swap: match atom(w)? {
                "0" => false,
                "1" => true,
                other => return Err(format!("equality lemma {id}: no swap {other}")),
            },
            u: sign(u)?,
            v: sign(v)?,
            form: match atom(form)? {
                "1" => 1,
                "2" => 2,
                other => return Err(format!("equality lemma {id}: no form {other}")),
            },
        });
    }
    let [Sexp::Atom("tangent"), p, s, t, form] = t.as_slice() else {
        return Err(format!(
            "product lemma {id}: expected (tangent <p> <s> <t> <form>)"
        ));
    };
    let form = match atom(form)? {
        "1" => 1,
        "2" => 2,
        "3" => 3,
        "4" => 4,
        other => return Err(format!("product lemma {id}: no form {other}")),
    };
    Ok(ProofLemma::Product {
        id,
        clause,
        p: parse_index(p)?,
        s: parse_integer(s)?,
        t: parse_integer(t)?,
        form,
    })
}

/// Reads one `(congruence <id> <literals> (apply <p> <q> <form>))`.
fn parse_congruence(l: &[Sexp<'_>]) -> Result<ProofLemma, String> {
    let id = parse_index(l.get(1).ok_or("expected (congruence <id>")?)?;
    let mut clause = Vec::new();
    let mut i = 2;
    while let Some(lit @ Sexp::Atom(_)) = l.get(i) {
        clause.push(parse_literal(lit)?);
        i += 1;
    }
    let (Some(Sexp::List(t)), None) = (l.get(i), l.get(i + 1)) else {
        return Err(format!("congruence lemma {id} needs one (apply"));
    };
    let [Sexp::Atom("apply"), p, q, form] = t.as_slice() else {
        return Err(format!(
            "congruence lemma {id}: expected (apply <p> <q> <form>)"
        ));
    };
    Ok(ProofLemma::Congruence {
        id,
        clause,
        p: parse_index(p)?,
        q: parse_index(q)?,
        form: match atom(form)? {
            "1" => 1,
            "2" => 2,
            other => return Err(format!("congruence lemma {id}: no form {other}")),
        },
    })
}

/// Reads one `(lemma <id> <literals> <nodes>)`, one `(product ...)` or one `(congruence ...)`.
fn parse_lemma(s: &Sexp<'_>) -> Result<ProofLemma, String> {
    let Sexp::List(l) = s else {
        return Err("expected (lemma".into());
    };
    if l.first() == Some(&Sexp::Atom("product")) {
        return parse_product(l);
    }
    if l.first() == Some(&Sexp::Atom("congruence")) {
        return parse_congruence(l);
    }
    if l.first() != Some(&Sexp::Atom("lemma")) || l.len() < 2 {
        return Err("expected (lemma <id>".into());
    }
    let id = parse_index(&l[1])?;
    let mut clause = Vec::new();
    let mut i = 2;
    while let Some(lit @ Sexp::Atom(_)) = l.get(i) {
        clause.push(parse_literal(lit)?);
        i += 1;
    }
    let mut nodes = Vec::new();
    for n in &l[i..] {
        let Sexp::List(n) = n else {
            return Err("expected a node of the tree".into());
        };
        nodes.push(match n.first() {
            Some(Sexp::Atom("leaf")) => {
                let mut entries = Vec::new();
                for e in &n[1..] {
                    let Sexp::List(e) = e else {
                        return Err("expected (<weight> <bound>)".into());
                    };
                    let bound = match e.as_slice() {
                        [_, lit] => LeafBound::Atom(parse_literal(lit)?),
                        [_, Sexp::Atom("split"), node] => LeafBound::Split(parse_index(node)?),
                        _ => return Err("expected (<weight> <bound>)".into()),
                    };
                    entries.push((parse_rational(&e[0])?, bound));
                }
                CertNode::Leaf(entries)
            }
            Some(Sexp::Atom("split")) if n.len() >= 5 => {
                let integer = match atom(&n[2])? {
                    "int" => true,
                    "cut" => false,
                    other => return Err(format!("expected int or cut, not {other}")),
                };
                let mut terms = Vec::new();
                for t in &n[5..] {
                    let Sexp::List(t) = t else {
                        return Err("expected (<coefficient> <variable>)".into());
                    };
                    let [c, v] = t.as_slice() else {
                        return Err("expected (<coefficient> <variable>)".into());
                    };
                    terms.push((parse_rational(c)?, parse_index(v)?));
                }
                CertNode::Split {
                    bound: parse_rational(&n[1])?,
                    integer,
                    below: parse_index(&n[3])?,
                    above: parse_index(&n[4])?,
                    terms,
                }
            }
            _ => return Err("expected (leaf or (split".into()),
        });
    }
    if nodes.is_empty() {
        return Err(format!("lemma {id} has no certificate"));
    }
    Ok(ProofLemma::Simplex(Lemma { id, clause, nodes }))
}

/// Splits the text of `get-proof` into its lemmas and the LRAT steps after them.
fn parse_lemmas(proof: &str) -> Result<(Vec<ProofLemma>, &str), String> {
    let mut lemmas = Vec::new();
    let mut rest = proof.trim_start();
    while rest.starts_with('(') {
        let mut depth = 0;
        let mut end = None;
        for (i, b) in rest.bytes().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let end = end.ok_or("a lemma does not end")?;
        let lemma = parse_sexps(&rest[..end])?;
        lemmas.push(parse_lemma(&lemma[0])?);
        rest = rest[end..].trim_start();
    }
    Ok((lemmas, rest))
}

/// A sum of integer variables, with fractions as coefficients.
fn fraction_terms(terms: &[(usize, BigInt)]) -> Vec<(usize, farkas::Rational)> {
    terms
        .iter()
        .map(|(v, c)| (*v, farkas::Rational::from_integer(c.clone())))
        .collect()
}

impl Blaster {
    /// The fact of the bound of `literal`: `terms <= bound` for an atom that is true, and
    /// `terms >= bound + 1` for one that is false.
    fn atom_fact(&self, literal: i32) -> Result<farkas::Fact, LemmaError> {
        let atom = self
            .atom_of
            .get(&literal.abs())
            .map(|&a| &self.atoms[a])
            .ok_or(LemmaError::NotAnAtom { literal })?;
        let bound = farkas::Rational::from_integer(atom.bound.clone());
        Ok(if literal > 0 {
            farkas::Fact {
                terms: fraction_terms(&atom.terms),
                relation: farkas::Relation::Le,
                bound,
            }
        } else {
            farkas::Fact {
                terms: fraction_terms(&atom.terms),
                relation: farkas::Relation::Ge,
                bound: bound + farkas::integer(1),
            }
        })
    }

    /// The sum `terms` over the variables of the simplex, with each row written as its sum over
    /// integer variables.
    fn expand(
        &self,
        terms: &[(farkas::Rational, usize)],
    ) -> Result<Vec<(usize, farkas::Rational)>, LemmaError> {
        let mut sum: std::collections::BTreeMap<usize, farkas::Rational> = Default::default();
        for (c, v) in terms {
            match self.lia.get(*v) {
                None => return Err(LemmaError::UnknownVariable { var: *v }),
                Some(None) => *sum.entry(*v).or_default() += c,
                Some(Some(row)) => {
                    for (x, a) in row {
                        *sum.entry(*x).or_default() +=
                            c * farkas::Rational::from_integer(a.clone());
                    }
                }
            }
        }
        Ok(sum.into_iter().filter(|(_, c)| !c.is_zero()).collect())
    }

    /// Checks that `lemma` holds: its tree shows that the bounds of the literals in its leaves have
    /// no integer solution, and the lemma has the negation of each of those literals.
    fn check_lemma(&self, lemma: &Lemma) -> Result<(), LemmaError> {
        let n = lemma.nodes.len();
        // The path from the root to each leaf: the splits on it, root first, with the side of the
        // child on the path.
        let mut paths: Vec<Option<Vec<(usize, farkas::Side)>>> = vec![None; n];
        let mut reached = vec![false; n];
        reached[0] = true;
        let mut stack = vec![(0, Vec::new())];
        while let Some((node, path)) = stack.pop() {
            match &lemma.nodes[node] {
                CertNode::Leaf(_) => paths[node] = Some(path),
                CertNode::Split { below, above, .. } => {
                    for (child, side) in
                        [(*below, farkas::Side::Upper), (*above, farkas::Side::Lower)]
                    {
                        if child >= n || reached[child] {
                            return Err(LemmaError::Tree(farkas::TreeError::NotATree { node }));
                        }
                        reached[child] = true;
                        let mut p = path.clone();
                        p.push((node, side));
                        stack.push((child, p));
                    }
                }
            }
        }
        // The facts are the bounds of the literals in the leaves, in the order of the leaves.
        let mut facts = Vec::new();
        let mut fact_of: FxHashMap<i32, usize> = FxHashMap::default();
        for (node, path) in lemma.nodes.iter().zip(&paths) {
            let (CertNode::Leaf(entries), Some(_)) = (node, path) else {
                continue;
            };
            for (_, bound) in entries {
                if let LeafBound::Atom(literal) = *bound {
                    if !lemma.clause.contains(&-literal) {
                        return Err(LemmaError::NotInLemma { literal });
                    }
                    if let std::collections::hash_map::Entry::Vacant(e) = fact_of.entry(literal) {
                        e.insert(facts.len());
                        facts.push(self.atom_fact(literal)?);
                    }
                }
            }
        }
        let mut tree = Vec::with_capacity(n);
        for (node, path) in lemma.nodes.iter().zip(&paths) {
            tree.push(match (node, path) {
                (
                    CertNode::Split {
                        bound,
                        integer,
                        below,
                        above,
                        terms,
                    },
                    _,
                ) => farkas::Node::Split {
                    terms: self.expand(terms)?,
                    bound: bound.clone(),
                    integer: *integer,
                    below: *below,
                    above: *above,
                },
                // A leaf that the root does not reach is not part of the proof.
                (CertNode::Leaf(_), None) => farkas::Node::Leaf(Vec::new()),
                (CertNode::Leaf(entries), Some(path)) => {
                    let mut certificate = Vec::new();
                    for (weight, bound) in entries {
                        let (fact, side) = match *bound {
                            LeafBound::Atom(literal) => (
                                fact_of[&literal],
                                if literal > 0 {
                                    farkas::Side::Upper
                                } else {
                                    farkas::Side::Lower
                                },
                            ),
                            LeafBound::Split(s) => {
                                let at = path
                                    .iter()
                                    .position(|&(split, _)| split == s)
                                    .ok_or(LemmaError::NotOnPath { node: s })?;
                                (facts.len() + at, path[at].1)
                            }
                        };
                        certificate.push(farkas::Entry {
                            fact,
                            side,
                            weight: weight.clone(),
                        });
                    }
                    farkas::Node::Leaf(certificate)
                }
            });
        }
        let integer: Vec<bool> = self.lia.iter().map(Option::is_none).collect();
        farkas::check_tree(&facts, &integer, &tree).map_err(LemmaError::Tree)
    }
}

/// Checks a `sat` answer: each assertion in scope after `commands` holds with the values of
/// `get_value`, the answer of a `get-value` of every name in scope.
pub fn check_sat(commands: &str, get_value: &str) -> Result<(), Rejected> {
    Query::parse(commands)
        .map_err(Rejected::Query)?
        .check_values(get_value)
}

/// Checks an `unsat` answer: `proof`, the LRAT steps of `get-proof`, shows that the clauses of the
/// assertions in scope after `commands` have no solution.
pub fn check_unsat(commands: &str, proof: &str) -> Result<(), Rejected> {
    Query::parse(commands)
        .map_err(Rejected::Query)?
        .check_proof(proof)
}

impl Query {
    /// Checks a `sat` answer of this query: each assertion holds with the values of `get_value`,
    /// the answer of a `get-value` of the terms of `value_terms`. Two applications of one function
    /// with equal arguments need equal values.
    pub fn check_values(&self, get_value: &str) -> Result<(), Rejected> {
        let model = parse_values(get_value).map_err(Rejected::Values)?;
        let applied = application_values(get_value).map_err(Rejected::Values)?;
        let mut memo = Memo::new(self.terms.len());
        let holds = self
            .apply_values(&applied, &model, &mut memo)
            .and_then(|()| self.holds_with(&model, &mut memo));
        match holds {
            Ok(true) => Ok(()),
            Ok(false) => Err(Rejected::False),
            Err(e) => Err(Rejected::Values(e)),
        }
    }

    /// Checks an `unsat` answer of this query with `proof`, the text of `get-proof`:
    ///
    /// - Each lemma of the simplex follows from its tree of certificates.
    /// - Each product lemma is the clause of its form at its point.
    /// - The LRAT steps after the lemmas show that the clauses of the assertions and the lemmas
    ///   have no solution. The lemmas are input clauses, after the clauses of the assertions.
    pub fn check_proof(&self, proof: &str) -> Result<(), Rejected> {
        let (lemmas, steps) = parse_lemmas(proof).map_err(Rejected::LemmaFormat)?;
        let steps = lrat::parse_lrat(steps).map_err(Rejected::ProofFormat)?;
        let mut b = self.translate();
        let mut clauses = b.clauses.clone();
        for lemma in &lemmas {
            let error = if lemma.id() != clauses.len() + 1 {
                Some(LemmaError::WrongId {
                    expected: clauses.len() + 1,
                })
            } else {
                match lemma {
                    ProofLemma::Simplex(l) => b.check_lemma(l).err(),
                    ProofLemma::Product {
                        clause,
                        p,
                        s,
                        t,
                        form,
                        ..
                    } => match b.tangent_clause(*p, s, t, *form) {
                        Ok(expected) if expected == *clause => None,
                        Ok(expected) => Some(LemmaError::NotTheTangent { expected }),
                        Err(e) => Some(e),
                    },
                    ProofLemma::Equal {
                        clause,
                        p,
                        q,
                        swap,
                        u,
                        v,
                        form,
                        ..
                    } => match b.equal_clause(*p, *q, *swap, *u, *v, *form) {
                        Ok(expected) if expected == *clause => None,
                        Ok(expected) => Some(LemmaError::NotTheEquality { expected }),
                        Err(e) => Some(e),
                    },
                    ProofLemma::Congruence {
                        clause, p, q, form, ..
                    } => match b.congruence_clause(*p, *q, *form) {
                        Ok(expected) if expected == *clause => None,
                        Ok(expected) => Some(LemmaError::NotTheCongruence { expected }),
                        Err(e) => Some(e),
                    },
                }
            };
            if let Some(error) = error {
                return Err(Rejected::Lemma {
                    id: lemma.id(),
                    error,
                });
            }
            clauses.push(lemma.clause().to_vec());
        }
        lrat::check(&clauses, &steps).map_err(Rejected::Proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(n: u64, w: usize) -> Vec<bool> {
        (0..w).map(|i| (n >> i) & 1 == 1).collect()
    }

    #[test]
    fn the_clauses_follow_the_rules_of_std_algo_smt() {
        // Variable 1 is true, `a` and `b` get 2 and 3 when the bit-blaster meets them, the AND
        // gate of `a` and `b` gets 4, and `c` gets 5. The assertion is one clause of its two
        // disjuncts, after the three clauses of the gate.
        let q = Query::parse(
            "(declare-const b Bool)\n(declare-const a Bool)\n(declare-const c Bool)\n\
             (assert (or (and a b) c))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![
                vec![1],
                vec![-4, 2],
                vec![-4, 3],
                vec![4, -2, -3],
                vec![4, 5]
            ]
        );
        // `(not (= x #b101))` is one clause, with a literal for each bit of `x`. `(=> p (not (and q
        // p)))` is the clause `-p -q -p`, and `(not (not r))` the clause `r`.
        let q = Query::parse(
            "(declare-const x (_ BitVec 3))\n(declare-const p Bool)\n(declare-const q Bool)\n\
             (declare-const r Bool)\n(assert (not (= x #b101)))\n\
             (assert (=> p (not (and q p))))\n(assert (not (not r)))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![vec![1], vec![-2, 3, -4], vec![-5, -6, -5], vec![7]]
        );
        // `(= x #b10)`, `p`, `(not q)` and `(= #b1 y)` fix their names, and add no clause. The bits
        // of `x` are then constants, so `x < 3` is true. `(= x #b01)` does not fix `x` again, and
        // it is false. Both disjuncts of `(or q (= y #b0))` are false too.
        let q = Query::parse(
            "(declare-const x (_ BitVec 2))\n(declare-const p Bool)\n(declare-const q Bool)\n\
             (declare-const y (_ BitVec 1))\n(assert (and (= x #b10) p))\n(assert (not q))\n\
             (assert (= #b1 y))\n(assert (bvult x #b11))\n(assert (= x #b01))\n\
             (assert (or q (= y #b0)))\n",
        )
        .unwrap();
        assert_eq!(q.clauses(), vec![vec![1], vec![1], vec![-1], vec![-1, -1]]);
        // Equal inputs share one gate. A constant input needs no gate. `(or a false)` is `a`, but
        // it is not a name, so it fixes nothing.
        let q = Query::parse(
            "(declare-const a Bool)\n(declare-const b Bool)\n\
             (assert (xor b a))\n(assert (xor (not a) b))\n(assert (or a false))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![
                vec![1],
                vec![-4, 2, 3],
                vec![-4, -2, -3],
                vec![4, -2, 3],
                vec![4, 2, -3],
                vec![4],
                vec![-4],
                vec![3, -1],
            ]
        );
    }

    #[test]
    fn the_clauses_of_a_shift_follow_the_rules_of_std_algo_smt() {
        // `x` gets 2 and 3, and `s` gets 4 and 5. In 2 bits there is one stage, by 1 when `s_0`
        // is set: bit 0 is the `ite` gate of 4, false and 2, which is the AND gate 6 of -4 and 2.
        // Bit 1 is the `ite` gate of 4, 2 and 3: the AND gates 7 and 8 and the OR gate -9. `big`
        // is `s_1`, so the result is the AND gates 10 and 11 of -5 with 6 and -9. The equality
        // with #b10 is the AND gate 12 of -10 and 11, and the assertion is the clause `12`.
        let q = Query::parse(
            "(declare-const x (_ BitVec 2))\n(declare-const s (_ BitVec 2))\n\
             (assert (= (bvshl x s) #b10))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![
                vec![1],
                vec![-6, -4],
                vec![-6, 2],
                vec![6, 4, -2],
                vec![-7, 2],
                vec![-7, 4],
                vec![7, -2, -4],
                vec![-8, -4],
                vec![-8, 3],
                vec![8, 4, -3],
                vec![-9, -8],
                vec![-9, -7],
                vec![9, 8, 7],
                vec![-10, -5],
                vec![-10, 6],
                vec![10, 5, -6],
                vec![-11, -9],
                vec![-11, -5],
                vec![11, 9, 5],
                vec![-12, -10],
                vec![-12, 11],
                vec![12, 10, -11],
                vec![12],
            ]
        );
    }

    #[test]
    fn a_stored_proof_of_a_shift_fails_after_the_count_changes() {
        // `s` is 0 or 1, so `x` shifted left by `s + 1` has a 0 in bit 0, and it is not 1. The proof
        // is the one that std::algo::smt gave for this query.
        let query = "(declare-const x (_ BitVec 4))\n(declare-const s (_ BitVec 4))\n\
                     (assert (bvult s #x2))\n(assert (= (bvshl x (bvadd s #x1)) #x1))\n";
        let proof = "\
        106 -5 0 8 5 0\n\
        107 6 0 8 6 0\n\
        108 -4 0 107 2 0\n\
        109 -3 0 107 3 0\n\
        110 -12 2 0 109 9 0\n\
        111 12 -2 0 109 11 0\n\
        112 -13 0 109 14 0\n\
        113 -14 0 108 112 16 0\n\
        114 -15 0 108 20 0\n\
        115 -16 0 106 114 23 0\n\
        116 35 0 115 113 83 0\n\
        117 36 -27 0 116 86 0\n\
        118 37 -28 0 116 89 0\n\
        119 38 31 0 116 92 0\n\
        120 39 34 0 116 95 0\n\
        121 -39 0 105 102 0\n\
        122 41 0 105 103 0\n\
        123 34 0 121 120 0\n\
        124 -38 0 122 99 0\n\
        125 40 0 122 100 0\n\
        126 -33 0 123 78 0\n\
        127 -32 0 123 79 0\n\
        128 31 0 124 119 0\n\
        129 -37 0 125 96 0\n\
        130 36 0 125 97 0\n\
        131 -30 0 128 69 0\n\
        132 -29 0 128 70 0\n\
        133 -28 0 129 118 0\n\
        134 27 0 130 84 0\n\
        135 -12 0 134 57 0\n\
        136 17 0 134 58 0\n\
        137 -2 0 135 111 0\n\
        138 26 0 135 126 77 0\n\
        139 23 0 135 131 68 0\n\
        140 20 0 135 133 62 0\n\
        141 0 137 136 27 0\n\
";
        assert_eq!(check_unsat(query, proof), Ok(()));
        // A shift by `s` keeps bit 0 when `s` is 0, so `x = 1` and `s = 0` make the query true.
        let sat = query.replace("(bvadd s #x1)", "(bvadd s #x0)");
        assert!(
            matches!(check_unsat(&sat, proof), Err(Rejected::Proof(_))),
            "a proof passed for a query that has a model"
        );
        // A shift by `s + 2` also gives no model, but its clauses differ, so this proof is not its
        // proof.
        let other = query.replace("(bvadd s #x1)", "(bvadd s #x2)");
        assert!(
            matches!(check_unsat(&other, proof), Err(Rejected::Proof(_))),
            "the proof of one query passed for another"
        );
    }

    #[test]
    fn a_proof_passes_for_its_own_clauses_only() {
        // Clauses: 1 is `1`, 2 is `2 2` (a or a), 3 is `-2` (not (or a a)). `(or a a)` is `a`, but
        // it is not a name, so it fixes nothing.
        let q = "(declare-const a Bool)\n(assert (or a a))\n(assert (not (or a a)))\n";
        assert_eq!(check_unsat(q, "4 0 2 3 0\n"), Ok(()));
        // With `a` asserted once, clause 3 does not exist.
        assert_eq!(
            check_unsat("(declare-const a Bool)\n(assert (or a a))\n", "4 0 2 3 0\n"),
            Err(Rejected::Proof(lrat::CheckError::UnknownHint {
                id: 4,
                hint: 3
            }))
        );
        // `pop` removes the second assertion before the proof is checked.
        assert_eq!(
            check_unsat(
                "(declare-const a Bool)\n(assert (or a a))\n(push 1)\n\
                 (assert (not (or a a)))\n(pop 1)\n",
                "4 0 2 3 0\n"
            ),
            Err(Rejected::Proof(lrat::CheckError::UnknownHint {
                id: 4,
                hint: 3
            }))
        );
    }

    #[test]
    fn each_operator_has_its_smt_lib_value() {
        let q = Query::parse(
            "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n\
             (declare-const z (_ BitVec 6))\n",
        )
        .unwrap();
        let mut model = Model::new();
        model.insert("x".into(), Value::Bits(bits(0x0f, 8)));
        model.insert("y".into(), Value::Bits(bits(0x3c, 8)));
        model.insert("z".into(), Value::Bits(bits(0b110110, 6)));
        let cases: &[(&str, u64, usize)] = &[
            ("(bvnot x)", 0xf0, 8),
            ("(bvand x y)", 0x0c, 8),
            ("(bvor x y)", 0x3f, 8),
            ("(bvxor x y)", 0x33, 8),
            ("(bvnand x y)", 0xf3, 8),
            ("(bvnor x y)", 0xc0, 8),
            ("(bvxnor x y)", 0xcc, 8),
            ("(bvneg x)", 0xf1, 8),
            ("(bvadd x y #xf0)", 0x3b, 8),
            ("(bvsub x y)", 0xd3, 8),
            ("(bvmul x y)", 0x84, 8),
            ("(concat z x)", 0b11011000001111, 14),
            ("((_ extract 5 2) z)", 0xd, 4),
            ("((_ extract 3 1) z)", 0b011, 3),
            ("((_ zero_extend 3) z)", 0b000110110, 9),
            ("((_ sign_extend 3) z)", 0b111110110, 9),
            ("((_ repeat 2) z)", 0xdb6, 12),
            ("((_ rotate_left 1) z)", 0b101101, 6),
            ("((_ rotate_right 8) z)", 0b101101, 6),
            ("(bvcomp x x)", 1, 1),
            ("(ite (bvult x y) y x)", 0x3c, 8),
            ("(bvadd x (_ bv300 8))", 0x3b, 8),
            ("(bvshl x #x04)", 0xf0, 8),
            ("(bvlshr y #x02)", 0x0f, 8),
            ("(bvlshr (bvnot x) #x02)", 0x3c, 8),
            ("(bvashr (bvnot x) #x02)", 0xfc, 8),
            ("(bvashr y #x02)", 0x0f, 8),
            // A count of the width or more moves every bit out.
            ("(bvshl x #x08)", 0x00, 8),
            ("(bvlshr (bvnot x) #x09)", 0x00, 8),
            ("(bvashr (bvnot x) #xff)", 0xff, 8),
            ("(bvashr x #xff)", 0x00, 8),
            // A width that is not a power of two: z is 0b110110.
            ("(bvshl z #b000011)", 0b110000, 6),
            ("(bvlshr z #b000101)", 0b000001, 6),
            ("(bvashr z #b000101)", 0b111111, 6),
            ("(bvashr z #b000110)", 0b111111, 6),
            ("(bvlshr z #b000110)", 0b000000, 6),
        ];
        for (term, value, w) in cases {
            let mut q2 = Query::parse("").unwrap();
            q2.terms = q.terms.clone();
            q2.names = q.names.clone();
            let mut symbols: FxHashMap<&str, usize> =
                q.names.iter().map(|(n, t)| (n.as_str(), *t)).collect();
            let t = q2
                .term(&parse_sexps(term).unwrap()[0], &mut symbols)
                .unwrap();
            let mut memo = Memo::new(q2.terms.len());
            assert_eq!(
                q2.eval(t, &model, &mut memo).unwrap(),
                bits(*value, *w),
                "{term}"
            );
        }
        // 0x3c is 60 as an unsigned and as a signed number. 0xf0 is 240 unsigned and -16 signed.
        let comparisons: &[(&str, bool)] = &[
            ("(bvult y (bvnot x))", true),
            ("(bvule (bvnot x) y)", false),
            ("(bvugt (bvnot x) y)", true),
            ("(bvuge y (bvnot x))", false),
            ("(bvslt y (bvnot x))", false),
            ("(bvsle (bvnot x) y)", true),
            ("(bvsgt (bvnot x) y)", false),
            ("(bvsge y (bvnot x))", true),
            ("(=> false true false)", true),
            ("(xor true (= x #x0f) false)", false),
            ("(distinct x y (bvnot x))", true),
            ("(= x #x0f (bvnot #xf0))", true),
            ("(or (= x #x0f))", true),
            ("(and (= x y))", false),
            ("(let ((x #x07) (c x)) (and (= x #x07) (= c #x0f)))", true),
        ];
        for (term, value) in comparisons {
            let text = format!(
                "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n\
                 (declare-const z (_ BitVec 6))\n(assert {term})\n"
            );
            assert_eq!(
                Query::parse(&text).unwrap().holds(&model),
                Ok(*value),
                "{term}"
            );
        }
    }

    #[test]
    fn a_model_that_breaks_an_assertion_is_rejected() {
        let q = "(declare-const a (_ BitVec 4))\n(assert (= (bvmul a #x3) #x1))\n";
        assert_eq!(check_sat(q, "((a #xb))"), Ok(()));
        assert_eq!(check_sat(q, "((a #xa))"), Err(Rejected::False));
        assert!(matches!(
            check_sat(q, "((b #xb))"),
            Err(Rejected::Values(_))
        ));
        assert!(matches!(check_sat(q, "((a #b1011))"), Ok(())));
        assert!(matches!(
            check_sat(q, "((a #x0b))"),
            Err(Rejected::Values(_))
        ));
    }

    #[test]
    fn a_model_of_ints_is_checked_with_the_smt_lib_meaning_of_each_operator() {
        let q = "(declare-const x Int)\n(declare-const y Int)\n(assert (<= 0 x 10))\n\
                 (assert (= (+ x (* 2 y)) 7))\n(assert (= (mod x 3) 1))\n(assert (> y (- 5)))\n";
        assert_eq!(check_sat(q, "((x 1) (y 3))"), Ok(()));
        assert_eq!(check_sat(q, "((x 7) (y 0))"), Ok(()));
        assert_eq!(check_sat(q, "((x 4) (y 3))"), Err(Rejected::False));
        assert_eq!(check_sat(q, "((x (- 5)) (y 6))"), Err(Rejected::False));
        // SMT-LIB rounds `div` so that `mod` is never below 0, also for a divisor below 0.
        for (term, holds) in [
            ("(= (mod x 3) 1)", true),
            ("(= (div x 3) (- 1))", true),
            ("(= (mod x (- 3)) 1)", true),
            ("(= (div x (- 3)) 1)", true),
            ("(= (ite (< x 0) (- x) x) 2)", true),
            ("(= (ite (> x 0) x (- x)) 2)", true),
            ("(distinct x (- 2))", false),
            ("(>= x (- 2))", true),
            ("(< x (- 2))", false),
        ] {
            let q = format!("(declare-const x Int)\n(assert {term})\n");
            let want = if holds { Ok(()) } else { Err(Rejected::False) };
            assert_eq!(check_sat(&q, "((x (- 2)))"), want, "{term}");
        }
        // A product of two names, and `mod` and `div` by a name, as in QF_NIA. With `x = -2` and
        // `y = -3`, `x * y` is 6, and `-2 = -3 * 1 + 1`.
        for (term, holds) in [
            ("(= (* x y) 6)", true),
            ("(= (* x y x) (- 12))", true),
            ("(= (* x y) (- 6))", false),
            ("(= (mod x y) 1)", true),
            ("(= (div x y) 1)", true),
            ("(= (mod y x) 1)", true),
            ("(= (div y x) 2)", true),
            ("(= (div y x) 1)", false),
        ] {
            let q = format!(
                "(set-logic QF_NIA)\n(declare-const x Int)\n(declare-const y Int)\n\
                 (assert {term})\n"
            );
            let want = if holds { Ok(()) } else { Err(Rejected::False) };
            assert_eq!(check_sat(&q, "((x (- 2)) (y (- 3)))"), want, "{term}");
        }
        let q = "(declare-const x Int)\n(assert (= (mod x 0) 1))\n";
        assert!(matches!(check_sat(q, "((x 1))"), Err(Rejected::Values(_))));
        let q = "(declare-const x Int)\n(declare-const y Int)\n(assert (= (div x y) 1))\n";
        assert!(matches!(
            check_sat(q, "((x 1) (y 0))"),
            Err(Rejected::Values(_))
        ));
        let q = "(declare-const x Int)\n(assert (<= x 1))\n";
        for values in ["((x #x1))", "((x -1))", "((x (- (- 1))))", "((y 1))"] {
            assert!(
                matches!(check_sat(q, values), Err(Rejected::Values(_))),
                "{values}"
            );
        }
        assert_eq!(
            check_sat(q, "((x 100000000000000000000000))"),
            Err(Rejected::False)
        );
    }

    #[test]
    fn commands_outside_the_subset_are_reported() {
        for (text, why) in [
            ("(assert (bvudiv a a))", "unknown name a"),
            (
                "(declare-const a (_ BitVec 4))\n(assert (bvudiv a a))",
                "unknown operator bvudiv",
            ),
            (
                "(declare-const a Bool)\n(declare-const a Bool)",
                "already declared: a",
            ),
            ("(pop 1)", "pop of more scopes than push made"),
            ("(assert (or))", "wrong number of arguments"),
            (
                "(set-logic QF_LRA)",
                "only the logics QF_BV, QF_LIA, QF_NIA, QF_UFLIA and QF_UFNIA are supported",
            ),
            (
                "(declare-fun f (Bool) Int)",
                "a function needs Int parameters",
            ),
            (
                "(declare-fun f (Int) Bool)",
                "a function needs an Int value",
            ),
            (
                "(declare-fun f (Int) Int)\n(assert (= f 1))",
                "a function needs arguments: f",
            ),
            (
                "(declare-fun f (Int) Int)\n(assert (= (f 1 2) 1))",
                "wrong number of arguments",
            ),
            (
                "(declare-fun f (Int) Int)\n(assert (= (f true) 1))",
                "an argument has the wrong sort",
            ),
            (
                "(declare-const x Int)\n(assert (bvult x x))",
                "an argument is an Int, not a bit-vector",
            ),
            (
                "(declare-const x Int)\n(assert (= x 12a))",
                "not an integer: 12a",
            ),
            ("(declare-const x Int)\n(assert (= x ||))", "unknown name "),
            (
                "(declare-const x Int)\n(assert (<= x true))",
                "an argument has the wrong sort",
            ),
            (
                "(declare-const a Bool)\n(assert (= a #b1))",
                "an argument has the wrong sort",
            ),
        ] {
            assert_eq!(Query::parse(text).unwrap_err(), why, "{text}");
        }
    }

    /// `3x + 5y = 1` in a box. It has no integer solution, and std::algo::smt gives `BOX_PROOF`
    /// for it. `x` and `y` are variables 0 and 1 of the simplex, and the row `3x + 5y` is
    /// variable 2.
    const BOX: &str = "(set-logic QF_LIA)\n(declare-const x Int)\n(declare-const y Int)\n\
                       (assert (= (+ (* 3 x) (* 5 y)) 1))\n(assert (<= 0 x 3))\n\
                       (assert (<= 0 y 3))\n";

    /// One lemma, clause 10, and the LRAT steps. Node 0 is a cut on `-y/2 - (3x + 5y)/2`, and
    /// node 2 an integer split on `x + 2y` at 0. Leaf 3 is below node 2, and leaf 4 above it.
    const BOX_PROOF: &str = "\
(lemma 10 5 -2 7 3
 (split -3/2 cut 1 2 (-1/2 1) (-1/2 2))
 (leaf (1 -5) (2 2) (10/3 split 0))
 (split 0 int 3 4 (1 0) (2 1))
 (leaf (1 -7) (1 -3) (3 split 2))
 (leaf (1 -5) (2 2) (5 split 2)))
11 -3 0 5 2 0
12 2 0 5 3 0
13 0 6 12 8 11 10 0
";

    /// `(mod x 3)` is 1 or 2, and 0. The proof of std::algo::smt has two lemmas.
    const MOD_ITE: &str = "(declare-const x Int)\n(declare-const p Bool)\n\
                           (assert (= (mod x 3) (ite p 1 2)))\n(assert (= (mod x 3) 0))\n";

    const MOD_ITE_PROOF: &str = "\
(lemma 20 15 -17 11
 (leaf (1 -15) (1 17) (1 -11)))
(lemma 21 15 -17 12
 (leaf (1 -15) (1 17) (1 -12)))
22 -15 0 15 12 0
23 14 0 15 13 0
24 18 -17 0 4 18 0
25 17 0 19 17 0
26 11 0 22 25 20 0
27 10 0 26 11 0
28 -12 0 27 9 0
29 0 22 25 28 21 0
";

    #[test]
    fn a_defined_name_gives_the_clauses_and_the_variables_of_its_term() {
        let translate = |asserts: &str| {
            let text = format!("(declare-const x Int)\n(declare-const y Int)\n{asserts}");
            let b = Query::parse(&text).unwrap().translate();
            (b.clauses, b.lia)
        };
        // `(= x (+ y 1))` defines `x`, so it adds no clause, and `x` has no variable.
        assert_eq!(
            translate("(assert (= x (+ y 1)))\n(assert (<= x 3))\n"),
            translate("(assert (<= (+ y 1) 3))\n")
        );
        // `(= y (- x 1))` would define `y` with a term that mentions `y` through `x`, so it stays
        // an assertion.
        assert_eq!(
            translate("(assert (= x (+ y 1)))\n(assert (= y (- x 1)))\n(assert (<= x 3))\n"),
            translate("(assert (= y (- (+ y 1) 1)))\n(assert (<= (+ y 1) 3))\n")
        );
        // `(= (+ y 1) x)` defines `x` too. A second equality of `x` stays an assertion.
        assert_eq!(
            translate("(assert (= (+ y 1) x))\n(assert (= x (* 2 y)))\n(assert (<= x 3))\n"),
            translate("(assert (= (+ y 1) (* 2 y)))\n(assert (<= (+ y 1) 3))\n")
        );
    }

    #[test]
    fn the_integer_clauses_follow_the_rules_of_std_algo_smt() {
        // The atom `3x + 5y <= 1` is variable 2, and `3x + 5y <= 0` is 3. `=` is their AND gate
        // 4, with its three clauses. `0 <= x` is the negation of the atom `x <= -1`, 5, and
        // `x <= 3` is the atom 6. `y` gets the atoms 7 and 8 in the same way.
        assert_eq!(
            Query::parse(BOX).unwrap().clauses(),
            vec![
                vec![1],
                vec![-4, -3],
                vec![-4, 2],
                vec![4, 3, -2],
                vec![4],
                vec![-5],
                vec![6],
                vec![-7],
                vec![8]
            ]
        );
        // The variables of the simplex are `x`, `y` and the row `3x + 5y`. A bound on `x` alone is
        // a bound on `x`, with no row.
        let big = |n: i32| BigInt::from(n);
        assert_eq!(
            Query::parse(BOX).unwrap().translate().lia,
            vec![None, None, Some(vec![(0, big(3)), (1, big(5))])]
        );
        // `(mod x 3)` adds `q` and `r`, and four unit clauses: the atoms `x - 3q - r <= 0` (2),
        // `x - 3q - r <= -1` (3), `r <= -1` (4) and `r <= 2` (5). Then `q` is 0 when `x` is from 0
        // to 2: the atoms `x <= -1` (6), `x <= 2` (7), `q <= 0` (8) and `q <= -1` (9). `(ite p 1
        // 2)` adds `v`, after `p` gets the variable 10. Its clauses use the atoms `v <= 1` (11),
        // `v <= 0` (12) and `v <= 2` (13). `=` is the AND gate 16 of `r - v <= 0` (14) and
        // `r - v <= -1` (15). The second `(mod x 3)` has the same `q` and `r`, and no more
        // clauses. `r = 0` is the AND gate 18 of the new atom `r <= 0` (17) and `r <= -1`.
        assert_eq!(
            Query::parse(MOD_ITE).unwrap().clauses(),
            vec![
                vec![1],
                vec![2],
                vec![-3],
                vec![-4],
                vec![5],
                vec![6, -7, 8],
                vec![6, -7, -9],
                vec![-10, 11],
                vec![-10, -12],
                vec![10, 13],
                vec![10, -11],
                vec![-16, -15],
                vec![-16, 14],
                vec![16, 15, -14],
                vec![16],
                vec![-18, -4],
                vec![-18, 17],
                vec![18, 4, -17],
                vec![18]
            ]
        );
        // `2x <= 5` is `x <= 2` after the division by the GCD 2, and `6 <= 4x` is `-x <= -2`,
        // the negation of `x <= 1`. So each pair of assertions shares one atom.
        let q = Query::parse(
            "(declare-const x Int)\n(assert (<= (* 2 x) 5))\n(assert (<= x 2))\n\
             (assert (<= 6 (* 4 x)))\n(assert (> x 1))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![vec![1], vec![2], vec![2], vec![-3], vec![-3]]
        );
        // An `ite` takes the literal of its condition before the sums of its branches. So `y` is
        // variable 0 of the simplex, and `y <= 0` is the Boolean variable 2. Then `(mod x 2)` adds
        // `x`, `q`, `r` and the row `x - 2q - r`, with the atoms 3 to 6, and the atoms 7 to 10 of
        // `q = 0` when `x` is 0 or 1. `v` is variable 5. Its clauses use the row `r - v`, variable
        // 6, as `v - r <= 0` is the negation of `r - v <= -1` (11).
        let q = Query::parse(
            "(declare-const x Int)\n(declare-const y Int)\n\
             (assert (= (ite (<= y 0) (mod x 2) 0) 1))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![
                vec![1],
                vec![3],
                vec![-4],
                vec![-5],
                vec![6],
                vec![7, -8, 9],
                vec![7, -8, -10],
                vec![-2, -11],
                vec![-2, 12],
                vec![2, 13],
                vec![2, -14],
                vec![-16, -13],
                vec![-16, 15],
                vec![16, 13, -15],
                vec![16]
            ]
        );
        assert_eq!(
            q.translate().lia,
            vec![
                None,
                None,
                None,
                None,
                Some(vec![(1, big(1)), (2, big(-2)), (3, big(-1))]),
                None,
                Some(vec![(3, big(1)), (5, big(-1))])
            ]
        );
    }

    #[test]
    fn the_clauses_of_products_follow_the_rules_of_std_algo_smt() {
        // `(* x y)` is the product `p`, variable 2 of the simplex. `p <= 6` (2) and `p <= 5` (3)
        // make the AND gate 4 of `=`.
        //
        // `(mod x y)` adds `q` (3) and `r` (4), and the product `p'` (5) of `y` and `q`. Then
        // `y <= -1` (5) and `y <= 0` (6) give the literals -5 for `y >= 0` and 6 for `y <= 0`.
        // Each of `x - p' - r <= 0` (7), `x - p' - r >= 0` (the negation of 8) and `r >= 0` (the
        // negation of 9) has a clause with each of the two. `r - y <= -1` is the negation of
        // `y - r <= 0` (10), and `r + y <= -1` is 11. Last, `r = 1` is the AND gate 14 of
        // `r <= 1` (12) and `r <= 0` (13).
        let q = Query::parse(
            "(set-logic QF_NIA)\n(declare-const x Int)\n(declare-const y Int)\n\
             (assert (= (* x y) 6))\n(assert (= (mod x y) 1))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![
                vec![1],
                vec![-4, -3],
                vec![-4, 2],
                vec![4, 3, -2],
                vec![4],
                vec![-5, 7],
                vec![6, 7],
                vec![-5, -8],
                vec![6, -8],
                vec![-5, -9],
                vec![6, -9],
                vec![6, -10],
                vec![-5, 11],
                vec![-14, -13],
                vec![-14, 12],
                vec![14, 13, -12],
                vec![14]
            ]
        );
        let big = |n: i32| BigInt::from(n);
        assert_eq!(
            q.translate().lia,
            vec![
                None,
                None,
                None,
                None,
                None,
                None,
                Some(vec![(0, big(1)), (4, big(-1)), (5, big(-1))]),
                Some(vec![(1, big(1)), (4, big(-1))]),
                Some(vec![(1, big(1)), (4, big(1))])
            ]
        );
        // A product with a side whose sum has no variables is linear. `(- x x)` is 0, so the
        // product is 0 and the assertion is false. A `mod` by such a sum is a `mod` by a constant,
        // with the variables `x`, `y`, `q`, `r` and the row `y - 3q - r`, and no product.
        let q = Query::parse(
            "(declare-const x Int)\n(declare-const y Int)\n\
             (assert (= (* (- x x) y) 1))\n(assert (= (mod y (+ x 3 (- x))) 1))\n",
        )
        .unwrap();
        assert_eq!(q.translate().lia.len(), 5);
        assert!(q.translate().products.is_empty());
        assert_eq!(q.clauses()[1], vec![-1]);
        // Two products of the same sums are one variable, in either order, and so are two `mod` of
        // the same sums. So each comparison is of a sum with itself, which is true with no atom.
        for term in [
            "(<= (* x y) (* x y))",
            "(<= (* x y) (* y x))",
            "(<= (* (+ y 1) x) (* x (+ y 1)))",
            "(= (mod x y) (mod x y))",
            "(= (div (+ x 1) y) (div (+ x 1) y))",
        ] {
            let q = Query::parse(&format!(
                "(declare-const x Int)\n(declare-const y Int)\n(assert {term})\n"
            ))
            .unwrap();
            assert_eq!(q.clauses().last(), Some(&vec![1]), "{term}");
            assert_eq!(q.translate().products.len(), 1, "{term}");
        }
    }

    #[test]
    fn constants_fold_as_the_solver_folds() {
        // Each assertion folds to `true` (clause 1) or `false` (clause -1). `div` and `mod` keep
        // the remainder from 0 to |k| - 1. `(<= 1 2 2)` is the AND of two comparisons, so it is
        // two conjuncts. An `ite` with a constant condition is its branch.
        let q = Query::parse(
            "(declare-const x Int)\n\
             (assert (= (div (- 7) 5) (- 2)))\n(assert (= (mod (- 7) 5) 3))\n\
             (assert (= (div 7 (- 5)) (- 1)))\n(assert (= (mod 7 (- 5)) 2))\n\
             (assert (< (* 2 3) (+ 1 5)))\n(assert (<= 1 2 2))\n\
             (assert (= (ite true 4 x) (- 8 4)))\n(assert (> (- 3) (- 2)))\n",
        )
        .unwrap();
        assert_eq!(
            q.clauses(),
            vec![
                vec![1],
                vec![1],
                vec![1],
                vec![1],
                vec![1],
                vec![-1],
                vec![1],
                vec![1],
                vec![1],
                vec![-1]
            ]
        );
        // The `ite` folds before the translation meets `x`, so `x` gets no variable of the
        // simplex.
        assert!(q.translate().lia.is_empty());
        // `(* 0 x)` has no term, so `0x >= 1` is false.
        let q = Query::parse("(declare-const x Int)\n(assert (>= (* 0 x) 1))\n").unwrap();
        assert_eq!(q.clauses(), vec![vec![1], vec![-1]]);
    }

    #[test]
    fn a_proof_with_lemmas_passes() {
        assert_eq!(check_unsat(BOX, BOX_PROOF), Ok(()));
        assert_eq!(check_unsat(MOD_ITE, MOD_ITE_PROOF), Ok(()));
        // A split on the row `3x + 5y` is a split on its sum: `-y/2 - (3x + 5y)/2` is
        // `-3x/2 - 3y`.
        assert_eq!(
            check_unsat(
                BOX,
                &BOX_PROOF.replace("(-1/2 1) (-1/2 2)", "(-3/2 0) (-3 1)")
            ),
            Ok(())
        );
    }

    /// The answer of the checker for `BOX_PROOF` with each `from` replaced by its `to`.
    fn box_with(changes: &[(&str, &str)]) -> Result<(), Rejected> {
        let mut proof = BOX_PROOF.to_string();
        for (from, to) in changes {
            assert!(proof.contains(from), "{from}");
            proof = proof.replacen(from, to, 1);
        }
        check_unsat(BOX, &proof)
    }

    fn lemma_10(error: LemmaError) -> Result<(), Rejected> {
        Err(Rejected::Lemma { id: 10, error })
    }

    #[test]
    fn each_wrong_lemma_is_rejected() {
        // The lemmas follow the clauses of the assertions, so the first is clause 10.
        assert_eq!(
            box_with(&[("(lemma 10", "(lemma 11")]),
            Err(Rejected::Lemma {
                id: 11,
                error: LemmaError::WrongId { expected: 10 }
            })
        );
        // Leaf 3 uses the bound of -3, so the lemma needs 3.
        assert_eq!(
            box_with(&[("(lemma 10 5 -2 7 3", "(lemma 10 5 -2 7")]),
            lemma_10(LemmaError::NotInLemma { literal: -3 })
        );
        // Variable 4 is the AND gate of `=`, not an atom.
        assert_eq!(
            box_with(&[
                ("(lemma 10 5 -2 7 3", "(lemma 10 5 -2 7 3 4"),
                ("(1 -3)", "(1 -4)")
            ]),
            lemma_10(LemmaError::NotAnAtom { literal: -4 })
        );
        // Leaf 1 is below node 0. Node 2 is not on its path.
        assert_eq!(
            box_with(&[("(10/3 split 0)", "(10/3 split 2)")]),
            lemma_10(LemmaError::NotOnPath { node: 2 })
        );
        // The simplex has the variables 0 to 2.
        assert_eq!(
            box_with(&[("(-1/2 2)", "(-1/2 9)")]),
            lemma_10(LemmaError::UnknownVariable { var: 9 })
        );
        // With the children of node 2 swapped, leaf 4 gets `x + 2y <= 0` for its `split 2`.
        assert_eq!(
            box_with(&[("(split 0 int 3 4", "(split 0 int 4 3")]),
            lemma_10(LemmaError::Tree(farkas::TreeError::Leaf {
                node: 4,
                error: farkas::CheckError::VariableLeft { var: 0 }
            }))
        );
        // A weight of 2 for `x + 2y <= 0` leaves `x` in the sum of leaf 3.
        assert_eq!(
            box_with(&[("(3 split 2)", "(2 split 2)")]),
            lemma_10(LemmaError::Tree(farkas::TreeError::Leaf {
                node: 3,
                error: farkas::CheckError::VariableLeft { var: 0 }
            }))
        );
        // A child of a split must be a node of the tree.
        assert_eq!(
            box_with(&[("(split 0 int 3 4", "(split 0 int 3 7")]),
            lemma_10(LemmaError::Tree(farkas::TreeError::NotATree { node: 2 }))
        );
    }

    /// `x >= 1`, `y >= 1` and `x * y < 1`, and the proof of std::algo::smt that no values fit.
    /// The atoms `x <= 0`, `y <= 0` and `p <= 0` are 2 to 4, and the product `p` is variable 2 of
    /// the simplex. The product lemmas 5 to 12 are the four forms at (0, 0) and at (1, 1).
    const PRODUCT: &str = "(set-logic QF_NIA)\n(declare-const x Int)\n(declare-const y Int)\n\
                           (assert (>= x 1))\n(assert (>= y 1))\n(assert (< (* x y) 1))\n";
    const PRODUCT_PROOF: &str = "(product 5 5 6 -7\n (tangent 2 0 0 1))\n\
                                 (product 6 2 3 8\n (tangent 2 1 1 1))\n\
                                 (product 7 -2 -3 -7\n (tangent 2 0 0 2))\n\
                                 (product 8 -9 -10 8\n (tangent 2 1 1 2))\n\
                                 (product 9 5 -3 4\n (tangent 2 0 0 3))\n\
                                 (product 10 2 -10 -11\n (tangent 2 1 1 3))\n\
                                 (product 11 -2 6 4\n (tangent 2 0 0 4))\n\
                                 (product 12 -9 3 -11\n (tangent 2 1 1 4))\n\
                                 (lemma 13 -8 9 10 -4\n (leaf (1 8) (1 -9) (1 -10) (1 4)))\n\
                                 (lemma 14 -8 9 3 -4\n (leaf (1 8) (1 -9) (1 -3) (1 4)))\n\
                                 (lemma 15 -8 2 3 -4\n (leaf (1 8) (1 -2) (1 -3) (1 4)))\n\
                                 16 8 0 2 3 6 0\n\
                                 17 -10 -11 0 2 10 0\n\
                                 18 -9 -11 0 3 12 0\n\
                                 19 9 10 0 16 4 13 0\n\
                                 20 9 0 16 3 4 14 0\n\
                                 21 -11 0 20 18 0\n\
                                 22 0 16 2 3 4 15 0\n";

    /// The answer of the checker for `PRODUCT_PROOF` with `from` replaced by `to`.
    fn product_with(from: &str, to: &str) -> Result<(), Rejected> {
        assert!(PRODUCT_PROOF.contains(from), "{from}");
        check_unsat(PRODUCT, &PRODUCT_PROOF.replacen(from, to, 1))
    }

    #[test]
    fn a_proof_with_product_lemmas_passes() {
        assert_eq!(check_unsat(PRODUCT, PRODUCT_PROOF), Ok(()));
    }

    #[test]
    fn each_wrong_product_lemma_is_rejected() {
        let lemma_6 = |error| Err(Rejected::Lemma { id: 6, error });
        // At (1, 1), form 1 is `(x <= 0) (y <= 0) (p - x - y >= -1)`. Its last literal is the
        // negation of the new atom `x + y - p <= 1`, 8. Lemma 6 must be that clause.
        assert_eq!(
            product_with("(product 6 2 3 8", "(product 6 2 3 -8"),
            lemma_6(LemmaError::NotTheTangent {
                expected: vec![2, 3, 8]
            })
        );
        // At (2, 1), form 1 needs the new atoms `x <= 1` (8) and `x + 2y - p <= 2` (9).
        assert_eq!(
            product_with("(tangent 2 1 1 1)", "(tangent 2 2 1 1)"),
            lemma_6(LemmaError::NotTheTangent {
                expected: vec![8, 3, 9]
            })
        );
        // Form 2 at (1, 1) is `(x >= 2) (y >= 2) (p - x - y >= -1)`.
        assert_eq!(
            product_with("(tangent 2 1 1 1)", "(tangent 2 1 1 2)"),
            lemma_6(LemmaError::NotTheTangent {
                expected: vec![-8, -9, 10]
            })
        );
        // Variable 1 of the simplex is `y`, not a product.
        assert_eq!(
            product_with("(tangent 2 1 1 1)", "(tangent 1 1 1 1)"),
            lemma_6(LemmaError::NotAProduct { var: 1 })
        );
        // The first lemma is clause 5, after the four clauses of the assertions.
        assert_eq!(
            product_with("(product 5 ", "(product 6 "),
            Err(Rejected::Lemma {
                id: 6,
                error: LemmaError::WrongId { expected: 5 }
            })
        );
        assert_eq!(
            product_with("(tangent 2 0 0 1)", "(tangent 2 0 0 5)"),
            Err(Rejected::LemmaFormat("product lemma 5: no form 5".into()))
        );
        // Without the product lemmas, the lemmas of the simplex do not have the next ids.
        let without = &PRODUCT_PROOF[PRODUCT_PROOF.find("(lemma 13").unwrap()..];
        assert_eq!(
            check_unsat(PRODUCT, without),
            Err(Rejected::Lemma {
                id: 13,
                error: LemmaError::WrongId { expected: 5 }
            })
        );
    }

    /// The proof of std::algo::smt for `PRODUCT` with `(* y x)`. The product keeps `y` as its first
    /// sum, so atom 5 is `y <= -1`, and lemma 9, form 3 at (0, 0), is `(y <= -1) (x >= 1) (p <= 0)`.
    const PRODUCT_Y_X_PROOF: &str = "(product 5 5 6 -7\n (tangent 2 0 0 1))\n\
                                     (product 6 3 2 8\n (tangent 2 1 1 1))\n\
                                     (product 7 -3 -2 -7\n (tangent 2 0 0 2))\n\
                                     (product 8 -9 -10 8\n (tangent 2 1 1 2))\n\
                                     (product 9 5 -2 4\n (tangent 2 0 0 3))\n\
                                     (product 10 3 -10 -11\n (tangent 2 1 1 3))\n\
                                     (product 11 -3 6 4\n (tangent 2 0 0 4))\n\
                                     (product 12 -9 2 -11\n (tangent 2 1 1 4))\n\
                                     (lemma 13 -8 10 9 -4\n (leaf (1 8) (1 -10) (1 -9) (1 4)))\n\
                                     (lemma 14 -8 2 9 -4\n (leaf (1 8) (1 -2) (1 -9) (1 4)))\n\
                                     (lemma 15 -8 2 3 -4\n (leaf (1 8) (1 -2) (1 -3) (1 4)))\n\
                                     16 8 0 3 2 6 0\n\
                                     17 -10 -11 0 3 10 0\n\
                                     18 -9 -11 0 2 12 0\n\
                                     19 10 9 0 16 4 13 0\n\
                                     20 9 0 16 2 4 14 0\n\
                                     21 -11 0 20 18 0\n\
                                     22 0 16 2 3 4 15 0\n";

    #[test]
    fn a_product_keeps_its_sums_in_the_order_of_the_query() {
        let query = PRODUCT.replace("(* x y)", "(* y x)");
        assert_eq!(check_unsat(&query, PRODUCT_Y_X_PROOF), Ok(()));
    }

    /// `x * y + v * x != 0`, where `v` is the `ite` of `y < 0` with `-y` in both branches, and the
    /// proof of std::algo::smt that no values fit. The product `x * y` is variable 2 of the
    /// simplex, and `v * x` is variable 5. Each equality lemma swaps the sums of variable 5, so
    /// its `D` is `x - x`, and the lemma leaves out its two literals. With `F` for `y - v` or
    /// `y + v`, lemmas 11 and 14 are `(F <= -1) (F >= 1) (p - q <= 0)` and
    /// `(F <= -1) (F >= 1) (p + q <= 0)`.
    const EQUAL: &str = "(set-logic QF_NIA)\n(declare-const x Int)\n(declare-const y Int)\n\
                         (assert (distinct (+ (* x y) (* (ite (< y 0) (- y) (- y)) x)) 0))\n";
    const EQUAL_PROOF: &str = "(lemma 10 -6 5\n (leaf (1 6) (1 -5)))\n\
                               (product 11 8 -9 10\n (equal 2 5 1 1 1 1))\n\
                               (product 12 8 -9 -11\n (equal 2 5 1 1 1 2))\n\
                               (lemma 13 -11 10\n (leaf (1 11) (1 -10)))\n\
                               (product 14 4 -3 5\n (equal 2 5 1 1 -1 1))\n\
                               (product 15 4 -3 -6\n (equal 2 5 1 1 -1 2))\n\
                               16 6 -5 0 9 8 0\n\
                               17 3 0 2 4 0\n\
                               18 -4 0 3 5 0\n\
                               19 5 0 18 17 14 0\n\
                               20 6 0 19 16 0\n\
                               21 0 18 20 17 15 0\n";

    /// The answer of the checker for `EQUAL_PROOF` with `from` replaced by `to`.
    fn equal_with(from: &str, to: &str) -> Result<(), Rejected> {
        assert!(EQUAL_PROOF.contains(from), "{from}");
        check_unsat(EQUAL, &EQUAL_PROOF.replacen(from, to, 1))
    }

    #[test]
    fn a_proof_with_equality_lemmas_of_two_products_passes() {
        assert_eq!(check_unsat(EQUAL, EQUAL_PROOF), Ok(()));
    }

    /// `f(x, 1) < f(y, 1)` when `x <= y` and `y <= x`, and the proof of std::algo::smt that no
    /// values fit. `x` and `y` are variables 0 and 1 of the simplex, `g(x, 1)` and `g(y, 1)` are
    /// variables 3 and 4, and `f(x, 1)` and `f(y, 1)` are variables 6 and 7. Atom 3 is
    /// `x - y <= -1`, and atom 2 is `x - y <= 0`. The second arguments are equal, so each lemma
    /// leaves out their two literals. Lemma 9 is `(x - y <= -1) (x - y >= 1) (f(x, 1) - f(y, 1) <= 0)`.
    const CONGRUENCE: &str = "(set-logic QF_UFLIA)\n(declare-fun f (Int Int) Int)\n\
                              (declare-fun g (Int Int) Int)\n(declare-const x Int)\n\
                              (declare-const y Int)\n(assert (<= x y))\n(assert (<= y x))\n\
                              (assert (= (g x 1) (g y 1)))\n(assert (< (f x 1) (f y 1)))\n";
    const CONGRUENCE_PROOF: &str = "(congruence 9 3 -2 8\n (apply 6 7 1))\n\
                                    (congruence 10 3 -2 -7\n (apply 6 7 2))\n\
                                    11 -5 0 7 4 0\n\
                                    12 4 0 7 5 0\n\
                                    13 8 0 3 2 9 0\n\
                                    14 0 3 2 8 10 0\n";

    /// The answer of the checker for `CONGRUENCE_PROOF` with `from` replaced by `to`.
    fn congruence_with(from: &str, to: &str) -> Result<(), Rejected> {
        assert!(CONGRUENCE_PROOF.contains(from), "{from}");
        check_unsat(CONGRUENCE, &CONGRUENCE_PROOF.replacen(from, to, 1))
    }

    #[test]
    fn a_proof_with_congruence_lemmas_passes() {
        assert_eq!(check_unsat(CONGRUENCE, CONGRUENCE_PROOF), Ok(()));
    }

    #[test]
    fn each_wrong_congruence_lemma_is_rejected() {
        let lemma_9 = |error| Err(Rejected::Lemma { id: 9, error });
        // Form 2 has `f(x, 1) - f(y, 1) >= 0`, the negation of atom 7.
        assert_eq!(
            congruence_with("(apply 6 7 1)", "(apply 6 7 2)"),
            lemma_9(LemmaError::NotTheCongruence {
                expected: vec![3, -2, -7]
            })
        );
        // With the two applications swapped, `D` is `y - x`, and `G` is `f(y, 1) - f(x, 1)`.
        assert_eq!(
            congruence_with("(apply 6 7 1)", "(apply 7 6 1)"),
            lemma_9(LemmaError::NotTheCongruence {
                expected: vec![-2, 3, -7]
            })
        );
        // `g(y, 1)` is an application of another function.
        assert_eq!(
            congruence_with("(apply 6 7 1)", "(apply 6 4 1)"),
            lemma_9(LemmaError::NotOneFunction { p: 6, q: 4 })
        );
        // Variable 0 of the simplex is `x`, not an application.
        assert_eq!(
            congruence_with("(apply 6 7 1)", "(apply 0 7 1)"),
            lemma_9(LemmaError::NotAnApplication { var: 0 })
        );
        assert_eq!(
            congruence_with("(apply 6 7 1)", "(apply 6 7 3)"),
            Err(Rejected::LemmaFormat(
                "congruence lemma 9: no form 3".into()
            ))
        );
        assert_eq!(
            congruence_with("(apply 6 7 1)", "(apply 6 7)"),
            Err(Rejected::LemmaFormat(
                "congruence lemma 9: expected (apply <p> <q> <form>)".into()
            ))
        );
    }

    #[test]
    fn two_applications_to_one_sum_have_one_variable() {
        let q = Query::parse(
            "(set-logic QF_UFLIA)\n(declare-fun h (Int) Int)\n(declare-const x Int)\n\
             (assert (< (h (+ x 1)) (h (+ 1 x))))\n",
        )
        .unwrap();
        let b = q.translate();
        assert_eq!(b.application_of.len(), 1);
        // So the assertion is `h(x + 1) < h(x + 1)`, the constant false.
        assert_eq!(b.clauses.last(), Some(&vec![FALSE]));
    }

    /// `h(x) == h(y) + 1` with `x` and `y` from 0 to 2, and `h(h(x)) == 5`.
    const APPLIED: &str = "(set-logic QF_UFLIA)\n(declare-fun h (Int) Int)\n\
                           (declare-const x Int)\n(declare-const y Int)\n\
                           (assert (= (h x) (+ (h y) 1)))\n(assert (<= 0 x 2))\n\
                           (assert (<= 0 y 2))\n(assert (= (h (h x)) 5))\n";

    #[test]
    fn a_get_value_asks_for_each_application_after_its_arguments() {
        let q = Query::parse(APPLIED).unwrap();
        assert_eq!(
            q.value_terms(),
            ["|x|", "|y|", "(|h| |x|)", "(|h| |y|)", "(|h| (|h| |x|))"]
        );
        let q = Query::parse(
            "(declare-fun h (Int) Int)\n(declare-const x Int)\n\
             (assert (= (h (+ (- x 2) (ite (< x 0) 1 (* 3 x)))) 0))\n",
        )
        .unwrap();
        // The reader writes `(- x 2)` as `x + -2`.
        assert_eq!(
            q.value_terms(),
            ["|x|", "(|h| (+ (+ |x| (- 2)) (ite (< |x| 0) 1 (* 3 |x|))))"]
        );
    }

    #[test]
    fn a_model_gives_one_value_to_each_function_at_each_argument() {
        let values = |x: i32, y: i32, hx: i32, hy: i32, hhx: i32| {
            format!("((|x| {x})\n (|y| {y})\n ((|h| |x|) {hx})\n ((|h| |y|) {hy})\n ((|h| (|h| |x|)) {hhx}))")
        };
        // `h(2)` is 3, `h(1)` is 2 and `h(3)` is 5.
        assert_eq!(check_sat(APPLIED, &values(2, 1, 3, 2, 5)), Ok(()));
        // `h(h(x))` is `h(2)`, the value of `h(x)`.
        assert_eq!(
            check_sat(APPLIED, &values(2, 1, 2, 1, 5)),
            Err(Rejected::Values(
                "two applications of |h| with equal arguments have two values".into()
            ))
        );
        // `h(x)` and `h(y)` are both `h(1)`.
        assert_eq!(
            check_sat(APPLIED, &values(1, 1, 3, 2, 5)),
            Err(Rejected::Values(
                "two applications of |h| with equal arguments have two values".into()
            ))
        );
        // `h(x)` is not `h(y) + 1`.
        assert_eq!(
            check_sat(APPLIED, &values(2, 1, 4, 2, 5)),
            Err(Rejected::False)
        );
        assert_eq!(
            check_sat(APPLIED, "((|x| 1)\n (|y| 0)\n ((|h| |x|) 1))"),
            Err(Rejected::Values(
                "expected values for 3 applications of functions, not 1".into()
            ))
        );
    }

    #[test]
    fn each_wrong_equality_lemma_is_rejected() {
        let lemma_14 = |error| Err(Rejected::Lemma { id: 14, error });
        // With the sign 1 in place of -1, lemma 14 is the clause of lemma 11.
        assert_eq!(
            equal_with("(equal 2 5 1 1 -1 1)", "(equal 2 5 1 1 1 1)"),
            lemma_14(LemmaError::NotTheEquality {
                expected: vec![8, -9, 10]
            })
        );
        // Without the swap, `D` is `x - v` and `F` is `y + x`, with the new atoms 12 to 15.
        assert_eq!(
            equal_with("(equal 2 5 1 1 -1 1)", "(equal 2 5 0 1 -1 1)"),
            lemma_14(LemmaError::NotTheEquality {
                expected: vec![12, -13, 14, -15, 5]
            })
        );
        // Form 2 has `p + q >= 0`, the negation of atom 6.
        assert_eq!(
            equal_with("(equal 2 5 1 1 -1 1)", "(equal 2 5 1 1 -1 2)"),
            lemma_14(LemmaError::NotTheEquality {
                expected: vec![4, -3, -6]
            })
        );
        // Variable 1 of the simplex is `y`, not a product.
        assert_eq!(
            equal_with("(equal 2 5 1 1 -1 1)", "(equal 1 5 1 1 -1 1)"),
            lemma_14(LemmaError::NotAProduct { var: 1 })
        );
        assert_eq!(
            equal_with("(equal 2 5 1 1 -1 1)", "(equal 2 5 1 1 2 1)"),
            Err(Rejected::LemmaFormat("equality lemma 14: no sign 2".into()))
        );
        assert_eq!(
            equal_with("(equal 2 5 1 1 -1 1)", "(equal 2 5 2 1 -1 1)"),
            Err(Rejected::LemmaFormat("equality lemma 14: no swap 2".into()))
        );
        assert_eq!(
            equal_with("(equal 2 5 1 1 -1 1)", "(equal 2 5 1 1 -1 3)"),
            Err(Rejected::LemmaFormat("equality lemma 14: no form 3".into()))
        );
    }

    #[test]
    fn two_copies_of_an_int_ite_are_one_variable() {
        // Both sides of `distinct` have the variable of the first `ite`, so the assertion is the
        // constant false, clause 6, after the four clauses of the `ite`. With a variable for each
        // copy, clause 6 would be a clause of the second `ite`, and step 7 would fail.
        let query = "(set-logic QF_LIA)\n(declare-const x Int)\n\
                     (assert (distinct (ite (< x 0) (- x) x) (ite (< x 0) (- x) x)))\n";
        assert_eq!(check_unsat(query, "7 0 1 6 0\n"), Ok(()));
    }

    #[test]
    fn the_lrat_steps_need_the_lemmas() {
        // Without the lemma, step 13 names clause 10, which does not exist.
        let without = &BOX_PROOF[BOX_PROOF.find("11 -3").unwrap()..];
        assert_eq!(
            check_unsat(BOX, without),
            Err(Rejected::Proof(lrat::CheckError::UnknownHint {
                id: 13,
                hint: 10
            }))
        );
        // The LRAT steps of MOD_ITE need its second lemma too.
        let one_lemma =
            MOD_ITE_PROOF.replace("(lemma 21 15 -17 12\n (leaf (1 -15) (1 17) (1 -12)))\n", "");
        assert!(matches!(
            check_unsat(MOD_ITE, &one_lemma),
            Err(Rejected::Proof(_))
        ));
    }

    #[test]
    fn a_lemma_outside_the_format_is_reported() {
        let q = "(declare-const x Int)\n";
        for (proof, why) in [
            ("(lemma 2 -2 3)", "lemma 2 has no certificate"),
            ("(lemma 2 0 (leaf (1 2)))", "not a literal: 0"),
            ("(lemma 2 -2 (leaf (1/0 2)))", "not a number: 1/0"),
            ("(lemma 2 -2 (leaf (-1/-2 2)))", "not a number: -1/-2"),
            ("(lemma 2 -2 (leaf (1 2 3)))", "expected (<weight> <bound>)"),
            (
                "(lemma 2 -2 (split 0 half 1 2))",
                "expected int or cut, not half",
            ),
            (
                "(lemma 2 -2 (split 0 int 1 2 (1)))",
                "expected (<coefficient> <variable>)",
            ),
            ("(lemma 2 -2 (cut))", "expected (leaf or (split"),
            ("(lemma 2 -2 (leaf (1 2))", "a lemma does not end"),
            ("(proof 2)", "expected (lemma <id>"),
        ] {
            assert_eq!(
                check_unsat(q, proof),
                Err(Rejected::LemmaFormat(why.into())),
                "{proof}"
            );
        }
    }
}
