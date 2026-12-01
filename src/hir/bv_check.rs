//===- bv_check.rs - Vx Compiler -----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A checker for the answers of the bit-vector solver in std::algo::smt. vxc reads the same
// SMT-LIB commands that it sends to the solver:
//
// - For `sat`, it evaluates each assertion with the values that `get-value` gave.
// - For `unsat`, it bit-blasts the assertions itself, and checks the LRAT proof of `get-proof`
//   against its own clauses.
//
// So a bug in the solver can make a check fail, but it cannot make vxc accept a false answer. The
// bit-blaster follows the rules at the top of stdlib/std/algo/smt.vx, so that the clauses and their
// numbers are the ones the proof names. Section 2.5 of
// docs/discussions/a_solver_written_in_vx_that_replaces_z3.md gives the design.
//
//===----------------------------------------------------------------------===//

use std::collections::HashMap;

use rustc_hash::FxHashMap;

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
}

#[derive(Clone, Debug)]
struct Term {
    op: Op,
    /// 0 for a Bool.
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

/// A value from `get-value`: the bits of a bit-vector, lowest first, or one bit for a Bool.
pub type Model = HashMap<String, Vec<bool>>;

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
                    let (name, s) = match (atom(head)?, c.len()) {
                        ("declare-const", 3) => (atom(&c[1])?, &c[2]),
                        ("declare-fun", 4) if c[2] == Sexp::List(Vec::new()) => {
                            (atom(&c[1])?, &c[3])
                        }
                        _ => return Err("a declaration needs a name and a sort".into()),
                    };
                    if symbols.contains_key(name) {
                        return Err(format!("already declared: {name}"));
                    }
                    let w = sort(s)?;
                    let t = q.add(Op::Name(q.names.len()), w, vec![]);
                    q.names.push((name.to_string(), t));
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
                    if c.len() != 2 || atom(&c[1])? != "QF_BV" {
                        return Err("only the logic QF_BV is supported".into());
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
                if *a == "true" || *a == "false" {
                    return Ok(self.add(Op::Bool(*a == "true"), 0, vec![]));
                }
                return symbols
                    .get(*a)
                    .copied()
                    .ok_or_else(|| format!("unknown name {a}"));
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
            let w = self.width(a);
            if w == 0 {
                return Err("an argument is a Bool, not a bit-vector".into());
            }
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
        let w = self.width(args[0]);
        if w == 0 {
            return Err("an argument is a Bool, not a bit-vector".into());
        }
        self.all_have_width(args, w)?;
        Ok(w)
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
                    let mut r = self.add(Op::Eq, 0, vec![args[0], args[1]]);
                    for i in 2..n {
                        let e = self.add(Op::Eq, 0, vec![args[i - 1], args[i]]);
                        r = self.add(Op::And, 0, vec![r, e]);
                    }
                    return Ok(r);
                }
                let mut r = None;
                for i in 0..n {
                    for j in i + 1..n {
                        let e = self.add(Op::Eq, 0, vec![args[i], args[j]]);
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
                Ok(self.add(Op::Ite, w, args.to_vec()))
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
                if args.iter().any(|&a| self.width(a) == 0) {
                    return Err("an argument is a Bool, not a bit-vector".into());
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
        let mut conjuncts = Vec::new();
        for &a in &self.assertions {
            self.conjuncts(a, &mut conjuncts);
        }
        let mut fixed: Vec<Option<Vec<i32>>> = vec![None; self.names.len()];
        let fixes: Vec<bool> = conjuncts
            .iter()
            .map(|&c| self.try_fix(c, &mut fixed))
            .collect();
        let mut b = Blaster {
            clauses: vec![vec![TRUE]],
            vars: 1,
            ands: FxHashMap::default(),
            xors: FxHashMap::default(),
            memo: vec![None; self.terms.len()],
            fixed,
        };
        for (&c, fixes) in conjuncts.iter().zip(fixes) {
            if !fixes {
                let mut lits = Vec::new();
                b.disjuncts(self, c, false, &mut lits);
                b.clauses.push(lits);
            }
        }
        b.clauses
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

    /// Whether each assertion holds with the values `model`. Each name of the assertions needs a
    /// value of its width.
    pub fn holds(&self, model: &Model) -> Result<bool, String> {
        let mut memo = vec![None; self.terms.len()];
        for &a in &self.assertions {
            if !self.eval(a, model, &mut memo)?[0] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The value of term `t`, lowest bit first.
    fn eval(
        &self,
        t: usize,
        model: &Model,
        memo: &mut Vec<Option<Vec<bool>>>,
    ) -> Result<Vec<bool>, String> {
        if let Some(v) = &memo[t] {
            return Ok(v.clone());
        }
        let term = &self.terms[t];
        let mut a = Vec::new();
        for &x in &term.args {
            a.push(self.eval(x, model, memo)?);
        }
        let w = term.width as usize;
        let v = match &term.op {
            Op::Name(i) => {
                let (name, _) = &self.names[*i];
                let v = model
                    .get(name)
                    .ok_or_else(|| format!("the model has no value for {name}"))?;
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
        };
        memo[t] = Some(v.clone());
        Ok(v)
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
            (Op::Eq, true) if q.terms[term.args[0]].width > 0 => {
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
        };
        self.memo[t] = Some(out.clone());
        out
    }
}

/// Reads the answer of `get-value`: `((name value) ...)`, with values such as `#x2a`, `#b101`,
/// `true` and `false`.
pub fn parse_values(text: &str) -> Result<Model, String> {
    let mut model = Model::new();
    for s in parse_sexps(text)? {
        let Sexp::List(pairs) = s else {
            return Err("expected ((name value) ...)".into());
        };
        for p in pairs {
            let Sexp::List(pair) = p else {
                return Err("expected (name value)".into());
            };
            if pair.len() != 2 {
                return Err("expected (name value)".into());
            }
            let value = atom(&pair[1])?;
            let bits = match value {
                "true" => vec![true],
                "false" => vec![false],
                _ => literal_bits(value)?,
            };
            model.insert(atom(&pair[0])?.to_string(), bits);
        }
    }
    Ok(model)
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
    /// The proof does not fit the LRAT text format.
    ProofFormat(lrat::FormatError),
    /// The proof does not show that the clauses of the assertions have no solution.
    Proof(lrat::CheckError),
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
    /// the answer of a `get-value` of every name in scope.
    pub fn check_values(&self, get_value: &str) -> Result<(), Rejected> {
        let model = parse_values(get_value).map_err(Rejected::Values)?;
        match self.holds(&model) {
            Ok(true) => Ok(()),
            Ok(false) => Err(Rejected::False),
            Err(e) => Err(Rejected::Values(e)),
        }
    }

    /// Checks an `unsat` answer of this query: `proof`, the LRAT steps of `get-proof`, shows that
    /// the clauses of its assertions have no solution.
    pub fn check_proof(&self, proof: &str) -> Result<(), Rejected> {
        let steps = lrat::parse_lrat(proof).map_err(Rejected::ProofFormat)?;
        lrat::check(&self.clauses(), &steps).map_err(Rejected::Proof)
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
        model.insert("x".into(), bits(0x0f, 8));
        model.insert("y".into(), bits(0x3c, 8));
        model.insert("z".into(), bits(0b110110, 6));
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
            let mut memo = vec![None; q2.terms.len()];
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
            ("(set-logic QF_LIA)", "only the logic QF_BV is supported"),
            (
                "(declare-const a Bool)\n(assert (= a #b1))",
                "an argument has the wrong sort",
            ),
        ] {
            assert_eq!(Query::parse(text).unwrap_err(), why, "{text}");
        }
    }
}
