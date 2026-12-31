//===- across_proof.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// L4 of #252: no pass of an `across` loop may access a place that another pass writes. The
// proof looks at each tensor that the loop writes. Every access to it must share one dimension
// whose index has the same affine form in both accesses, and that form must fix the loop's
// variable. A form fixes it when its terms are the digits of a mixed-radix number: each
// coefficient is larger than the most that the smaller terms can add up to.
//
// An atomic access, through a call or an `mlir!` block with an `atomic(t)` clause, races with no
// other atomic access. A tensor that the loop changes atomically has only atomic accesses.
//
// Two accesses whose index forms differ by a number are apart when that number, as one more
// digit, keeps the form a mixed-radix number: `2 * j` and `2 * j + 1` never meet.
//
// Two accesses whose forms have the same coefficient for the loop's variable are apart when the
// rest of the two forms always differ by less than it: `4 * j + c`, with `c` below 3, and
// `4 * j + 3` never meet.
//
// `v / n` and `v % n`, where `v` is the variable of the loop or of a loop in it, are two more
// variables of the pass. When one index fixes `v / n` and another fixes `v % n`, the two together
// fix `v`. `n` is a number above zero, or a value from outside the loop that is a factor of the
// loop's end, as in `0..m * n`: when `n` is zero, the loop has no passes.
//
// A part of a part, such as `(v % 32) / 4`, is a digit of `v` when its numbers divide each other.
// The numbers of the parts that two accesses use cut `v` into digits, such as `v % 4`,
// `(v % 32) / 4` and `v / 32`. Each part is then a sum of digits, and the accesses fix `v` when
// their indices fix every digit.
//
// The proof compares two passes, and their inner loops can be at different values, so a key of an
// inner loop stands for any value of its range. Two loops that follow one another, with the same
// range in numbers, can then share one key. No index can use both, as it can use two nested loops.
//
// An access in `if v == c`, where `v` is the loop's variable and `c` a number, is made by one
// pass only. Two such accesses with the same `c` are made by the same pass, so they never race.
//
// No two elements of a `Distinct` tensor are equal. So a read `idx[e]` of one is a variable of
// the pass that fixes whatever `e` fixes: two passes that read the same value read it at the
// same `e`.
//
// No two ranges `[t[e][0], t[e][1])` of a `DisjointRanges` table overlap. So in the `then` block
// of `if x < t[e][1]`, an index `x` that is `t[e][0]` plus a value that is never below zero is a
// row of range `e`. Such a row is a variable of the pass that fixes whatever `e` fixes.
//
//===----------------------------------------------------------------------===//

use crate::hir::comptime_interpreter::ComptimeInterpreter;
use crate::hir::flatten::is_tensor_alloc_call;
use crate::syntax::stmt::{AcrossClause, ForLoopStmt, Statement};
use crate::syntax::types::{scalar_of, ElementType};
use crate::syntax::{BinaryOp, Expr, LogicalOp, Pattern, RelationalOp, Span, UnaryOp};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

/// `Σ coefficient · variable + constant`. A variable is a loop index of this pass, by a name that
/// is unique to its loop, or a value from outside the loop, which is the same in every pass.
#[derive(Clone, Debug, PartialEq)]
struct Affine {
    terms: BTreeMap<String, i64>,
    constant: i64,
}

impl Affine {
    fn constant(c: i64) -> Self {
        Affine {
            terms: BTreeMap::new(),
            constant: c,
        }
    }
    fn var(name: String) -> Self {
        Affine {
            terms: BTreeMap::from([(name, 1)]),
            constant: 0,
        }
    }
    fn add(mut self, other: &Affine, sign: i64) -> Option<Self> {
        for (v, c) in &other.terms {
            let e = self.terms.entry(v.clone()).or_insert(0);
            *e = e.checked_add(c.checked_mul(sign)?)?;
        }
        self.terms.retain(|_, c| *c != 0);
        self.constant = self
            .constant
            .checked_add(other.constant.checked_mul(sign)?)?;
        Some(self)
    }
    fn scale(mut self, k: i64) -> Option<Self> {
        for c in self.terms.values_mut() {
            *c = c.checked_mul(k)?;
        }
        self.terms.retain(|_, c| *c != 0);
        self.constant = self.constant.checked_mul(k)?;
        Some(self)
    }
    fn as_constant(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }
}

/// A claim about the values of a tensor parameter, which its type states.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Claim {
    /// `Distinct<..>`: no two elements are equal.
    Distinct,
    /// `DisjointRanges<..>`: no two ranges `[t[i][0], t[i][1])` overlap.
    DisjointRanges,
}

/// The `Distinct` tensors and `DisjointRanges` tables among the parameters, by name: the local of
/// the parameter, its claim and the type of its elements.
pub(crate) type Claims = HashMap<String, (crate::syntax::LocalId, Claim, ElementType)>;

/// What a name means inside the pass.
#[derive(Clone)]
enum Binding {
    /// A loop index of this pass, with its range when the bounds are numbers.
    Index {
        key: String,
        ty: Option<ElementType>,
    },
    /// A `let` whose value is this form, of this type, the same each time it is read.
    Value(Affine, Option<ElementType>),
    /// A tensor that the pass makes, so no other pass sees it.
    Tensor,
    /// A name that a `match` arm binds, with the form and the type of its value when the proof
    /// knows them. It can also name a tensor from outside the loop.
    Arm(Option<Affine>, Option<ElementType>),
    /// Any other name of the pass.
    Other,
}

/// One access to a tensor from outside the loop.
struct Access {
    write: bool,
    /// An atomic operation, which races with no other one.
    atomic: bool,
    indices: Vec<Option<Affine>>,
    span: Span,
    /// `c`, when only the pass whose variable is `c` makes the access.
    pass: Option<i64>,
}

struct Proof<'c> {
    /// The parameters with an `atomic` clause, for each function that has one.
    contracts: &'c HashMap<String, Vec<usize>>,
    effects: &'c super::call_effects::CallEffects,
    /// The names of the generic functions.
    templates: &'c HashSet<String>,
    /// The shape of the tile of each `lanes::copy` out of shared memory, by the position of its
    /// call.
    copies_out: &'c HashMap<Span, Vec<u64>>,
    /// Whether a call to this function writes only the callee's own frame. The checker froze
    /// this before it checked any body, so a call the compiler has shown writes only its own
    /// variables writes nothing that a pass may race with.
    pure: &'c dyn Fn(&str) -> bool,
    /// The key of the loop's own variable.
    own: String,
    /// The values from outside the loop that are factors of its end, by key.
    end_factors: HashSet<String>,
    scopes: Vec<HashMap<String, Binding>>,
    /// The ranges of the loop indices, by key.
    ranges: HashMap<String, Option<(i64, i64)>>,
    /// The least and the greatest value of each loop index whose range is not numbers, from its
    /// type and from its range.
    type_ranges: HashMap<String, (i128, i128)>,
    /// When set, each open `across` loop has at most this many passes.
    most: Option<i128>,
    /// The open `across` loops, whose size is not a number and whose range starts at a number:
    /// the position of the `across` clause, the start, and the type of the index.
    open: Vec<(Span, i128, ElementType)>,
    accesses: BTreeMap<String, Vec<Access>>,
    /// Tensors from outside the loop that the pass uses whole, not by element.
    whole: HashMap<String, Span>,
    next_key: usize,
    /// The keys of the inner loops that ended, with their ranges.
    finished: Vec<(String, (i64, i64))>,
    error: Option<(String, Span)>,
    /// The statement being walked, for an expression with no position of its own.
    at: Span,
    /// `c` in the `then` block of an `if` that tests that the loop's variable is `c`.
    pass: Option<i64>,
    /// Each slot that `let at = atomic_fetch_add_..(count, i, k, ..)` takes, by its key: the
    /// element of the counter, and `k`.
    slots: HashMap<String, (String, i64)>,
    /// The tensor argument of each call that takes a slot.
    slot_calls: HashSet<Span>,
    /// The `Distinct` tensors and `DisjointRanges` tables among the parameters.
    claims: &'c Claims,
    /// Each read `idx[e]` of a `Distinct` tensor: the tensor and the form of `e`. The key of the
    /// read as a variable is the tensor, then `#distinct` and its place in this list.
    distinct_reads: RefCell<Vec<(String, Affine)>>,
    /// Each read `t[e][c]` of a `DisjointRanges` table: the table, the form of `e`, and `c`, 0
    /// for the start and 1 for the end. The key of the read as a variable is the table, then
    /// `#range` and its place in this list, then `#outside` when `e` is the same in every pass.
    range_reads: RefCell<Vec<(String, Affine, i64)>>,
    /// Each row of a range: the table and the form of `e`. The key of the row as a variable is
    /// the table, then `#row` and its place in this list.
    range_rows: Vec<(String, Affine)>,
    /// The tests `x < t[e][1]` of the `if` blocks that the walk is in: `x`, and the key of the
    /// read `t[e][1]`.
    below_ends: Vec<(Affine, String)>,
}

/// The position of an `across` clause, the largest end that its loop may have, and the type of
/// the loop's index.
pub(crate) type LargestEnd = (Span, i128, ElementType);

/// Why the passes of `f` may touch a place that another pass writes, as an error. When the proof
/// holds, the largest end that each `across` loop in `f` may have, by the position of its
/// `across` clause, with the type of its index. A loop that is not there may have any end.
/// `level` names the loop's level in the message.
///
/// An index of a loop whose size is not a number can have each value of its type, so arithmetic
/// on it may wrap. When the proof fails, it runs again with two passes for each such `across`
/// loop. If it fails again, this second error is the result, because the first one may come only
/// from a wrap. If it holds, the loops get the most passes that it allows, and the program checks
/// each one at launch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn across_loop_race(
    f: &ForLoopStmt,
    level: &str,
    contracts: &HashMap<String, Vec<usize>>,
    effects: &super::call_effects::CallEffects,
    templates: &HashSet<String>,
    copies_out: &HashMap<Span, Vec<u64>>,
    claims: &Claims,
    pure: &dyn Fn(&str) -> bool,
) -> Result<Vec<LargestEnd>, (String, Span)> {
    let range = match &*f.iterable {
        Expr::Range(r) => int(&r.start).zip(int(&r.end)),
        _ => None,
    };
    // One pass races with nothing.
    if matches!(range, Some((lo, hi)) if hi - lo <= 1) {
        return Ok(Vec::new());
    }
    let prove = |most: Option<i128>| {
        let mut p = Proof {
            contracts,
            effects,
            templates,
            copies_out,
            pure,
            own: String::new(),
            end_factors: match &*f.iterable {
                Expr::Range(r) => factors(&r.end),
                _ => HashSet::new(),
            },
            scopes: vec![HashMap::new()],
            ranges: HashMap::new(),
            type_ranges: HashMap::new(),
            most,
            open: Vec::new(),
            accesses: BTreeMap::new(),
            whole: HashMap::new(),
            next_key: 0,
            finished: Vec::new(),
            error: None,
            at: f.span,
            pass: None,
            slots: HashMap::new(),
            slot_calls: HashSet::new(),
            claims,
            distinct_reads: RefCell::new(Vec::new()),
            range_reads: RefCell::new(Vec::new()),
            range_rows: Vec::new(),
            below_ends: Vec::new(),
        };
        p.own = p.bind_index(&f.iter, &f.iterable, range, f.across.as_ref());
        p.stmts(&f.body);
        let error = p.error.take().or_else(|| p.check(&f.iter, level));
        (error, p.open)
    };
    let (error, open) = prove(None);
    let Some(error) = error else {
        return Ok(Vec::new());
    };
    if open.is_empty() {
        return Err(error);
    }
    // One pass races with nothing, so try two. The first error can name a tensor whose index only
    // wraps for a huge size, when the race is in the writes to another tensor.
    let (error, open) = prove(Some(2));
    if let Some(error) = error {
        return Err(error);
    }
    // The most passes that the proof allows is the largest `k` for which it holds.
    let (mut ok, mut bad) = (2i128, 1i128 << 64);
    while bad - ok > 1 {
        let mid = ok + (bad - ok) / 2;
        if prove(Some(mid)).0.is_none() {
            ok = mid;
        } else {
            bad = mid;
        }
    }
    Ok(open
        .into_iter()
        .map(|(at, start, ty)| (at, start + ok, ty))
        .collect())
}

/// The names in a product such as `m * n`, as keys of values from outside the loop.
fn factors(e: &Expr) -> HashSet<String> {
    match e {
        Expr::Identifier(id) => HashSet::from([format!("{}#outside", id.name)]),
        Expr::BinaryOp(b) if b.op == BinaryOp::Mul => {
            let mut all = factors(&b.lhs);
            all.extend(factors(&b.rhs));
            all
        }
        _ => HashSet::new(),
    }
}

fn int(e: &Expr) -> Option<i64> {
    match e {
        Expr::Number(n) => n.value.parse().ok(),
        _ => None,
    }
}

/// The type of a loop's index, from a number at either end of its range.
fn range_type(iterable: &Expr) -> Option<ElementType> {
    match iterable {
        Expr::Range(r) => [&*r.start, &*r.end].into_iter().find_map(|e| match e {
            Expr::Number(n) => n.ty.clone(),
            _ => None,
        }),
        _ => None,
    }
}

impl Proof<'_> {
    fn fail(&mut self, why: String, at: Span) {
        let at = if at == Span::default() { self.at } else { at };
        if self.error.is_none() {
            self.error = Some((why, at));
        }
    }

    fn lookup(&self, name: &str) -> Option<&Binding> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn bind(&mut self, name: &str, b: Binding) {
        self.scopes
            .last_mut()
            .expect("a scope")
            .insert(name.to_string(), b);
    }

    fn bind_index(
        &mut self,
        name: &str,
        iterable: &Expr,
        range: Option<(i64, i64)>,
        across: Option<&AcrossClause>,
    ) -> String {
        let key = format!("{name}#{}", self.next_key);
        self.next_key += 1;
        self.ranges.insert(key.clone(), range);
        let ty = range_type(iterable);
        if range.is_none() {
            if let Some((mut lo, mut hi)) = ty.as_ref().and_then(ComptimeInterpreter::integer_range)
            {
                if let Expr::Range(r) = iterable {
                    let full = Some((lo, hi));
                    if let Some((a, _)) = self.value_bounds(&r.start, full) {
                        lo = lo.max(a);
                    }
                    if let Some((_, b)) = self.value_bounds(&r.end, full) {
                        hi = hi.min(b - 1);
                    }
                    if let (Some(a), Some(start), Some(ty)) = (across, int(&r.start), &ty) {
                        let start = start as i128;
                        self.open.push((a.span, start, ty.clone()));
                        if let Some(k) = self.most {
                            hi = hi.min(start + k - 1);
                        }
                    }
                }
                self.type_ranges.insert(key.clone(), (lo, hi));
            }
        }
        self.bind(
            name,
            Binding::Index {
                key: key.clone(),
                ty,
            },
        );
        key
    }

    /// The least and the greatest value that `e` can have, when the program computes it with
    /// integers. An operation that may wrap can give any value of its type. A name from outside
    /// the loop can have any value of `ty`.
    fn value_bounds(&self, e: &Expr, ty: Option<(i128, i128)>) -> Option<(i128, i128)> {
        match e {
            Expr::Number(n) => n.value.parse::<i128>().ok().map(|v| (v, v)),
            Expr::Identifier(id) => match self.lookup(id.name.as_ref()) {
                Some(Binding::Index { key, .. }) => match self.ranges.get(key).copied().flatten() {
                    Some((a, b)) if b > a => Some((a as i128, b as i128 - 1)),
                    _ => self.type_ranges.get(key).copied(),
                },
                Some(Binding::Arm(Some(a), _))
                    if a.terms.keys().all(|v| v.ends_with("#outside")) =>
                {
                    ty
                }
                None => ty,
                _ => None,
            },
            Expr::BinaryOp(b) => {
                let t = b
                    .operand_ty
                    .as_ref()
                    .and_then(ComptimeInterpreter::integer_range)?;
                let wrapped = |(lo, hi): (i128, i128)| {
                    if t.0 <= lo && hi <= t.1 {
                        (lo, hi)
                    } else {
                        t
                    }
                };
                let l = self.value_bounds(&b.lhs, Some(t)).unwrap_or(t);
                let r = self.value_bounds(&b.rhs, Some(t)).unwrap_or(t);
                let corners = |f: fn(i128, i128) -> Option<i128>| {
                    let v = [f(l.0, r.0), f(l.0, r.1), f(l.1, r.0), f(l.1, r.1)];
                    let v: Option<Vec<i128>> = v.into_iter().collect();
                    v.map_or(t, |v| (*v.iter().min().unwrap(), *v.iter().max().unwrap()))
                };
                Some(match b.op {
                    BinaryOp::Add => wrapped(corners(i128::checked_add)),
                    BinaryOp::Sub => wrapped(corners(i128::checked_sub)),
                    BinaryOp::Mul => wrapped(corners(i128::checked_mul)),
                    // A division by a positive number only brings a value closer to zero.
                    BinaryOp::Div if r.0 > 0 => corners(i128::checked_div),
                    _ => t,
                })
            }
            _ => None,
        }
    }

    fn block(&mut self, stmts: &[Statement]) {
        self.scopes.push(HashMap::new());
        self.stmts(stmts);
        self.scopes.pop();
    }

    fn stmts(&mut self, stmts: &[Statement]) {
        for s in stmts {
            self.stmt(s);
        }
    }

    fn stmt(&mut self, s: &Statement) {
        if s.span() != Span::default() {
            self.at = s.span();
        }
        match s {
            Statement::LetDecl(l) => {
                self.expr(&l.expr);
                let value = crate::syntax::bare_unsafe_value(&l.expr);
                let slot = match value {
                    Expr::FunctionCall(fc) if !l.is_mut => self.slot_of(fc),
                    _ => None,
                };
                let b = match value {
                    _ if slot.is_some() => {
                        let key = format!("{}#slot{}", l.name, self.next_key);
                        self.next_key += 1;
                        let (counter, step, ty) = slot.expect("matched above");
                        self.slots.insert(key.clone(), (counter, step));
                        // A slot is any value of its type.
                        if let Some(range) = ComptimeInterpreter::integer_range(&ty) {
                            self.type_ranges.insert(key.clone(), range);
                        }
                        Binding::Value(Affine::var(key), Some(ty))
                    }
                    Expr::FunctionCall(fc) if is_tensor_alloc_call(fc) => Binding::Tensor,
                    _ if !l.is_mut => self.affine(&l.expr).map_or(Binding::Other, |a| {
                        Binding::Value(a, self.int_type(&l.expr))
                    }),
                    _ => Binding::Other,
                };
                self.bind(l.name.as_ref(), b);
            }
            Statement::Assign(a) => {
                self.target(&a.lhs, a.span);
                self.expr(&a.rhs);
            }
            Statement::CompoundAssign(a) => {
                self.target(&a.lhs, a.span);
                // `x += v` reads `x` too.
                self.expr(&a.lhs);
                self.expr(&a.rhs);
            }
            Statement::ForLoop(inner) => {
                self.expr(&inner.iterable);
                let range = match &*inner.iterable {
                    Expr::Range(r) => int(&r.start).zip(int(&r.end)),
                    _ => None,
                };
                self.scopes.push(HashMap::new());
                let earlier = range.and_then(|r| {
                    let at = self.finished.iter().position(|(_, f)| *f == r)?;
                    Some(self.finished.remove(at).0)
                });
                let key = match earlier {
                    Some(key) => {
                        let ty = range_type(&inner.iterable);
                        self.bind(
                            &inner.iter,
                            Binding::Index {
                                key: key.clone(),
                                ty,
                            },
                        );
                        key
                    }
                    None => {
                        self.bind_index(&inner.iter, &inner.iterable, range, inner.across.as_ref())
                    }
                };
                self.stmts(&inner.body);
                self.scopes.pop();
                if let Some(r) = range {
                    self.finished.push((key, r));
                }
            }
            Statement::Loop(l) => self.block(&l.body),
            Statement::ExprStmt(e) => self.expr(&e.expr),
            Statement::Return(r) => {
                if let Some(e) = &r.expr {
                    self.expr(e);
                }
            }
            Statement::Assert(a) => self.expr(&a.expr),
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::Drop(_)
            | Statement::MacroCall(_)
            | Statement::Error(_) => {}
        }
    }

    /// The tensor and the indices of `a[i][j]`, outermost index first.
    fn element(e: &Expr) -> Option<(&str, Vec<&Expr>)> {
        let mut indices = Vec::new();
        let mut at = e;
        while let Expr::IndexAccess(ix) = at {
            indices.push(&*ix.index);
            at = &ix.base;
        }
        indices.reverse();
        match at {
            Expr::Identifier(id) if !indices.is_empty() => Some((id.name.as_ref(), indices)),
            _ => None,
        }
    }

    /// Whether `name` can name a tensor from outside the loop.
    fn outside(&self, name: &str) -> bool {
        matches!(self.lookup(name), None | Some(Binding::Arm(..)))
    }

    /// The claim of the parameter that `id` is. A variable that hides the parameter has none.
    fn claim_of(&self, id: &crate::syntax::expr::IdentifierExpr) -> Option<Claim> {
        let (local, claim, _) = self.claims.get(id.name.as_ref())?;
        (id.local == Some(*local)).then_some(*claim)
    }

    /// `atomic_fetch_add_..(count, i, k, ..)` of an integer, with a number `k` above 0 and an index
    /// `i` that is the same in every pass: the element of the counter, and `k`. Each call gets the
    /// old value, so the calls of all passes get the slots `[old, old + k)`, and no two of them
    /// meet while only such calls change the counter.
    fn slot_of(
        &mut self,
        fc: &crate::syntax::expr::FunctionCallExpr,
    ) -> Option<(String, i64, ElementType)> {
        // A generic instance is the name with `$` and its type arguments after it.
        let name = fc.name.split('$').next().unwrap_or_default();
        let ty = match name {
            "atomic_fetch_add_i32" => ElementType::I32,
            "atomic_fetch_add_u32" => ElementType::U32,
            "atomic_fetch_add_i64" => ElementType::I64,
            "atomic_fetch_add_u64" => ElementType::U64,
            _ => return None,
        };
        if fc.args.len() < 3 {
            return None;
        }
        let tensor = crate::hir::check::atomic_contracts::passed_tensor(&fc.args[0])?;
        if self.lookup(tensor).is_some() {
            return None;
        }
        let index = self.affine(&fc.args[1])?;
        if !index.terms.keys().all(|k| k.ends_with("#outside")) {
            return None;
        }
        let step = self.affine(&fc.args[2])?.as_constant().filter(|k| *k > 0)?;
        self.slot_calls.insert(fc.args[0].span());
        Some((format!("{tensor}[{index:?}]"), step, ty))
    }

    /// Whether `x` and `y` are slots of one counter, each plus a number below its `k`, while only
    /// calls that take slots change the counter. Two such places never meet, in one pass or in
    /// two.
    fn slots_apart(&self, x: &Affine, y: &Affine) -> bool {
        let slot = |a: &Affine| {
            let (key, coefficient) = a.terms.iter().next().filter(|_| a.terms.len() == 1)?;
            let (counter, step) = self.slots.get(key).filter(|_| *coefficient == 1)?;
            (0..*step).contains(&a.constant).then_some(counter.as_str())
        };
        let trusted = |counter: &str| {
            let tensor = counter.split('[').next().unwrap_or_default();
            self.accesses.get(tensor).is_some_and(|all| {
                all.iter()
                    .all(|a| a.atomic && self.slot_calls.contains(&a.span))
            })
        };
        match (slot(x), slot(y)) {
            (Some(a), Some(b)) => a == b && trusted(a),
            _ => false,
        }
    }

    fn record(&mut self, name: &str, indices: &[&Expr], write: bool, at: Span) {
        let indices = indices
            .iter()
            .map(|i| self.affine(i).map(|f| self.row(f)))
            .collect();
        self.accesses
            .entry(name.to_string())
            .or_default()
            .push(Access {
                write,
                atomic: false,
                indices,
                span: at,
                pass: self.pass,
            });
    }

    /// The writes that the clause `writes_only(t)` or `writes_only(t[i][j])` of an `mlir!` block
    /// declares. An index `lo..lo + k`, with a number `k`, is one more index of the pass, as the
    /// index of a serial loop is.
    fn declared_write(&mut self, name: &str, indices: &[&Expr], at: Span) {
        for i in indices {
            match i {
                Expr::Range(r) => {
                    self.expr(&r.start);
                    self.expr(&r.end);
                }
                _ => self.expr(i),
            }
        }
        if !self.outside(name) {
            return;
        }
        if indices.is_empty() {
            self.fail(
                format!(
                    "`writes_only({name})` says that the block may write any element of \
                     `{name}`, and each pass runs the block. Name the elements that one pass \
                     writes, such as `writes_only({name}[i])`"
                ),
                at,
            );
            return;
        }
        let mut forms = Vec::new();
        for i in indices {
            let Expr::Range(r) = i else {
                let form = self.affine(i).map(|f| self.row(f));
                forms.push(form);
                continue;
            };
            let lo = self.affine(&r.start);
            let width = lo
                .clone()
                .zip(self.affine(&r.end))
                .and_then(|(lo, hi)| hi.add(&lo, -1))
                .and_then(|w| w.as_constant())
                .filter(|&w| w > 0);
            let (Some(lo), Some(width)) = (lo, width) else {
                self.fail(
                    "a range in a `writes_only` clause must be `lo..lo + k`, with a number `k` \
                     above 0"
                        .to_string(),
                    r.span,
                );
                return;
            };
            let key = format!("{name}[..]#{}", self.next_key);
            self.next_key += 1;
            self.ranges.insert(key.clone(), Some((0, width)));
            forms.push(lo.add(&Affine::var(key), 1));
        }
        self.accesses
            .entry(name.to_string())
            .or_default()
            .push(Access {
                write: true,
                atomic: false,
                indices: forms,
                span: at,
                pass: self.pass,
            });
    }

    /// An atomic access to the tensor that `arg` passes. A tensor that the pass makes needs
    /// nothing.
    fn atomic_arg(&mut self, arg: &Expr) {
        match crate::hir::check::atomic_contracts::passed_tensor(arg) {
            Some(name) if self.outside(name) => {
                self.accesses
                    .entry(name.to_string())
                    .or_default()
                    .push(Access {
                        write: true,
                        atomic: true,
                        indices: Vec::new(),
                        span: arg.span(),
                        pass: self.pass,
                    });
            }
            Some(_) => {}
            None => self.fail(
                "the checker cannot see which tensor this atomic operation changes. Pass the \
                 tensor by name"
                    .to_string(),
                arg.span(),
            ),
        }
    }

    /// `lanes::copy(&mut x, &tile, [i, j, ..])`, which writes the part of `x` that starts at
    /// `[i, j, ..]` and has the shape `tile`. Each index of the part is the place plus an index
    /// below the size of the tile in that dimension.
    fn copy_out(&mut self, fc: &crate::syntax::expr::FunctionCallExpr, tile: &[u64]) {
        let (Some(dst), Some(src), Some(Expr::Array(place))) =
            (fc.args.first(), fc.args.get(1), fc.args.get(2))
        else {
            self.fail(
                "the checker cannot see which part of a tensor this copy writes".to_string(),
                fc.span,
            );
            return;
        };
        self.expr(src);
        place.elements.iter().for_each(|e| self.expr(e));
        // `&mut y`, or `y` for a parameter `y : &mut Tensor<..>`.
        let (dst, at) = match dst {
            Expr::Borrow(b) => (b.expr.as_ref(), b.span),
            e => (e, e.span()),
        };
        let (name, rows) = match dst {
            Expr::Identifier(id) => (id.name.as_ref(), Vec::new()),
            e => match Self::element(e) {
                Some(found) => found,
                None => {
                    self.fail(
                        "the checker cannot see which tensor this copy writes. Pass the tensor \
                         by name"
                            .to_string(),
                        at,
                    );
                    return;
                }
            },
        };
        rows.iter().for_each(|i| self.expr(i));
        if !self.outside(name) {
            return;
        }
        let mut indices: Vec<Option<Affine>> = rows.iter().map(|i| self.affine(i)).collect();
        for (at, &size) in place.elements.iter().zip(tile) {
            let key = format!("copy#{}", self.next_key);
            self.next_key += 1;
            self.ranges
                .insert(key.clone(), i64::try_from(size).ok().map(|n| (0, n)));
            indices.push(self.affine(at).and_then(|a| a.add(&Affine::var(key), 1)));
        }
        self.accesses
            .entry(name.to_string())
            .or_default()
            .push(Access {
                write: true,
                atomic: false,
                indices,
                span: at,
                pass: self.pass,
            });
    }

    fn target(&mut self, lhs: &Expr, at: Span) {
        if let Some((name, indices)) = Self::element(lhs) {
            for i in &indices {
                self.expr(i);
            }
            if self.outside(name) {
                self.record(name, &indices, true, at);
            }
            return;
        }
        match lhs {
            Expr::Identifier(id) if self.outside(id.name.as_ref()) => self.fail(
                format!(
                    "each pass writes `{}`, which is declared outside the loop, so the passes \
                     race. Declare it in the loop, or give each pass an element of a tensor",
                    id.name
                ),
                at,
            ),
            Expr::Identifier(_) => {}
            Expr::MemberAccess(m) => self.target(&m.base, at),
            other => self.fail(
                "the checker cannot see which place this assignment writes".to_string(),
                other.span(),
            ),
        }
    }

    fn expr(&mut self, e: &Expr) {
        if self.error.is_some() {
            return;
        }
        // `t.len()` and `t.extent(i)` read the shape of `t`, and no pass writes a shape.
        if let Some((of, axis)) = crate::hir::check::parallel::extent_read(e) {
            self.expr(axis);
            match Self::element(of) {
                Some((_, indices)) => indices.into_iter().for_each(|i| self.expr(i)),
                None if matches!(of, Expr::Identifier(_)) => {}
                None => self.expr(of),
            }
            return;
        }
        if let Some((name, indices)) = Self::element(e) {
            for i in &indices {
                self.expr(i);
            }
            if self.outside(name) {
                self.record(name, &indices, false, e.span());
            }
            return;
        }
        match e {
            Expr::Identifier(id) => {
                if self.outside(id.name.as_ref()) {
                    self.whole
                        .entry(id.name.as_ref().to_string())
                        .or_insert(id.span);
                }
            }
            Expr::FunctionCall(fc) => {
                // Making a tensor writes only the new tensor.
                // A lane reduction reads its tensor and writes nothing. The type checker
                // refuses a name after `lanes::` that is not one.
                // Main's call effects prove a callee writes nothing through a `writes_only()`
                // contract; the purity fact proves it from the body. Either answer lets the
                // call run in every pass of the loop.
                let writes_nothing = (self.pure)(&fc.name)
                    || !self.effects.for_callee(&fc.name).may_write_memory
                    || is_tensor_alloc_call(fc)
                    || fc.name.as_ref().starts_with("lanes::");
                // A call with an atomic contract changes only the tensors that it names.
                if let Some(params) = (!writes_nothing)
                    .then(|| self.contracts.get(fc.name.as_ref()))
                    .flatten()
                {
                    let params = params.clone();
                    for (i, a) in fc.args.iter().enumerate() {
                        if params.contains(&i) {
                            self.atomic_arg(a);
                        } else {
                            self.expr(a);
                        }
                    }
                    return;
                }
                if !writes_nothing {
                    let why = if fc.name.as_ref() == "barrier" {
                        "`barrier()` may not be in an `across` loop: the end of a lane loop is \
                         the barrier"
                            .to_string()
                    } else {
                        let name =
                            crate::hir::check::atomic_contracts::shown_function(&fc.name, |t| {
                                self.templates.contains(t)
                            });
                        format!(
                            "the call to `{name}` writes memory that another pass can see, or the \
                             compiler cannot show that it writes only its own variables. If \
                             `{name}` writes no memory, give it `ensures writes_only()`. If it \
                             only reads a tensor parameter `t`, give it `ensures reads_only(t)`. \
                             Or write its work in the loop"
                        )
                    };
                    self.fail(why, fc.span);
                    return;
                }
                if let Some(tile) = self.copies_out.get(&fc.span) {
                    self.copy_out(fc, tile);
                    return;
                }
                // A lane sort and a lane copy write the tensor that they borrow first: a row
                // `t[w]`, or a tensor of this pass.
                let sort = crate::hir::check::lanes::lane_routine(&fc.name)
                    .is_some_and(|r| r.writes_first);
                if let (true, Some(Expr::Borrow(b))) = (sort, fc.args.first()) {
                    if let Some((name, indices)) = Self::element(&b.expr) {
                        for i in &indices {
                            self.expr(i);
                        }
                        if self.outside(name) {
                            self.record(name, &indices, true, b.span);
                        }
                    } else {
                        self.target(&b.expr, b.span);
                    }
                    fc.args[1..].iter().for_each(|a| self.expr(a));
                    return;
                }
                fc.args.iter().for_each(|a| self.expr(a));
            }
            Expr::Borrow(b) => {
                // A tensor that the pass declares is its own, so no other pass can write it.
                if let Expr::Identifier(id) = &*b.expr {
                    if b.is_mut && !self.outside(&id.name) {
                        return;
                    }
                }
                if b.is_mut {
                    self.fail(
                        "a `&mut` borrow in an `across` loop may write any element".to_string(),
                        b.span,
                    );
                    return;
                }
                self.expr(&b.expr);
            }
            Expr::If(i) => {
                self.expr(&i.cond);
                let outer = self.pass;
                self.pass = self.pass.or(self.one_pass(&i.cond));
                let held = self.below_ends.len();
                self.below_end(&i.cond);
                self.block(&i.then_block);
                self.below_ends.truncate(held);
                self.pass = outer;
                if let Some(b) = &i.else_block {
                    self.block(b);
                }
            }
            Expr::Match(m) => {
                self.expr(&m.expr);
                let invariant = self.pass_invariant(&m.expr);
                for arm in &m.arms {
                    self.scopes.push(HashMap::new());
                    let mut names = Vec::new();
                    crate::hir::check::control::pattern_names(&arm.pattern, &mut names);
                    // `v => ..` binds the whole value, as `let v = ..` does. A payload bound out
                    // of a variant of a pass-invariant value is also the same in every pass, so
                    // model it as a fresh outside value.
                    let whole = matches!(arm.pattern, Pattern::Identifier(..));
                    let form = whole.then(|| self.affine(&m.expr)).flatten();
                    let ty = whole.then(|| self.int_type(&m.expr)).flatten();
                    for name in names {
                        let binding = if whole {
                            Binding::Arm(form.clone(), ty.clone())
                        } else if invariant {
                            let id = self.next_key;
                            self.next_key += 1;
                            let key = format!("{name}#arm{id}#outside");
                            Binding::Arm(Some(Affine::var(key)), None)
                        } else {
                            Binding::Arm(None, None)
                        };
                        self.bind(name.as_ref(), binding);
                    }
                    self.stmts(&arm.body);
                    self.scopes.pop();
                }
            }
            Expr::UnsafeBlock(b) => {
                self.scopes.push(HashMap::new());
                self.stmts(&b.stmts);
                if let Some(r) = &b.ret {
                    self.expr(r);
                }
                self.scopes.pop();
            }
            // A block with clauses changes only the tensors that they name.
            Expr::InlineMlir(m) if !m.ensures.is_empty() => {
                let named = crate::hir::check::atomic_contracts::atomic_inputs(m);
                let mut written = HashSet::new();
                for clause in &m.ensures {
                    if let Some((name, indices)) =
                        crate::hir::check::atomic_contracts::writes_only_target(clause)
                    {
                        written.insert(name);
                        self.declared_write(name, &indices, clause.span());
                    }
                }
                for (_, input, _) in &m.inputs {
                    let written_here = crate::hir::check::atomic_contracts::written_tensor(input)
                        .is_some_and(|n| written.contains(n));
                    match crate::hir::check::atomic_contracts::passed_tensor(input) {
                        Some(n) if named.contains(n) => self.atomic_arg(input),
                        _ if written_here => {}
                        _ => self.expr(input),
                    }
                }
            }
            Expr::Print(_) | Expr::Println(_) => self.fail(
                "printing in an `across` loop: the passes run at the same time, so the order of \
                 the lines is not known"
                    .to_string(),
                e.span(),
            ),
            Expr::MethodCall(_)
            | Expr::IndirectCall(_)
            | Expr::InlineMlir(_)
            | Expr::SpawnOn(_)
            | Expr::TaskBlock(_)
            | Expr::Closure(_)
            | Expr::ComptimeBlock(_)
            | Expr::Grad(_)
            | Expr::Vjp(_)
            | Expr::Jvp(_) => self.fail(
                format!(
                    "{} in an `across` loop may write memory that the checker cannot see",
                    what(e)
                ),
                e.span(),
            ),
            // The rest hold only expressions.
            _ => {
                let mut operands: Vec<&Expr> = Vec::new();
                crate::syntax::visit_expr_pruned(e, &mut |s| {
                    if std::ptr::eq(s, e) {
                        return true;
                    }
                    operands.push(s);
                    false
                });
                for s in operands {
                    self.expr(s);
                }
            }
        }
    }

    /// Whether `e` evaluates to the same value in every pass of the `across` loop.
    fn pass_invariant(&self, e: &Expr) -> bool {
        let affine_outside = |f: &Affine| f.terms.keys().all(|v| v.ends_with("#outside"));
        match e {
            Expr::Number(_) | Expr::StringLiteral(_) => true,
            Expr::Identifier(id) => match self.lookup(id.name.as_ref()) {
                None => true,
                Some(Binding::Value(a, _) | Binding::Arm(Some(a), _)) => affine_outside(a),
                _ => false,
            },
            Expr::MemberAccess(m) => self.pass_invariant(&m.base),
            Expr::UnaryOp(u) => self.pass_invariant(&u.expr),
            Expr::AsCast(c) => self.pass_invariant(&c.expr),
            Expr::BinaryOp(b) => self.pass_invariant(&b.lhs) && self.pass_invariant(&b.rhs),
            Expr::RelationalOp(r) => self.pass_invariant(&r.lhs) && self.pass_invariant(&r.rhs),
            Expr::LogicalOp(l) => self.pass_invariant(&l.lhs) && self.pass_invariant(&l.rhs),
            Expr::EnumVariant(v) => v
                .payload
                .as_ref()
                .is_none_or(|ps| ps.iter().all(|p| self.pass_invariant(p))),
            Expr::Array(a) => a.elements.iter().all(|el| self.pass_invariant(el)),
            Expr::StructInit(s) => s.fields.iter().all(|(_, v)| self.pass_invariant(v)),
            Expr::Borrow(b) => !b.is_mut && self.pass_invariant(&b.expr),
            Expr::IndexAccess(ix) => {
                self.pass_invariant(&ix.base) && self.pass_invariant(&ix.index)
            }
            _ => false,
        }
    }

    /// The form of `e`, when the program computes it as an exact integer. A cast that may change
    /// the value, or arithmetic that may wrap, has no form: two passes could then meet.
    fn affine(&self, e: &Expr) -> Option<Affine> {
        match e {
            Expr::Number(n) => n.value.parse().ok().map(Affine::constant),
            Expr::Identifier(id) => match self.lookup(id.name.as_ref()) {
                Some(Binding::Index { key, .. }) => Some(Affine::var(key.clone())),
                Some(Binding::Value(a, _)) => Some(a.clone()),
                Some(Binding::Arm(a, _)) => a.clone(),
                Some(Binding::Tensor | Binding::Other) => None,
                // From outside the loop: the same in every pass.
                None => Some(Affine::var(format!("{}#outside", id.name))),
            },
            Expr::IndexAccess(ix) if matches!(&*ix.base, Expr::IndexAccess(_)) => {
                self.range_read(ix)
            }
            Expr::IndexAccess(ix) => {
                let Expr::Identifier(id) = &*ix.base else {
                    return None;
                };
                let name = id.name.as_ref();
                if self.claim_of(id) != Some(Claim::Distinct) {
                    return None;
                }
                let index = self.affine(&ix.index)?;
                let mut reads = self.distinct_reads.borrow_mut();
                let at = match reads.iter().position(|(t, f)| t == name && *f == index) {
                    Some(at) => at,
                    None => {
                        reads.push((name.to_string(), index));
                        reads.len() - 1
                    }
                };
                Some(Affine::var(format!("{name}#distinct{at}")))
            }
            Expr::AsCast(c) => {
                let form = self.affine(&c.expr)?;
                let (min, max) = scalar_of(&c.target_ty)
                    .as_ref()
                    .and_then(ComptimeInterpreter::integer_range)?;
                let holds = |(lo, hi): (i128, i128)| min <= lo && hi <= max;
                let source = c
                    .source_ty
                    .as_ref()
                    .and_then(scalar_of)
                    .as_ref()
                    .and_then(ComptimeInterpreter::integer_range);
                (source.is_some_and(holds) || self.bounds(&form, false, None).is_some_and(holds))
                    .then_some(form)
            }
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => {
                let form = self.affine(&u.expr)?.scale(-1)?;
                self.fits(&form, self.int_type(&u.expr).as_ref())
                    .then_some(form)
            }
            Expr::BinaryOp(b) => {
                let (l, r) = (self.affine(&b.lhs)?, self.affine(&b.rhs)?);
                let outside = |f: &Affine| f.terms.keys().all(|v| v.ends_with("#outside"));
                let form = match b.op {
                    BinaryOp::Add => l.add(&r, 1),
                    BinaryOp::Sub => l.add(&r, -1),
                    BinaryOp::Mul => match (l.as_constant(), r.as_constant()) {
                        (Some(k), _) => r.scale(k),
                        (_, Some(k)) => l.scale(k),
                        _ => None,
                    },
                    BinaryOp::Div | BinaryOp::Rem if outside(&l) && outside(&r) => {
                        // Made only of values from outside the loop, so the same in every pass.
                        let op = if b.op == BinaryOp::Div { '/' } else { '%' };
                        return Some(Affine::var(format!("({l:?}){op}({r:?})#outside")));
                    }
                    BinaryOp::Div | BinaryOp::Rem => self.part(&l, &r, b.op == BinaryOp::Div),
                    _ => None,
                }?;
                self.fits(&form, b.operand_ty.as_ref()).then_some(form)
            }
            _ => None,
        }
    }

    /// `v / n` or `v % n` as a variable of its own, when `v` is a loop index of the pass, `v` is
    /// never below zero, and `n` is a number above zero or a factor of the loop's end. Its key is
    /// the key of `v`, then `/` or `%`, then `n` in parentheses.
    fn part(&self, v: &Affine, n: &Affine, quotient: bool) -> Option<Affine> {
        let index = v.terms.keys().next()?;
        if *v != Affine::var(index.clone()) {
            return None;
        }
        if !self.ranges.contains_key(index) {
            return self.part_of_a_digit(index, n.as_constant()?, quotient);
        }
        if self.index_range(index)?.0 < 0 {
            return None;
        }
        let n = match n.as_constant() {
            Some(c) if c > 0 => c.to_string(),
            Some(_) => return None,
            None => {
                let (key, &c) = n.terms.iter().next()?;
                if n.terms.len() != 1
                    || c != 1
                    || n.constant != 0
                    || !self.end_factors.contains(key)
                {
                    return None;
                }
                key.clone()
            }
        };
        let op = if quotient { '/' } else { '%' };
        // The key cannot end with `#outside`, which marks a value from outside the loop.
        Some(Affine::var(format!("{index}{op}({n})")))
    }

    /// `key / n` or `key % n`, when `key` is a digit of a loop index and `n` a number above zero.
    /// The result is a digit again: `(v % 32) / 4` is `v / 4` below 8, and `(v / 4) % 8` is the
    /// same digit.
    fn part_of_a_digit(&self, key: &str, n: i64, quotient: bool) -> Option<Affine> {
        let (index, lo, hi) = self.digit_of(key)?;
        if n <= 0 {
            return None;
        }
        let (lo, hi) = match (quotient, hi) {
            (true, None) => (lo.checked_mul(n)?, None),
            // `(v % hi) / lo / n` is `(v % hi) / (lo * n)` when `lo * n` divides `hi`.
            (true, Some(hi)) => {
                let lo = lo.checked_mul(n)?;
                (hi % lo == 0).then_some((lo, Some(hi)))?
            }
            (false, None) => (lo, Some(lo.checked_mul(n)?)),
            // `(v % hi) / lo % n` is `(v % (lo * n)) / lo` when `n` divides `hi / lo`.
            (false, Some(hi)) => ((hi / lo) % n == 0).then_some((lo, Some(lo.checked_mul(n)?)))?,
        };
        if hi == Some(lo) {
            return Some(Affine::constant(0));
        }
        Some(Affine::var(digit_key(index, lo, hi)))
    }

    /// For the key of a digit of a loop index `v` that is never below zero: the key of `v`,
    /// `lo` and `hi`, for the digit `(v % hi) / lo`, or `v / lo` when there is no `hi`. `lo`
    /// divides `hi`. `v` itself is the digit with `lo` 1 and no `hi`.
    fn digit_of<'k>(&self, key: &'k str) -> Option<(&'k str, i64, Option<i64>)> {
        let number = |s: &str| s.parse::<i64>().ok().filter(|n| *n > 0);
        let (index, lo, hi) = match key.find(['/', '%']) {
            None => (key, 1, None),
            Some(at) => {
                let rest = &key[at..];
                let inside = |s: &'k str| s.strip_prefix('(')?.strip_suffix(')');
                let (lo, hi) = if let Some(n) = rest.strip_prefix('/') {
                    (number(inside(n)?)?, None)
                } else {
                    let rest = &rest[1..];
                    match rest.split_once(")/(") {
                        Some((hi, lo)) => (
                            number(lo.strip_suffix(')')?)?,
                            Some(number(hi.strip_prefix('(')?)?),
                        ),
                        None => (1, Some(number(inside(rest)?)?)),
                    }
                };
                (&key[..at], lo, hi)
            }
        };
        if !self.ranges.contains_key(index) || self.index_range(index)?.0 < 0 {
            return None;
        }
        Some((index, lo, hi))
    }

    /// The key of the loop index, whether the key is of `v / n`, and `n`, for a key that `part`
    /// made.
    fn part_of(key: &str) -> Option<(&str, bool, &str)> {
        let at = key.find(['/', '%'])?;
        let n = key[at + 1..].strip_prefix('(')?.strip_suffix(')')?;
        Some((&key[..at], &key[at..at + 1] == "/", n))
    }

    /// `c` when `cond` holds only in the pass whose variable is `c`: `v == c` or `c == v`, also
    /// as one side of `&&`.
    fn one_pass(&self, cond: &Expr) -> Option<i64> {
        match cond {
            Expr::RelationalOp(r) if r.op == RelationalOp::Eq => {
                let own = Affine::var(self.own.clone());
                let (l, r) = (self.affine(&r.lhs)?, self.affine(&r.rhs)?);
                if l == own {
                    r.as_constant()
                } else if r == own {
                    l.as_constant()
                } else {
                    None
                }
            }
            Expr::LogicalOp(l) if l.op == LogicalOp::And => {
                self.one_pass(&l.lhs).or_else(|| self.one_pass(&l.rhs))
            }
            _ => None,
        }
    }

    /// The integer type of `e`, when the checker recorded it.
    fn int_type(&self, e: &Expr) -> Option<ElementType> {
        match e {
            Expr::Number(n) => n.ty.clone(),
            Expr::BinaryOp(b) => b.operand_ty.clone(),
            Expr::AsCast(c) => scalar_of(&c.target_ty),
            Expr::UnaryOp(u) => self.int_type(&u.expr),
            Expr::Identifier(id) => match self.lookup(id.name.as_ref()) {
                Some(Binding::Index { ty, .. } | Binding::Value(_, ty) | Binding::Arm(_, ty)) => {
                    ty.clone()
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// The tensor and the form of the index of the read of a `Distinct` tensor whose key is
    /// `v`.
    fn distinct_read(&self, v: &str) -> Option<(String, Affine)> {
        let (_, at) = v.rsplit_once("#distinct")?;
        self.distinct_reads
            .borrow()
            .get(at.parse::<usize>().ok()?)
            .cloned()
    }

    /// The form `t[e][c]`, a read of the start or the end of a range of a `DisjointRanges` table.
    fn range_read(&self, ix: &crate::syntax::expr::IndexAccessExpr) -> Option<Affine> {
        let Expr::IndexAccess(row) = &*ix.base else {
            return None;
        };
        let Expr::Identifier(id) = &*row.base else {
            return None;
        };
        let name = id.name.as_ref();
        if self.claim_of(id) != Some(Claim::DisjointRanges) {
            return None;
        }
        let column = self
            .affine(&ix.index)?
            .as_constant()
            .filter(|c| *c == 0 || *c == 1)?;
        let index = self.affine(&row.index)?;
        let mut reads = self.range_reads.borrow_mut();
        let at = match reads
            .iter()
            .position(|(t, f, c)| t == name && *f == index && *c == column)
        {
            Some(at) => at,
            None => {
                reads.push((name.to_string(), index.clone(), column));
                reads.len() - 1
            }
        };
        // A read at an index that is the same in every pass is the same in every pass.
        let same = if index.terms.keys().all(|v| v.ends_with("#outside")) {
            "#outside"
        } else {
            ""
        };
        Some(Affine::var(format!("{name}#range{at}{same}")))
    }

    /// The table, the form of the index and the column of the read of a `DisjointRanges` table
    /// whose key is `v`.
    fn range_read_of(&self, v: &str) -> Option<(String, Affine, i64)> {
        let (_, at) = v.trim_end_matches("#outside").rsplit_once("#range")?;
        self.range_reads
            .borrow()
            .get(at.parse::<usize>().ok()?)
            .cloned()
    }

    /// The table and the form of the index of the row of a range whose key is `v`.
    fn row_of(&self, v: &str) -> Option<(String, Affine)> {
        let (_, at) = v.rsplit_once("#row")?;
        self.range_rows.get(at.parse::<usize>().ok()?).cloned()
    }

    /// Records each test `x < t[e][1]` in `cond`, also as one side of `&&`. `a <= b` is
    /// `a - 1 < b`, and `b > a` is `a < b`.
    fn below_end(&mut self, cond: &Expr) {
        match cond {
            Expr::LogicalOp(l) if l.op == LogicalOp::And => {
                self.below_end(&l.lhs);
                self.below_end(&l.rhs);
            }
            Expr::RelationalOp(r) => {
                let (a, b, step) = match r.op {
                    RelationalOp::Lt => (&r.lhs, &r.rhs, 0),
                    RelationalOp::Le => (&r.lhs, &r.rhs, 1),
                    RelationalOp::Gt => (&r.rhs, &r.lhs, 0),
                    RelationalOp::Ge => (&r.rhs, &r.lhs, 1),
                    _ => return,
                };
                // `a < b` is `x < end`, with `x = a - b + end`.
                let Some(d) = self
                    .affine(a)
                    .zip(self.affine(b))
                    .and_then(|(a, b)| a.add(&b, -1))
                    .and_then(|d| d.add(&Affine::constant(step), -1))
                else {
                    return;
                };
                let ends: Vec<String> = d
                    .terms
                    .iter()
                    .filter(|(v, c)| {
                        **c == -1 && self.range_read_of(v).is_some_and(|(_, _, c)| c == 1)
                    })
                    .map(|(v, _)| v.clone())
                    .collect();
                for end in ends {
                    if let Some(x) = d.clone().add(&Affine::var(end.clone()), 1) {
                        self.below_ends.push((x, end));
                    }
                }
            }
            _ => {}
        }
    }

    /// `form` with a row of a range in place of `x`, when `form` is `k * x` plus terms without
    /// `t[e][0]`, `x` is `t[e][0]` plus a value that is never below zero, and a test
    /// `x < t[e][1]` holds. Otherwise `form`.
    fn row(&mut self, form: Affine) -> Affine {
        let found = self.below_ends.iter().find_map(|(x, end)| {
            let (table, index, _) = self.range_read_of(end)?;
            // A range that is the same in every pass keeps no two passes apart.
            if index.terms.keys().all(|v| v.ends_with("#outside")) {
                return None;
            }
            let start = x.terms.iter().find_map(|(v, c)| {
                let (t, i, column) = self.range_read_of(v)?;
                (*c == 1 && t == table && i == index && column == 0).then(|| v.clone())
            })?;
            let rest = x.clone().add(&Affine::var(start.clone()), -1)?;
            let (lo, _) = self.bounds(&rest, false, None)?;
            let k = *form.terms.get(&start)?;
            let others = form.clone().add(&x.clone().scale(k)?, -1)?;
            (lo >= 0).then_some((table, index, k, others))
        });
        let Some((table, index, k, others)) = found else {
            return form;
        };
        let at = match self
            .range_rows
            .iter()
            .position(|(t, i)| *t == table && *i == index)
        {
            Some(at) => at,
            None => {
                self.range_rows.push((table.clone(), index));
                self.range_rows.len() - 1
            }
        };
        let row = Affine::var(format!("{table}#row{at}")).scale(k);
        row.and_then(|row| others.add(&row, 1)).unwrap_or(form)
    }

    /// The least and the greatest value of the loop index `v`, from its range or its type.
    fn index_range(&self, v: &str) -> Option<(i128, i128)> {
        // A read of a `Distinct` tensor or of a `DisjointRanges` table, or a row of a range, is
        // any value of its element type.
        let read = self
            .distinct_read(v)
            .map(|(t, _)| t)
            .or_else(|| self.range_read_of(v).map(|(t, ..)| t))
            .or_else(|| self.row_of(v).map(|(t, _)| t));
        if let Some(tensor) = read {
            return ComptimeInterpreter::integer_range(&self.claims[&tensor].2);
        }
        // `v` is never below zero. A remainder is below `n`, and neither part is above `v`.
        let nested = v.contains(")/(");
        if let Some((index, lo, Some(hi))) = nested.then(|| self.digit_of(v)).flatten() {
            let (_, top) = self.index_range(index)?;
            return Some((0, (top / lo as i128).min((hi / lo) as i128 - 1)));
        }
        if let Some((index, quotient, n)) = Self::part_of(v) {
            let (lo, hi) = self.index_range(index)?;
            return Some(match (n.parse::<i128>(), quotient) {
                (Ok(n), true) => (lo / n, hi / n),
                (Ok(n), false) => (0, hi.min(n - 1)),
                (Err(_), true) => (-hi, hi),
                (Err(_), false) => (0, hi),
            });
        }
        match self.ranges.get(v).copied().flatten() {
            Some((a, b)) if b > a => Some((a as i128, b as i128 - 1)),
            _ => self.type_ranges.get(v).copied(),
        }
    }

    /// The least and the greatest value of `form`. `fallback` gives the range of a variable
    /// whose range the proof does not know. With `passes_only`, a value from outside the loop
    /// counts as zero. The result is `None` when a variable has no known range and there is no
    /// `fallback`, or when a bound does not fit an `i128`.
    fn bounds(
        &self,
        form: &Affine,
        passes_only: bool,
        fallback: Option<(i128, i128)>,
    ) -> Option<(i128, i128)> {
        let (mut lo, mut hi) = (form.constant as i128, form.constant as i128);
        for (v, &c) in &form.terms {
            if passes_only && v.ends_with("#outside") {
                continue;
            }
            let (a, b) = self.index_range(v).or(fallback)?;
            let (x, y) = ((c as i128).checked_mul(a)?, (c as i128).checked_mul(b)?);
            lo = lo.checked_add(x.min(y))?;
            hi = hi.checked_add(x.max(y))?;
        }
        Some((lo, hi))
    }

    /// Whether the program computes `form` in `ty` without a wrap that can make two passes meet.
    /// A coefficient or the constant must fit the type. A value from outside the loop is the same
    /// in every pass, so it moves every pass by the same amount. Then the passes must spread over
    /// fewer values than the type has. Without such a value, each value must fit the type.
    fn fits(&self, form: &Affine, ty: Option<&ElementType>) -> bool {
        let Some((min, max)) = ty.and_then(ComptimeInterpreter::integer_range) else {
            return false;
        };
        let small = |c: i64| (c.unsigned_abs() as i128) <= max;
        if !(form.terms.values().all(|&c| small(c)) && small(form.constant)) {
            return false;
        }
        // An index whose type the proof does not know has the type of the arithmetic.
        let Some((lo, hi)) = self.bounds(form, true, Some((min, max))) else {
            return false;
        };
        if form.terms.keys().any(|v| v.ends_with("#outside")) {
            // For an `i128`, `max - min` is 2^128 - 1, which only a `u128` holds.
            hi.abs_diff(lo) <= max.abs_diff(min)
        } else {
            min <= lo && hi <= max
        }
    }

    /// Whether two passes that compute `form` to the same value are the same pass.
    fn fixes_own(&self, form: &Affine) -> bool {
        self.fixes_own_with(form, None)
    }

    /// As `fixes_own`, for two forms that differ by the constant `gap`: `form` and
    /// `form + gap`. The gap is one more digit, `gap * d` with `d` 0 or 1. So two passes never
    /// meet when the passes and the digit together are a mixed-radix number, as for
    /// `out[2 * j]` and `out[2 * j + 1]`, or `out[j]` and `out[j + 32]` with `j` below 32.
    fn fixes_own_with(&self, form: &Affine, gap: Option<i64>) -> bool {
        self.fixes_with(form, &self.own, gap)
    }

    /// As `fixes_own_with`, for the variable `key` of the pass.
    fn fixes_with(&self, form: &Affine, key: &str, gap: Option<i64>) -> bool {
        // Two passes with the same value of `idx[e]`, or a row of the range `e`, have the same
        // `e`.
        let fixes = |v: &String| {
            v == key
                || self
                    .distinct_read(v)
                    .or_else(|| self.row_of(v))
                    .is_some_and(|(_, index)| self.fixes_with(&index, key, None))
        };
        if !form.terms.keys().any(fixes) {
            return false;
        }
        // A value from outside the loop is the same in both passes, so it cancels.
        let mut digits: Vec<(i64, Option<i64>)> = form
            .terms
            .iter()
            .filter(|(v, _)| !v.ends_with("#outside"))
            .map(|(v, c)| {
                // The number of values that `v` can have. A digit `(v % hi) / lo` has at most
                // `hi / lo`.
                let digit = match self.digit_of(v) {
                    Some((_, lo, Some(hi))) if lo > 1 => Some(hi / lo),
                    _ => None,
                };
                let span = match Self::part_of(v) {
                    _ if digit.is_some() => self
                        .index_range(v)
                        .and_then(|(lo, hi)| i64::try_from(hi - lo + 1).ok())
                        .or(digit),
                    Some((index, ..)) if self.ranges.get(index).copied().flatten().is_some() => {
                        self.index_range(v)
                            .and_then(|(lo, hi)| i64::try_from(hi - lo + 1).ok())
                    }
                    Some(_) => None,
                    None => self
                        .ranges
                        .get(v)
                        .copied()
                        .flatten()
                        .map(|(lo, hi)| hi - lo),
                };
                (c.abs(), span)
            })
            .collect();
        if let Some(gap) = gap {
            digits.push((gap, Some(2)));
        }
        // For equal coefficients, a smaller range goes first, and a range of unknown size last.
        digits.sort_by_key(|&(c, span)| (c, span.unwrap_or(i64::MAX)));
        let last = digits.len() - 1;
        let mut most: i64 = 0;
        for (i, (c, span)) in digits.into_iter().enumerate() {
            if c <= most {
                return false;
            }
            match span {
                Some(s) if s >= 1 => match c.checked_mul(s - 1).and_then(|x| most.checked_add(x)) {
                    Some(m) => most = m,
                    None => return false,
                },
                _ if i == last => {}
                _ => return false,
            }
        }
        true
    }

    /// Whether two passes that make `x` and `y` equal are the same pass, when the loop's
    /// variable has the same coefficient `a` in both. Passes `v` and `v'` meet only when
    /// `a * (v - v')` equals what the other terms differ by. When that difference is always
    /// smaller than `a`, `v` is `v'`: `out[4 * x + c]` with `c` below 3 and `out[4 * x + 3]`.
    fn own_term_decides(&self, x: &Affine, y: &Affine) -> bool {
        let (Some(&a), Some(&b)) = (x.terms.get(&self.own), y.terms.get(&self.own)) else {
            return false;
        };
        // A value from outside the loop is the same in both passes. It cancels only when both
        // forms have it with the same coefficient.
        let outside = |f: &Affine| {
            f.terms
                .iter()
                .filter(|(v, _)| v.ends_with("#outside"))
                .map(|(v, c)| (v.clone(), *c))
                .collect::<Vec<_>>()
        };
        if a != b || outside(x) != outside(y) {
            return false;
        }
        // Each pass gives its other loop indices their own values.
        let mut lo = y.constant as i128 - x.constant as i128;
        let mut hi = lo;
        for (form, sign) in [(y, 1i128), (x, -1i128)] {
            for (v, &c) in &form.terms {
                if *v == self.own || v.ends_with("#outside") {
                    continue;
                }
                let Some((p, q)) = self.index_range(v) else {
                    return false;
                };
                let (s, t) = (sign * c as i128 * p, sign * c as i128 * q);
                lo += s.min(t);
                hi += s.max(t);
            }
        }
        let a = (a as i128).abs();
        -a < lo && hi < a
    }

    /// Whether one index of `x` and `y` fixes `v / n` and another fixes `v % n`, for one `n`, so
    /// that the two together fix `v`.
    fn parts_fix_own(&self, x: &[Option<Affine>], y: &[Option<Affine>]) -> bool {
        let fixed = |key: &str| {
            x.iter().zip(y).any(|(x, y)| match (x, y) {
                (Some(x), Some(y)) if x == y => self.fixes_with(x, key, None),
                (Some(x), Some(y)) if x.terms == y.terms => x
                    .constant
                    .checked_sub(y.constant)
                    .and_then(i64::checked_abs)
                    .is_some_and(|gap| self.fixes_with(x, key, Some(gap))),
                _ => false,
            })
        };
        x.iter()
            .flatten()
            .flat_map(|f| f.terms.keys())
            .filter_map(|k| Self::part_of(k))
            .filter(|(own, quotient, _)| *own == self.own && *quotient)
            .any(|(own, _, n)| fixed(&format!("{own}/({n})")) && fixed(&format!("{own}%({n})")))
    }

    /// Whether the indices of `x` and `y` together fix every digit of the loop's variable `v`.
    /// The parts of `v` that they use cut `v` at numbers that each divide the next, such as
    /// `v % 4`, `(v % 32) / 4` and `v / 32`, which cut it at 4 and 32. Each part becomes a sum
    /// of the digits between the cuts, so `v / 4` is `(v % 32) / 4 + 8 * (v / 32)`. Then each
    /// digit must be fixed, as `parts_fix_own` asks of `v / n` and `v % n`.
    fn digits_fix_own(&self, x: &[Option<Affine>], y: &[Option<Affine>]) -> bool {
        let own = self.own.as_str();
        let mut cuts = std::collections::BTreeSet::from([1i64]);
        for form in x.iter().chain(y).flatten() {
            for (index, lo, hi) in form.terms.keys().filter_map(|k| self.digit_of(k)) {
                if index == own {
                    cuts.insert(lo);
                    cuts.extend(hi);
                }
            }
        }
        let cuts: Vec<i64> = cuts.into_iter().collect();
        if cuts.len() < 2 || cuts.windows(2).any(|w| w[1] % w[0] != 0) {
            return false;
        }
        // The digits: one between each two cuts, and `v / last` above the last cut.
        let digits: Vec<(i64, Option<i64>)> = cuts
            .iter()
            .enumerate()
            .map(|(i, &lo)| (lo, cuts.get(i + 1).copied()))
            .collect();
        let split = |form: &Affine| -> Option<Affine> {
            let mut out = Affine::constant(form.constant);
            for (k, &c) in &form.terms {
                let part = match self.digit_of(k) {
                    Some((index, lo, hi)) if index == own => {
                        // `(v % hi) / lo` is the sum of the digits from `lo` up to `hi`.
                        let mut sum = Affine::constant(0);
                        for &(cut, next) in digits
                            .iter()
                            .filter(|(cut, _)| *cut >= lo && hi.is_none_or(|hi| *cut < hi))
                        {
                            let digit = Affine::var(digit_key(own, cut, next));
                            sum = sum.add(&digit.scale(cut / lo)?, 1)?;
                        }
                        sum
                    }
                    _ => Affine::var(k.clone()),
                };
                out = out.add(&part.scale(c)?, 1)?;
            }
            Some(out)
        };
        let x: Vec<Option<Affine>> = x.iter().map(|f| f.as_ref().and_then(split)).collect();
        let y: Vec<Option<Affine>> = y.iter().map(|f| f.as_ref().and_then(split)).collect();
        let fixed = |key: &str| {
            x.iter().zip(&y).any(|(x, y)| match (x, y) {
                (Some(x), Some(y)) if x == y => self.fixes_with(x, key, None),
                (Some(x), Some(y)) if x.terms == y.terms => x
                    .constant
                    .checked_sub(y.constant)
                    .and_then(i64::checked_abs)
                    .is_some_and(|gap| self.fixes_with(x, key, Some(gap))),
                _ => false,
            })
        };
        // A digit that is zero in every pass needs no index.
        digits.iter().all(|&(lo, hi)| {
            let key = digit_key(own, lo, hi);
            self.index_range(&key).is_some_and(|(a, b)| a == b) || fixed(&key)
        })
    }

    fn check(&self, own: &str, level: &str) -> Option<(String, Span)> {
        for (name, accesses) in &self.accesses {
            if accesses.iter().any(|a| a.atomic) {
                let plain = accesses
                    .iter()
                    .find(|a| !a.atomic)
                    .map(|a| a.span)
                    .or_else(|| self.whole.get(name).copied());
                if let Some(at) = plain {
                    return Some((
                        format!(
                            "the passes of this {level} loop change `{name}` with atomic \
                             operations, so every access to it in the loop must be one"
                        ),
                        at,
                    ));
                }
                continue;
            }
            if let Some(&at) = self.whole.get(name) {
                if accesses.iter().any(|a| a.write) {
                    return Some((
                        format!(
                            "a pass uses all of `{name}`, which the passes of this {level} loop \
                             write"
                        ),
                        at,
                    ));
                }
            }
            for w in accesses.iter().filter(|a| a.write) {
                for other in accesses {
                    // One pass makes both.
                    if w.pass.is_some() && w.pass == other.pass {
                        continue;
                    }
                    let apart = w
                        .indices
                        .iter()
                        .zip(&other.indices)
                        .any(|(x, y)| match (x, y) {
                            (Some(x), Some(y)) if self.slots_apart(x, y) => true,
                            (Some(x), Some(y)) if x == y => {
                                self.fixes_own(x) || self.own_term_decides(x, y)
                            }
                            (Some(x), Some(y)) if x.terms == y.terms => {
                                x.constant
                                    .checked_sub(y.constant)
                                    .and_then(i64::checked_abs)
                                    .is_some_and(|gap| self.fixes_own_with(x, Some(gap)))
                                    || self.own_term_decides(x, y)
                            }
                            (Some(x), Some(y)) => self.own_term_decides(x, y),
                            _ => false,
                        })
                        || self.parts_fix_own(&w.indices, &other.indices)
                        || self.digits_fix_own(&w.indices, &other.indices);
                    if apart {
                        continue;
                    }
                    let why = if std::ptr::eq(w, other) {
                        format!(
                            "two passes of this {level} loop may write the same element of \
                             `{name}`: an index of the write must fix `{own}`"
                        )
                    } else if other.write {
                        format!(
                            "two passes of this {level} loop may write the same element of \
                             `{name}`: the writes must use the same index that fixes `{own}`, \
                             or indices that no two passes make equal, such as `2 * {own}` and \
                             `2 * {own} + 1`"
                        )
                    } else {
                        format!(
                            "a pass of this {level} loop may read an element of `{name}` that \
                             another pass writes: the read must use the same index as the \
                             write, one that fixes `{own}`"
                        )
                    };
                    return Some((why, other.span));
                }
            }
        }
        None
    }
}

/// The key of the digit `(index % hi) / lo` of a loop index, or of `index / lo` when there is no
/// `hi`. The keys of `v / n` and `v % n` are those that `part` makes.
fn digit_key(index: &str, lo: i64, hi: Option<i64>) -> String {
    match (lo, hi) {
        (1, None) => index.to_string(),
        (lo, None) => format!("{index}/({lo})"),
        (1, Some(hi)) => format!("{index}%({hi})"),
        (lo, Some(hi)) => format!("{index}%({hi})/({lo})"),
    }
}

/// The name of an expression that the proof cannot see into, for a message.
fn what(e: &Expr) -> &'static str {
    match e {
        Expr::MethodCall(_) => "a method call",
        Expr::IndirectCall(_) => "a call through a function value",
        Expr::InlineMlir(_) => "an `mlir!` block",
        Expr::SpawnOn(_) => "a `spawn on` region",
        Expr::TaskBlock(_) => "a task",
        Expr::Closure(_) => "a closure",
        Expr::ComptimeBlock(_) => "a `comptime` block",
        _ => "a derivative",
    }
}
