//===- stmt.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Semantic analysis for statements, verifying types, variable definitions, and scoping.
//
//===----------------------------------------------------------------------===//

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::*;

use crate::hir;
use crate::hir::borrow_cx::{BlockUses, StoreHolder};
use crate::hir::env::{AssignmentTarget, BorrowRecord};

/// The constant values and the scope of each, read before a statement that is a call.
pub(crate) struct ValuesBeforeACall {
    values: HashMap<crate::symbol::Symbol, Value>,
    scopes: HashMap<crate::symbol::Symbol, usize>,
}

/// The integer type of an expression, and whether its range is a fact, as `prover_int_type`
/// gives it.
type ProverIntType = Option<(ElementType, bool)>;

/// The facts of the current function, lowered for the prover. A new fact is lowered once, and a
/// change of the facts or of a type that a fact used undoes only the facts from that point on. A
/// goal changes the prover only until `with_cached_proof_facts` rolls it back.
pub(crate) struct ProofCache {
    /// The facts that `prover` holds.
    facts: crate::hir::fact_list::FactList,
    /// For each fact of `facts`, the size of the cache before the fact was lowered.
    entries: Vec<CachedFactEntry>,
    prover: hir::prover::SmtProver,
    calls: CallNames,
    warnings: Vec<String>,
    ranges: RangeFacts,
    types: TypeDependencies,
    /// What the checker held at the last sync, to see a change that `types` does not record.
    cached_return_type: Option<Type>,
    cached_extent_homes_len: usize,
    cached_body_values: Vec<crate::hir::env::BodyValue>,
}

impl Default for ProofCache {
    fn default() -> Self {
        Self {
            facts: Default::default(),
            entries: Vec::new(),
            prover: hir::prover::SmtProver::new(),
            calls: CallNames::default(),
            warnings: Vec::new(),
            ranges: RangeFacts::default(),
            types: TypeDependencies::default(),
            cached_return_type: None,
            cached_extent_homes_len: 0,
            cached_body_values: Vec::new(),
        }
    }
}

/// The facts about a range whose ends are not constants, which each proof writes out for the
/// numbers that it reads.
#[derive(Clone, Default, Debug, PartialEq)]
pub(crate) struct RangeFacts {
    /// Each fact `$all(a, b, v, c)`.
    quantified: Vec<Expr>,
    /// Each element read `a[i]` of the other facts, as `(a, i)`.
    reads: Vec<(Expr, Expr)>,
    /// Each fact `x == y` of two names, as `(x, y)`.
    equal_names: Vec<(Expr, Expr)>,
    /// How many names `$witness_N` the facts made.
    witnesses: usize,
}

/// The size of a `RangeFacts` at one moment. `RangeFacts::rollback` goes back to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RangeFactsCheckpoint {
    quantified_len: usize,
    reads_len: usize,
    equal_names_len: usize,
    witnesses: usize,
}

impl RangeFacts {
    fn checkpoint(&self) -> RangeFactsCheckpoint {
        RangeFactsCheckpoint {
            quantified_len: self.quantified.len(),
            reads_len: self.reads.len(),
            equal_names_len: self.equal_names.len(),
            witnesses: self.witnesses,
        }
    }

    fn rollback(&mut self, cp: RangeFactsCheckpoint) {
        self.quantified.truncate(cp.quantified_len);
        self.reads.truncate(cp.reads_len);
        self.equal_names.truncate(cp.equal_names_len);
        self.witnesses = cp.witnesses;
    }
}

/// The most facts that one proof writes out from the facts `$all(..)`.
const MAX_RANGE_INSTANCES: usize = 256;

/// The size of a `ProofCache` before one of its facts was lowered.
#[derive(Clone, Copy)]
struct CachedFactEntry {
    prover_cp: hir::prover::ProverCheckpoint,
    calls_cp: CallNamesCheckpoint,
    ranges_cp: RangeFactsCheckpoint,
    warnings_len: usize,
    id_dep_log_len: usize,
    other_deps_len: usize,
}

/// A type that the lowering of a fact read, of an expression that is not a name.
struct OtherDependency {
    /// The first fact that read it.
    fact: usize,
    expr: Expr,
    ty: ProverIntType,
    /// Structural key of the parts that `check_expr_type_probe` reads, for O(1) deduplication.
    key: String,
    /// The names in `expr` whose bindings `check_expr_type_probe` reads.
    names: Box<[crate::symbol::Symbol]>,
}

/// Encodes the parts of `e` that `check_expr_type_probe` inspects, and collects the variable and
/// callee names whose bindings it reads. Two expressions with one key always get the same type in
/// one checker state.
fn write_probe_key(
    e: &Expr,
    key: &mut crate::syntax::identity::SemanticKey,
    names: &mut Vec<crate::symbol::Symbol>,
) {
    match e {
        Expr::Identifier(id) => {
            names.push(id.name.clone());
            match id.local {
                Some(local) => key.atom("id", format_args!("{}@{}", id.name, local.0)),
                None => key.atom("id", &id.name),
            }
        }
        Expr::Borrow(b) => {
            key.begin(if b.is_mut { "mutref" } else { "ref" });
            write_probe_key(&b.expr, key, names);
            key.end();
        }
        Expr::Dereference(d) => {
            key.begin("deref");
            write_probe_key(&d.expr, key, names);
            key.end();
        }
        Expr::MemberAccess(m) => {
            key.begin("member");
            write_probe_key(&m.base, key, names);
            key.atom("field", &m.member);
            key.end();
        }
        Expr::StructInit(s) => {
            key.atom("struct", &s.name);
        }
        Expr::IndexAccess(ix) => {
            key.begin(if matches!(&*ix.index, Expr::Range(_)) {
                "slice"
            } else {
                "index"
            });
            write_probe_key(&ix.base, key, names);
            key.end();
        }
        Expr::AsCast(c) => {
            key.atom("cast", format_args!("{:?}", c.target_ty));
        }
        Expr::FunctionCall(fc) => {
            names.push(fc.name.clone());
            key.atom("call", &fc.name);
        }
        _ => {
            key.atom("other", "");
        }
    }
}

/// The types that the lowered facts read. When a type changes, the facts from the first fact
/// that read it on must be lowered again.
#[derive(Default)]
struct TypeDependencies {
    /// The type of each variable that a fact read, and the first fact that read it.
    id_deps: rustc_hash::FxHashMap<hir::prover::Var, (usize, ProverIntType)>,
    /// The keys of `id_deps`, in the order they were added, so that a rollback can remove them.
    id_dep_log: Vec<hir::prover::Var>,
    /// The variables in `id_deps` with each name, so `mark_dirty` checks each local of that name.
    id_by_name: rustc_hash::FxHashMap<crate::symbol::Symbol, Vec<hir::prover::Var>>,
    other_deps: Vec<OtherDependency>,
    /// Keys of `other_deps`, so repeated expressions deduplicate in O(1).
    other_keys: rustc_hash::FxHashSet<String>,
    /// The positions in `other_deps` of the expressions that each name is in.
    other_by_name: rustc_hash::FxHashMap<crate::symbol::Symbol, Vec<usize>>,
    /// The names of `id_by_name` and `other_by_name` whose type may have changed since the last
    /// sync.
    dirty_names: rustc_hash::FxHashSet<crate::symbol::Symbol>,
    /// Each type may have changed since the last sync.
    force_recheck_types: bool,
}

impl TypeDependencies {
    /// Notes that the fact at `fact` read the type `ty` of `e`.
    fn record(&mut self, fact: usize, e: &Expr, ty: &ProverIntType) {
        match e {
            Expr::Identifier(id) => {
                let var = hir::prover::Var::of(id);
                // A type does not change during a sync, so the first read is enough.
                if self.id_deps.contains_key(&var) {
                    return;
                }
                self.id_deps.insert(var.clone(), (fact, ty.clone()));
                self.id_dep_log.push(var.clone());
                self.id_by_name
                    .entry(var.name.clone())
                    .or_default()
                    .push(var);
            }
            // Only these non-identifier forms can get a scope- or table-dependent scalar type
            // from `check_expr_type_probe`.
            Expr::Dereference(_)
            | Expr::MemberAccess(_)
            | Expr::IndexAccess(_)
            | Expr::FunctionCall(_) => {
                let mut key = crate::syntax::identity::SemanticKey::default();
                let mut names = Vec::new();
                write_probe_key(e, &mut key, &mut names);
                // An expression with no names does not depend on any variable or scope.
                if names.is_empty() {
                    return;
                }
                let key = key.finish();
                if self.other_keys.contains(&key) {
                    return;
                }
                names.sort();
                names.dedup();
                let at = self.other_deps.len();
                for name in &names {
                    self.other_by_name.entry(name.clone()).or_default().push(at);
                }
                self.other_keys.insert(key.clone());
                self.other_deps.push(OtherDependency {
                    fact,
                    expr: e.clone(),
                    ty: ty.clone(),
                    key,
                    names: names.into_boxed_slice(),
                });
            }
            _ => {
                assert!(
                    ty.is_none() || matches!(e, Expr::AsCast(_)),
                    "a new expression kind in check_expr_type_probe must be tracked here"
                );
            }
        }
    }

    fn mark_dirty(&mut self, name: &str) {
        if self.id_by_name.contains_key(name) || self.other_by_name.contains_key(name) {
            self.dirty_names.insert(name.into());
        }
    }

    /// Removes the types that the facts from `entry` on read.
    fn rollback(&mut self, entry: &CachedFactEntry) {
        for var in self.id_dep_log.drain(entry.id_dep_log_len..).rev() {
            self.id_deps.remove(&var);
            let vars = self
                .id_by_name
                .get_mut(&var.name)
                .expect("each recorded variable is indexed by name");
            let popped = vars.pop();
            assert_eq!(popped.as_ref(), Some(&var));
            if vars.is_empty() {
                self.id_by_name.remove(&var.name);
            }
        }
        let len = entry.other_deps_len;
        for dep in self.other_deps.drain(len..) {
            self.other_keys.remove(&dep.key);
            for name in dep.names.iter() {
                // An earlier expression of the rollback may have removed each position already.
                let Some(positions) = self.other_by_name.get_mut(name) else {
                    continue;
                };
                positions.truncate(positions.partition_point(|&at| at < len));
                if positions.is_empty() {
                    self.other_by_name.remove(name);
                }
            }
        }
    }
}

impl ProofCache {
    /// The size of the cache now, for the fact that is lowered next.
    fn entry(&self) -> CachedFactEntry {
        CachedFactEntry {
            prover_cp: self.prover.checkpoint(),
            calls_cp: self.calls.checkpoint(),
            ranges_cp: self.ranges.checkpoint(),
            warnings_len: self.warnings.len(),
            id_dep_log_len: self.types.id_dep_log.len(),
            other_deps_len: self.types.other_deps.len(),
        }
    }

    /// Undoes the lowering of each fact from `keep` on.
    fn rollback_to(&mut self, keep: usize) {
        let entry = self.entries[keep];
        self.entries.truncate(keep);
        self.prover.rollback(entry.prover_cp);
        self.calls.rollback(entry.calls_cp);
        self.ranges.rollback(entry.ranges_cp);
        self.warnings.truncate(entry.warnings_len);
        self.types.rollback(&entry);
    }

    /// Each type that a fact read may have changed, such as after a `CheckerSnapshot::restore`.
    pub(crate) fn mark_all_types_dirty(&mut self) {
        self.types.force_recheck_types = true;
    }
}

/// How deep the prover follows calls in the `ensures` of a callee. Past this depth a call gets
/// a name but no facts, so a contract that calls its own function cannot add facts forever.
const CONTRACT_CALL_DEPTH: usize = 3;

/// The names the prover gives calls, `$call_N`.
#[derive(Clone, Default)]
pub(crate) struct CallNames {
    count: usize,
    /// The name of each call to a function that writes only its own variables, by the callee and
    /// the arguments. Such a function returns the same value for the same arguments.
    same_value: HashMap<String, Expr>,
    /// How many callee `ensures` the call being named is inside.
    depth: usize,
    /// The keys of `same_value`, in the order they were added, so that a rollback can remove them.
    added_same_value: Vec<String>,
}

/// The size of a `CallNames` at one moment. `CallNames::rollback` goes back to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CallNamesCheckpoint {
    count: usize,
    added_len: usize,
}

impl CallNames {
    pub(crate) fn checkpoint(&self) -> CallNamesCheckpoint {
        CallNamesCheckpoint {
            count: self.count,
            added_len: self.added_same_value.len(),
        }
    }

    pub(crate) fn rollback(&mut self, cp: CallNamesCheckpoint) {
        assert_eq!(
            self.depth, 0,
            "a rollback of the call names inside a callee `ensures`"
        );
        assert!(cp.count <= self.count && cp.added_len <= self.added_same_value.len());
        self.count = cp.count;
        for key in self.added_same_value.drain(cp.added_len..) {
            self.same_value.remove(&key);
        }
    }
}

/// The compile-time values before a loop body.
pub(crate) enum ValuesBeforeALoop {
    /// Inside a `comptime` block, where the loop runs: all the values as one map, and the
    /// scope of each name.
    Comptime {
        values: HashMap<crate::symbol::Symbol, Value>,
        scopes: HashMap<crate::symbol::Symbol, usize>,
    },
    /// A run-time loop: the scopes as they were. A copy shares the shards of the values.
    RunTime(Vec<crate::hir::scope_values::ScopeValues>),
}

/// See [`TypeChecker::save_flow_state`].
pub(crate) struct FlowState {
    moved: crate::hir::borrow_cx::MovedMarks,
    borrows: crate::hir::borrow_cx::BorrowTable,
    drops: crate::hir::check::drops::DropFrames,
    loop_exit_borrows: crate::hir::borrow_cx::LoopExitBorrowCount,
}

/// Where a field path of a value leads: see [`TypeChecker::field_path_end`].
enum FieldPathEnd {
    /// A place inside the value, such as `q.n`.
    Inside,
    /// A field that holds a reference, such as `c.cur`. A borrow recorded there is a borrow of
    /// the field, or a reborrow of what the field points at.
    AtAReference,
    /// A place behind a reference that a field holds, such as `o.r.n` with `r : &Inner`.
    BehindAReference,
}
use crate::hir::check_state::{ComptimeEvalContext, Fact};
use crate::hir::comptime_interpreter::{
    ComptimeFunctionBodies, ComptimeInterpreter, ComptimeObservation,
};
use crate::syntax;

/// What a loop's header names for its body. The header runs before every pass.
#[derive(Clone, Copy)]
pub(crate) struct LoopHeader<'e> {
    /// The variable a `for` loop declares.
    pub(crate) binds: Option<crate::syntax::LocalId>,
    /// The iterator a `for` loop takes each value from.
    pub(crate) evaluates: Option<&'e Expr>,
}

/// A loop that the checker is in. Each invariant must hold at the start of each pass, so the
/// checker proves it for the next pass at the end of the body and at each `continue`.
#[derive(Clone)]
pub(crate) struct InvariantLoop {
    invariants: Vec<Expr>,
    /// The first scope of the loop. It and the scopes above it hold the variables of the body.
    scope: usize,
    /// The variable of a `for` loop, and its value in the next pass when the checker knows it.
    next: Option<(hir::prover::Var, Option<Expr>)>,
    /// Each pointer that a pointer clause of an invariant names and the body assigns, with the
    /// base that it gets at the start of a pass.
    pass_bases: Vec<(hir::prover::Var, usize)>,
    /// The facts that can hold where the loop ends: each invariant that the prover models, and
    /// `!c` for a `while c` loop.
    exit_facts: Vec<Expr>,
    /// For each fact of `exit_facts`, the first `break` of the loop where it may not hold.
    lost_at: Vec<Option<Span>>,
    /// Whether a `break` ends the loop.
    breaks: bool,
}

/// The goal `q`, `$all(a, b, v, c)`, as `b == e + n && $all(a, e, v, c) && c(e) && .. &&
/// c(e + n - 1)` for a fact `$all(a, e, ..)` among `facts` and a number `n` from 1 to 16. The forms
/// of `b` and `e` give `n`, and the goal `b == e + n` checks it, as a cast in them can wrap. `None`
/// when no fact has the start of `q` and such an end.
fn extend_a_range_fact(
    q: &crate::hir::check::range_quantifiers::Quantifier<'_>,
    facts: &[Expr],
) -> Option<Expr> {
    use crate::hir::check::range_quantifiers::{distance_through_casts, quantifier, Candidate};
    let start = crate::hir::prover::to_source(q.at)?;
    let fact = facts.iter().filter_map(quantifier).find(|f| {
        f.all
            && crate::hir::prover::to_source(f.at).as_ref() == Some(&start)
            && distance_through_casts(f.end, q.end).is_some_and(|n| (1..=16).contains(&n))
    })?;
    let n = distance_through_casts(fact.end, q.end)?;
    let plus = |k: i128| match k {
        0 => fact.end.clone(),
        _ => Expr::BinaryOp(BinaryOpExpr {
            lhs: Box::new(fact.end.clone()),
            op: BinaryOp::Add,
            rhs: Box::new(Expr::Number(NumberExpr::new(
                k.to_string(),
                Some(ElementType::I64),
                Span::default(),
            ))),
            span: Span::default(),
            operand_ty: Some(ElementType::I64),
        }),
    };
    let the_end = Expr::RelationalOp(RelationalOpExpr {
        lhs: Box::new(q.end.clone()),
        op: RelationalOp::Eq,
        rhs: Box::new(plus(n)),
        span: Span::default(),
        operand_ty: Some(ElementType::I64),
    });
    let old = Expr::FunctionCall(FunctionCallExpr::by_the_compiler(
        "$all".into(),
        vec![
            q.at.clone(),
            fact.end.clone(),
            Expr::Identifier(IdentifierExpr::new(q.var.clone(), Span::default())),
            q.body.clone(),
        ],
        Span::default(),
    ));
    let mut covered = Expr::LogicalOp(LogicalOpExpr {
        lhs: Box::new(the_end),
        op: LogicalOp::And,
        rhs: Box::new(old),
        span: Span::default(),
    });
    for k in 0..n {
        let each = q.body_at(&Candidate {
            int: plus(k),
            index: None,
        })?;
        covered = Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(covered),
            op: LogicalOp::And,
            rhs: Box::new(each),
            span: Span::default(),
        });
    }
    Some(covered)
}

/// Pushes each part of the conjunction `e`, as `a`, `b` and `c` of `a && (b && c)`, to `parts`.
fn conjuncts<'e>(e: &'e Expr, parts: &mut Vec<&'e Expr>) {
    match e {
        Expr::LogicalOp(l) if l.op == LogicalOp::And => {
            conjuncts(&l.lhs, parts);
            conjuncts(&l.rhs, parts);
        }
        _ => parts.push(e),
    }
}

/// Whether the loop invariant `inv` is a pointer clause, which the raw-pointer facts prove.
fn is_pointer_clause(inv: &Expr) -> bool {
    crate::hir::check::pointer_facts::read_clause(inv).is_some()
}

/// The name of a marker in the prover's facts. It holds a loop invariant that a `break` lost, for
/// the note of a later error. The prover skips it.
const LOST_INVARIANT: &str = "$lost_invariant";

/// The marker for the invariant `inv`, whose fact after the loop is `fact`, and which may not
/// hold at the `break` at `at_break`.
fn lost_invariant_marker(fact: Expr, inv: &Expr, at_break: Span) -> Expr {
    let at = |span| Expr::Number(syntax::expr::NumberExpr::new("0".to_string(), None, span));
    let args = vec![fact, at(inv.span()), at(at_break)];
    Expr::FunctionCall(syntax::expr::FunctionCallExpr::new(
        LOST_INVARIANT.into(),
        None,
        args,
        Span::default(),
    ))
}

/// The fact of a marker, the line of its invariant and the place of its `break`.
pub(crate) fn read_lost_invariant(e: &Expr) -> Option<(&Expr, usize, Span)> {
    match e {
        Expr::FunctionCall(fc) if fc.name.as_ref() == LOST_INVARIANT => {
            Some((&fc.args[0], fc.args[1].span().line, fc.args[2].span()))
        }
        _ => None,
    }
}

/// The facts that can hold where the loop `body` ends: the invariants that the prover models,
/// and `!c` when the body is the `if c { .. } else { break; }` of `while c`. `modelled` gives `c`
/// as the prover reads it, or `None` when the prover cannot model it.
fn exit_facts_of_a_loop(
    invariants: &[Expr],
    body: &[Statement],
    modelled: impl Fn(&Expr) -> Option<Expr>,
) -> Vec<Expr> {
    let mut facts: Vec<Expr> = invariants
        .iter()
        .filter(|inv| !is_pointer_clause(inv))
        .cloned()
        .collect();
    if let [Statement::ExprStmt(s)] = body {
        if let Expr::If(i) = &s.expr {
            let ends = matches!(i.else_block.as_deref(), Some([Statement::Break(b)]) if b.tasks_value.is_none());
            if let Some(c) = ends.then(|| modelled(&i.cond)).flatten() {
                facts.push(crate::hir::prover::negate(&c));
            }
        }
    }
    facts
}

/// The fact that `place` holds the value of one branch of the `if` value `value`. For
/// `if c { x } else { y }` it is `(c && place == x) || (!c && place == y)`, and an `else if` nests
/// the same fact. A condition that the prover cannot read, such as a `bool` variable, stays out.
///
/// `None` when a branch has more than its value, or when a value or a condition calls a function
/// or is one that the prover cannot model. A branch that moves an owner may set its moved flag
/// before its value.
fn one_of_the_branch_values(place: &Expr, value: &Expr) -> Option<Expr> {
    use crate::hir::prover::is_modelled;
    let usable = |e: &Expr| (is_modelled(e) && calls_no_function(e)).then(|| e.clone());
    let Expr::If(i) = value else {
        return Some(eq(place.clone(), usable(value)?));
    };
    // A branch that moves an owner sets its moved flag first.
    let only_value = |block: &[Statement]| match block {
        [flags @ .., Statement::ExprStmt(s)]
            if !s.has_semi
                && flags
                    .iter()
                    .all(crate::hir::check::drops::sets_a_moved_flag) =>
        {
            Some(s.expr.clone())
        }
        _ => None,
    };
    let then_fact = one_of_the_branch_values(place, &only_value(&i.then_block)?)?;
    let else_fact = one_of_the_branch_values(place, &only_value(i.else_block.as_ref()?)?)?;
    let cond = usable(&i.cond).filter(crate::hir::check::control::is_a_condition);
    let Some(cond) = cond else {
        return Some(logical(then_fact, LogicalOp::Or, else_fact));
    };
    let then_fact = logical(cond.clone(), LogicalOp::And, then_fact);
    let else_fact = logical(crate::hir::prover::negate(&cond), LogicalOp::And, else_fact);
    Some(logical(then_fact, LogicalOp::Or, else_fact))
}

/// Whether `e` holds only names, numbers, operators, element reads, field reads and casts.
fn calls_no_function(e: &Expr) -> bool {
    match e {
        Expr::Identifier(_) | Expr::Number(_) => true,
        Expr::BinaryOp(b) => calls_no_function(&b.lhs) && calls_no_function(&b.rhs),
        Expr::RelationalOp(r) => calls_no_function(&r.lhs) && calls_no_function(&r.rhs),
        Expr::LogicalOp(l) => calls_no_function(&l.lhs) && calls_no_function(&l.rhs),
        Expr::UnaryOp(u) => calls_no_function(&u.expr),
        Expr::AsCast(c) => calls_no_function(&c.expr),
        Expr::MemberAccess(m) => calls_no_function(&m.base),
        Expr::IndexAccess(i) => calls_no_function(&i.base) && calls_no_function(&i.index),
        _ => false,
    }
}

fn eq(lhs: Expr, rhs: Expr) -> Expr {
    Expr::RelationalOp(RelationalOpExpr {
        lhs: Box::new(lhs),
        op: RelationalOp::Eq,
        rhs: Box::new(rhs),
        span: Span::default(),
        operand_ty: None,
    })
}

fn logical(lhs: Expr, op: LogicalOp, rhs: Expr) -> Expr {
    Expr::LogicalOp(LogicalOpExpr {
        lhs: Box::new(lhs),
        op,
        rhs: Box::new(rhs),
        span: Span::default(),
    })
}

/// Where the checker proves a loop invariant, for its error.
#[derive(Clone, Copy)]
enum InvariantProof<'a> {
    Start,
    /// For the next pass: at the end of the body, or at the `continue` at the span. `var` is
    /// the variable of a `for` loop when the invariant names it.
    Next {
        at_continue: Option<Span>,
        var: Option<&'a str>,
    },
}

/// What running a statement did to the block it sits in.
///
/// The evaluator used to answer `Option<Value>`, which said "a return produced this" and
/// could not say "a return produced nothing the evaluator could compute", nor anything at
/// all about `break` and `continue`. Running a loop needs all four answers.
pub(crate) enum EvalFlow {
    /// Carry on with the next statement.
    Normal,
    /// A `return` ran. `None` when the evaluator could not compute what it returned -- the
    /// body still ends there, so the statements after it must not run.
    Return(Option<Value>),
    /// Leave the innermost loop.
    Break,
    /// Start the innermost loop's next iteration.
    Continue,
}

impl<'a> TypeChecker<'a> {
    /// Run the comptime interpreter and return the observation that decides folding.
    ///
    /// The control checker uses its concrete result when it is supported and has no escaping
    /// effects; otherwise it reports the refusal reason instead of retaining run-time code.
    pub(crate) fn observe_comptime_block(
        &self,
        stmts: &[Statement],
        tail: Option<&Expr>,
        before: &HashMap<crate::symbol::Symbol, Value>,
    ) -> ComptimeObservation {
        let mut outer_bindings = HashSet::new();
        let mut outer_reference_bindings = HashSet::new();
        let mut outer_callable_bindings = HashSet::new();
        for scope in &self.scopes {
            for (name, crate::hir::env::ScopeVar { ty: (ty, _), .. }) in scope.iter() {
                outer_bindings.insert(name.clone());
                if self.type_can_carry_mut_reference(ty) {
                    outer_reference_bindings.insert(name.clone());
                }
                if matches!(ty, Type::Closure(..)) {
                    outer_callable_bindings.insert(name.clone());
                }
            }
        }
        // The interpreter mutates its value environment, but function bodies are immutable.
        // Borrow the three existing registries instead of rebuilding and cloning their complete
        // union for every comptime block (and for every speculative branch it explores).
        // The interpreter runs on its own thread, and the checker is not thread-safe, so it is
        // handed only the type definitions this question needs.
        let types = self.mut_reference_types();
        let carries_mut_reference = move |ty: &Type| types.can_carry(ty);
        let function_bodies = ComptimeFunctionBodies::new(
            &self.env.comptime_bodies,
            &self.env.syntax_functions,
            &self.mono.functions,
            &carries_mut_reference,
        );
        let mut interpreter = ComptimeInterpreter::new(
            before,
            function_bodies,
            self.transfer_cost_graph,
            self.active_topology.clone(),
            ComptimeEvalContext::new(
                outer_bindings,
                outer_reference_bindings,
                outer_callable_bindings,
            ),
        );
        interpreter.observe_block(stmts, tail)
    }

    /// Whether a type can transport a mutable reference to an outer place through a value.
    ///
    /// The shared comptime interpreter uses this only to seed facts at the block boundary; once a
    /// value is inside the interpreter, provenance moves with that value rather than with its
    /// spelling or declared type.
    pub(crate) fn type_can_carry_mut_reference(&self, ty: &Type) -> bool {
        self.mut_reference_types().can_carry(ty)
    }

    /// The type definitions `type_can_carry_mut_reference` looks through.
    pub(crate) fn mut_reference_types(&self) -> MutReferenceTypes<'_> {
        MutReferenceTypes {
            structs: &self.env.structs,
            enums: &self.env.enums,
            generated_structs: &self.mono.generated_structs,
        }
    }

    /// Performs semantic analysis on a block of statements.
    ///
    /// A **block** is a sequence of statements enclosed in `{ ... }` that defines a new lexical scope.
    /// This includes function bodies, `if` branches, loop bodies, and raw blocks. Variables declared
    /// inside a block are dropped when the block ends.
    ///
    /// # Liveness Analysis (Block-Local)
    /// Before type-checking and executing the statements, we perform a single O(N) forward
    /// pass over the block to precompute the liveness of all variables within this lexical scope.
    ///
    /// **The Algorithm:**
    /// 1. We instantiate a `last_use` map (`HashMap<crate::symbol::Symbol, usize>`).
    /// 2. We iterate over the block's statements from `0` to `N-1`.
    /// 3. For each statement, we recursively extract all variable identifiers used in that
    ///    statement (`extract_uses_stmt`) and insert them into `last_use` with the current statement index `i`.
    /// 4. By the end of the pass, `last_use[var]` holds the exact index of the *last* statement
    ///    that references `var` within this block.
    /// 5. We hand this map, with the names the block declares, to `self.borrow` (via `enter_block`)
    ///    and advance its statement cursor with `set_stmt`, so the borrow context carries the
    ///    per-block liveness.
    ///
    /// This allows the Non-Lexical Lifetimes (NLL) borrow checker to query its `is_variable_used_after`
    /// in O(1) time instead of performing an O(N^2) AST tree-walk!
    pub(crate) fn check_block(&mut self, body: &mut Vec<Statement>, return_type: &Type) {
        self.check_block_as(body, return_type, None);
    }

    /// Checks a loop body, which runs again after its last statement. The loop's header runs
    /// before every pass: `header.binds` is the variable a `for` loop declares, and
    /// `header.evaluates` the iterator it takes each value from.
    pub(crate) fn check_loop_body(
        &mut self,
        body: &mut Vec<Statement>,
        return_type: &Type,
        header: LoopHeader,
    ) {
        self.check_block_as(body, return_type, Some(header));
    }

    fn check_block_as(
        &mut self,
        body: &mut Vec<Statement>,
        return_type: &Type,
        header: Option<LoopHeader>,
    ) {
        let Some(header) = header else {
            self.check_block_once(body, return_type, None);
            return;
        };
        // The check below changes the body and the state of the checker. A later pass is
        // checked from a copy of both, as they are now.
        let root = self.borrow.block_count();
        let body_before = body.clone();
        // On the heap: a loop in a loop holds one copy for each level, and the stack is small.
        let state_before = Box::new(self.snapshot());
        // A loop with at most one pass, such as `for i in 0..1`, has no later pass.
        let one_pass = self
            .borrow
            .loop_exits
            .last()
            .and_then(|l| l.passes)
            .is_some_and(|n| n <= 1);
        let first = self.check_block_once(body, return_type, Some(header));
        if let Some(first) = first.filter(|_| !one_pass) {
            self.check_the_later_passes(
                root,
                body_before,
                state_before,
                first,
                return_type,
                header,
            );
        }
    }

    /// Checks `body` one time. For a loop body, returns what this pass leaves for the next
    /// pass. See `check/loop_borrows.rs`.
    pub(crate) fn check_block_once(
        &mut self,
        body: &mut Vec<Statement>,
        return_type: &Type,
        header: Option<LoopHeader>,
    ) -> Option<crate::hir::check::loop_borrows::LoopPassEnd> {
        self.name_loop_literals(body);
        let mut terminated = false;
        // Only a loop body has a header; the other block checked here is a function's body.
        let is_function_body = header.is_none();

        // 1. Liveness Analysis Pass
        self.hoist_spawn_allocations(body);
        let mut uses = Self::block_uses(body, None);
        if let Some(LoopHeader { binds, evaluates }) = header {
            uses.is_loop = true;
            if let Some(local) = binds {
                uses.declares.insert(local);
            }
            if let Some(evaluates) = evaluates {
                let mut found = HashSet::new();
                Self::extract_uses_expr(evaluates, &mut found);
                for u in &found {
                    uses.note_use(u.clone(), 0);
                }
                uses.header_reads = crate::hir::borrow_cx::uses_by_name(found);
            }
        }

        self.borrow.enter_block(uses);
        // A block is always checked for real, never speculatively. Force `speculating` off for the
        // loop so a block reached from *inside* a return-type probe (e.g. a generic function body
        // instantiated during the methodcall probe) is still fully checked — reproducing the old
        // hard-coded `silent = false` this loop passed to `check_statement` (#279 R3).
        let saved_speculating = self.speculating;
        self.speculating = false;
        let carried_root = (!is_function_body).then(|| self.borrow.block_count() - 1);
        let borrows_before_body = (!is_function_body).then(|| self.borrow.snapshot());
        let mut log_is_open = false;
        if carried_root.is_some() {
            self.record_inner_loop_start();
            log_is_open = self.start_loop_borrow_log();
        }
        self.drops_enter_block(body, None);

        let mut terminated_at = None;
        let mut state_at_end = None;
        let mut declared = HashMap::new();
        if is_function_body {
            let scope = self.scopes.last().expect("the function's scope is open");
            for (name, var) in scope.iter() {
                if self.borrow.current_params.contains_key(&var.local) {
                    declared.insert(name.clone(), true);
                }
            }
        }
        #[allow(clippy::needless_range_loop)]
        for i in 0..body.len() {
            self.borrow.set_stmt(i);
            self.drops_set_stmt(i);
            // Code that never runs is still checked, as rustc checks it. The warning is once
            // per block.
            if terminated && terminated_at == Some(i - 1) {
                let stmt_span = body[i].span();
                self.errors.warn(
                    crate::diagnostic::DiagnosticCode::W1003,
                    "Unreachable code after return, break, or continue",
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&stmt_span)),
                );
            }

            self.warn_if_declared_twice(&body[i], &mut declared);
            self.check_statement(&mut body[i], return_type, true);
            if is_function_body {
                self.borrow.clear_stored();
            }
            match &body[i] {
                Statement::Return(_) | Statement::Break(_) | Statement::Continue(_)
                    if !terminated =>
                {
                    terminated = true;
                    terminated_at = Some(i);
                    if Self::exit_leaves_code_after(i, body.len(), false) {
                        state_at_end = Some(self.save_flow_state());
                    }
                }
                _ => {}
            }
        }
        if let Some(state) = state_at_end {
            self.restore_flow_state(state);
        }
        let mut pass_end = None;
        if let Some(before) = borrows_before_body {
            if log_is_open {
                pass_end = Some(self.end_loop_pass(terminated, &before));
            }
            self.record_inner_loop_end();
        }
        self.drops_exit_block(body, None, terminated_at, false);
        self.speculating = saved_speculating;
        self.borrow.exit_block();
        pass_end
    }

    /// Whether code that is checked after the exit at `index` follows it: a later statement or
    /// the block's value. With none, the saved state would be put back unchanged.
    pub(crate) fn exit_leaves_code_after(index: usize, stmt_count: usize, has_value: bool) -> bool {
        index + 1 < stmt_count || has_value
    }

    /// What the checks after a `return`, `break` or `continue` change, but code that runs
    /// must not see: moves, borrows, drop points, and the borrows that a `break` or a `continue`
    /// takes out of a pass of the loop.
    pub(crate) fn save_flow_state(&self) -> FlowState {
        FlowState {
            moved: self.moved_snapshot(),
            borrows: self.borrow.snapshot(),
            drops: self.drops_save(),
            loop_exit_borrows: self.borrow.loop_exit_borrow_count(),
        }
    }

    pub(crate) fn restore_flow_state(&mut self, state: FlowState) {
        self.restore_moved(state.moved);
        self.borrow.restore(state.borrows);
        self.drops_restore(state.drops);
        self.borrow
            .forget_loop_exit_borrows_since(state.loop_exit_borrows);
    }

    /// W1005: `stmt` is a `let` of a name its block already declared, so the earlier value can no
    /// longer be named. `declared` maps each name declared so far to whether it is a parameter.
    pub(crate) fn warn_if_declared_twice(
        &mut self,
        stmt: &Statement,
        declared: &mut HashMap<crate::symbol::Symbol, bool>,
    ) {
        let Statement::LetDecl(decl) = stmt else {
            return;
        };
        // Names the compiler makes up start with `$` or `_`, and a let with no position is one
        // it wrote. A `_` name also says the program does not mean to use the value.
        let name: &str = decl.name.as_ref();
        if name.starts_with(['$', '_']) || decl.span == Span::default() {
            return;
        }
        let message = match declared.insert(decl.name.clone(), false) {
            None => return,
            Some(true) => {
                format!("`{name}` is already a parameter of this function; this `let` hides it")
            }
            Some(false) => {
                format!(
                    "`{name}` is already declared in this block; this `let` hides the earlier one"
                )
            }
        };
        if !self.speculating {
            self.errors.warn(
                crate::diagnostic::DiagnosticCode::W1005,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(&decl.span)),
            );
        }
    }

    /// Drop the bindings of comptime lambdas once their calls have folded.
    ///
    /// Nothing is left to call, and keeping the binding emits the closure and its generated
    /// body -- the run-time code a `comptime` block must not leave behind.
    pub(crate) fn drop_spent_comptime_lambdas(body: &mut Vec<Statement>) {
        body.retain(|stmt| !Self::binds_a_comptime_lambda(stmt));
    }

    /// What the borrow checker needs to know about `body` before checking it: the last statement
    /// that names each variable, and the variables `body` declares. `tail` is a value the block
    /// ends with after its statements, such as an `unsafe` block's result; it counts as one more
    /// statement.
    pub(crate) fn block_uses(body: &[Statement], tail: Option<&Expr>) -> BlockUses {
        use crate::hir::borrow_cx::uses_by_name;
        let mut uses = BlockUses::default();
        // A use with no ID names no variable, so no earlier `let` of the block declares its name.
        let mut lets: HashSet<crate::symbol::Symbol> = HashSet::new();
        let checked = |found: HashSet<crate::hir::env::Use>, lets: &HashSet<_>| {
            for u in found.iter().filter(|u| u.local.is_none()) {
                assert!(
                    !lets.contains(&u.name),
                    "the use of `{}` has no variable ID, but an earlier `let` of its block \
                     declares it",
                    u.name
                );
            }
            found
        };
        let (mut reads, mut assigns) = (Vec::new(), Vec::new());
        for (i, stmt) in body.iter().enumerate() {
            let mut found = HashSet::new();
            Self::extract_uses_stmt(stmt, &mut found);
            for u in checked(found, &lets) {
                uses.note_use(u, i);
            }
            let (read, assign) = Self::reads_and_assigns(stmt);
            reads.push(uses_by_name(checked(read, &lets)));
            assigns.push(assign);
            if let Statement::LetDecl(l) = stmt {
                if let Some(local) = l.local {
                    lets.insert(l.name.clone());
                    uses.declares.insert(local);
                }
            }
        }
        let mut tail_uses = HashSet::new();
        if let Some(tail) = tail {
            Self::extract_uses_expr(tail, &mut tail_uses);
            for u in checked(tail_uses.clone(), &lets) {
                uses.note_use(u, body.len());
            }
        }
        let one = std::slice::from_ref;
        let mut breaks: Vec<bool> = body
            .iter()
            .map(|s| syntax::expr::breaks_out_of_loop(one(s)))
            .collect();
        let mut continues: Vec<bool> = body
            .iter()
            .map(|s| syntax::expr::continues_loop(one(s)))
            .collect();
        let mut bare_block: Vec<bool> = body.iter().map(Self::is_bare_block_stmt).collect();
        let mut returns: Vec<bool> = body
            .iter()
            .map(|s| syntax::expr::holds_a_return(one(s)))
            .collect();
        if let Some(tail) = tail {
            reads.push(uses_by_name(checked(tail_uses, &lets)));
            assigns.push(None);
            breaks.push(syntax::expr::expr_breaks_out_of_loop(tail));
            continues.push(syntax::expr::expr_continues_loop(tail));
            bare_block.push(Self::is_bare_block_expr(tail));
            returns.push(syntax::expr::expr_holds_a_return(tail));
        }
        assert_eq!(assigns.len(), reads.len());
        assert_eq!(breaks.len(), reads.len());
        assert_eq!(continues.len(), reads.len());
        assert_eq!(bare_block.len(), reads.len());
        uses.reads = reads;
        uses.assigns = assigns;
        uses.breaks = breaks;
        uses.continues = continues;
        uses.bare_block = bare_block;
        uses.returns = returns;
        uses.index();
        uses
    }

    /// Whether `expr` is a bare block or branch with no sibling expression around it.
    fn is_bare_block_expr(expr: &Expr) -> bool {
        matches!(
            expr,
            Expr::If(_) | Expr::Match(_) | Expr::UnsafeBlock(_) | Expr::TaskBlock(_)
        )
    }

    /// Whether `stmt` has no expression that runs after one of its child blocks ends. A jump in
    /// another branch of such a statement cannot run after the branch being checked.
    fn is_bare_block_stmt(stmt: &Statement) -> bool {
        match stmt {
            Statement::Loop(_) | Statement::ForLoop(_) => true,
            Statement::ExprStmt(s) => Self::is_bare_block_expr(&s.expr),
            Statement::LetDecl(l) => Self::is_bare_block_expr(&l.expr),
            Statement::Assign(a) => {
                matches!(a.lhs, Expr::Identifier(_)) && Self::is_bare_block_expr(&a.rhs)
            }
            Statement::Return(r) => r.expr.as_ref().is_some_and(Self::is_bare_block_expr),
            _ => false,
        }
    }

    /// What `stmt` reads, and the variable it gives a new value without reading it first.
    fn reads_and_assigns(
        stmt: &Statement,
    ) -> (HashSet<crate::hir::env::Use>, Option<crate::hir::env::Use>) {
        let (target, value) = match stmt {
            Statement::Assign(a) => match &a.lhs {
                Expr::Identifier(id) => (Some(crate::hir::env::Use::of(id)), Some(&a.rhs)),
                _ => (None, None),
            },
            Statement::LetDecl(l) => (
                Some(crate::hir::env::Use {
                    name: l.name.clone(),
                    local: l.local,
                }),
                Some(&l.expr),
            ),
            _ => (None, None),
        };
        let mut uses = HashSet::new();
        match value {
            Some(value) => Self::extract_uses_expr(value, &mut uses),
            None => Self::extract_uses_stmt(stmt, &mut uses),
        }
        // A value that reads the variable it gives to does not end the old value.
        let target = target.filter(|t| {
            !uses.iter().any(|u| {
                u.name == t.name && (u.local.is_none() || t.local.is_none() || u.local == t.local)
            })
        });
        if target.is_none() {
            Self::extract_uses_stmt(stmt, &mut uses);
        }
        (uses, target)
    }

    /// A `break` or `continue` with no loop around it in its own function or closure (E3064).
    /// It returns whether it reported the error.
    fn report_exit_outside_a_loop(&mut self, what: &str, span: Span) -> bool {
        let loops_outside = self.borrow.loops_outside_the_closure;
        if self.borrow.loop_exits.len() > loops_outside {
            return false;
        }
        let mut message = format!("a `{what}` must be inside a loop");
        if loops_outside > 0 {
            message.push_str(". A closure body is not inside the loop around the closure");
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3064,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
        );
        true
    }

    pub(crate) fn check_statement(
        &mut self,
        stmt: &mut Statement,
        return_type: &Type,
        consume: bool,
    ) {
        let prev_statement_span = self.errors.enter_statement(stmt.span());
        match stmt {
            Statement::LetDecl(decl) if crate::hir::check::tasks::is_spawn(&decl.expr) => {
                self.check_spawn_let(decl, consume)
            }
            Statement::LetDecl(decl) => {
                let from_a_raw_pointer =
                    self.may_give_a_reference_from_a_raw_pointer(&decl.expr, &Default::default());
                self.check_let_decl_stmt(decl, consume);
                let declared = IdentifierExpr {
                    local: decl.local,
                    name: decl.name.clone(),
                    span: decl.span,
                };
                self.note_a_reference_from_a_raw_pointer(&declared, from_a_raw_pointer);
                self.note_token_let(&decl.name, decl.local, decl.span);
            }
            Statement::ForLoop(floop) => self.check_for_loop_stmt(floop, consume, return_type),
            Statement::Loop(lp) => self.check_loop_stmt(lp, return_type),
            // The `Err` arm of the join of a task that failed: it leaves the `tasks` block,
            // and the error moves into the value of the block.
            Statement::Break(b) if b.tasks_value.is_some() => {
                let value = b.tasks_value.as_mut().expect("matched above");
                self.check_expr_type_flag(value, true);
                self.note_borrows_at_tasks_exit();
                self.drops_exit(
                    "join",
                    &b.span,
                    crate::hir::check::drops::ExitTo::TasksBlock,
                )
            }
            Statement::Break(b) if self.report_exit_outside_a_loop("break", b.span) => {}
            Statement::Continue(c) if self.report_exit_outside_a_loop("continue", c.span) => {}
            Statement::Break(b) => {
                self.check_task_exit(&Statement::Break(b.clone()));
                self.note_borrows_at_break();
                self.note_exit_facts_at_break(b.span);
                self.pointer_facts_at_break();
                self.drops_exit("break", &b.span, crate::hir::check::drops::ExitTo::Loop)
            }
            Statement::Continue(c) => {
                self.check_task_exit(&Statement::Continue(c.clone()));
                self.note_borrows_at_continue();
                self.prove_invariants_for_the_next_pass(Some(c.span));
                self.drops_exit("continue", &c.span, crate::hir::check::drops::ExitTo::Loop)
            }
            Statement::Assign(AssignStmt {
                lhs,
                rhs,
                span,
                in_place,
            }) => {
                let span = *span;
                self.check_token_overwrite(lhs, &span);
                if let Some(call) = self.container_store(lhs, None, rhs, span) {
                    *stmt = Statement::ExprStmt(ExprStmtStmt::new(call, true, span));
                    self.check_statement(stmt, return_type, consume);
                } else {
                    let from_a_raw_pointer =
                        self.may_give_a_reference_from_a_raw_pointer(rhs, &Default::default());
                    *in_place = self.check_assign_stmt(lhs, None, rhs, consume, None);
                    let mut root = &*lhs;
                    while let Expr::MemberAccess(m) = root {
                        root = &m.base;
                    }
                    if let Expr::Identifier(id) = root {
                        self.note_a_reference_from_a_raw_pointer(id, from_a_raw_pointer);
                    }
                }
            }
            Statement::CompoundAssign(CompoundAssignStmt {
                lhs,
                op,
                rhs,
                span,
                operand_ty,
                in_place,
            }) => {
                let op = op.clone();
                let span = *span;
                // `a += b` on a struct or an enum is `a = a + b`, through `Add`: Vx has no
                // `AddAssign`. The left side is read twice, so it must name a variable or its
                // fields, whose reads have no effect.
                let on_user_type = Self::is_user_type(&self.check_expr_type_probe(lhs));
                if on_user_type && !Self::names_a_variable_or_its_fields(lhs) {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3004,
                        "a compound assignment on a struct or an enum reads its left side \
                         twice, so the left side must be a variable, a field of one, or `*r`: \
                         put the value in a variable, or write `a = a + b`"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                    );
                } else if on_user_type {
                    let value = Expr::BinaryOp(BinaryOpExpr {
                        lhs: Box::new(lhs.clone()),
                        op,
                        rhs: Box::new(rhs.clone()),
                        span,
                        operand_ty: None,
                    });
                    *stmt = Statement::Assign(AssignStmt::new(lhs.clone(), value, span));
                    self.check_statement(stmt, return_type, consume);
                } else if let Some(call) = self.container_store(lhs, Some(&op), rhs, span) {
                    *stmt = Statement::ExprStmt(ExprStmtStmt::new(call, true, span));
                    self.check_statement(stmt, return_type, consume);
                } else {
                    *in_place =
                        self.check_assign_stmt(lhs, Some(&op), rhs, consume, Some(operand_ty));
                }
            }
            Statement::Return(ret) => {
                self.check_task_exit(&Statement::Return(ret.clone()));
                if self.check_return_stmt(ret, consume, return_type) {
                    // `return todo()`: the call never finishes, so nothing is returned. Keep the
                    // call as a statement, which the code generators end the block after.
                    let expr = ret.expr.take().expect("a returned value was checked");
                    let span = ret.span;
                    *stmt = Statement::ExprStmt(ExprStmtStmt {
                        expr,
                        has_semi: true,
                        span,
                    });
                }
            }
            Statement::ExprStmt(ExprStmtStmt {
                expr,
                has_semi: _,
                span: _,
            }) => {
                // Taken before the arguments are checked: checking `&mut a` is what drops
                // `a`'s compile-time value, so afterwards there is nothing left to run the
                // call against.
                let before = self.values_before_a_call(expr);
                let saved_borrows = self.borrows_before_statement();
                self.value_unused = true;
                // `v;` reads `v`: it does not move it.
                let consume = consume && !matches!(expr, Expr::Identifier(_));
                self.allow_spawn_statement(expr);
                self.check_expr_type_flag(expr, consume);
                self.restore_borrows_keeping_held(saved_borrows);
                self.settle_mut_borrow_call(expr, before);
            }
            Statement::Assert(assert) => self.check_assert_stmt(assert, consume, return_type),
            Statement::MacroCall(_) => {
                self.errors.push("Macro failed to expand".to_string());
            }
            Statement::Drop(_) | Statement::Error(_) => {}
        }
        self.check_frame_escape(stmt, None);
        self.end_moved_tiles();
        self.errors.at = prev_statement_span;
    }

    /// The tiles of the value of a `let`, held by its local `holder`. A tensor that the
    /// initializer moved, as in `let b = id(a)`, is gone before them.
    fn place_for_let(
        &mut self,
        holder: crate::syntax::LocalId,
        ty: &Type,
        context: &str,
        span: &Span,
    ) {
        self.end_moved_tiles();
        let prev = self.traffic.tile_holder.replace(holder);
        self.check_type_placement(ty, context, span);
        self.traffic.tile_holder = prev;
    }

    /// Check a `let` binding: type the initializer, bind the name (annotation wins), record the
    /// binding's reference provenance (#243), and register an equality constraint for an immutable.
    pub(crate) fn check_let_decl_stmt(&mut self, decl: &mut LetDeclStmt, consume: bool) {
        let LetDeclStmt {
            local,
            name,
            is_mut: _is_mut,
            ty_ann,
            expr,
            span,
        } = decl;
        // Track declared variables for W1001 (unused variable) and W1004 (`mut` never needed)
        let declared = self.local_of_binder(local, name, crate::syntax::LocalKind::Let);
        self.declared_vars.push((name.clone(), *span, declared));
        if *_is_mut && !self.task_copies.contains_key(&declared) {
            self.declared_mut_vars.push((name.clone(), *span, declared));
        }

        // The borrows of an outer variable of this name stay its own: they last for its scope,
        // and do not end with the scope of the new variable.
        if let Some(i) = self.scopes.iter().rposition(|s| s.contains_key(&*name)) {
            let outer = crate::hir::env::Holder {
                name: name.to_string(),
                local: Some(self.scopes[i][&*name].local),
            };
            self.borrow.hold_at_least_to(&outer, i + 1);
        }
        // Forward the annotation as an expected-type hint so a generic call can
        // deduce a return-only topology/type variable from it.
        if let Some(ann) = ty_ann.as_mut() {
            self.fold_extents(ann);
        }
        let target_depth = self.scopes.len();
        let prev_let_local = self.current_let_local.replace((name.clone(), declared));
        self.current_assignment_target = if ty_ann
            .as_ref()
            .is_some_and(|ann| matches!(ann, Type::Scalar(_)))
        {
            AssignmentTarget::ValueOnly {
                name: name.clone(),
                local: Some(declared),
            }
        } else {
            AssignmentTarget::BorrowHolder {
                name: name.clone(),
                local: Some(declared),
                depth: target_depth,
            }
        };
        // The value holds what it borrows while the rest of it runs, as the arguments of a call
        // do (A2 in borrow_check_sequence_points_for_calls.md): a later part may read the
        // place, but not move it or write it. The check of a call or a literal compares the
        // borrows of its parts.
        let pending = crate::hir::env::Holder {
            name: name.to_string(),
            local: Some(declared),
        };
        self.borrow.start_let(pending, target_depth);
        let bare = match &*expr {
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => &*u.expr,
            e => e,
        };
        let from_literal = ty_ann.is_none() && matches!(bare, Expr::Number(n) if n.ty.is_none());
        // `let s = "abc"` makes `s` a name for the text, so `==` on `s` compares the text.
        let text_len = match &*expr {
            Expr::StringLiteral(l) if !*_is_mut => Some(l.value.as_ref().len()),
            _ => None,
        };
        let prev_expected = self.expected_type.take();
        self.expected_type = ty_ann.clone();
        self.let_closure = matches!(&*expr, Expr::Closure(_)).then_some(*span);
        let prev_holder = self.traffic.tile_holder.take();
        if matches!(&*expr, Expr::Transfer(_)) {
            self.traffic.tile_holder = Some(declared);
        }
        // The parser's `let` for the sum in `let r = (v + w)[1]` holds what was the base of an
        // index. Reading an index does not move its base, so `v` and `w` stay usable.
        let consume = consume && !name.starts_with(crate::syntax::expr::INDEXED_TEMPORARY);
        let borrows_before = self.borrow.snapshot();
        let log_mark = self.loop_log_mark();
        let ty = self.check_whole_value(expr, |c, e| c.check_expr_type_flag(e, consume));
        self.traffic.tile_holder = prev_holder;
        self.let_closure = None;
        let ty = crate::hir::check::operators::round_narrow_arithmetic(expr, ty, ty_ann.as_ref());
        self.expected_type = prev_expected;
        self.current_assignment_target = AssignmentTarget::None;
        self.current_let_local = prev_let_local;
        self.borrow.end_let();

        // The value is the new variable's, by its ID. A `let` that hides another variable of the
        // name leaves that variable's value alone, and the name now finds the new variable.
        let innermost = self.consteval.env.len() - 1;
        let new_local = self.local_of_binder(local, name, crate::syntax::LocalKind::Let);
        match self.eval_expr(expr, &self.consteval_values_for(expr)) {
            Some(val) => self
                .consteval
                .scope_values_mut(innermost)
                .insert(new_local, val),
            None => self.consteval.forget_value(innermost, new_local),
        }

        // The binding records no tile when its memory is already recorded. A `transfer(..)`
        // validates its destination and records the tile it lands, at its own site. A view
        // (`g[1]`, `h.t`, `g.reshape(..)`) is part of a tile its owner already holds. Checking
        // the binding's type as well counted one tile as two and reported the same overflow
        // twice.
        let memory_already_recorded =
            matches!(expr, Expr::Transfer(_)) || self.view_of(expr, &ty).is_some();
        let context = format!("variable '{}'", name);
        let prepared_view = self.prepare_view(expr, ty_ann.as_ref().unwrap_or(&ty), *_is_mut, span);
        // Where the value points, read before the new variable hides a variable of the same
        // name: `let p = p` keeps what the old `p` points at.
        let value_provenance = self
            .type_can_hold_reference(ty_ann.as_ref().unwrap_or(&ty))
            .then(|| (self.ref_provenance_of(expr), self.store_target_of(expr)));
        let foreign_view_provenance =
            Self::foreign_view_pointer(expr).map(|p| self.ref_provenance_of(p));
        // The value reads each name before this `let` declares its own: in `let y = y + 1`, the
        // `y` on the right is the old `y`.
        let read = self.with_local_ids(crate::syntax::bare_unsafe_value(expr).clone());
        let binding_ty = if let Some(ann) = ty_ann {
            let ty = self.closure_literal_as_value(expr, ann).unwrap_or(ty);
            // `Unknown` is the poison type of an already-reported failure (an unresolved call, a
            // type parameter nothing binds); a mismatch against it would report that twice.
            if ty != Type::Unknown && !self.is_assignable(ann, &ty) {
                let splat = matches!(
                    (&*ann, &ty),
                    (Type::Tensor(el, dims, _), Type::Scalar(s)) if !dims.is_empty() && el == s
                );
                if splat {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3023,
                        format!(
                            "'{}' is a shaped tensor initialized from a scalar; write \
                             `Tensor<..>::fill(v)` to fill every element with it",
                            name
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                } else {
                    // `Some(..)` has no type arguments of its own, so it needs the type spelled.
                    let bare_some = matches!(
                        expr,
                        Expr::FunctionCall(c)
                            if c.name.as_ref() == "Some" && c.owner_type_args.is_none()
                    ) || matches!(
                        expr,
                        Expr::EnumVariant(v)
                            if v.enum_name.as_ref() == "Option"
                                && v.variant_name.as_ref() == "Some"
                                && v.type_args.as_ref().is_none_or(|a| a.is_empty())
                    );
                    let bare_some = bare_some
                        && matches!(&*ann, Type::GenericInstance(base, _)
                        if matches!(&**base, Type::Enum(n, _) | Type::Struct(n, _) if n.as_ref() == "Option"));
                    let hint = if bare_some {
                        format!(". Write `{ann}::Some(value)`")
                    } else {
                        String::new()
                    };
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3001,
                        format!("'{name}' is declared {ann} but its initializer is {ty}{hint}"),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
            // Capacity: a placed tensor annotation must fit its memory space.
            if !memory_already_recorded {
                self.place_for_let(declared, ann, &context, span);
            }
            self.shadow_borrows(name);
            let local = self.local_of_binder(local, name, crate::syntax::LocalKind::Let);
            self.insert_local(name.to_string(), ann.clone(), local);
            ann.clone()
        } else {
            // A placement is in the type whether or not the binding repeats it as an annotation,
            // so the inferred type gets the same check. Without this, every placement written
            // only in the initializer -- the ordinary spelling -- escaped capacity admission,
            // element-type admission, and the working set.
            if !memory_already_recorded {
                self.place_for_let(declared, &ty, &context, span);
            }
            self.shadow_borrows(name);
            // A reference is valid no longer than the variable that holds it. So `alias` in
            // `let mut alias = &mut outside` in an inner block can later take a borrow there.
            let held = match ty.clone() {
                Type::Borrow {
                    inner,
                    mem_space,
                    is_mut,
                    region_id,
                } => Type::Borrow {
                    inner,
                    mem_space,
                    is_mut,
                    region_id: region_id.max(self.scopes.len()),
                },
                other => other,
            };
            let local = self.local_of_binder(local, name, crate::syntax::LocalKind::Let);
            self.insert_local(name.to_string(), held, local);
            let here = self
                .literal_typed_lets
                .last_mut()
                .expect("a `let` is in a scope");
            if from_literal && !here.contains(&local) {
                Rc::make_mut(here).insert(local);
            }
            ty
        };
        let holder = crate::hir::env::Holder {
            name: name.to_string(),
            local: Some(declared),
        };
        if matches!(binding_ty, Type::Scalar(_)) && !self.speculating {
            self.forget_new_borrows_of_tracked(&holder, &borrows_before, &log_mark);
            self.end_unheld_borrows_since(&borrows_before);
        }
        let here = self
            .string_literal_lets
            .last_mut()
            .expect("a `let` is in a scope");
        if let Some(len) = text_len {
            if here.get(&declared) != Some(&len) {
                Rc::make_mut(here).insert(declared, len);
            }
        }

        // The region's device has to represent what the body builds. A type annotation, or a
        // type inferred from an untyped literal, has no expression that carries it, so the
        // binding is checked here. Expression types are checked as they are typed.
        if self.active_device_declares_dtypes {
            self.check_type_element_types_in_active_region(&binding_ty, &context, span, span);
        }

        self.bind_view(name.as_ref(), declared, *_is_mut, expr, prepared_view, span);
        if self.view_of_local(new_local).is_none() {
            self.check_spawn_capture_moved(expr);
        }
        // A view of a `*const` pointer stays read-only also when another name takes it.
        let read_only_view = match crate::syntax::expr::bare_unsafe_value(expr) {
            Expr::Identifier(id) => self.borrow.const_views.contains(&id.name),
            e => Self::foreign_view_pointer(e).is_some_and(|p| self.is_const_pointer(p)),
        };
        if read_only_view {
            self.borrow.const_views.insert(name.clone());
        } else {
            self.borrow.const_views.remove(name);
        }
        self.set_foreign_view(declared, foreign_view_provenance);
        if foreign_view_provenance.is_none() && !self.speculating {
            self.drops_note_owner(name.as_ref(), declared, &binding_ty, *_is_mut);
        }
        // `let r = if c { a } else { b }` holds what `a` and `b` hold.
        if !self.speculating {
            for from in Self::value_variables(expr) {
                let source = self.holder_of_use(&from);
                self.copy_borrows_tracked(&source, &holder, self.scopes.len());
                self.reborrow_mut_variable(&from, &holder, Some(&binding_ty));
            }
        }
        self.hold_borrows_of_a_field_read(&holder, expr, &binding_ty);

        // Record where a binding points, so a later `return` of it can be checked for
        // escape (#243): a reference, or any value that can hold one -- a `View { r : &x }`
        // or a closure that uses a local. A binding whose provenance we can't determine is
        // left unrecorded rather than assumed safe-or-unsafe.
        if let Some((provenance, store_target)) = value_provenance {
            // `let r = if c { let t = 1; &t } else { .. }`: `t`'s block has ended.
            if let Some(crate::hir::env::RefProvenance::Local(depth)) = provenance {
                if depth > self.current_scope_depth() && !self.speculating {
                    self.report_block_escape(name.as_ref(), depth, span);
                }
            }
            self.set_ref_provenance_of(declared, provenance);
            self.set_store_target_of(declared, store_target);
        }
        let declared_use = IdentifierExpr {
            local: Some(declared),
            name: name.clone(),
            span: *span,
        };
        self.note_reference_to_a_broadcast(&declared_use, expr, &binding_ty);
        let reference = crate::hir::env::Holder {
            name: name.to_string(),
            local: Some(declared),
        };
        self.set_store_target_var(&reference, expr, self.current_scope_depth(), true);
        self.reach_borrows_of(&holder, expr, self.scopes.len());

        // A variable that this one hides keeps its pointer facts. A fact about this local can stay
        // from an earlier check of a loop body, so it ends here, after the value read the facts.
        self.set_mutable(declared, *_is_mut);
        let var = crate::hir::prover::Var {
            name: name.clone(),
            local: Some(declared),
        };
        let binder = var.as_use();
        let pointer = self.pointer_value_for(&binder, expr);
        self.pointer_facts.forget_var(&var);
        self.note_pointer_value(var, pointer);
        self.pointer_facts_name_the_result(&binder, expr);
        self.pointer_facts_note_an_owner(&binder, expr);
        // `raw::extent(t)` folds to its literal element count first: the prover cannot
        // lower a function call, so `let n = raw::extent(src)` would otherwise record
        // an unlowerable fact and every bound written against `n` would be unprovable
        // (Vx#353). An `unsafe` block holding only a value is that value.
        let value = self.fold_raw_extent(&read);
        // After `let r = &x;`, the prover reads `*r` as `x`. It cannot read the fact `r == &x`.
        let reference =
            self.note_the_place_behind_a_reference(declared, *_is_mut, &value, &binding_ty);
        // `let v = if c { x } else { y }` gives `(c && v == x) || (!c && v == y)`.
        let branch_fact = match &value {
            Expr::If(_) => {
                let place = Expr::Identifier(IdentifierExpr::new(name.clone(), Span::default()));
                one_of_the_branch_values(&place, &value)
            }
            _ => None,
        };
        // Each change of a `let mut` ends its facts. Its fact must be one that the prover can
        // model, so that no new program warns. The `ensures` facts of a call are always ones that
        // it can model.
        let recorded = !*_is_mut || crate::hir::prover::is_modelled(&value);
        let a_call = matches!(value, Expr::FunctionCall(_) | Expr::MethodCall(_))
            && !self.calls_a_function_without_invariant(&value);
        // The variable that this `let` declares, as a use of it.
        let this = IdentifierExpr {
            local: Some(declared),
            name: name.clone(),
            span: Span::default(),
        };
        // `let x = y` of a struct copies the facts of `y`. A number has the fact `x == y`.
        let struct_copy = match &value {
            Expr::Identifier(from) if self.is_a_struct_variable(&this) => Some(hir::prover::Var {
                name: from.name.clone(),
                local: self.local_of_use(from),
            }),
            _ => None,
        };
        if matches!(value, Expr::StructInit(_)) {
            let place = Expr::Identifier(IdentifierExpr {
                local: None,
                name: name.clone(),
                span: Span::default(),
            });
            let ty = self.lookup_local(&this).map(|(t, _)| t.clone());
            if let Some(ty) = ty {
                let facts = self.facts_of_a_struct_literal(&place, &ty, &value);
                self.add_facts(facts);
                self.assume_invariants_in_a_literal(&place, &ty, &value);
            }
        } else if let Some(from) = struct_copy {
            self.copy_the_facts_of_a_struct(&from, name);
        } else if let Some(fact) = branch_fact {
            self.add_fact(fact);
        } else if !reference && crate::hir::check::raw::names_are_visible_in(&value) {
            // A call can change its arguments. Re-evaluating it in a later proof would use
            // their new values, not the values from when the result was returned.
            let changes_an_argument = self.a_call_that_changes_an_argument(&value);
            // A fact reads each variable as it is after the `let`. A variable that the value
            // read before a call in the value changed it had another value at the read.
            let read_before_a_change = self.variables_read_before_a_change(&value);
            let id_expr = Expr::Identifier(IdentifierExpr {
                local: None,
                name: name.clone(),
                span: Span::default(),
            });
            if matches!(binding_ty, Type::Simd(..)) {
                // A vector has a fact about each lane.
                if !changes_an_argument && read_before_a_change.is_empty() {
                    let facts = self.facts_about_the_lanes(&id_expr, &binding_ty, &value);
                    self.add_facts(facts);
                }
            } else if recorded && !changes_an_argument && read_before_a_change.is_empty() {
                let eq_expr = Expr::RelationalOp(RelationalOpExpr {
                    lhs: Box::new(id_expr),
                    op: RelationalOp::Eq,
                    rhs: Box::new(value.clone()),
                    span: Span::default(),
                    operand_ty: None,
                });
                self.add_fact(eq_expr);
            }
            self.keep_call_result_ensures(name, &value);
        }
        // Each function of the file of a type gives back the invariant of the value it returns.
        if a_call {
            self.assume_invariants_of_var(&hir::prover::Var {
                name: name.clone(),
                local: Some(declared),
            });
        }
    }

    /// The facts of the struct literal `value` of type `ty` at `place`: `place.f == e` for each
    /// field `f` of an integer type, when the prover can model `e`. A field that is a struct
    /// literal gives the facts of its own fields.
    fn facts_of_a_struct_literal(&self, place: &Expr, ty: &Type, value: &Expr) -> Vec<Expr> {
        let Expr::StructInit(si) = value else {
            return Vec::new();
        };
        let (name, args) = match ty {
            Type::Struct(n, _) => (n.clone(), Vec::new()),
            Type::GenericInstance(b, a) => match &**b {
                Type::Struct(n, _) => (n.clone(), a.clone()),
                _ => return Vec::new(),
            },
            _ => return Vec::new(),
        };
        let mut facts = Vec::new();
        for (field, e) in &si.fields {
            let Some(field_ty) = self.struct_field_type(&name, &args, field) else {
                continue;
            };
            let member = Expr::MemberAccess(MemberAccessExpr::new(
                Box::new(place.clone()),
                field.clone(),
                Span::default(),
            ));
            let e = crate::syntax::bare_unsafe_value(e);
            if matches!(e, Expr::StructInit(_)) {
                facts.extend(self.facts_of_a_struct_literal(&member, &field_ty, e));
                continue;
            }
            let integer = matches!(field_ty,
                Type::Scalar(t) if t.int_bits().is_some() && t != ElementType::Bool);
            // As in a `let`, a call that can change its arguments gives no fact.
            let changes_an_argument = matches!(e, Expr::FunctionCall(c)
                if c.args.iter().any(|a| self.call_may_change_argument(a)));
            if integer && hir::prover::is_modelled(e) && !changes_an_argument {
                facts.push(Expr::RelationalOp(RelationalOpExpr {
                    lhs: Box::new(member),
                    op: RelationalOp::Eq,
                    rhs: Box::new(e.clone()),
                    span: Span::default(),
                    operand_ty: None,
                }));
            }
        }
        facts
    }

    /// Whether the variable `var` holds a struct, also through a reference.
    fn is_a_struct_variable(&self, var: &IdentifierExpr) -> bool {
        let ty = match self.lookup_local(var) {
            Some((Type::Borrow { inner, .. }, _)) => (**inner).clone(),
            Some((ty, _)) => ty.clone(),
            None => return false,
        };
        matches!(ty, Type::Struct(..))
            || matches!(&ty, Type::GenericInstance(base, _) if matches!(**base, Type::Struct(..)))
    }

    /// Whether a call can change the value behind the argument `arg`: a `&mut` or a pointer.
    /// Whether `value` is a call that can change one of its arguments. A `&mut` argument for a
    /// `&` parameter becomes a `&`, which the call cannot change.
    pub(crate) fn a_call_that_changes_an_argument(&self, value: &Expr) -> bool {
        matches!(value, Expr::FunctionCall(c)
        if c.args.iter().enumerate().any(|(i, a)| {
            self.call_may_change_argument(a) && !self.parameter_is_shared(c, i)
        }))
    }

    /// Whether the parameter `i` of the function that `call` calls is a `&`.
    fn parameter_is_shared(&self, call: &FunctionCallExpr, i: usize) -> bool {
        self.declared_callee(call)
            .and_then(|(params, _, _)| params.get(i))
            .is_some_and(|(_, ty)| matches!(ty, Type::Borrow { is_mut: false, .. }))
    }

    fn call_may_change_argument(&self, arg: &Expr) -> bool {
        matches!(arg, Expr::Borrow(b) if b.is_mut)
            || matches!(
                self.check_expr_type_probe(arg),
                Type::Borrow { is_mut: true, .. } | Type::Pointer(..) | Type::Ref(..)
            )
    }

    /// The variables that `value` read before a call inside `value` changed them. In
    /// `first(read(&c), halve(&mut c))`, `read` gets the old `c`. A fact made from the text of
    /// `value` reads the new `c`, so a fact that names one of these variables can be false.
    fn variables_read_before_a_change(&self, value: &Expr) -> Vec<String> {
        let mut order = ReadsAndChanges::default();
        self.note_reads_and_changes(value, &mut order);
        order.read_before_a_change
    }

    /// Adds the reads and the changes of `e` to `order`, in the order in which `e` runs.
    fn note_reads_and_changes(&self, e: &Expr, order: &mut ReadsAndChanges) {
        match e {
            Expr::Identifier(id) => order.read.push(id.name.to_string()),
            Expr::Number(_) | Expr::StringLiteral(_) | Expr::MemorySpace(_) | Expr::Topology(_) => {
            }
            Expr::BinaryOp(b) => {
                self.note_reads_and_changes(&b.lhs, order);
                self.note_reads_and_changes(&b.rhs, order);
            }
            Expr::RelationalOp(r) => {
                self.note_reads_and_changes(&r.lhs, order);
                self.note_reads_and_changes(&r.rhs, order);
            }
            Expr::LogicalOp(l) => {
                self.note_reads_and_changes(&l.lhs, order);
                self.note_reads_and_changes(&l.rhs, order);
            }
            Expr::IndexAccess(ix) => {
                self.note_reads_and_changes(&ix.base, order);
                self.note_reads_and_changes(&ix.index, order);
            }
            Expr::UnaryOp(u) => self.note_reads_and_changes(&u.expr, order),
            Expr::Borrow(b) => self.note_reads_and_changes(&b.expr, order),
            Expr::Dereference(d) => self.note_reads_and_changes(&d.expr, order),
            Expr::MemberAccess(m) => self.note_reads_and_changes(&m.base, order),
            Expr::AsCast(c) => self.note_reads_and_changes(&c.expr, order),
            Expr::EnumVariant(v) => {
                for x in v.payload.iter().flatten() {
                    self.note_reads_and_changes(x, order);
                }
            }
            Expr::FunctionCall(c) => {
                let params = self.call_param_types(c.name.as_ref(), e);
                self.note_a_call(None, &c.args, params.as_deref(), order);
            }
            // The check of the `let` turned each method call that it found into a call of the
            // function of the method. A method call that stays is of a built-in method.
            Expr::MethodCall(m) => self.note_a_call(Some(&m.base), &m.args, None, order),
            // Any other expression can read and change each variable.
            _ => {
                order
                    .read_before_a_change
                    .extend(order.read.iter().cloned());
                order.unknown_read = true;
            }
        }
    }

    /// A call reads its receiver and its arguments from left to right. Then it changes each
    /// variable that it can write through. It cannot write through the argument of a `&`
    /// parameter. `params` has the parameter types, when the checker knows them.
    fn note_a_call(
        &self,
        receiver: Option<&Expr>,
        args: &[Expr],
        params: Option<&[Type]>,
        order: &mut ReadsAndChanges,
    ) {
        let mut changed = Vec::new();
        if let Some(receiver) = receiver {
            self.note_reads_and_changes(receiver, order);
            // The method can take `&mut self` when the receiver is a `let mut` or a `&mut`.
            let root = Self::arg_reborrow_base(receiver).map(|(root, _)| root);
            let can_change = self.call_may_change_argument(receiver)
                || crate::hir::places::reborrow_base_use(receiver)
                    .is_none_or(|root| self.is_mutable_use(root));
            changed.extend(root.filter(|_| can_change));
        }
        for (i, arg) in args.iter().enumerate() {
            self.note_reads_and_changes(arg, order);
            let param = params.and_then(|p| p.get(i));
            let reads_only = matches!(param, Some(Type::Borrow { is_mut: false, .. }));
            if !reads_only && self.call_may_change_argument(arg) {
                changed.extend(Self::arg_reborrow_base(arg).map(|(root, _)| root));
            }
        }
        for root in &changed {
            // The `&mut` in the call reads the variable once. Any other read came before.
            let reads = order.read.iter().filter(|r| *r == root).count();
            let by_this_call = changed.iter().filter(|r| *r == root).count();
            if reads > by_this_call || order.unknown_read {
                order.read_before_a_change.push(root.clone());
            }
        }
    }

    /// A returned number keeps its postconditions even when a later call changes an input
    /// buffer. The equation `name == call(args)` does not: a later proof evaluates the call
    /// again with the new buffer. A postcondition is not kept when it names a variable that the
    /// call read before a call in an argument changed it.
    fn keep_call_result_ensures(&mut self, name: &crate::symbol::Symbol, value: &Expr) {
        let place = Expr::Identifier(IdentifierExpr {
            local: None,
            name: name.clone(),
            span: Span::default(),
        });
        self.keep_call_result_ensures_at(&place, value);
    }

    /// After the call `call` changed its arguments: each `ensures` of the callee about a value
    /// that it changes through a `&mut` parameter, with the place of the argument, as `c`, `f` or
    /// `h.counter`, in place of the parameter. A clause that names `return` is about the result.
    /// A clause gives no fact when it names a parameter whose argument is not a place, or a
    /// by-value parameter whose argument reads a variable that the call changes: that argument
    /// was read before the change.
    pub(crate) fn keep_ensures_about_changed_arguments(&mut self, call: &Expr) {
        use crate::hir::check::raw::expr_mentions;
        let call_expr = crate::syntax::bare_unsafe_value(call);
        let Expr::FunctionCall(call) = call_expr else {
            return;
        };
        let Some((params, return_type, ensures)) = self.declared_callee(call) else {
            return;
        };
        if ensures.is_empty() || params.len() != call.args.len() {
            return;
        }
        let places: Vec<Option<Expr>> = call
            .args
            .iter()
            .map(|a| {
                let place = self.argument_place(a);
                crate::hir::prover::to_source(place).map(|_| place.clone())
            })
            .collect();
        let through_mut = |i: usize| matches!(params[i].1, Type::Borrow { is_mut: true, .. });
        let changed: Vec<String> = (0..params.len())
            .filter(|&i| through_mut(i))
            .filter_map(|i| {
                let arg = self.argument_place(&call.args[i]);
                Self::arg_reborrow_base(arg).map(|(root, _)| root)
            })
            .collect();
        if changed.is_empty() {
            return;
        }
        // A parameter whose argument gives no fact: not a place, or read before the change.
        let written_through_a_pointer =
            self.arguments_a_raw_pointer_write_can_change(call_expr, params, &call.args);
        let unusable: Vec<&crate::symbol::Symbol> = params
            .iter()
            .enumerate()
            .filter(|&(i, _)| {
                places[i].is_none()
                    || written_through_a_pointer.contains(&&params[i].0)
                    || (!through_mut(i)
                        && changed
                            .iter()
                            .any(|root| expr_mentions(&call.args[i], root)))
            })
            .map(|(_, (p, _))| p)
            .collect();
        let at = format!("{}_{}", call.span.line, call.span.column);
        let mut names = self
            .callee_extent_values(params, &call.args, &mut |extent| {
                Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: format!("$extent_{at}_{extent}").into(),
                    span: Span::default(),
                })
            })
            .values;
        for ((p, _), place) in params.iter().zip(&places) {
            if let Some(place) = place {
                names.insert(p.clone(), place.clone());
            }
        }
        // A range is written out first: `expr_mentions` counts a closure as naming each name.
        let names_a_changed_parameter =
            |e: &Expr| (0..params.len()).any(|i| through_mut(i) && expr_mentions(e, &params[i].0));
        let facts: Vec<_> = ensures
            .iter()
            .filter(|e| crate::hir::check::atomic_contracts::is_prover_clause(e))
            .map(|e| {
                self.typed_callee_contract(
                    e,
                    params,
                    return_type,
                    crate::hir::check::range_quantifiers::ClauseUse::Fact,
                )
            })
            .filter(|e| !expr_mentions(e, "return"))
            .filter(names_a_changed_parameter)
            .filter(|e| !unusable.iter().any(|p| expr_mentions(e, p)))
            .filter_map(|e| self.with_the_old_values_of_the_call(&e, call, params))
            .map(|e| hir::prover::substitute_names(&e, &names))
            .filter(hir::prover::is_modelled)
            .collect();
        self.add_facts(facts);
    }

    /// `keep_call_result_ensures` for a result that goes to `place`, a variable or a field.
    fn keep_call_result_ensures_at(&mut self, place: &Expr, value: &Expr) {
        assert!(
            hir::prover::to_source(place).is_some(),
            "a variable or a field has a source text"
        );
        let value = crate::syntax::bare_unsafe_value(value);
        let Expr::FunctionCall(call) = value else {
            return;
        };
        let read_before_a_change = self.variables_read_before_a_change(value);
        let Some((params, return_type, ensures)) = self.declared_callee(call) else {
            return;
        };
        let changed: Vec<_> = call
            .args
            .iter()
            .filter(|arg| self.call_may_change_argument(arg))
            .filter_map(|arg| Self::arg_reborrow_base(arg).map(|(root, _)| root))
            .collect();
        // Two calls can give their results to one variable, so an extent name comes from the
        // place of the call.
        let at = format!("{}_{}", call.span.line, call.span.column);
        let mut names = self
            .callee_extent_values(params, &call.args, &mut |extent| {
                assert_ne!(
                    call.span,
                    Span::default(),
                    "a call with an unknown extent has a place"
                );
                Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: format!("$extent_{at}_{extent}").into(),
                    span: Span::default(),
                })
            })
            .values;
        names.extend(
            params.iter().map(|(p, _)| p.clone()).zip(
                call.args
                    .iter()
                    .map(|a| crate::hir::prover::without_borrow(a).clone()),
            ),
        );
        names.insert("return".into(), place.clone());
        let param_names: Vec<_> = params.iter().map(|(p, _)| p.clone()).collect();
        let written_through_a_pointer =
            self.arguments_a_raw_pointer_write_can_change(value, params, &call.args);
        let facts: Vec<_> = ensures
            .iter()
            .filter(|e| crate::hir::check::atomic_contracts::is_prover_clause(e))
            .filter_map(|e| {
                let typed = self.typed_callee_contract(
                    e,
                    params,
                    return_type,
                    crate::hir::check::range_quantifiers::ClauseUse::Fact,
                );
                if (written_through_a_pointer.iter())
                    .any(|p| crate::hir::check::raw::expr_mentions(&typed, p))
                {
                    return None;
                }
                let typed = self.with_the_old_values_of_the_call(&typed, call, params)?;
                let typed = crate::hir::check::reference_places::read_through_borrowed_arguments(
                    &typed,
                    &param_names,
                    &call.args,
                );
                let at_call = hir::prover::substitute_names(&typed, &names);
                // An argument `r` after `let r = &x;` gives `*r`, which is `x`.
                Some(self.read_through_references_in(&at_call).unwrap_or(at_call))
            })
            .filter(hir::prover::is_modelled)
            .filter(|e| {
                !changed
                    .iter()
                    .chain(&read_before_a_change)
                    .any(|root| crate::hir::check::raw::expr_mentions(e, root))
            })
            .collect();
        self.add_facts(facts);
    }

    /// Check a `for` loop: type the iterable, bind the induction variable's element type, prove
    /// loop invariants on entry, and check the body.
    fn iter_method_name(is_mut: bool) -> &'static str {
        if is_mut {
            "iter_mut"
        } else {
            "iter"
        }
    }

    fn has_iter_method(&mut self, collection: &Type, method: &str) -> bool {
        matches!(collection, Type::GenericInstance(..) | Type::Struct(..))
            && self
                .resolve_method_in_impls(collection, &method.into(), &mut HashMap::new())
                .is_some()
    }

    fn method_call_on(base: Expr, method: &str, span: syntax::Span) -> Expr {
        Expr::MethodCall(syntax::expr::MethodCallExpr {
            base: Box::new(base),
            method_name: method.into(),
            type_args: None,
            args: vec![],
            span,
        })
    }

    /// `for x in [1, 2, 3]` loops over the tensor the literal makes. The literal is bound to a
    /// variable first, so the loop reads it by index as it does a tensor variable. That variable
    /// gets a new ID.
    pub(crate) fn name_loop_literals(&mut self, stmts: &mut Vec<Statement>) {
        let mut i = 0;
        while i < stmts.len() {
            if let Statement::ForLoop(f) = &mut stmts[i] {
                if matches!(&*f.iterable, Expr::Array(a)
                    if !a.elements.iter().any(|el| matches!(el, Expr::Array(_))))
                {
                    let name = format!("$for_items_{}_{}", f.span.line, f.span.column);
                    let span = f.span;
                    let local = self.new_local(&name, syntax::LocalKind::Let);
                    let literal = std::mem::replace(
                        &mut *f.iterable,
                        Expr::Identifier(syntax::expr::IdentifierExpr {
                            local: Some(local),
                            name: name.as_str().into(),
                            span,
                        }),
                    );
                    stmts.insert(
                        i,
                        Statement::LetDecl(syntax::stmt::LetDeclStmt {
                            local: Some(local),
                            ..syntax::stmt::LetDeclStmt::new(name, false, None, literal, span)
                        }),
                    );
                    i += 1;
                }
            }
            i += 1;
        }
    }

    /// Whether `e` is a tensor, or a reference to one, that a `for` loop reads by index.
    fn is_tensor_or_reference_to_one(&mut self, e: &Expr) -> bool {
        let mut ty = self.check_expr_type_probe(e);
        while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = ty {
            ty = *inner;
        }
        matches!(ty, Type::Tensor(..))
    }

    fn check_for_loop_stmt(&mut self, floop: &mut ForLoopStmt, consume: bool, return_type: &Type) {
        let ForLoopStmt {
            local,
            iter,
            iterable,
            invariants,
            body,
            span: loop_span,
            next_fn,
            unroll,
            across,
        } = floop;
        let loop_span = *loop_span;
        let invariants = &self.invariants_with_ranges(invariants);
        // The `n` of `across blocks(n)` is a count, as a loop bound is.
        if let Some(a) = across.as_mut() {
            let at = a.span;
            if let Some(n) = a.share.as_deref_mut() {
                let ty = self.check_expr_type_flag(n, false);
                if ty != Type::Scalar(ElementType::I32) && ty != Type::Unknown {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E6032,
                        format!(
                            "the count of an `across` loop is an `i32`, as a loop bound is, not \
                             `{ty}`"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                    );
                }
            }
        }
        // `for x in &t` reads the tensor as `for x in t` does: neither moves it. An `across` loop
        // goes over a range, and the check of `across` refuses a tensor.
        let over_tensor = across.is_none();
        if let (Expr::Borrow(b), true) = (&**iterable, over_tensor) {
            if self.is_tensor_or_reference_to_one(&b.expr) {
                if b.is_mut && !self.speculating {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3046,
                        "a `for` loop over a tensor gives copies of its elements, so it cannot \
                         change them; write `for i in 0..t.len() { t[i] = ..; }`"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(
                            &iterable.span(),
                        )),
                    );
                }
                **iterable = (*b.expr).clone();
            }
        }
        // `for x in t` over a tensor reads it by index: `for $i in 0..t.len() { let x = t[$i]; .. }`.
        // A tensor of rank 2 or more gives its rows. `t` can also be a reference to a tensor.
        if over_tensor
            && (matches!(&**iterable, Expr::Array(_))
                || self.is_tensor_or_reference_to_one(iterable))
        {
            if let Expr::Identifier(id) = &**iterable {
                let index = format!("$for_index_{}_{}", loop_span.line, loop_span.column);
                let index_local = self.new_local(&index, crate::syntax::LocalKind::For);
                let item = Expr::IndexAccess(syntax::expr::IndexAccessExpr::new(
                    Box::new(Expr::Identifier(id.clone())),
                    Box::new(Expr::Identifier(syntax::expr::IdentifierExpr {
                        local: Some(index_local),
                        name: index.as_str().into(),
                        span: loop_span,
                    })),
                    loop_span,
                ));
                let len = Self::method_call_on(Expr::Identifier(id.clone()), "len", loop_span);
                let mut item_let =
                    syntax::stmt::LetDeclStmt::new(iter.clone(), false, None, item, loop_span);
                // The program's loop variable is now this `let`, and the loop binds the index.
                item_let.local = local.replace(index_local);
                body.insert(0, Statement::LetDecl(item_let));
                **iterable = Expr::Range(syntax::expr::RangeExpr::new(
                    Box::new(Expr::Number(syntax::expr::NumberExpr::new(
                        "0".to_string(),
                        Some(ElementType::I32),
                        loop_span,
                    ))),
                    Box::new(len),
                    loop_span,
                ));
                *iter = index;
            } else if !self.speculating {
                let message = if matches!(&**iterable, Expr::Array(_)) {
                    "a `for` loop cannot go over a nested array literal; make it with \
                     `Tensor<T>([[..], [..]])` and bind it with `let` first"
                } else {
                    "a `for` loop over a tensor reads it by index, so the tensor needs a name: \
                     bind it with `let` first"
                };
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3046,
                    message.to_string(),
                    // An array literal has no position of its own; the loop has.
                    Some(crate::diagnostic::SourceSpan::from_ast_span(
                        &match &**iterable {
                            Expr::Array(_) => loop_span,
                            other => other.span(),
                        },
                    )),
                );
            }
        }
        // `for x in it` consumes `it`, as Rust's does: the loop drives a copy of the
        // iterator to exhaustion, so letting the name live on would hand back a value
        // that had not moved.
        //
        // The consumption is deferred past the synthesized `next` below, though. Marking
        // the move here left that call looking the method up on a consumed variable, of
        // type `?`. Whether this is an iterator is read off the binding rather than by
        // type-checking the expression twice, which would report each of its errors twice.
        let defers_consume = consume
            && match &**iterable {
                Expr::Identifier(id) => matches!(
                    self.lookup_local(id).map(|(t, _)| t),
                    Some(Type::GenericInstance(..)) | Some(Type::Struct(..))
                ),
                _ => false,
            };
        // `for x in &c` reads the items through `c.iter()`, and `for x in &mut c` changes them
        // through `c.iter_mut()`, as Rust's collections do. Rewritten before `&c` is checked,
        // so the only borrow of `c` is the method call's, as when `c.iter()` is written.
        if let Expr::Borrow(b) = &**iterable {
            let method = Self::iter_method_name(b.is_mut);
            let collection = self.check_expr_type_probe(&b.expr);
            if self.has_iter_method(&collection, method) {
                let span = iterable.span();
                **iterable = Self::method_call_on((*b.expr).clone(), method, span);
            }
        }
        // `for x in v.iter()` borrows `v` for the whole loop and no longer: the iterator has no
        // name, so its borrow has no last use to end at.
        let borrows_before_iterable = self.borrow.snapshot();
        let mut iterable_ty = self.where_a_range_can_be(iterable, |s, e| {
            s.check_expr_type_flag(e, consume && !defers_consume)
        });

        // A value that is not an iterator but can be turned into one, as a `Vec` can: the
        // loop drives `iterable.into_iter()`, as Rust's does.
        if matches!(iterable_ty, Type::GenericInstance(..) | Type::Struct(..))
            && self
                .resolve_method_in_impls(&iterable_ty, &"into_iter".into(), &mut HashMap::new())
                .is_some()
        {
            let span = iterable.span();
            **iterable = Expr::MethodCall(syntax::expr::MethodCallExpr {
                base: Box::new((**iterable).clone()),
                method_name: "into_iter".into(),
                type_args: None,
                args: vec![],
                span,
            });
            iterable_ty = self.check_expr_type_flag(iterable, consume && !defers_consume);
        }
        // The same for a variable that holds a reference to a collection.
        if let Type::Borrow { inner, is_mut, .. } = iterable_ty.clone() {
            if matches!(*inner, Type::GenericInstance(..) | Type::Struct(..)) {
                let method = Self::iter_method_name(is_mut);
                if self.has_iter_method(&inner, method) {
                    let span = iterable.span();
                    **iterable = Self::method_call_on((**iterable).clone(), method, span);
                    iterable_ty = self.check_expr_type_flag(iterable, false);
                } else if !self.speculating {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3043,
                        format!(
                            "a `for` loop over a reference to {inner} calls its `{method}()` \
                             method, and {inner} has none"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(
                            &match &**iterable {
                                Expr::Borrow(b) => b.expr.span(),
                                other => other.span(),
                            },
                        )),
                    );
                }
            }
        }
        // A range is two numbers, so the borrows that its ends made, as in `0..v[i].len()`, end
        // before the body. An iterator can point into what it walks, so its borrows last.
        if !self.type_can_hold_reference(&iterable_ty) {
            self.end_unheld_borrows_since(&borrows_before_iterable);
        }
        let iterable_borrows = self.borrow.added_since(&borrows_before_iterable);
        let outer_depth = self.scopes.len();
        self.push_releasing_scope();

        // If it's Range, it's I64. If it's Iterator, we extract from Option<T>
        // If it's Tensor, we extract the ElementType
        let mut iter_ty = Type::Scalar(ElementType::I64); // fallback

        // Check if it's a generic iterator by synthesizing a `.next()` call
        if matches!(iterable_ty, Type::GenericInstance(..))
            || matches!(iterable_ty, Type::Struct(..))
        {
            use syntax::expr::{Expr, MethodCallExpr};
            use syntax::Span;
            let mut next_call = Expr::MethodCall(MethodCallExpr {
                base: (*iterable).clone(),
                method_name: "next".to_string().into(),
                type_args: None,
                args: vec![],
                span: Span::default(),
            });
            // This will resolve and monomorphize `next`! Its result is `Option<Element>`, so
            // the loop variable takes the payload type. The `Option` base may be spelled
            // `Enum` *or* `Struct` after resolution — accept both, else the element type is
            // lost and the loop variable wrongly falls back to `i64` (E3004 against an i32
            // body, the for-over-iterator typing bug, #242).
            //
            // Its receiver is the iterable, already checked above, so it is only probed here:
            // checking it again would report each of the iterable's errors a second time. Only
            // a `next` that could not be found is checked for real, to report that.
            let saved_speculating = self.speculating;
            self.speculating = true;
            let mut opt_ty = self.check_expr_type_flag(&mut next_call, consume);
            self.speculating = saved_speculating;
            if matches!(next_call, Expr::MethodCall(_)) {
                opt_ty = self.check_expr_type_flag(&mut next_call, consume);
            }
            if let Expr::FunctionCall(call) = &next_call {
                *next_fn = Some(call.name.clone());
            }
            if let Type::GenericInstance(base, args) = opt_ty {
                if let Type::Enum(name, _) | Type::Struct(name, _) = &*base {
                    if name.as_ref() == "Option" && args.len() == 1 {
                        iter_ty = args[0].clone();
                    }
                }
            }
            if defers_consume {
                self.where_a_range_can_be(iterable, |s, e| s.check_expr_type_flag(e, true));
            }
        } else {
            iter_ty = match iterable_ty {
                Type::GenericInstance(base, args) => {
                    if let Type::Enum(name, _) | Type::Struct(name, _) = &*base {
                        if name.as_ref() == "Option" && args.len() == 1 {
                            args[0].clone()
                        } else {
                            Type::Scalar(ElementType::I64)
                        }
                    } else {
                        Type::Scalar(ElementType::I64)
                    }
                }
                // An element of a tensor of rank 2 or more is a row.
                Type::Tensor(el_ty, dims, top) if dims.len() > 1 => {
                    Type::Tensor(el_ty, dims[1..].to_vec(), top)
                }
                Type::Tensor(el_ty, _, _) => Type::Scalar(el_ty),
                // A scalar iterable is an integer range (`a..b`); the induction variable takes
                // the range's element type, so `for i in 0..10` binds `i: i32` and code like
                // `sum + i` / `return i` type-checks without a coercion (#240). The flat
                // lowerer already types the loop var from the same range bound.
                Type::Scalar(e) => Type::Scalar(e),
                _ => Type::Scalar(ElementType::I64),
            };
        }

        if next_fn.is_some() {
            self.drops_bind_loop_item(iter, local, body, &iter_ty);
        }
        // The values before the loop and the bounds of the range are read before `iter` exists.
        // In `for i in 0..i`, the end is the outer `i`, which `iter` hides from here on.
        let mut values_before = self.values_before_a_loop();
        if let ValuesBeforeALoop::RunTime(env) = &mut values_before {
            // The values are settled after the scope of the loop ends.
            assert_eq!(env.len(), outer_depth + 1);
            env.truncate(outer_depth);
        }
        // The loop variable as the body names it. One that the checker made has no ID yet, and
        // the body names it with none.
        let loop_var = crate::hir::prover::Var {
            name: iter.as_str().into(),
            local: *local,
        };
        let reassigns_iter = crate::hir::check::raw::body_reassigns(body, &loop_var);
        let range_bounds = match &**iterable {
            Expr::Range(r) if !reassigns_iter => Some((
                self.eval_with_known_values(&r.start),
                self.eval_with_known_values(&r.end),
            )),
            _ => None,
        };
        // `for i in a..b` runs as `let mut i = a; let end = b; while i < end { ..; i = i + 1; }`,
        // so each invariant holds for `i == a` when the loop starts, and for `i + 1` after a pass.
        // `a` and `b` read the names before the loop declares `i`.
        let range = match &**iterable {
            Expr::Range(r) => Some((
                self.with_local_ids(self.fold_raw_extent(&r.start)),
                self.with_local_ids(self.fold_raw_extent(&r.end)),
            )),
            _ => None,
        };
        let local = self.local_of_binder(local, iter, crate::syntax::LocalKind::For);
        let var_ty = iter_ty.clone();
        self.insert_local(iter.clone(), iter_ty, local); // Still assuming i64 for most things, but it works for our current test cases.
        let from_a_raw_pointer =
            self.may_give_a_reference_from_a_raw_pointer(iterable, &Default::default());
        let loop_variable = IdentifierExpr {
            local: Some(local),
            name: iter.as_str().into(),
            span: Span::default(),
        };
        self.note_a_reference_from_a_raw_pointer(&loop_variable, from_a_raw_pointer);

        // A range loop constrains its induction variable: `for i in a..b` gives
        // `a <= i && i < b` for the body. Recorded as prover facts so bounds obligations
        // over `i` (the `raw::` primitives, Vx#353) and `Verified<T>` assertions can
        // close without a hand-written invariant. Skipped when the body reassigns the
        // variable: the checker does not version mutated symbols, so a stale fact would
        // prove false things. The facts sit above `prev_constraints_len`, so the
        // truncation below drops them at loop exit with the invariants.
        // A pointer fact about this local can stay from an earlier check of an outer loop body.
        let var = crate::hir::prover::Var {
            name: iter.as_str().into(),
            local: Some(local),
        };
        self.pointer_facts.forget_var(&var);
        // Only facts the prover can lower are recorded; an unlowerable bound
        // (a call) would make every later proof in the function warn.
        let usable = |bound: &Expr| crate::hir::check::raw::prover_expressible(bound);
        let iter_expr = Expr::Identifier(syntax::expr::IdentifierExpr {
            local: Some(local),
            name: iter.clone().into(),
            span: Span::default(),
        });
        let range = range.map(|(lo, hi)| (lo, self.name_the_end_of_a_range(hi, &var_ty)));
        // The facts of the loop sit above this length, so the truncation after the loop drops
        // them. The fact that names the end stays, for the facts after the loop.
        let prev_constraints_len = self.consteval.constraints.len();
        let mut first = Vec::new();
        if let Some((lo, hi)) = range.as_ref().filter(|(lo, _)| usable(lo)) {
            first.push(Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(iter_expr.clone()),
                op: RelationalOp::Eq,
                rhs: Box::new(lo.clone()),
                span: Span::default(),
                operand_ty: None,
            }));
            // The body runs only when `a < b`, and when `a > b` nothing uses this proof. So it
            // can assume `a <= b`, and `invariant i <= n` needs no `requires 0 <= n`.
            if usable(hi) {
                first.push(Expr::RelationalOp(RelationalOpExpr {
                    lhs: Box::new(lo.clone()),
                    op: RelationalOp::Le,
                    rhs: Box::new(hi.clone()),
                    span: Span::default(),
                    operand_ty: None,
                }));
            }
        }
        // The proof when the loop starts assumes `a <= b`. So the invariants give facts after the
        // loop only when the prover proves `a <= b` here.
        let ordered =
            !invariants.is_empty() && first.get(1).is_some_and(|a_le_b| self.prove_expr(a_le_b));
        let exit_range = range.clone().filter(|_| ordered);
        self.prove_invariants_at_the_start(invariants, first);
        let next = range.as_ref().map(|_| {
            Expr::BinaryOp(syntax::expr::BinaryOpExpr {
                lhs: Box::new(iter_expr.clone()),
                op: syntax::expr::BinaryOp::Add,
                rhs: Box::new(Expr::Number(syntax::expr::NumberExpr::new(
                    "1".to_string(),
                    None,
                    Span::default(),
                ))),
                span: Span::default(),
                operand_ty: None,
            })
        });
        if let Some((lo, hi)) = range {
            if !crate::hir::check::raw::body_reassigns(body, &loop_var) {
                if usable(&lo) {
                    self.add_fact(Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(iter_expr.clone()),
                        op: RelationalOp::Ge,
                        rhs: Box::new(lo),
                        span: Span::default(),
                        operand_ty: None,
                    }));
                }
                if usable(&hi) {
                    self.add_fact(Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(iter_expr),
                        op: RelationalOp::Lt,
                        rhs: Box::new(hi),
                        span: Span::default(),
                        operand_ty: None,
                    }));
                }
            }
        }
        let (pass_bases, without_clauses, keeps) = self.assume_loop_invariants(invariants, body);

        self.forget_values_a_loop_writes(body);

        let marks_before = self.moved_snapshot();
        let passes = self.pass_count(iterable);
        self.borrow
            .loop_exits
            .push(crate::hir::borrow_cx::LoopExits {
                changed_before: Rc::new(std::mem::take(&mut self.changed_vars)),
                passes,
                outer_depth,
                order: self.traffic.placement_order,
                ..Default::default()
            });
        self.drops_enter_loop();
        let header = LoopHeader {
            binds: Some(local),
            evaluates: Some(&**iterable),
        };
        let bounds = match range_bounds {
            Some((Some(Value::Int(lo)), Some(Value::Int(hi)))) => Some((lo, hi)),
            _ => None,
        };
        self.unroll_candidates
            .push(crate::hir::env::UnrollCandidate {
                var: iter.as_str().into(),
                bounds,
                used: false,
                across: across.is_some(),
            });
        let pointers_at_head = match ordered {
            true => self.pointer_facts.clone(),
            false => without_clauses,
        };
        self.pointer_facts_enter_loop();
        let next = next.filter(|_| !crate::hir::check::raw::body_reassigns(body, &loop_var));
        // A `for` loop also ends at its head, where `!c` is not known.
        let exit_facts = exit_facts_of_a_loop(invariants, &[], |_| None);
        let exit_facts: Vec<Expr> = exit_facts
            .into_iter()
            .map(|f| self.with_local_ids(f))
            .collect();
        self.invariant_loops.push(InvariantLoop {
            invariants: invariants.clone(),
            scope: self.scopes.len() - 1,
            next: Some((
                hir::prover::Var {
                    name: iter.as_str().into(),
                    local: Some(local),
                },
                next,
            )),
            pass_bases,
            lost_at: vec![None; exit_facts.len()],
            exit_facts,
            breaks: false,
        });
        let borrows_before_body = self.borrow.snapshot();
        self.check_loop_body(body, return_type, header);
        // The body may run no times, so a borrow from before the loop can still hold after it, as
        // after an `if` with no `else`: `r = &w` in the body does not end the borrow `r` held.
        let after_body = self.borrow.next_branch(&borrows_before_body);
        self.borrow.add_back_branch(after_body);
        let at_the_end = self.pointer_facts.clone();
        // The value of `i` where the loop ends gets a new name, so that a fact about it stays
        // after the end of the scope of `i`.
        let exit = self.exit_value_of(&var_ty);
        let iter_var = hir::prover::Var {
            name: iter.as_str().into(),
            local: Some(local),
        };
        let renamed = exit.as_ref().map(|e| (iter_var, e));
        self.pointer_facts_after_a_loop(Some(pointers_at_head), renamed);
        if let Some(c) = self.unroll_candidates.pop().filter(|c| c.used) {
            *unroll = c.bounds;
        }
        self.drops_exit_loop();
        self.settle_loop_moves(marks_before, outer_depth, body, &loop_span);

        if !self.branch_ends_early(body) {
            self.prove_invariants_at_the_end_of_the_body(at_the_end);
        }
        let lp = self.invariant_loops.pop().expect("pushed above");

        self.consteval.constraints.truncate(prev_constraints_len);
        for var in &keeps {
            self.assume_invariants_of_var(var);
        }
        // The values are settled without the scope of `iter`, as they were read.
        self.pop_scope();
        self.settle_values_after_a_loop(values_before, |checker, env| {
            checker.eval_for_loop(iter, iterable, body, env)
        });
        self.report_steps_exceeded(&loop_span);
        self.borrow.forget(&iterable_borrows);
        if let (true, Some(exit), Some((lo, hi))) = (ordered, exit, exit_range) {
            let iter = hir::prover::Var {
                name: iter.as_str().into(),
                local: Some(local),
            };
            self.add_facts_after_a_for_loop(&lp, iter, exit, lo, hi);
        }
    }

    /// Check an infinite `loop`: prove invariants on entry, check the body, then re-prove them
    /// across iterations.
    /// After a loop body: a variable from outside the loop that the body moves, on a path that
    /// goes round again, is used after the move on the next pass (E4001). After the loop, a
    /// variable is moved if any path out of it moved it.
    fn settle_loop_moves(
        &mut self,
        marks_before: crate::hir::borrow_cx::MovedMarks,
        outer_depth: usize,
        body: &[Statement],
        span: &syntax::Span,
    ) {
        let end = self.branch_end(body);
        let exits = self.borrow.loop_exits.pop().expect("pushed by the loop");
        self.borrow.add_back(exits.borrows_at_break);
        let changed_in_loop = std::mem::replace(
            &mut self.changed_vars,
            Rc::unwrap_or_clone(exits.changed_before),
        );
        self.changed_vars.extend(changed_in_loop.iter().cloned());
        self.check_tasks_in_loop(outer_depth, &changed_in_loop, span);
        self.warn_repeated_transfers(exits.transfers, body);
        let next_pass = [end.clone(), exits.at_continue.clone()]
            .into_iter()
            .flatten()
            .reduce(Self::union_moved);
        if let Some(next_pass) = next_pass {
            // Only a variable from outside the loop is there on the next pass.
            let mut moved: Vec<String> = Vec::new();
            if !Rc::ptr_eq(&next_pass, &marks_before) {
                moved = (next_pass.difference(&marks_before))
                    .filter(|(local, _)| self.is_a_local_of_the_first_scopes(*local, outer_depth))
                    .map(|(_, place)| place.clone())
                    .collect();
            }
            moved.sort();
            for name in moved {
                if !self.speculating {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4001,
                        format!(
                            "`{name}` is moved inside this loop and not given a new value \
                             before the loop goes round again, so the next pass uses it after \
                             the move"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
        }
        let after = [end, exits.at_continue, exits.at_break]
            .into_iter()
            .flatten()
            .fold(marks_before, Self::union_moved);
        self.restore_moved(after);
    }

    /// E8008 or E8009: a loop invariant that the prover cannot show to hold when the loop
    /// starts, or in the next pass. `ended` is the event that ended a fact that would prove it.
    fn report_unproven_invariant(
        &mut self,
        inv: &Expr,
        proof: InvariantProof,
        ended: Option<(Span, String)>,
    ) {
        let condition = crate::hir::prover::to_source(inv)
            .or_else(|| {
                is_pointer_clause(inv).then(|| crate::hir::check::pointer_facts::clause_source(inv))
            })
            .map(|c| format!(" `{c}`"))
            .unwrap_or_default();
        let (code, when, where_known) = match proof {
            InvariantProof::Start => (
                crate::diagnostic::DiagnosticCode::E8008,
                "when the loop starts".to_string(),
                "before the loop",
            ),
            InvariantProof::Next { at_continue, var } => {
                let next = var
                    .map(|v| format!("for the next `{v}` "))
                    .unwrap_or_default();
                match at_continue {
                    Some(at) => (
                        crate::diagnostic::DiagnosticCode::E8009,
                        format!("{next}after the `continue` at line {}", at.line),
                        "there",
                    ),
                    None => (
                        crate::diagnostic::DiagnosticCode::E8009,
                        format!("{next}after a pass through the loop body"),
                        "at the end of the body",
                    ),
                }
            }
        };
        let error = self.errors.error_with_code(
            code,
            format!(
                "this loop invariant{condition} may not hold {when}: the compiler cannot prove \
                 it from what it knows {where_known}"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&inv.span())),
        );
        if let Some((at, why)) = ended {
            error.notes.push(crate::diagnostic::Note {
                message: format!("a fact that proves it ended at {why}").into(),
                span: Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
            });
        }
    }

    /// Proves each invariant on entry to a loop, from the facts before it. `first` holds facts
    /// about the range of a `for` loop in the first pass. An invariant can use the invariants
    /// before it. The raw-pointer facts prove a pointer clause, as at a call.
    fn prove_invariants_at_the_start(&mut self, invariants: &[Expr], first: Vec<Expr>) {
        let facts_before = self.consteval.constraints.len();
        self.add_facts(first);
        for inv in invariants {
            if is_pointer_clause(inv) {
                if let Err(ended) = self.prove_pointer_clause_here(inv) {
                    self.report_unproven_invariant(inv, InvariantProof::Start, ended);
                }
                continue;
            }
            if !self.prove_expr(inv) {
                self.report_unproven_invariant(inv, InvariantProof::Start, None);
            }
            self.add_fact(inv.clone());
        }
        self.consteval.constraints.truncate(facts_before);
    }

    /// Proves each invariant of the innermost loop for its next pass, from the facts here: at
    /// the end of the body, or at the `continue` at `at_continue`. As at an assignment, each
    /// variable of the body and the variable of a `for` loop get a new name in the facts. So a
    /// `let` that hides a variable of an invariant cannot prove it.
    pub(crate) fn prove_invariants_for_the_next_pass(&mut self, at_continue: Option<Span>) {
        let Some(lp) = self.invariant_loops.last() else {
            return;
        };
        if lp.invariants.is_empty() {
            return;
        }
        let invariants = lp.invariants.clone();
        let pass_bases = lp.pass_bases.clone();
        // The new names live only in this proof, so no fact outside it can meet them. A name of
        // an inner block replaces the same name of the body in `renamed`, so the count of the
        // types gives the number of each new name.
        let mut renamed = HashMap::new();
        let mut renamed_vars = Vec::new();
        let mut body_values = Vec::new();
        for scope in &self.scopes[lp.scope..] {
            // In the order of the names, so that each run gives the same names and queries.
            let mut names: Vec<_> = scope.iter().collect();
            names.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
            let names = names
                .into_iter()
                .flat_map(|(n, v)| v.locals().map(move |l| (n, l)));
            for (name, (local, ty)) in names {
                let new_name = format!("$body_{}", body_values.len()).into();
                let int = |e: &ElementType| e.int_bits().is_some() && *e != ElementType::Bool;
                body_values.push(match ty {
                    Type::Scalar(e) if int(e) => crate::hir::env::BodyValue::Number(e.clone()),
                    Type::Simd(e, _) if int(e) => crate::hir::env::BodyValue::Elements(e.clone()),
                    Type::Tensor(e, dims, _) if dims.len() == 1 && int(e) => {
                        crate::hir::env::BodyValue::Elements(e.clone())
                    }
                    _ => crate::hir::env::BodyValue::Other,
                });
                let new = Expr::Identifier(syntax::expr::IdentifierExpr {
                    local: None,
                    name: new_name,
                    span: Span::default(),
                });
                let var = hir::prover::Var {
                    name: name.clone(),
                    local: Some(local),
                };
                renamed_vars.push((var, new.clone()));
                renamed.insert(name.clone(), new);
            }
        }
        // In the next pass, the variable of `for i in a..b` is `i + 1`.
        if let Some((var, _)) = &lp.next {
            assert!(
                renamed_vars.iter().any(|(v, _)| v == var),
                "the variable of a loop is in a scope of the loop"
            );
        }
        let next_fact = match &lp.next {
            Some((var, Some(next))) => Some(Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(Expr::Identifier(syntax::expr::IdentifierExpr {
                    local: var.local,
                    name: var.name.clone(),
                    span: Span::default(),
                })),
                op: RelationalOp::Eq,
                rhs: Box::new(hir::prover::substitute_vars(
                    &self.with_local_ids(next.clone()),
                    &renamed_vars,
                )),
                span: Span::default(),
                operand_ty: None,
            })),
            _ => None,
        };
        let var = lp.next.as_ref().map(|(var, _)| var.name.to_string());
        let facts = self.consteval.constraints.clone();
        let is_renamed = |n: &str| renamed.contains_key(n);
        let names_a_renamed = |c: &Fact| renamed_vars.iter().any(|(v, _)| c.mentions_var(v));
        self.consteval
            .constraints
            .rewrite_naming_any(is_renamed, |c| {
                if !names_a_renamed(c) {
                    return None;
                }
                let new = Fact::new(hir::prover::substitute_vars(c, &renamed_vars));
                Some(match names_a_renamed(&new) {
                    true => Fact::new(crate::hir::check::raw::no_fact()),
                    false => new,
                })
            });
        // The goal names the next value of the variable, `$body_0 + 1`, so that a range that the
        // pass extends by a number has the end of the fact from the pass before.
        let next_value = match &next_fact {
            Some(Expr::RelationalOp(r)) => match &*r.lhs {
                Expr::Identifier(var) => {
                    Some(HashMap::from([(var.name.clone(), (*r.rhs).clone())]))
                }
                _ => None,
            },
            _ => None,
        };
        self.add_facts(next_fact);
        self.body_values = body_values;
        for inv in &invariants {
            let holds = match is_pointer_clause(inv) {
                true => self.pointer_clause_holds_in_the_next_pass(inv, &renamed_vars, &pass_bases),
                false => match &next_value {
                    Some(next) => self.prove_expr(&crate::hir::prover::substitute_names(inv, next)),
                    None => self.prove_expr(inv),
                },
            };
            if !holds {
                let mut names = HashSet::new();
                Self::extract_use_names_expr(inv, &mut names);
                let var = var.as_deref().filter(|v| names.contains(*v));
                let proof = InvariantProof::Next { at_continue, var };
                self.report_unproven_invariant(inv, proof, None);
            }
        }
        self.body_values.clear();
        self.consteval.constraints = facts;
    }

    /// Proves each invariant of the innermost loop at the end of its body. `at_the_end` holds the
    /// raw-pointer facts there, because the facts after the loop have taken their place.
    fn prove_invariants_at_the_end_of_the_body(
        &mut self,
        at_the_end: crate::hir::check::pointer_facts::PointerFacts,
    ) {
        let after_the_loop = std::mem::replace(&mut self.pointer_facts, at_the_end);
        self.prove_invariants_for_the_next_pass(None);
        self.pointer_facts = after_the_loop;
    }

    /// The body of a loop starts from the facts that its writes cannot make false, and the
    /// invariants. The raw-pointer facts get the pointer clauses. Returns each pointer that the
    /// body assigns with its base in a pass, and the raw-pointer facts without the clauses.
    fn assume_loop_invariants(
        &mut self,
        invariants: &[Expr],
        body: &[Statement],
    ) -> (
        Vec<(hir::prover::Var, usize)>,
        crate::hir::check::pointer_facts::PointerFacts,
        Vec<hir::prover::Var>,
    ) {
        let (clauses, others): (Vec<Expr>, Vec<Expr>) =
            invariants.iter().cloned().partition(is_pointer_clause);
        let pointers = self.invariant_pointers(&clauses);
        self.pointer_facts_events_then_changes(
            |this| this.end_pointer_facts_a_loop_can_end(body),
            |this| this.neutralize_facts_a_loop_writes(body),
        );
        let keeps = std::mem::take(&mut self.invariants_a_loop_keeps);
        let without_clauses = self.pointer_facts.clone();
        self.add_facts(others);
        let pass_bases = self.pointer_facts_assume_invariants(&clauses, &pointers);
        (pass_bases, without_clauses, keeps)
    }

    fn check_loop_stmt(&mut self, lp: &mut LoopStmt, return_type: &Type) {
        let LoopStmt {
            body,
            span: loop_span,
            invariants,
        } = lp;
        let loop_span = *loop_span;
        let invariants = &self.invariants_with_ranges(invariants);
        // Only variables declared before the loop can be used again on its next pass.
        let outer_depth = self.scopes.len();
        self.push_releasing_scope();

        let prev_constraints_len = self.consteval.constraints.len();
        self.prove_invariants_at_the_start(invariants, Vec::new());
        let (pass_bases, _, keeps) = self.assume_loop_invariants(invariants, body);

        // See `check_for_loop_stmt`: the single pass the checker makes over the body is not
        // what the program does, so what it folded is settled up once the loop has been run.
        let values_before = self.values_before_a_loop();
        self.forget_values_a_loop_writes(body);

        let marks_before = self.moved_snapshot();
        self.borrow
            .loop_exits
            .push(crate::hir::borrow_cx::LoopExits {
                changed_before: Rc::new(std::mem::take(&mut self.changed_vars)),
                outer_depth,
                order: self.traffic.placement_order,
                ..Default::default()
            });
        self.drops_enter_loop();
        let header = LoopHeader {
            binds: None,
            evaluates: None,
        };
        self.cancel_loops
            .push(crate::hir::check::cancel_loops::loop_exits(body));
        self.pointer_facts_enter_loop();
        let exit_facts =
            exit_facts_of_a_loop(invariants, body, |c| self.with_local_ids_if_modelled(c));
        let exit_facts: Vec<Expr> = exit_facts
            .into_iter()
            .map(|f| self.with_local_ids(f))
            .collect();
        self.invariant_loops.push(InvariantLoop {
            invariants: invariants.clone(),
            scope: self.scopes.len() - 1,
            next: None,
            pass_bases,
            lost_at: vec![None; exit_facts.len()],
            exit_facts,
            breaks: false,
        });
        self.check_loop_body(body, return_type, header);
        let at_the_end = self.pointer_facts.clone();
        self.pointer_facts_after_a_loop(None, None);
        self.cancel_loops.pop();
        self.drops_exit_loop();
        self.settle_loop_moves(marks_before, outer_depth, body, &loop_span);

        if !self.branch_ends_early(body) {
            self.prove_invariants_at_the_end_of_the_body(at_the_end);
        }
        let lp = self.invariant_loops.pop().expect("pushed above");

        self.settle_values_after_a_loop(values_before, |checker, env| checker.eval_loop(body, env));
        self.report_steps_exceeded(&loop_span);

        self.consteval.constraints.truncate(prev_constraints_len);
        for var in &keeps {
            self.assume_invariants_of_var(var);
        }
        self.pop_scope();
        // A loop with no `break` never ends, so no code after it runs.
        if lp.breaks {
            self.add_facts_after_a_loop(&lp, &[]);
        }
    }

    /// A `break` ends the innermost loop. A fact of the loop that may not hold here gives no fact
    /// after the loop. This is not an error, because no pass starts after the `break`.
    fn note_exit_facts_at_break(&mut self, at: Span) {
        if self.speculating {
            return;
        }
        let Some(lp) = self.invariant_loops.last() else {
            return;
        };
        let open: Vec<(usize, Expr)> = lp
            .exit_facts
            .iter()
            .enumerate()
            .filter(|(k, _)| lp.lost_at[*k].is_none())
            .map(|(k, f)| (k, f.clone()))
            .collect();
        let lost: Vec<usize> = open
            .into_iter()
            .filter(|(_, fact)| !self.prove_quietly(fact))
            .map(|(k, _)| k)
            .collect();
        let lp = self.invariant_loops.last_mut().expect("checked above");
        lp.breaks = true;
        for k in lost {
            lp.lost_at[k] = Some(at);
        }
    }

    /// `let to = from` of a struct: `to` has each fact of `from`, as `to.n == from.n` says.
    fn copy_the_facts_of_a_struct(&mut self, from: &hir::prover::Var, to: &crate::symbol::Symbol) {
        let to = Expr::Identifier(IdentifierExpr::new(to.clone(), Span::default()));
        let vars = [(from.clone(), to)];
        let copies: Vec<Expr> = (self.consteval.constraints.iter())
            .filter(|c| c.mentions_var(from) && crate::hir::prover::is_modelled(c))
            .map(|c| hir::prover::substitute_vars(c, &vars))
            .collect();
        self.add_facts(copies);
    }

    /// After a loop: each fact of the loop that holds at each place where it ends. `names` gives
    /// the variable of a `for` loop its value there. A fact that a `break` lost gives a marker
    /// instead, for the note of a later error.
    fn add_facts_after_a_loop(&mut self, lp: &InvariantLoop, names: &[(hir::prover::Var, Expr)]) {
        for (fact, lost) in lp.exit_facts.iter().zip(&lp.lost_at) {
            let after = hir::prover::substitute_vars(fact, names);
            match lost {
                None => self.add_fact(after),
                // The `!c` of a `while c` loop is no invariant, so its note would mislead.
                Some(at) if lp.invariants.contains(fact) => {
                    let marker = lost_invariant_marker(after, fact, *at);
                    self.add_fact(marker);
                }
                Some(_) => {}
            }
        }
    }

    /// After `for i in a..b`, when the prover proves `a <= b`: `exit` names the value of `i` where
    /// the loop ended. Each invariant gives its fact with `exit` in place of `i`, and the prover
    /// knows `a <= exit <= b`. Without a `break`, the loop ends at the head, where `exit == b`.
    fn add_facts_after_a_for_loop(
        &mut self,
        lp: &InvariantLoop,
        iter: hir::prover::Var,
        exit: Expr,
        lo: Expr,
        hi: Expr,
    ) {
        self.add_facts_after_a_loop(lp, &[(iter, exit.clone())]);
        let relation = |lhs: &Expr, op, rhs: &Expr| {
            Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(lhs.clone()),
                op,
                rhs: Box::new(rhs.clone()),
                span: Span::default(),
                operand_ty: None,
            })
        };
        self.add_fact(relation(&lo, RelationalOp::Le, &exit));
        self.add_fact(relation(&exit, RelationalOp::Le, &hi));
        if !lp.breaks {
            self.add_fact(relation(&exit, RelationalOp::Eq, &hi));
        }
    }

    /// A new name `$end_N` for the end `b` of `for var in a..b`. The loop reads `b` once, and the
    /// name has the range of the type of `var`, so `i < b` keeps `i + 1` from wrapping also when
    /// `b` is a call or a `let` with no range fact. `$end_N == b` is a fact as a `let` would give.
    fn name_the_end_of_a_range(&mut self, end: Expr, var_ty: &Type) -> Expr {
        if matches!(end, Expr::Number(_)) {
            return end;
        }
        let int = match var_ty {
            Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool => e.clone(),
            _ => return end,
        };
        let name: crate::symbol::Symbol = format!("$end_{}", self.end_values.len()).into();
        self.end_values.push(int);
        let named = Expr::Identifier(IdentifierExpr {
            local: None,
            name: name.clone(),
            span: Span::default(),
        });
        // A call can change its arguments, and a later proof would read their new values.
        let changes_an_argument = matches!(&end, Expr::FunctionCall(c)
            if c.args.iter().any(|a| self.call_may_change_argument(a)));
        if crate::hir::prover::is_modelled(&end) && !changes_an_argument {
            self.add_fact(Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(named.clone()),
                op: RelationalOp::Eq,
                rhs: Box::new(end),
                span: Span::default(),
                operand_ty: None,
            }));
        }
        named
    }

    /// A new name for the value of the integer loop variable, of type `var_ty`, where its loop
    /// ends.
    fn exit_value_of(&mut self, var_ty: &Type) -> Option<Expr> {
        let int = match var_ty {
            Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool => e.clone(),
            _ => return None,
        };
        let name = format!("$exit_{}", self.exit_values.len());
        self.exit_values.push(int);
        Some(Expr::Identifier(syntax::expr::IdentifierExpr {
            local: None,
            name: name.into(),
            span: Span::default(),
        }))
    }

    /// The note for a goal that a loop invariant that a `break` lost would prove: the last such
    /// invariant with which `proves` succeeds.
    pub(crate) fn note_of_a_lost_invariant(
        &mut self,
        mut proves: impl FnMut(&mut Self) -> bool,
    ) -> Option<crate::diagnostic::Note> {
        let lost: Vec<(Expr, usize, Span)> = self
            .consteval
            .constraints
            .iter()
            .filter_map(|fact| read_lost_invariant(fact))
            .map(|(fact, line, at)| (fact.clone(), line, at))
            .collect();
        for (fact, line, at_break) in lost.into_iter().rev() {
            self.add_fact(fact);
            let proven = proves(self);
            self.consteval.constraints.pop();
            if proven {
                return Some(crate::diagnostic::Note {
                    message: format!(
                        "the invariant at line {line} would prove this, but it may not hold at \
                         the `break` at line {}",
                        at_break.line
                    )
                    .into(),
                    span: Some(crate::diagnostic::SourceSpan::from_ast_span(&at_break)),
                });
            }
        }
        None
    }

    /// `x`, `x.f.g` or `*r`: a place whose read has no effect, so it can be read twice.
    /// `place op= rhs` on a whole tensor: whether the operator writes into the elements of
    /// `place`, which both code generators then do. A broadcast is read-only (E4019). A variable
    /// that a `let` made a view does not own its elements (E4020). The right side must not be a view
    /// of the tensor that the operator writes, because it would read elements already written
    /// (E4009).
    fn changes_tensor_in_place(
        &mut self,
        place: &Expr,
        op: &BinaryOp,
        rhs: &Expr,
        rhs_ty: &Type,
    ) -> bool {
        // A row `q[i] op= x` writes through its own path, and `@=` cannot write into an operand.
        if !Self::names_a_variable_or_its_fields(place) || *op == BinaryOp::MatMul {
            return false;
        }
        let span = place.span();
        let symbol = crate::hir::check::operators::binary_op_symbol(op);
        if let Expr::Identifier(id) = place {
            let name = id.name.as_ref();
            if self.repeats(place) {
                self.check_broadcast_not_written(place, "this compound assignment changes", &span);
                return false;
            }
            let declared = self.local_of_use(id);
            let view_of = match declared.and_then(|l| self.borrow.declared_views.get(&l)) {
                Some(owner) => Some(format!("A `let` made `{name}` a view of `{owner}`")),
                None => self
                    .is_foreign_view_use(id)
                    .then(|| format!("`{name}` is a view of memory from a pointer")),
            };
            if let Some(view_of) = view_of {
                if !self.speculating {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4020,
                        format!(
                            "`{name} {symbol}= ..` changes the elements of `{name}` in place. \
                             {view_of}, so `{name}` does not own its elements. Change the \
                             tensor that owns them, or give `{name}` a new tensor with \
                             `{name} = {name} {symbol} ..`"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                    );
                }
                return false;
            }
        }
        let root = Self::extract_base_and_path(place).map(|(root, _)| root);
        let root_var = (root.as_ref())
            .and_then(|_| crate::hir::places::root_use(place))
            .map(|id| self.borrowed_var_of_use(id));
        let reads_place = self.view_of(rhs, rhs_ty).is_some_and(|view| {
            view.owners
                .iter()
                .chain(&view.behind)
                .any(|(owner, _)| Some(owner) == root_var.as_ref())
        });
        if reads_place {
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E4009,
                    format!(
                        "`{symbol}=` changes the elements of `{}` in place, and the right side \
                         is a view of the same tensor, which it reads at the same time. Use a \
                         copy of the right side, made with `.clone()`",
                        root.as_deref().unwrap_or("the left side")
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&rhs.span())),
                );
            }
            return false;
        }
        true
    }

    fn names_a_variable_or_its_fields(place: &Expr) -> bool {
        match place {
            Expr::Identifier(_) => true,
            Expr::MemberAccess(m) => Self::names_a_variable_or_its_fields(&m.base),
            Expr::Dereference(d) => Self::names_a_variable_or_its_fields(&d.expr),
            _ => false,
        }
    }

    /// Check an assignment / compound assignment: type the LHS, then the RHS expecting the LHS
    /// type (#240), verify assignability, and fold a const RHS into the eval environment.
    /// `op` is `Some` for a compound assignment, and carries the operator that sits between
    /// the two sides. It has to be checked here as well as in `check_binaryop_expr`: `a %= b`
    /// never builds a `BinaryOp` expression for that rule to see.
    /// The expression a written place is reached through when that is a shared `&`
    /// reference: `r` in `*r = v`, `r.f = v` or `r[i] = v` with `r : &T`. `None` when every
    /// step is a variable, a field, an index, a `&mut` or a raw pointer.
    pub(crate) fn shared_reference_in_place(&self, place: &Expr) -> Option<String> {
        self.shared_reference_on_the_way(place, true)
    }

    /// The same, but only for a reference that the program names, such as a parameter `t` or a
    /// field `h.r`. A reference that a call gives ends the search: `v[i]` on a `Vec` reads
    /// `*v.get_ref(i)`, but a `&mut self` call on it changes the element through `v`.
    pub(crate) fn shared_reference_in_named_place(&self, place: &Expr) -> Option<String> {
        self.shared_reference_on_the_way(place, false)
    }

    fn shared_reference_on_the_way(&self, place: &Expr, through_calls: bool) -> Option<String> {
        let is_shared = |ty: &Type| matches!(ty, Type::Borrow { is_mut: false, .. });
        let mut place = place;
        loop {
            let base = match place {
                Expr::Dereference(d)
                    if !through_calls
                        && matches!(*d.expr, Expr::FunctionCall(_) | Expr::MethodCall(_)) =>
                {
                    return None
                }
                Expr::Dereference(d) => &*d.expr,
                Expr::MemberAccess(m) => &*m.base,
                Expr::IndexAccess(i) => &*i.base,
                _ => return None,
            };
            if is_shared(&self.check_expr_type_probe(base)) {
                return Some(match Self::extract_base_and_path(base) {
                    Some((root, path)) => crate::hir::places::display_place(&root, &path),
                    None => "a reference".to_string(),
                });
            }
            place = base;
        }
    }

    /// Is `e` a `*const` pointer?
    pub(crate) fn is_const_pointer(&self, e: &Expr) -> bool {
        matches!(self.check_expr_type_probe(e), Type::Pointer(_, _, false))
    }

    /// What a write to `place` goes through that only allows reading, as the program names it:
    /// a `*const` pointer on the way to the place (`*p`, `p[i]`, `(*p).f`), or a view of memory
    /// from one. The flag is true for a view. `None` when the write goes through no `*const`
    /// pointer.
    pub(crate) fn const_pointer_in_place(&self, place: &Expr) -> Option<(String, bool)> {
        let name_of = |e: &Expr| match Self::extract_base_and_path(e) {
            Some((root, path)) => crate::hir::places::display_place(&root, &path),
            None => "a pointer".to_string(),
        };
        let mut place = crate::syntax::expr::bare_unsafe_value(place);
        loop {
            if let Expr::Identifier(id) = place {
                if self.borrow.const_views.contains(&id.name) {
                    return Some((id.name.to_string(), true));
                }
            }
            if let Some(p) = Self::foreign_view_pointer(place) {
                if self.is_const_pointer(p) {
                    return Some((name_of(p), false));
                }
            }
            let base = match place {
                Expr::Dereference(d) => &*d.expr,
                Expr::MemberAccess(m) => &*m.base,
                Expr::IndexAccess(i) => &*i.base,
                _ => return None,
            };
            if self.is_const_pointer(base) {
                return Some((name_of(base), false));
            }
            place = crate::syntax::expr::bare_unsafe_value(base);
        }
    }

    /// Whether `place` is reached through a shared reference (`&T`) that a parameter holds, and
    /// the parameter is not declared `mut`: `t` with `t : &Tensor`, or `layer.codes` with
    /// `layer : &Layer` or `codes : &Tensor`. Nothing can write such a place until the call
    /// returns. A local reference does not count: its borrow can end before the function does.
    pub(crate) fn borrowed_for_the_call(&self, place: &Expr) -> bool {
        let mut place = crate::syntax::expr::bare_unsafe_value(place);
        let mut through_shared = false;
        loop {
            if matches!(
                self.check_expr_type_probe(place),
                Type::Borrow { is_mut: false, .. }
            ) {
                through_shared = true;
            }
            let base = match place {
                Expr::Identifier(id) => {
                    return through_shared
                        && self.current_param_use(id).is_some()
                        && !self.is_mutable_use(id);
                }
                Expr::MemberAccess(m) => &*m.base,
                Expr::IndexAccess(i) => &*i.base,
                Expr::Dereference(d) => &*d.expr,
                _ => return false,
            };
            place = crate::syntax::expr::bare_unsafe_value(base);
        }
    }

    /// E4006 for a change, `what`, to memory that `place` reaches through a `*const` pointer.
    pub(crate) fn check_const_pointer_change(&mut self, place: &Expr, what: &str) {
        if self.speculating {
            return;
        }
        if let Some((name, is_view)) = self.const_pointer_in_place(place) {
            let message = if is_view {
                format!(
                    "{what} memory through `{name}`, a view of memory from a `*const` pointer. \
                     It only allows reading. Make the view from a `*mut` pointer to change the \
                     memory"
                )
            } else {
                format!(
                    "{what} memory through `{name}`, a `*const` pointer. It only allows \
                     reading. Use a `*mut` pointer to change the memory"
                )
            };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4006,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(&place.span())),
            );
        }
    }

    /// `holder = h.r`, `holder.f = h.r` or `Holder { f : h.r }`: the value copies a reference
    /// out of the variable `h`, so `holder` holds the borrows that `h` holds. `ty` is the type
    /// of the value. An `if`, a `match` or an `unsafe` block can give the value: then `holder`
    /// holds the borrows of each field read or variable that a branch ends with.
    pub(crate) fn hold_borrows_of_a_field_read(
        &mut self,
        holder: &crate::hir::env::Holder,
        value: &Expr,
        ty: &Type,
    ) {
        self.hold_borrows_of_a_field_read_to(Some(holder), value, ty);
    }

    pub(crate) fn hold_borrows_of_a_field_read_to(
        &mut self,
        holder: Option<&crate::hir::env::Holder>,
        value: &Expr,
        ty: &Type,
    ) {
        if self.speculating || !self.type_can_hold_reference(ty) {
            return;
        }
        if let Some(values) = crate::syntax::branch_values(value) {
            for value in values {
                match value {
                    Expr::Identifier(id) if holder != Some(&self.holder_of_use(id)) => {
                        let depth = self.target_borrow_depth(holder);
                        let source = self.holder_of_use(id);
                        self.copy_borrows_through_to_tracked(&source, holder, depth);
                    }
                    _ => self.hold_borrows_of_a_field_read_to(holder, value, ty),
                }
            }
            return;
        }
        if !matches!(value, Expr::MemberAccess(_) | Expr::Dereference(_)) {
            return;
        }
        let Some((_, path)) =
            Self::extract_base_and_path(value).or_else(|| self.reborrow_base_and_path(value))
        else {
            return;
        };
        let root = crate::hir::places::root_use(value).expect("a place has a root variable");
        let source = self.holder_of_use(root);
        let depth = self.target_borrow_depth(holder);
        self.copy_borrows_through_to_tracked(&source, holder, depth);
        if holder != Some(&source) && matches!(ty, Type::Borrow { is_mut: true, .. }) {
            self.borrow.record(
                &self.borrowed_var_of_use(root),
                crate::hir::env::BorrowRecord {
                    carried_from: None,
                    through_reference: false,
                    is_mut: true,
                    scope_depth: depth,
                    borrower: holder.cloned(),
                    path,
                },
            );
        }
    }

    /// Copy the borrows held by a value being stored into `holder` (a local variable, field, or
    /// dereference).
    pub(crate) fn hold_borrows_of_stored_value(
        &mut self,
        holder: &crate::hir::env::Holder,
        value: &Expr,
        ty: &Type,
    ) {
        self.hold_borrows_of_stored_value_to(Some(holder), value, ty);
    }

    pub(crate) fn hold_borrows_of_stored_value_to(
        &mut self,
        holder: Option<&crate::hir::env::Holder>,
        value: &Expr,
        ty: &Type,
    ) {
        // `h.join()` gives the value of the task, which the handle `h` holds.
        let value = crate::syntax::task_join_handle(value).unwrap_or(value);
        if let Expr::Identifier(from) = value {
            if !self.speculating
                && (self.type_can_hold_reference(ty) || matches!(ty, Type::Pointer(..)))
            {
                let depth = self.target_borrow_depth(holder);
                let source = self.holder_of_use(from);
                self.copy_borrows_through_to_tracked(&source, holder, depth);
                if holder != Some(&source) {
                    self.reborrow_mut_variable_to(from, holder, Some(ty));
                }
            }
        } else {
            self.hold_borrows_of_a_field_read_to(holder, value, ty);
        }
    }

    fn note_assignment_borrows(
        &mut self,
        target: &crate::hir::env::Holder,
        before_rhs: &crate::hir::borrow_cx::BorrowTable,
        holders: Vec<StoreHolder>,
    ) {
        let mut stored: Vec<_> = self
            .borrow
            .added_copies_since(before_rhs)
            .into_iter()
            .filter(|(_, r)| r.is_held_by(target))
            .collect();
        if stored.is_empty() {
            return;
        }
        let mut copies = Vec::new();
        for StoreHolder {
            name: holder,
            local,
            depth,
            for_caller,
            ..
        } in holders
        {
            if for_caller {
                self.borrow.held_until_return.insert(Holder {
                    name: holder.to_string(),
                    local,
                });
            }
            if holder.as_ref() == target.name && local == target.local {
                continue;
            }
            for (base, record) in &stored {
                if base.name != holder {
                    let held = BorrowRecord {
                        borrower: Some(crate::hir::env::Holder {
                            name: holder.to_string(),
                            local,
                        }),
                        scope_depth: depth,
                        carried_from: None,
                        ..record.clone()
                    };
                    self.borrow.record(base, held.clone());
                    copies.push((base.clone(), held));
                }
            }
        }
        stored.extend(copies);
        self.borrow.note_stored(stored);
    }

    /// `holder = &v` or `&mut v`: a use of `holder` reaches what `v` borrows, so `holder` holds
    /// those borrows too.
    fn reach_borrows_of(&mut self, holder: &crate::hir::env::Holder, value: &Expr, depth: usize) {
        if let Expr::Borrow(b) = value {
            if let Expr::Identifier(v) = &*b.expr {
                if !self.speculating {
                    let source = self.holder_of_use(v);
                    self.copy_borrows_tracked(&source, holder, depth);
                }
            }
        }
    }

    /// Whether `value`, in `target = value`, is an `if` or a `match` that reads `target` only to
    /// keep it. An example is `r = if c { v } else { r }`. A branch that does not keep `target` can then
    /// use what `target` borrowed, because `target` gets a new value there. `held` has the
    /// variables that `target` borrows. The condition, or the value that the `match` tests, runs
    /// while `target` can still keep them, so it must not name one of them.
    fn only_keeps_the_target_in_a_branch(
        value: &Expr,
        target: &crate::hir::env::Holder,
        held: &[crate::hir::env::Holder],
    ) -> bool {
        let (head, branches): (&Expr, Vec<&[Statement]>) = match value {
            Expr::If(i) => {
                let Some(else_block) = &i.else_block else {
                    return false;
                };
                (
                    &i.cond,
                    vec![i.then_block.as_slice(), else_block.as_slice()],
                )
            }
            Expr::Match(m) => (&m.expr, m.arms.iter().map(|a| a.body.as_slice()).collect()),
            _ => return false,
        };
        let is_target = |e: &Expr| matches!(e, Expr::Identifier(id) if target.may_be_used_as(&id.name, id.local));
        let mut head_is_apart = true;
        crate::syntax::visit_expr(head, &mut |e| {
            if let Expr::Identifier(id) = e {
                head_is_apart &= !target.may_be_used_as(&id.name, id.local)
                    && !held.iter().any(|b| b.may_be_used_as(&id.name, id.local));
            }
        });
        let keeps_or_does_not_read = |block: &[Statement]| {
            let keeps =
                matches!(block, [Statement::ExprStmt(s)] if !s.has_semi && is_target(&s.expr));
            let mut reads = false;
            crate::syntax::visit_exprs(block, &mut |e| reads |= is_target(e));
            keeps || !reads
        };
        head_is_apart && branches.into_iter().all(keeps_or_does_not_read)
    }

    /// E4009 when the new value of a place holds a borrow of that place, or of a part of it:
    /// `q = R { p : &q.n, .. }`. The value would point into the variable that holds it, and a
    /// move of the variable leaves the reference at the old place. A place behind a reference,
    /// as in `cur = &cur.next`, is not the variable, so it may. A value that cannot hold a
    /// reference, as the tensor of `c = &c @ &a`, keeps nothing.
    fn refuse_a_value_that_borrows_its_own_place(
        &mut self,
        lhs: &Expr,
        lhs_ty: &Type,
        rhs: &Expr,
        target: &crate::hir::env::Holder,
        before_rhs: &crate::hir::borrow_cx::BorrowTable,
    ) {
        if self.speculating
            || self.borrow.skip_borrow_check
            || !self.type_can_hold_reference(lhs_ty)
        {
            return;
        }
        let (Some((root, path)), Some(root_use)) = (
            Self::extract_base_and_path(lhs),
            crate::hir::places::root_use(lhs),
        ) else {
            return;
        };
        let root_var = self.borrowed_var_of_use(root_use);
        if root_var.name.as_ref() != target.name
            || root_var.local != target.local
            || matches!(
                self.lookup_local(root_use).map(|(t, _)| t),
                Some(Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..))
            )
        {
            return;
        }
        let root_ty = self.lookup_local(root_use).map(|(t, _)| t.clone());
        // `c.cur = advance(c.cur)` passes on what the field `cur` points at. The checker records
        // that reborrow on `c` at `[cur]` too, but the value does not point into `c`.
        let held = self
            .borrow
            .added_copies_since(before_rhs)
            .into_iter()
            .filter(|(base, r)| {
                *base == root_var && r.is_held_by(target) && self.places_may_alias(&path, &r.path)
            })
            .find(
                |(_, r)| match root_ty.as_ref().map(|t| self.field_path_end(t, &r.path)) {
                    Some(FieldPathEnd::BehindAReference) => false,
                    Some(FieldPathEnd::AtAReference) => {
                        Self::borrows_the_place(rhs, &root, &r.path)
                    }
                    Some(FieldPathEnd::Inside) | None => true,
                },
            );
        let Some((_, record)) = held else {
            return;
        };
        let place = crate::hir::places::display_place(&root, &path);
        let borrowed = crate::hir::places::display_place(&root, &record.path);
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4009,
            format!(
                "`{place}` is assigned a value that borrows `{borrowed}`. A value cannot point \
                 into the variable that holds it: a move of the variable would leave the \
                 reference at the old place"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&lhs.span())),
        );
    }

    /// Where the field path `path` of a value of type `ty` leads. An element, or a part that the
    /// walk cannot type, counts as inside the value.
    fn field_path_end(&self, ty: &Type, path: &[String]) -> FieldPathEnd {
        let mut ty = ty.clone();
        for part in path {
            if Self::is_ref_type(&ty) {
                return FieldPathEnd::BehindAReference;
            }
            let (name, args) = match &ty {
                Type::Struct(n, _) => (n.clone(), Vec::new()),
                Type::GenericInstance(b, a) => match &**b {
                    Type::Struct(n, _) => (n.clone(), a.clone()),
                    _ => return FieldPathEnd::Inside,
                },
                _ => return FieldPathEnd::Inside,
            };
            let Some(field_ty) = self.struct_field_type(&name, &args, &part.as_str().into()) else {
                return FieldPathEnd::Inside;
            };
            ty = field_ty;
        }
        if Self::is_ref_type(&ty) {
            FieldPathEnd::AtAReference
        } else {
            FieldPathEnd::Inside
        }
    }

    /// Whether `value` holds `&root.path` or `&mut root.path` written out, a borrow of the
    /// place itself.
    fn borrows_the_place(value: &Expr, root: &str, path: &[String]) -> bool {
        let mut found = false;
        crate::syntax::expr::visit_expr(value, &mut |e| {
            if let Expr::Borrow(b) = e {
                found |= Self::extract_base_and_path(&b.expr)
                    .is_some_and(|(r, p)| r == root && p.as_slice() == path);
            }
        });
        found
    }

    /// Refuse writing to a variable, or a field or element of it, while a `&` borrow of that
    /// part is still used afterwards (E4009): the borrow would see the value change under it.
    /// A live `&mut` borrow is already refused as a use of the variable (E4002).
    /// `joined` holds the tasks that the right side joins before the write.
    fn check_assign_while_borrowed(
        &mut self,
        lhs: &Expr,
        joined: &[String],
        whole_overwrite: bool,
    ) {
        if self.speculating || self.borrow.skip_borrow_check {
            return;
        }
        // `m = &mut y` gives the reference `m` a new value, and does not change what `&*m`
        // borrowed.
        let writes_whole_variable = whole_overwrite && matches!(lhs, Expr::Identifier(_));
        // `*m = v` writes what `m` points at, which `&*m` borrowed.
        let direct = Self::extract_base_and_path(lhs);
        let through_deref = direct.is_none();
        let Some((root, path)) = direct.or_else(|| self.reborrow_base_and_path(lhs)) else {
            return;
        };
        let root_use = crate::hir::places::root_use(lhs).expect("a place has a root variable");
        let base = self.borrowed_var_of_use(root_use);
        let live = self.borrow.live_borrows(&base).to_vec();
        let shared = live
            .iter()
            // A borrow with no borrower is a temporary, `f(&x)`, over by the end of its statement.
            .find(|b| {
                !(b.is_mut || (writes_whole_variable && b.through_reference))
                    && b.holder_name().is_some_and(|n| {
                        !joined
                            .iter()
                            .any(|t| n.split('/').next() == Some(t.as_str()))
                    })
                    && self.places_may_alias(&path, &b.path)
            })
            .map(|b| self.held_by_note(b, &base));
        let mut place = crate::hir::places::display_place(&root, &path);
        if through_deref {
            place = format!("*{place}");
        }
        let Some(note) = shared else {
            self.refuse_assigning_what_a_call_holds(root_use, &path, &place, &lhs.span());
            return;
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4009,
            format!(
                "`{place}` is assigned while it is borrowed, and the borrow is used after the \
                 assignment.{note}"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&lhs.span())),
        );
    }

    fn check_assign_stmt(
        &mut self,
        lhs: &mut Expr,
        op: Option<&BinaryOp>,
        rhs: &mut Expr,
        consume: bool,
        operand_ty: Option<&mut Option<crate::syntax::ElementType>>,
    ) -> bool {
        // An assignment in the value of a `let` writes another variable than that `let`.
        let prev_let_local = self.current_let_local.take();
        let in_place = self.check_assign_stmt_in(lhs, op, rhs, consume, operand_ty);
        self.current_let_local = prev_let_local;
        in_place
    }

    fn check_assign_stmt_in(
        &mut self,
        lhs: &mut Expr,
        op: Option<&BinaryOp>,
        rhs: &mut Expr,
        consume: bool,
        operand_ty: Option<&mut Option<crate::syntax::ElementType>>,
    ) -> bool {
        self.strip_tensor_deref_at_root(lhs);
        // Assigning to a moved variable gives it a value again. A write does not read what
        // was there, so the move stops being in the way -- and the mark has to go before the
        // left-hand side is checked, which is what would otherwise report it as a use.
        //
        // Only a plain `x = v`. `x op= v` reads `x` first, and `a[i] = v` writes *through* a
        // value the name no longer owns; both stay refused.
        let mut owner_before = None;
        let mut holds_its_buffer = false;
        let mut in_place = false;
        let mut moved_fields_before = Vec::new();
        let moved_before = self.moved_snapshot();
        if op.is_none() {
            if let Expr::Identifier(id) = lhs {
                owner_before = self.drops_owner_state(id);
                holds_its_buffer = self.holds_its_buffer(id);
                self.unconsume(id);
            }
            // `p.a = v` after `p.a` was moved out gives the field a value again.
            if let Expr::MemberAccess(_) = lhs {
                if let Some((_, path)) = Self::extract_base_and_path(lhs) {
                    let root = crate::hir::places::root_use(lhs).expect("a place has a root");
                    moved_fields_before = self.drops_moved_fields(root);
                    self.unconsume_field(root, &path);
                }
            }
        }

        let joined = self.tasks_joined_in(rhs);
        self.check_assign_while_borrowed(lhs, &joined, op.is_none());
        self.record_change(lhs);
        // Through a shared reference, E4006 below says why, and a `mut` variable would not help.
        if self.shared_reference_in_place(lhs).is_none() {
            if let Some(root) = self.read_only_root(lhs).cloned() {
                self.report_read_only(&root, "it cannot be assigned", &lhs.span());
            }
        }
        // `wide = t` gives the variable a new value and writes nothing through the view.
        if !matches!(lhs, Expr::Identifier(_)) {
            self.check_broadcast_not_written(lhs, "this writes to", &lhs.span());
        }
        // `*v.at_mut(i) = x`, or `v[i] = x` through `IndexMut`, writes through a reference
        // the call returns and nothing keeps, so the borrow it makes ends with the statement.
        // The check is what turns `v[i]` into that call, so the place is looked at after it.
        let before_lhs = self.borrow.snapshot();
        self.checking_assign_lhs = true;
        self.last_deref_is_borrow = false;
        // `b = a` replaces the whole of `b`, and `b += a` reads it.
        let lhs_ty = if op.is_none() {
            self.check_whole_value(lhs, |c, e| c.check_expr_type_flag(e, false))
        } else {
            self.check_expr_type_flag(lhs, false)
        };
        let derefs_borrow = self.last_deref_is_borrow;
        self.checking_assign_lhs = false;
        self.check_field_change(lhs, "this assignment changes");
        // `(*v.index_mut(i)).n = x`, from `v[i].n = x`, writes through such a reference too.
        let mut place = &*lhs;
        while let Expr::MemberAccess(m) = place {
            place = &m.base;
        }
        let temporary_place = matches!(place, Expr::Dereference(d)
            if matches!(*d.expr, Expr::FunctionCall(_) | Expr::MethodCall(_)));
        // The place runs before the value, so its mutable borrow is only reserved while the
        // right-hand side is checked: `v[i] = v[i] + 1` reads `v` there.
        let lhs_borrows = temporary_place.then(|| {
            let added = self.borrow.added_since(&before_lhs);
            self.borrow.reserve(&added)
        });
        if !matches!(lhs, Expr::Identifier(_)) {
            self.check_const_pointer_change(lhs, "this assigns to");
        }
        if let Some(shared) = self.shared_reference_in_place(lhs) {
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E4006,
                    format!(
                        "this assigns through `{shared}`, which is a shared reference (`&`); \
                         only a `&mut` reference can be written through"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&lhs.span())),
                );
            }
        }

        // Recorded for code generation, as for a plain binary operator: `/=`, `%=` and
        // `>>=` need the sign that an MLIR integer does not carry.
        let element = match &lhs_ty {
            Type::Scalar(e) | Type::Simd(e, _) => Some(e.clone()),
            other => Self::as_tensor_operand(other).map(|(e, _, _)| e.clone()),
        };
        if let (Some(slot), Some(e)) = (operand_ty, element) {
            *slot = Some(e);
        }

        let base = match &*lhs {
            Expr::MemberAccess(field) => Some(&*field.base),
            Expr::Dereference(d)
                if matches!(
                    self.check_expr_type_probe(&d.expr),
                    Type::Borrow { is_mut: true, .. }
                ) =>
            {
                Some(&*d.expr)
            }
            _ => None,
        };
        let projected = base.is_some();
        let scalar_id = matches!((&*lhs, &lhs_ty), (Expr::Identifier(_), Type::Scalar(_)));
        let reference_free = scalar_id || (projected && !self.type_can_hold_reference(&lhs_ty));
        let mut holders = Vec::new();
        if let Expr::Identifier(id) = &*lhs {
            self.current_assignment_target = if scalar_id {
                AssignmentTarget::ValueOnly {
                    name: id.name.clone(),
                    local: id.local,
                }
            } else {
                self.borrow_holder_target(id)
            };
        } else if let Some((base, root_use)) =
            base.and_then(|base| Some((base, crate::hir::places::root_use_through(base)?.0)))
        {
            if reference_free {
                let target = if matches!(lhs, Expr::Dereference(_)) {
                    self.store_target_use_of(lhs)
                } else {
                    Some(root_use.clone())
                };
                self.current_assignment_target = (target.map(|t| AssignmentTarget::ValueOnly {
                    name: t.name,
                    local: t.local,
                }))
                .unwrap_or_default();
            } else {
                if !self.speculating && op.is_none() {
                    holders = self.store_holders_through(base, root_use);
                }
                self.current_assignment_target = self.borrow_holder_target(root_use);
            }
        } else if matches!(&*lhs, Expr::MemberAccess(_)) {
            // In `first(&mut a, &mut b).r = &x`, a call gives the `&mut` reference. An `if`, a
            // `match` or an `unsafe` block can give it too. The variable it points at holds the
            // borrow.
            let mut inner: &Expr = lhs;
            while let Expr::MemberAccess(ma) = inner {
                inner = &ma.base;
            }
            let mut wrapped = Vec::new();
            self.wrapped_mutable_references(inner, &mut wrapped);
            if let Some((root_use, _)) = wrapped
                .first()
                .and_then(|(e, _)| crate::hir::places::root_use_through(e))
            {
                self.current_assignment_target = if reference_free {
                    AssignmentTarget::ValueOnly {
                        name: root_use.name.clone(),
                        local: root_use.local,
                    }
                } else {
                    self.borrow_holder_target(root_use)
                };
            }
        }

        // Check the RHS expecting the target's type, so an untyped literal is born at that
        // type (`a[i] = 1.0` into a bf16 tensor, `r = 5` into an i64 slot) rather than
        // defaulting and mismatching (#240).
        // `*t = v` with `t : &mut Tensor<..>` copies `v`'s elements into the tensor `t` refers
        // to, so it reads `v` rather than moving it. The copy needs the shapes to match, which a
        // `?` extent does not promise. `*p = v` through a raw pointer stores `v` itself, as
        // `p[0] = v` does, so it moves `v`.
        let copies_into_tensor = derefs_borrow
            && matches!(lhs, Expr::Dereference(_))
            && matches!(lhs_ty, Type::Tensor(..));
        if let (true, Type::Tensor(_, dims, _)) = (copies_into_tensor, &lhs_ty) {
            if dims.iter().any(|d| d.as_static().is_none()) && !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3003,
                    format!(
                        "assigning through a reference writes the new values into the tensor it \
                         refers to, so the shapes have to match, and a `?` extent in `{lhs_ty}` \
                         does not say they do; write the elements one by one"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&lhs.span())),
                );
            }
        }
        if copies_into_tensor && derefs_borrow {
            self.check_tensor_written_through_reference_is_visible(&lhs_ty, &lhs.span());
        }
        // The right-hand side is read before the write, so `o = o` still reads a moved `o`.
        self.restore_moved(moved_before);
        // `r = v` gives `r` a new value, so the borrows `r` held end, unless `v` reads `r`. A
        // reference that a call stored through a parameter `r` stays where the caller can read it.
        let prev_overwritten = self.borrow.overwritten_on_branch.take();
        if let (None, Expr::Identifier(id)) = (op, &*lhs) {
            let target = self.holder_of_use(id);
            let mut reads_target = false;
            crate::syntax::visit_expr(rhs, &mut |e| {
                reads_target |=
                    matches!(e, Expr::Identifier(i) if target.may_be_used_as(&i.name, i.local));
            });
            let held_until_return = self.borrow.held_until_return.contains(&target);
            if !held_until_return && !self.speculating {
                if !reads_target {
                    // The end stays after the statement, also when an outer variable has the
                    // name of `r`: the borrows of `r` are under its ID.
                    self.borrow.end_reassigned_borrows(&target, true);
                    self.record_loop_kill_holder(&target);
                } else {
                    let held: Vec<crate::hir::env::Holder> = (self.borrow.borrowed_by(&target))
                        .into_iter()
                        .map(|(base, _)| crate::hir::env::Holder {
                            name: base.name.to_string(),
                            local: base.local,
                        })
                        .collect();
                    if Self::only_keeps_the_target_in_a_branch(rhs, &target, &held) {
                        self.borrow.overwritten_on_branch = Some(target);
                    }
                }
            }
        }
        let before_rhs = self.borrow.snapshot();
        if !holders.is_empty() {
            self.borrow.begin_field_value(
                self.current_assignment_target
                    .holder()
                    .expect("a field with a holder has a root"),
            );
        }
        // `t += 10` on a tensor: a number with no written type takes the element type.
        let expected = match Self::shaped_element(&lhs_ty) {
            Some(e) if op.is_some() && crate::hir::expr::is_untyped_numeric_literal(rhs) => {
                Type::Scalar(e)
            }
            _ => lhs_ty.clone(),
        };
        let mut rhs_ty = self.check_whole_value(rhs, |c, e| {
            c.check_expr_expecting(e, Some(expected.clone()), consume && !copies_into_tensor)
        });
        self.borrow.overwritten_on_branch = prev_overwritten;
        if op.is_none() && projected {
            if let Some(target) = self.current_assignment_target.holder() {
                self.hold_borrows_of_stored_value(&target, rhs, &lhs_ty);
            }
        }
        if !holders.is_empty() {
            self.borrow.end_field_value();
        }
        rhs_ty = crate::hir::check::operators::round_narrow_arithmetic(rhs, rhs_ty, Some(&lhs_ty));
        let assignment_target = std::mem::take(&mut self.current_assignment_target).holder();
        if reference_free && !self.speculating {
            self.end_unheld_borrows_since(&before_rhs);
        }
        if let Some(borrows) = lhs_borrows {
            self.borrow.forget(&borrows);
        }
        // `s += r` with `r : &i64` adds the number `r` points at, as `s + r` does.
        if op.is_some() && matches!(lhs_ty, Type::Scalar(_)) {
            if let Some(t) = Self::deref_number_operand(rhs, &rhs_ty) {
                rhs_ty = t;
            }
        }
        // `v *= 2.0` multiplies each lane of the vector `v`, as `v * 2.0` does.
        if op.is_some() {
            if let Some(t) = Self::splat_beside_vector(rhs, &rhs_ty, &lhs_ty) {
                rhs_ty = t;
            }
        }

        // Again, because the right-hand side may have moved the very variable being
        // assigned: in `w = transform(w)` the call consumes `w` and the result is then put
        // back under the same name, which leaves it perfectly usable.
        if op.is_none() {
            self.check_view_assign(lhs, rhs, &rhs_ty);
            if let Expr::Identifier(id) = lhs {
                in_place = holds_its_buffer && self.writes_in_place(id, rhs);
                self.drops_note_assign(id, owner_before, id.span.line, in_place);
                self.unconsume(id);
                self.remove_view_of_use(id);
                self.note_reference_to_a_broadcast(id, rhs, &lhs_ty);
                let target = self.holder_of_use(id);
                if !self.speculating {
                    // After the value is checked, so `m = &mut *m` still conflicts with an
                    // older `&mut *m`.
                    self.borrow
                        .end_borrows_through(&self.borrowed_var_of_use(id), true);
                    let depth = self.borrow_holder_depth(&target);
                    for from in Self::value_variables(rhs) {
                        let source = self.holder_of_use(&from);
                        self.copy_borrows_tracked(&source, &target, depth);
                        // `alias = p`, with `p : &mut Holder`, makes `alias` point where `p` does.
                        self.reborrow_mut_variable(&from, &target, Some(&lhs_ty));
                    }
                }
                self.hold_borrows_of_a_field_read(&target, rhs, &lhs_ty);
                let depth = self.borrow_holder_depth(&target);
                self.reach_borrows_of(&target, rhs, depth);
            } else {
                if let Some((_, path)) = Self::extract_base_and_path(lhs) {
                    let root_use = crate::hir::places::root_use(lhs).expect("a place has a root");
                    self.unconsume_field(root_use, &path);
                    if !projected {
                        let root = self.holder_of_use(root_use);
                        self.hold_borrows_of_stored_value(&root, rhs, &lhs_ty);
                    }
                }
                self.drops_note_place_assign(
                    lhs,
                    rhs,
                    &lhs_ty,
                    lhs.span().line,
                    &moved_fields_before,
                );
            }
        }
        if let Some(target) = assignment_target {
            self.note_assignment_borrows(&target, &before_rhs, holders);
            self.refuse_a_value_that_borrows_its_own_place(lhs, &lhs_ty, rhs, &target, &before_rhs);
        }
        if let Some(op) = op.filter(|_| matches!(lhs_ty, Type::Tensor(..))) {
            // `t -= u` moves `u` into the operator, as `t - u` does.
            self.drops_note_operands(&[(rhs, &rhs_ty)]);
            in_place = self.changes_tensor_in_place(lhs, op, rhs, &rhs_ty);
        }
        if let Some(op) = op {
            let span = lhs.span();
            if !self.check_restricted_operands(op, &lhs_ty, &rhs_ty, &span) {
                return false;
            }
            let narrow = [&lhs_ty, &rhs_ty]
                .iter()
                .find_map(|t| Self::scalar_elem(t).filter(|e| e.is_narrow_float()));
            if let Some(elem) = narrow {
                let symbol = crate::hir::check::operators::binary_op_symbol(op);
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3052,
                    format!(
                        "`{symbol}=` on `{elem}` values is not supported. Write `x = x {symbol} y`, \
                         which computes in f32 and rounds once to the type of `x`"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                );
                return false;
            }
        }
        // `t += 2` on a tensor applies the number to each element, as `t + 2` does.
        let number_beside_tensor = op.is_some_and(|o| *o != BinaryOp::MatMul)
            && Self::number_beside_tensor(&lhs_ty, &rhs_ty);
        // A moved variable reads as `Unknown`, and E4001 already reported it. A place of type
        // `Unknown`, such as a lane with an index out of range, has its error too.
        if rhs_ty != Type::Unknown
            && lhs_ty != Type::Unknown
            && !number_beside_tensor
            && !self.is_assignable(&lhs_ty, &rhs_ty)
        {
            // Named types and a location, like every other type error: this fires on a
            // narrowing store into half storage, where the fix is to write the `as` the
            // language requires rather than to guess what was meant.
            // A type is printed without its lifetimes, so two references that differ only
            // there print the same, and a cast cannot help.
            let message = if matches!(lhs_ty, Type::Borrow { .. })
                && lhs_ty.to_string() == rhs_ty.to_string()
            {
                format!(
                    "Type mismatch in assignment: both sides are {}, but they are valid in \
                     different blocks. A cast cannot change how long a reference is valid",
                    lhs_ty
                )
            } else {
                match self.literal_default_note(lhs, &lhs_ty, &rhs_ty) {
                    Some(note) => {
                        format!(
                            "Type mismatch in assignment: cannot assign {rhs_ty} to {lhs_ty}; {note}"
                        )
                    }
                    None => format!(
                        "Type mismatch in assignment: cannot assign {} to {}; write an explicit \
                         `as` cast if the conversion is intended",
                        rhs_ty, lhs_ty
                    ),
                }
            };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3004,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(&lhs.span())),
            );
        }

        // `x op= v` gives `x` the value of `x op v`.
        let assigned = match op {
            Some(op) => Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(lhs.clone()),
                op: op.clone(),
                rhs: Box::new(rhs.clone()),
                span: Span::default(),
                operand_ty: match &lhs_ty {
                    Type::Scalar(elem) => Some(elem.clone()),
                    _ => None,
                },
            }),
            None => rhs.clone(),
        };
        // `*r = v` after `let r = &mut x;` is `x = v` for the prover. A `*r` in the value reads
        // `x` before the old value of `x` gets its new name.
        let place_read = self.read_through_references_in(lhs);
        let place: &Expr = place_read.as_ref().unwrap_or(lhs);
        let value_read = self.read_through_references_in(&assigned);
        let value: &Expr = value_read.as_ref().unwrap_or(&assigned);
        let renamed = self.name_the_old_value(place, &lhs_ty);
        // As in a `let`: a call that can change an argument gives no equation, because a later
        // proof would evaluate the call again with the new value.
        let changes_an_argument = matches!(crate::syntax::bare_unsafe_value(&assigned),
            Expr::FunctionCall(c) if c.args.iter().any(|a| self.call_may_change_argument(a)));
        let new_fact = renamed
            .as_ref()
            .filter(|_| !changes_an_argument)
            .and_then(|names| Self::fact_of_an_assignment(place, value, names));
        // `x = f(x)`: the `x` in the argument is the old value.
        let call_result = match (op, place, &renamed) {
            (None, Expr::Identifier(id), Some(names)) => Some((
                id.name.clone(),
                hir::prover::substitute_names(crate::syntax::bare_unsafe_value(value), names),
            )),
            _ => None,
        };
        // A write to an integer field keeps the facts about the other fields. As for a variable,
        // a call that can change an argument gives no equation, but its `ensures` stay. A value
        // that names the variable of the field reads the old field, so then no `ensures` stays.
        let field_fact = match renamed {
            Some(_) => None,
            None => self
                .name_the_old_value_of_a_field(place, &lhs_ty, value)
                .map(|fact| fact.filter(|_| !changes_an_argument)),
        };
        let names_the_field_variable = crate::hir::check::raw::field_path(place)
            .is_some_and(|(root, _)| crate::hir::check::raw::expr_mentions(value, root.as_ref()));
        if changes_an_argument && field_fact.is_some() && !names_the_field_variable {
            self.keep_call_result_ensures_at(place, value);
        }
        // A write to one element of a tensor keeps the facts about the other elements.
        let element_fact = match (&renamed, &field_fact) {
            (None, None) => {
                self.keep_facts_over_an_element_write(place, &lhs_ty, value, !changes_an_argument)
            }
            _ => None,
        };
        // `v = a + b` of a vector gives a fact about each lane, as a `let` does.
        let lane_facts = match (op, &*lhs) {
            (None, Expr::Identifier(id))
                if matches!(lhs_ty, Type::Simd(..))
                    && self.fact_change_frames.is_empty()
                    && !changes_an_argument
                    && !crate::hir::check::raw::expr_mentions(rhs, id.name.as_ref())
                    && self.variables_read_before_a_change(rhs).is_empty() =>
            {
                self.facts_about_the_lanes(lhs, &lhs_ty, rhs)
            }
            _ => Vec::new(),
        };
        // `b = a` of a tensor gives `b == a`, as a `let` does, so `b` has the elements of `a`.
        // For a reference `b`, a read `b[i]` names an element of `b`, so `*b = a` gives `b == a`
        // too, and the value `*a` is `a`. The name of a raw pointer is its address, so a write
        // through one gives no fact.
        let reference_to_a_tensor = |id: &IdentifierExpr| {
            matches!(self.lookup_local(id),
                Some((Type::Borrow { inner, .. }, _)) if matches!(**inner, Type::Tensor(..)))
        };
        let copied_to = match (op, place) {
            (None, Expr::Identifier(id)) if matches!(lhs_ty, Type::Tensor(..)) => Some(id),
            (None, Expr::Dereference(d)) => match &*d.expr {
                Expr::Identifier(id) if reference_to_a_tensor(id) => Some(id),
                _ => None,
            },
            _ => None,
        };
        let copied = match &*rhs {
            Expr::Dereference(d) => match &*d.expr {
                a @ Expr::Identifier(id) if reference_to_a_tensor(id) => a,
                _ => &*rhs,
            },
            _ => &*rhs,
        };
        let tensor_fact = copied_to
            .filter(|id| {
                self.fact_change_frames.is_empty()
                    && !changes_an_argument
                    && hir::prover::is_modelled(copied)
                    && !crate::hir::check::raw::expr_mentions(copied, id.name.as_ref())
                    && self.variables_read_before_a_change(copied).is_empty()
            })
            .map(|id| {
                Expr::RelationalOp(RelationalOpExpr {
                    lhs: Box::new(Expr::Identifier(id.clone())),
                    op: RelationalOp::Eq,
                    rhs: Box::new(copied.clone()),
                    span: Span::default(),
                    operand_ty: None,
                })
            });

        // A fact the prover holds about the assigned variable stops being true here. A write to
        // a field, an element or through a pointer drops every fact about the variable.
        let pointer = match &*lhs {
            Expr::Identifier(id) => self.pointer_value_for(id, rhs),
            _ => None,
        };
        if let Some(root_use) = crate::hir::places::root_use(place) {
            // A write through a raw pointer changes the memory, but the pointer keeps its value.
            let through_a_pointer = !matches!(place, Expr::Identifier(_))
                && matches!(self.lookup_local(root_use), Some((Type::Pointer(..), _)));
            if through_a_pointer {
                self.note_a_change_behind_var(self.var_of_use(root_use));
            } else if let Some(names) = &renamed {
                self.pointer_facts_name_the_old_value(root_use, &names[&root_use.name]);
            } else if field_fact.is_none()
                && element_fact.is_none()
                && !self.end_the_facts_of_a_field(place)
            {
                self.note_a_change_to_var(self.var_of_use(root_use));
            }
        }
        if self.writes_through_a_raw_pointer(lhs) {
            self.end_the_facts_that_a_raw_pointer_write_can_change(lhs);
        }
        self.add_facts(new_fact);
        self.add_facts(field_fact.flatten());
        self.add_facts(element_fact.flatten());
        self.add_facts(tensor_fact);
        self.add_facts(lane_facts);
        if let Some((name, value)) = call_result {
            self.keep_call_result_ensures(&name, &value);
        }
        if let Expr::Identifier(id) = lhs {
            let var = self.pointer_var_of(id);
            self.note_pointer_value(var, pointer);
        }
        // The old value of a type with a drop is dropped, which can free memory.
        if !self.drops_glue(&lhs_ty).is_empty() {
            let at = self.errors.at;
            self.pointer_facts_event(at, |_| "an assignment that drops the old value".to_string());
        }
        // After the event, so that the event does not end the new fact.
        self.pointer_facts_note_a_write(lhs);
        // Keep the compile-time value of the assigned variable in step with the assignment.
        // An assignment the evaluator cannot compute makes the variable unknown rather than
        // leaving the previous value behind, which later reads would report as a certainty.
        match lhs {
            Expr::Identifier(id) => {
                let new_val = self.eval_expr(&assigned, &self.consteval_values_for(&assigned));
                if let Some((scope, local)) = self.consteval_scope_of(id) {
                    match new_val {
                        Some(val) => self.consteval.scope_values_mut(scope).insert(local, val),
                        None => self.consteval.forget_value(scope, local),
                    }
                }
            }
            // `a[i] = v`: replace that one element. Anything unknown -- the index, the new
            // value, or the array -- drops the whole array instead of leaving it stale.
            Expr::IndexAccess(IndexAccessExpr {
                base,
                index,
                span: _,
            }) => {
                if let Some(root) = Self::place_root_use(base) {
                    // Only a write straight into a variable is carried out. A nested place
                    // like `a[i][j]` is not, so the array it belongs to becomes unknown.
                    // No compiling program reaches this today, because a nested array
                    // literal is refused by code generation; it guards the evaluator from
                    // reporting a stale element if that ever changes.
                    let direct = matches!(&**base, Expr::Identifier(_));
                    let index_val = if direct {
                        self.eval_expr(index, &self.consteval_values_for(index))
                    } else {
                        None
                    };
                    let new_val = if direct {
                        self.eval_expr(&assigned, &self.consteval_values_for(&assigned))
                    } else {
                        None
                    };
                    if let Some((scope, local)) = self.consteval_scope_of(root) {
                        let env = self.consteval.scope_values_mut(scope);
                        let stored = match (index_val, new_val) {
                            (Some(index_val), Some(val)) => match env.get_mut(local) {
                                Some(Value::Array(items)) => {
                                    match Self::array_index(&index_val, items.len()) {
                                        Some(i) => {
                                            items[i] = val;
                                            true
                                        }
                                        None => false,
                                    }
                                }
                                _ => false,
                            },
                            _ => false,
                        };
                        if !stored {
                            env.remove(local);
                        }
                    }
                }
            }
            _ => {}
        }
        in_place
    }

    /// Which constant scope each known name currently lives in, innermost winning.
    ///
    /// Taken before a loop body is type checked, so that a variable the single pass drops
    /// can still be put back afterwards. `consteval_scope_of` could not find it by then:
    /// the name is gone from every scope, which is exactly the case that matters.
    /// A variable without a known value hides outer variables with its name.
    pub(crate) fn consteval_scopes(&self) -> HashMap<crate::symbol::Symbol, usize> {
        self.fold_consteval_scopes(|scopes, index, known| {
            for (name, _) in known {
                scopes.insert(name.clone(), index);
            }
        })
    }

    /// Drop the compile-time value of each variable that a loop body writes, before the body
    /// is checked. The body is checked once, but it runs many times. On a later pass such a
    /// variable does not hold the value that it had before the loop. A variable that the body
    /// declares is not in scope yet, and its writes leave an outer variable of its name alone.
    fn forget_values_a_loop_writes(&mut self, body: &[Statement]) {
        for var in crate::hir::check::raw::vars_a_body_writes(body) {
            let in_scope = |id| {
                let use_of = syntax::expr::IdentifierExpr {
                    local: Some(id),
                    name: var.name.clone(),
                    span: Span::default(),
                };
                self.type_of_local(&use_of).is_some()
            };
            let Some(written) = var.local else {
                crate::hir::env::assert_names_no_variable(&self.scopes, &var.as_use());
                continue;
            };
            if !in_scope(written) {
                continue;
            }
            for (scope, names) in self.scopes.iter().enumerate() {
                let declares = names
                    .get(&var.name)
                    .is_some_and(|v| v.locals().any(|(l, _)| l == written));
                if declares {
                    self.consteval.env[scope].remove(written);
                }
            }
        }
    }

    /// The compile-time values before a loop body, for [`Self::settle_values_after_a_loop`].
    fn values_before_a_loop(&self) -> ValuesBeforeALoop {
        if self.consteval.comptime_depth > 0 {
            ValuesBeforeALoop::Comptime {
                values: self.consteval_snapshot(),
                scopes: self.consteval_scopes(),
            }
        } else {
            ValuesBeforeALoop::RunTime(self.consteval.env.clone())
        }
    }

    /// After a loop body: each value that the body changed gets the value that the loop
    /// leaves, or no value. `run` runs the loop, inside a `comptime` block only.
    fn settle_values_after_a_loop(
        &mut self,
        before: ValuesBeforeALoop,
        run: impl FnOnce(&Self, &mut HashMap<crate::symbol::Symbol, Value>) -> EvalFlow,
    ) {
        match before {
            ValuesBeforeALoop::Comptime { values, scopes } => {
                let mut after = values.clone();
                let ran = self.run_loop_for_consteval(&mut after, run);
                self.settle_loop_consteval(&values, &scopes, ran, &after);
            }
            // The loop does not run now, so a value stays only when the body left it as it
            // was. A shard that the body did not change is not visited.
            ValuesBeforeALoop::RunTime(before) => {
                assert_eq!(
                    self.consteval.env.len(),
                    before.len(),
                    "a loop body left a scope of compile-time values open"
                );
                for (scope, before) in self.consteval.env.iter_mut().zip(&before) {
                    scope.keep_the_values_of_both(before);
                }
            }
        }
    }

    /// Settle what the constant environment knows about the variables a loop body writes.
    ///
    /// Type checking walks the body once and folds whatever it can, so afterwards the
    /// environment holds the value after a single iteration. That is not what the program
    /// does. Every name that single pass changed is replaced here with the value the loop
    /// really produces, or dropped when the evaluator could not run the loop -- because the
    /// alternative is reporting the one-iteration value as a certainty, which is how a
    /// correct program comes to be rejected.
    fn settle_loop_consteval(
        &mut self,
        before: &HashMap<crate::symbol::Symbol, Value>,
        scopes: &HashMap<crate::symbol::Symbol, usize>,
        ran: bool,
        after: &HashMap<crate::symbol::Symbol, Value>,
    ) {
        // Whatever the single pass changed, added or dropped is what it touched. Comparing
        // the environment against itself this way needs no list of the statement forms that
        // can write to a variable -- a list that would silently go stale.
        let folded = self.consteval_snapshot();
        let mut touched: Vec<crate::symbol::Symbol> = Vec::new();
        for (name, value) in before {
            if folded.get(name.as_ref()) != Some(value) {
                touched.push(name.clone());
            }
        }
        for name in folded.keys() {
            if !before.contains_key(name.as_ref()) {
                touched.push(name.clone());
            }
        }

        for name in touched {
            let Some(&scope) = scopes.get(name.as_ref()) else {
                // Declared inside the body. Its scope is about to be popped, so there is
                // nothing outside the loop that could read it.
                continue;
            };
            let local = self.scopes[scope]
                .get(&name)
                .expect("a scope that held the value declares the name")
                .local;
            match after.get(name.as_ref()).filter(|_| ran) {
                Some(value) => {
                    let values = self.consteval.scope_values_mut(scope);
                    values.insert(local, value.clone());
                }
                None => self.consteval.forget_value(scope, local),
            }
        }
    }

    /// Run a loop for its compile-time value, and say whether the answer can be trusted.
    ///
    /// Only inside a `comptime` block. Elsewhere the value is not wanted, and walking a
    /// run-time loop's trip count would spend the compiler's time to learn nothing -- one
    /// benchmark in the corpus loops a million times, and evaluating it cost a second and
    /// an E8005 about a loop that was never meant to be evaluated.
    fn run_loop_for_consteval(
        &mut self,
        env: &mut HashMap<crate::symbol::Symbol, Value>,
        run: impl FnOnce(&Self, &mut HashMap<crate::symbol::Symbol, Value>) -> EvalFlow,
    ) -> bool {
        if self.consteval.comptime_depth == 0 {
            return false;
        }
        let outer_unsupported = self.consteval.unsupported_stmt.replace(false);
        let flow = run(self, env);
        // A `return` out of the loop leaves the rest of the function unreached, which the
        // checker goes on walking anyway; treating it as run would hand those statements a
        // state the program never arrives in.
        let ran = !self.consteval.unsupported_stmt.get()
            && !self.consteval.steps_exceeded.get()
            && matches!(flow, EvalFlow::Normal);
        self.consteval.unsupported_stmt.set(outer_unsupported);
        ran
    }

    /// The constant values and their scopes before the statement `expr`, for
    /// `settle_mut_borrow_call` after it. Only a call in compile-time code needs them, so any other
    /// statement copies no value.
    pub(crate) fn values_before_a_call(&self, expr: &Expr) -> Option<ValuesBeforeACall> {
        (self.consteval.comptime_depth > 0 && matches!(expr, Expr::FunctionCall(_))).then(|| {
            ValuesBeforeACall {
                values: self.consteval_snapshot(),
                scopes: self.consteval_scopes(),
            }
        })
    }

    /// Follow what a call written as a statement wrote through its mutable borrows.
    ///
    /// Taking `&mut a` drops `a`'s compile-time value, because whoever holds the borrow can
    /// write through it. The write can be followed now: the call runs with the borrowed
    /// argument bound to the value `a` held, and what the body leaves there is put back.
    /// When the body cannot be run the value stays dropped, which is the old behaviour and
    /// the safe one -- the callee has by now overwritten what the caller was holding.
    pub(crate) fn settle_mut_borrow_call(
        &mut self,
        expr: &Expr,
        before: Option<ValuesBeforeACall>,
    ) {
        let (Some(before), Expr::FunctionCall(call)) = (before, expr) else {
            return;
        };
        let Some(written) = self.eval_call_effects(call, &before.values) else {
            return;
        };
        for (place, value) in written {
            // The name was dropped when the borrow was taken, so its scope has to come
            // from the reading made before that happened.
            if let Some(&scope) = before.scopes.get(place.as_ref()) {
                let local = self.scopes[scope]
                    .get(&place)
                    .expect("a scope that held the value declares the name")
                    .local;
                self.consteval.scope_values_mut(scope).insert(local, value);
            }
        }
    }

    /// Report an evaluation stopped by the loop budget, and clear the flag so the next one
    /// starts fresh. Called where a value was asked for and a diagnostic can be raised.
    fn report_steps_exceeded(&mut self, span: &Span) {
        if !self.consteval.steps_exceeded.replace(false) {
            return;
        }
        self.consteval.loop_steps.set(0);
        if self.speculating {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E8005,
            format!(
                "compile-time evaluation ran more than {} loop iterations and was stopped. A \
                 loop whose end condition is never reached is the usual cause.",
                crate::hir::check_state::MAX_LOOP_STEPS
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// The scope that declares the variable of `id` and its local, when the local has a known
    /// value. The variable can be one that a later `let` of its name hides.
    fn consteval_scope_of(&self, id: &IdentifierExpr) -> Option<(usize, crate::syntax::LocalId)> {
        let Some(local) = id.local else {
            crate::hir::env::assert_names_no_variable(&self.scopes, id);
            return None;
        };
        let declares = |names: &HashMap<crate::symbol::Symbol, crate::hir::env::ScopeVar>| {
            names
                .get(&id.name)
                .is_some_and(|v| v.locals().any(|(l, _)| l == local))
        };
        let scope = self.scopes.iter().rposition(|names| declares(names))?;
        self.consteval.env[scope].get(local).map(|_| (scope, local))
    }

    /// Drop the compile-time value of the variable of `id`. Used where something happened that
    /// the evaluator cannot follow, so that it stops claiming to know what the variable holds.
    pub(crate) fn consteval_forget(&mut self, id: &IdentifierExpr) {
        if let Some((scope, local)) = self.consteval_scope_of(id) {
            self.consteval.forget_value(scope, local);
        }
    }

    /// The use of the variable a place expression writes through: `a` for `a`, `a[i]` and
    /// `a[i][j]`.
    pub(crate) fn place_root_use(expr: &Expr) -> Option<&IdentifierExpr> {
        match expr {
            Expr::Identifier(id) => Some(id),
            Expr::IndexAccess(IndexAccessExpr { base, .. }) => Self::place_root_use(base),
            _ => None,
        }
    }

    /// The name of the variable a place expression writes through, as [`Self::place_root_use`].
    pub(crate) fn place_root(expr: &Expr) -> Option<&crate::symbol::Symbol> {
        Self::place_root_use(expr).map(|id| &id.name)
    }

    /// Check a `return`: type the returned expression against the declared return type, run the
    /// return-escape analysis (#243), and bind `return` for `ensures` constraints.
    /// Returns whether the returned expression has the type `!`, so never finishes.
    fn check_return_stmt(
        &mut self,
        ret: &mut ReturnStmt,
        consume: bool,
        return_type: &Type,
    ) -> bool {
        let ReturnStmt { expr, span } = ret;

        if crate::syntax::is_never_ty(return_type) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3002,
                "this function is declared `-> !`, so it cannot return".to_string(),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }

        // `return;` -- valid only where there is no value to return. Everything below types a
        // returned expression, so there is nothing left to do once the function type is checked.
        let Some(expr) = expr else {
            // The first `return` of a closure or a task gives the type of the others.
            if self.current_return_type == Some(Type::Unknown) {
                self.current_return_type = Some(Type::Struct("void".into(), None));
            } else if !crate::syntax::is_void_ty(return_type) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3002,
                    format!("this function returns {return_type}, so `return` needs a value"),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            self.prove_pointer_ensures(None, *span, "at this `return`");
            self.prove_invariants_at_return(None, span);
            // Each `ensures` must hold here, as at the end of the body.
            if !self.speculating {
                for ens in self.consteval.current_ensures.clone() {
                    if !self.prove_expr(&ens) {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E8001,
                            format!(
                                "Function '{}' cannot prove postcondition (ensures) at compile time",
                                self.current_function
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                }
            }
            self.drops_exit("return", span, crate::hir::check::drops::ExitTo::Function);
            return false;
        };

        let prev_expected = self.expected_type.take();
        self.expected_type = Some(return_type.clone());
        self.consteval.comptime_return_is_value = matches!(&*expr, Expr::ComptimeBlock(_));
        // The parser writes the last `match` of a function as `return match ..`. A `void`
        // function reads no value, so an arm can end with an `if` that has no `else`.
        let unused = crate::syntax::is_void_ty(return_type)
            && !crate::syntax::is_never_ty(return_type)
            && self.current_return_type != Some(Type::Unknown);
        // A `return` in a task gives the value of the task, as its last value does. So what takes
        // that value holds the borrows of the returned value.
        let task_value = self.tasks.value_target(self.mono.closure_depths.len());
        let outer_target = task_value
            .clone()
            .map(|t| std::mem::replace(&mut self.current_assignment_target, t));
        let ty = self.check_whole_value(expr, |c, e| {
            c.value_unused = unused;
            c.check_expr_type_flag(e, consume)
        });
        self.consteval.comptime_return_is_value = false;
        let ty = crate::hir::check::operators::round_narrow_arithmetic(expr, ty, Some(return_type));
        if let Some(outer) = outer_target {
            if let Some(holder) = self.current_assignment_target.holder() {
                self.hold_borrows_of_stored_value_to(Some(&holder), expr, &ty);
                let target = self.current_assignment_target.holder();
                let held = self.borrows_held_by(target.as_slice());
                self.tasks
                    .keep_returned_borrows(self.mono.closure_depths.len(), held);
            }
            self.current_assignment_target = outer;
        }
        self.expected_type = prev_expected;
        self.prove_pointer_ensures(Some(expr), *span, "at this `return`");
        self.check_frame_escape_of_a_return(expr, &ty);
        self.drops_exit("return", span, crate::hir::check::drops::ExitTo::Function);

        let mut expected_ty = return_type.clone();
        if let Some(Type::Unknown) = self.current_return_type {
            self.current_return_type = Some(ty.clone());
            expected_ty = ty.clone();
        }

        // `Unknown` is the poison type of an already-reported resolution failure (an undefined
        // variable, a name tombstoned by the import merge): a mismatch against it is pure noise
        // that misdirects from the root cause, so only genuinely-typed values are checked (#294).
        if ty != Type::Unknown && !self.is_assignable(&expected_ty, &ty) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3002,
                format!(
                    "Type mismatch on return. Expected {}, got {}",
                    expected_ty, ty
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }

        // Return-escape analysis (#243, bc4): a returned reference must root in
        // caller-owned memory. Returning a reference to a function-local — `return &x`
        // for a local `x`, or a binding that reborrows one — leaves a dangling pointer
        // once this frame unwinds.
        //
        // Any value that can hold a reference is asked, not only a bare one: a `&local`
        // returned inside a struct, or a closure that uses a local, dangles the same way.
        self.check_view_return(expr, &ty, span);
        // A `return` in a closure ends only the closure's call, not the function around it. The
        // `let` of a task's handle checks what the value of the task points at.
        let closure_depth = self.mono.closure_depths.last().copied();
        if !self.speculating
            && task_value.is_none()
            && self.type_can_hold_reference(&ty)
            && matches!(
                self.ref_provenance_of(expr),
                Some(crate::hir::env::RefProvenance::Local(d)) if closure_depth.is_none_or(|c| d >= c)
            )
        {
            self.report_frame_escape(
                "this returns a value that points into this function's stack frame",
                span,
            );
        }
        if !self.speculating && self.type_can_hold_reference(&ty) {
            self.check_return_of_a_mut_held_by_a_dropped_value(expr, span);
        }

        // Each `ensures` must hold here, from what is known on this path, with `return` standing
        // for this value.
        let return_ident = Expr::Identifier(IdentifierExpr {
            local: None,
            name: "return".to_string().into(),
            span: *span,
        });
        // A `match` or an `if` whose branches all return makes no value. The parser writes a
        // `match` at the end of a body as such a `return`.
        let makes_no_value = crate::syntax::is_never_ty(&ty)
            || match expr {
                Expr::Match(m) => {
                    !m.arms.is_empty() && m.arms.iter().all(|a| self.branch_ends_early(&a.body))
                }
                Expr::If(i) => {
                    self.branch_ends_early(&i.then_block)
                        && i.else_block
                            .as_ref()
                            .is_some_and(|b| self.branch_ends_early(b))
                }
                _ => false,
            };
        let ensures = !self.consteval.current_ensures.is_empty();
        let invariants = !makes_no_value && self.invariants_to_prove_at_return();
        if (ensures || invariants) && !self.speculating {
            let facts = self.consteval.constraints.len();
            // A struct literal gives the fact of each field, such as `return.n == 0`. Only an
            // `ensures`, or the invariant of a returned value, reads `return`.
            if !makes_no_value && (ensures || self.return_type_has_invariants()) {
                let return_facts = match crate::syntax::bare_unsafe_value(expr) {
                    value @ Expr::StructInit(_) => {
                        self.facts_of_a_struct_literal(&return_ident, return_type, value)
                    }
                    value if matches!(return_type, Type::Simd(..)) => {
                        self.facts_about_the_lanes(&return_ident, return_type, value)
                    }
                    _ => vec![Expr::RelationalOp(RelationalOpExpr {
                        lhs: Box::new(return_ident),
                        op: RelationalOp::Eq,
                        rhs: Box::new(expr.clone()),
                        span: *span,
                        operand_ty: None,
                    })],
                };
                self.add_facts(return_facts);
            }
            let function = self.current_function.clone();
            self.prove_ensures(&function, Some(span));
            if invariants {
                self.prove_invariants_at_return(Some(expr), span);
            }
            self.consteval.constraints.truncate(facts);
        }
        crate::syntax::is_never_ty(&ty)
    }

    /// Check an `assert`: require a boolean condition, evaluate it at comptime when possible, and
    /// either flag a failure or fold it into the SMT constraints (Verified<T> discharge).
    fn check_assert_stmt(&mut self, assert: &mut AssertStmt, consume: bool, return_type: &Type) {
        let AssertStmt {
            expr,
            msg,
            span,
            at,
        } = assert;
        *at = Some(format!("{}:{}", self.file_name(), span.line));
        // The check makes a closure the struct of its captures, which the prover cannot read.
        let written = (**expr).clone();
        let ty = self.check_expr_type_flag(expr, consume);
        if ty != Type::Scalar(ElementType::Bool) {
            self.errors
                .push("Assertion condition must be boolean".to_string());
        }

        let is_verified = matches!(return_type, Type::Verified(_));
        // The `comptime` interpreter decides an assert inside a `comptime` block, when the
        // block is folded.
        if self.consteval.comptime_depth > 0 && !is_verified {
            return;
        }
        let tmp_env = self.consteval_snapshot();
        // Each assert has its own loop budget. Each evaluation has its own call budget.
        let outer_steps = self.consteval.loop_steps.replace(0);
        let eval_res = self.eval_expr(expr, &tmp_env);
        self.report_depth_exceeded(span);
        self.report_steps_exceeded(span);
        if self.consteval.calls.get() > crate::hir::check_state::MAX_COMPTIME_CALLS {
            self.report_comptime_call_limit(span);
        }
        self.consteval.loop_steps.set(outer_steps);

        if let Some(Value::Bool(b)) = eval_res {
            if !b {
                let m = msg
                    .clone()
                    .unwrap_or_else(|| "Comptime assertion failed".to_string());
                if is_verified {
                    self.errors
                        .push(format!("Contract violated for Verified return type: {}", m));
                } else if self.consteval.uncertain_branch_depth == 0 {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E8002,
                        format!("Comptime assert failed: {}", m),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
        } else if is_verified {
            // Try to prove mathematically using our SMT constraints
            if !self.prove_expr(expr) {
                self.errors
                    .push("Cannot statically prove assertion for Verified return type".to_string());
            }
        } else {
            // It's a standard dynamic assert, add it to our mathematical constraints
            // so we can prove future Verified<T> return conditions!
            // `range(a, b).all(f)` gives its facts from the condition as the program wrote it. A
            // variable in scope hides a module `const` of its name in `a` and `b`.
            let hides = |name: &crate::symbol::Symbol| self.has_a_variable_named(name.as_ref());
            let expanded = self.expand_range_quantifiers(
                &written,
                &hides,
                crate::hir::check::range_quantifiers::ClauseUse::Fact,
            );
            let fact = if expanded != written {
                expanded
            } else {
                *expr.clone()
            };
            self.add_fact(fact);
        }
    }

    /// `e` with each call replaced by a name, `$call_N`. For a callee that declares `ensures`, each
    /// one is pushed onto `facts` with the call's arguments in place of the parameters and the
    /// name in place of `return`. A call in such a fact gets a name and facts too. Two calls of a
    /// function that writes only its own variables, with the same arguments, get one name. A
    /// method call is a call of its instance by then, with the receiver as the first argument.
    fn abstract_calls(&self, e: &Expr, calls: &mut CallNames, facts: &mut Vec<Expr>) -> Expr {
        let e = self.with_local_ids(e.clone());
        let typed = hir::prover::with_integer_types(&e, &|e| self.prover_int_type(e));
        self.abstract_typed_calls(&typed, calls, facts)
    }

    fn abstract_typed_calls(&self, e: &Expr, calls: &mut CallNames, facts: &mut Vec<Expr>) -> Expr {
        let mut sub = |x: &Expr| Box::new(self.abstract_typed_calls(x, calls, facts));
        match e {
            // The body of a range names its variable. Its calls get names where a proof writes
            // it out for a number.
            Expr::FunctionCall(c)
                if crate::hir::check::range_quantifiers::quantifier(e).is_some() =>
            {
                let mut c = c.clone();
                c.args[0] = *sub(&c.args[0]);
                c.args[1] = *sub(&c.args[1]);
                Expr::FunctionCall(c)
            }
            // A read `v[i]` of a `Vec` is a call of `get`, and it reads the element `v[i]`, as a
            // read of a tensor does.
            Expr::FunctionCall(c) if self.vec_element_read(c).is_some() => {
                let Some(Expr::IndexAccess(mut read)) = self.vec_element_read(c) else {
                    unreachable!("the guard found an element read");
                };
                read.index = sub(&read.index);
                Expr::IndexAccess(read)
            }
            // `*v.get_ref(i)` reads the element `v[i]` too.
            Expr::Dereference(_) if self.vec_element_read_through_a_reference(e).is_some() => {
                let Some(Expr::IndexAccess(mut read)) =
                    self.vec_element_read_through_a_reference(e)
                else {
                    unreachable!("the guard found an element read");
                };
                read.index = sub(&read.index);
                Expr::IndexAccess(read)
            }
            // `v.len()` in a `requires` is the field `v.len`, as the `ensures` of `len` says.
            Expr::MethodCall(m) if self.vec_len_of_a_method(m).is_some() => {
                self.vec_len_of_a_method(m).expect("the guard found it")
            }
            Expr::FunctionCall(c) => {
                let result = Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: format!("$call_{}", calls.count).into(),
                    span: c.span,
                });
                calls.count += 1;
                let callee = self.declared_callee(c);
                // Keep the declared scalar type after replacing a call with a fresh name.
                let result = match callee.map(|(_, ret, _)| ret) {
                    Some(Type::Scalar(ty))
                        if ty.int_bits().is_some() && *ty != ElementType::Bool =>
                    {
                        Expr::AsCast(AsCastExpr {
                            expr: Box::new(result),
                            target_ty: Type::Scalar(ty.clone()),
                            source_ty: Some(Type::Scalar(ty.clone())),
                            span: c.span,
                        })
                    }
                    _ => result,
                };
                let args: Vec<Expr> =
                    c.args
                        .iter()
                        .enumerate()
                        .map(|(i, arg)| {
                            let expected = callee
                                .and_then(|(params, _, _)| params.get(i))
                                .and_then(|(_, ty)| match ty {
                                    Type::Scalar(e)
                                        if e.int_bits().is_some() && *e != ElementType::Bool =>
                                    {
                                        Some(e.clone())
                                    }
                                    _ => None,
                                });
                            let arg = hir::prover::with_integer_context(
                                hir::prover::without_borrow(arg),
                                expected,
                                &|e| self.prover_int_type(e),
                            );
                            self.abstract_typed_calls(&arg, calls, facts)
                        })
                        .collect();
                // A function that writes only its own variables, and takes and returns integers,
                // gives equal results for equal arguments. So the name of its call is also an
                // application of a function of the solver, and `i == j` gives `f(i) == f(j)`.
                let integer = |t: &Type| match t {
                    Type::Scalar(e) => e.int_bits().is_some() && *e != ElementType::Bool,
                    _ => false,
                };
                let application = match callee {
                    Some((params, ret, _))
                        if integer(ret)
                            && params.len() == args.len()
                            && params.iter().all(|(_, t)| integer(t))
                            && self.spawn_pure_before_checking(&c.name) =>
                    {
                        let name = format!("{}{}", hir::prover::FUNCTION_PREFIX, c.name);
                        Some(Expr::AsCast(AsCastExpr {
                            expr: Box::new(Expr::FunctionCall(FunctionCallExpr::by_the_compiler(
                                name.into(),
                                args.clone(),
                                c.span,
                            ))),
                            target_ty: ret.clone(),
                            source_ty: Some(ret.clone()),
                            span: c.span,
                        }))
                    }
                    _ => None,
                };
                // A function that writes only its own variables, and takes only values, returns
                // the same integer or `bool` for the same arguments.
                let same_value = callee
                    .filter(|(_, ret, _)| matches!(ret, Type::Scalar(t) if t.int_bits().is_some()))
                    .filter(|_| self.spawn_pure_before_checking(&c.name))
                    .and_then(|_| {
                        let args: Option<Vec<String>> =
                            args.iter().map(hir::prover::value_key).collect();
                        Some(format!("{}({})", c.name, args?.join(", ")))
                    });
                if let Some(key) = same_value {
                    if let Some(name) = calls.same_value.get(&key) {
                        return name.clone();
                    }
                    calls.added_same_value.push(key.clone());
                    calls.same_value.insert(key, result.clone());
                }
                if let Some((params, return_type, ensures)) =
                    callee.filter(|_| calls.depth < CONTRACT_CALL_DEPTH)
                {
                    let call_index = calls.count;
                    let mut names = self
                        .callee_extent_values(params, &c.args, &mut |extent| {
                            Expr::Identifier(IdentifierExpr {
                                local: None,
                                name: format!("$extent_{call_index}_{extent}").into(),
                                span: c.span,
                            })
                        })
                        .values;
                    names.extend(params.iter().map(|(p, _)| p.clone()).zip(args));
                    names.insert("return".into(), result.clone());
                    calls.depth += 1;
                    for ens in ensures
                        .iter()
                        .filter(|e| crate::hir::check::atomic_contracts::is_prover_clause(e))
                    {
                        let typed = self.typed_callee_contract(
                            ens,
                            params,
                            return_type,
                            crate::hir::check::range_quantifiers::ClauseUse::Fact,
                        );
                        let typed =
                            crate::hir::check::reference_places::read_through_borrowed_arguments(
                                &typed,
                                &params.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>(),
                                &c.args,
                            );
                        let fact = hir::prover::substitute_names(&typed, &names);
                        // An extent of the caller, such as `k` in `[?k]`, comes in by its name.
                        let fact = self.with_local_ids(fact);
                        let fact = self.abstract_typed_calls(&fact, calls, facts);
                        facts.push(fact);
                    }
                    calls.depth -= 1;
                }
                if let Some(application) = application {
                    facts.push(crate::hir::check::element_writes::equal(
                        result.clone(),
                        application,
                    ));
                }
                result
            }
            Expr::BinaryOp(b) => {
                let mut b = b.clone();
                b.lhs = sub(&b.lhs);
                b.rhs = sub(&b.rhs);
                Expr::BinaryOp(b)
            }
            Expr::RelationalOp(r) => {
                let mut r = r.clone();
                r.lhs = sub(&r.lhs);
                r.rhs = sub(&r.rhs);
                Expr::RelationalOp(r)
            }
            Expr::LogicalOp(l) => {
                let mut l = l.clone();
                l.lhs = sub(&l.lhs);
                l.rhs = sub(&l.rhs);
                Expr::LogicalOp(l)
            }
            Expr::UnaryOp(u) => {
                let mut u = u.clone();
                u.expr = sub(&u.expr);
                Expr::UnaryOp(u)
            }
            Expr::AsCast(c) => {
                let mut c = c.clone();
                c.expr = sub(&c.expr);
                Expr::AsCast(c)
            }
            _ => e.clone(),
        }
    }

    /// The parameters, return type and `ensures` that the declaration of `name` states.
    #[allow(clippy::type_complexity)]
    pub(crate) fn declared_callee(
        &self,
        call: &FunctionCallExpr,
    ) -> Option<(&[(crate::symbol::Symbol, Type)], &Type, &[Expr])> {
        // A parameter or a `let` of this name hides the function, and the call goes through it.
        // Such a call holds that variable, so this needs no scope.
        if call.local.is_some() {
            return None;
        }
        let name = &call.name;
        self.env
            .syntax_functions
            .get(name.as_ref())
            .copied()
            .or_else(|| {
                self.mono
                    .functions
                    .iter()
                    .find(|(f, _)| f.name == *name)
                    .map(|(f, _)| f)
            })
            .map(|f| (&f.params[..], &f.return_type, &f.ensures[..]))
            // The compiler trusts the `ensures` of an `extern` function.
            .or_else(|| {
                let ext = self.env.externs.iter().find(|x| x.name == *name)?;
                Some((&ext.params[..], &ext.return_type, &ext.ensures[..]))
            })
    }

    /// Resolve clauses in the callee's scope before replacing its names. `used` says whether
    /// the caller knows the clause, as an `ensures`, or proves it, as a `requires`.
    pub(crate) fn typed_callee_contract(
        &self,
        expr: &Expr,
        params: &[(crate::symbol::Symbol, Type)],
        return_type: &Type,
        used: crate::hir::check::range_quantifiers::ClauseUse,
    ) -> Expr {
        fn declared_type(
            checker: &TypeChecker<'_>,
            expr: &Expr,
            params: &[(crate::symbol::Symbol, Type)],
            return_type: &Type,
        ) -> Option<Type> {
            match expr {
                Expr::Identifier(id) if id.name.as_ref() == "return" => Some(return_type.clone()),
                Expr::Identifier(id) => params
                    .iter()
                    .find(|(name, _)| *name == id.name)
                    .map(|(_, ty)| ty.clone())
                    .or_else(|| {
                        // An extent name, `n` of `?n`, is a `usize`.
                        crate::syntax::types::extent_names(params)
                            .iter()
                            .any(|(n, _, _)| *n == id.name)
                            .then_some(Type::Scalar(ElementType::USize))
                    }),
                Expr::MemberAccess(m) => {
                    let mut base = declared_type(checker, &m.base, params, return_type)?;
                    while let Type::Borrow { inner, .. }
                    | Type::Pointer(inner, ..)
                    | Type::Ref(inner, _) = base
                    {
                        base = *inner;
                    }
                    match base {
                        Type::Struct(name, _) => checker.struct_field_type(&name, &[], &m.member),
                        Type::GenericInstance(base, args) => match *base {
                            Type::Struct(name, _) => {
                                checker.struct_field_type(&name, &args, &m.member)
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                }
                // The declared return type, not a type found in the caller's scope: a caller
                // name can hide a callee parameter of another type.
                Expr::FunctionCall(c) => Some(checker.declared_callee(c)?.1.clone()),
                _ => None,
            }
        }
        // A `const` in the contract is its value, not a variable of the caller with its name.
        let expr = self.with_const_values(expr, params, used);
        let mut typed = hir::prover::with_integer_types(&expr, &|e| match declared_type(
            self,
            e,
            params,
            return_type,
        )? {
            Type::Scalar(ty) if ty.int_bits().is_some() && ty != ElementType::Bool => {
                Some((ty, false))
            }
            _ => None,
        });
        // A cast of a lane or an element of the result, `return[k] as T`, also inside the body of
        // a range. A closure parameter cannot hide `return`.
        let element = match return_type {
            Type::Simd(e, _) => Some(e),
            Type::Tensor(e, dims, _) if dims.len() == 1 => Some(e),
            _ => None,
        }
        .filter(|e| e.int_bits().is_some() && **e != ElementType::Bool);
        if let Some(element) = element {
            crate::syntax::visit_expr_mut(&mut typed, &mut |e| {
                let Expr::AsCast(c) = e else {
                    return;
                };
                let Expr::IndexAccess(read) = &*c.expr else {
                    return;
                };
                if c.source_ty.is_none()
                    && matches!(&*read.base, Expr::Identifier(b) if b.name.as_ref() == "return")
                {
                    c.source_ty = Some(Type::Scalar(element.clone()));
                }
            });
        }
        typed
    }

    /// `contract`, a `requires` or an `ensures` of a function with the parameters `params`, with
    /// the value of each module `const` that it names, and of each element of a `const` table
    /// that it reads at a constant index. A parameter or an extent name with the name of a
    /// `const` hides the `const`. Each `range(a, b).all(f)` with constant ends is written out for
    /// each number first, while the contract is as the program wrote it.
    pub(crate) fn with_const_values(
        &self,
        contract: &Expr,
        params: &[(crate::symbol::Symbol, Type)],
        used: crate::hir::check::range_quantifiers::ClauseUse,
    ) -> Expr {
        let extents = crate::syntax::types::extent_names(params);
        let hides = |name: &crate::symbol::Symbol| {
            params.iter().any(|(p, _)| p == name) || extents.iter().any(|(n, _, _)| n == name)
        };
        let mut contract = self.expand_range_quantifiers(contract, &hides, used);
        crate::syntax::visit_expr_mut(&mut contract, &mut |e| {
            let Expr::IndexAccess(ix) = e else {
                return;
            };
            let Expr::Identifier(table) = &*ix.base else {
                return;
            };
            if hides(&table.name) {
                return;
            }
            let element = self
                .constant_range_end(&ix.index, &hides)
                .and_then(|index| self.module_const_element(&table.name, index));
            if let Some(element) = element {
                *e = element;
            }
        });
        let contract = &contract;
        let mut values = HashMap::new();
        crate::syntax::visit_expr(contract, &mut |e| {
            let Expr::Identifier(id) = e else {
                return;
            };
            let hidden = params.iter().any(|(p, _)| *p == id.name)
                || extents.iter().any(|(n, _, _)| *n == id.name);
            if !hidden {
                if let Some(value) = self.module_const_literal(&id.name) {
                    values.insert(id.name.clone(), value);
                }
            }
        });
        hir::prover::substitute_names(contract, &values)
    }

    /// At the start of the body of a function with the parameters `params`: gives each `const`
    /// in its `requires`, which are the facts so far, and in its `ensures` its value. A call of
    /// the function reads its contracts in the same way.
    pub(crate) fn give_consts_their_values_in_the_contracts(
        &mut self,
        params: &[(crate::symbol::Symbol, Type)],
    ) {
        let requires = std::mem::take(&mut self.consteval.constraints);
        self.consteval.constraints = requires
            .iter()
            .map(|e| {
                Fact::new(self.with_const_values(
                    e,
                    params,
                    crate::hir::check::range_quantifiers::ClauseUse::Fact,
                ))
            })
            .collect();
        let ensures = std::mem::take(&mut self.consteval.current_ensures);
        self.consteval.current_ensures = ensures
            .iter()
            .map(|e| {
                self.with_const_values(
                    e,
                    params,
                    crate::hir::check::range_quantifiers::ClauseUse::Goal,
                )
            })
            .collect();
    }

    /// Whether `id` is a parameter of the function or of a closure. Only then is the range of its
    /// type a fact.
    fn is_a_parameter(&self, id: &IdentifierExpr) -> bool {
        use crate::syntax::LocalKind;
        let param = |l: crate::syntax::LocalId| {
            (self.locals.get(l.0 as usize))
                .is_some_and(|l| matches!(l.kind, LocalKind::Param | LocalKind::ClosureParam))
        };
        match id.local {
            Some(l) => param(l),
            None => {
                crate::hir::env::assert_names_no_variable(&self.scopes, id);
                false
            }
        }
    }

    /// Whether `expr` is a field or an element of such a parameter, as `p.x` or `a[i]`.
    fn is_a_part_of_a_parameter(&self, expr: &Expr) -> bool {
        match expr {
            Expr::IndexAccess(i) => self.is_a_part_of_a_parameter(&i.base),
            Expr::MemberAccess(m) => self.is_a_part_of_a_parameter(&m.base),
            Expr::Identifier(id) => self.is_a_parameter(id),
            _ => false,
        }
    }

    /// The integer type of an expression. Parameters, their fields and elements, and saved old
    /// values have range facts.
    /// Other names can hide an earlier binding, so their ranges cannot be assumed.
    /// A range from the wrong binding could contradict valid facts and prove anything.
    /// The return value is bounded by its operands.
    pub(crate) fn prover_int_type(&self, expr: &Expr) -> Option<(ElementType, bool)> {
        let Expr::Identifier(id) = expr else {
            // An element of a tensor before a write, `$tensor_N[i]`, has the type of the elements.
            if let Expr::IndexAccess(access) = expr {
                if let Expr::Identifier(base) = &*access.base {
                    if let Some(n) = base.name.strip_prefix("$tensor_") {
                        let int = n
                            .parse::<usize>()
                            .ok()
                            .and_then(|n| self.tensor_values.get(n));
                        return Some((int.expect("each `$tensor_N` has a type").clone(), true));
                    }
                }
            }
            // A lane or an element of a vector or a tensor of a loop body at the end of a pass,
            // `$body_N[k]`, has the type of its lanes or elements.
            if let Expr::IndexAccess(access) = expr {
                if let Expr::Identifier(b) = &*access.base {
                    if let Some(body) = b.name.strip_prefix("$body_") {
                        let value = body
                            .parse::<usize>()
                            .ok()
                            .and_then(|i| self.body_values.get(i));
                        if let Some(crate::hir::env::BodyValue::Elements(e)) = value {
                            return Some((e.clone(), false));
                        }
                    }
                }
            }
            // A lane or an element of the returned value, `return[k]`, has the type of the lanes or
            // of the elements. `return` is not a variable, so the checker cannot type it.
            if let Expr::IndexAccess(access) = expr {
                if matches!(&*access.base, Expr::Identifier(b) if b.name.as_ref() == "return") {
                    let element = match self.current_return_type.clone()? {
                        Type::Simd(e, _) => e,
                        Type::Tensor(e, dims, _) if dims.len() == 1 => e,
                        _ => return None,
                    };
                    return (element.int_bits().is_some() && element != ElementType::Bool)
                        .then_some((element, false));
                }
            }
            // An element of a `Vec` has the type of its elements, as for a tensor.
            let vec_element = match expr {
                Expr::IndexAccess(access) => self.vec_element_type(&access.base),
                _ => None,
            };
            return match vec_element.unwrap_or_else(|| self.check_expr_type_probe(expr)) {
                Type::Scalar(e) if e.int_bits().is_some() && e != ElementType::Bool => {
                    Some((e, self.is_a_part_of_a_parameter(expr)))
                }
                _ => None,
            };
        };
        let n = id.name.as_ref();
        // A number of a range that a proof names, `$witness_N`, is an `i64`.
        if n.starts_with("$witness_") {
            return Some((ElementType::I64, true));
        }
        // An old value has the type of its variable, and no `let` can hide its name.
        if let Some(int) = self.old_values.type_of(n) {
            return Some((int.clone(), true));
        }
        // The same for the number `*r` behind a parameter `r : &i64`.
        if let Some(int) = self.type_of_the_number_behind_a_parameter(n) {
            return Some((int, true));
        }
        // The same for the value of the variable of a `for` loop where the loop ends.
        if let Some(exit) = n.strip_prefix("$exit_") {
            let int = exit
                .parse::<usize>()
                .ok()
                .and_then(|i| self.exit_values.get(i));
            return Some((int.expect("each `$exit_N` has a type").clone(), true));
        }
        // The same for the value of a variable of a loop body at the end of a pass.
        if let Some(body) = n.strip_prefix("$body_") {
            let value = body
                .parse::<usize>()
                .ok()
                .and_then(|i| self.body_values.get(i))
                .expect("each `$body_N` has an entry");
            return match value {
                crate::hir::env::BodyValue::Number(int) => Some((int.clone(), false)),
                _ => None,
            };
        }
        // The same for the end of a `for` loop over a range.
        if let Some(end) = n.strip_prefix("$end_") {
            let int = end
                .parse::<usize>()
                .ok()
                .and_then(|i| self.end_values.get(i));
            return Some((int.expect("each `$end_N` has a type").clone(), true));
        }
        let (ty, ranged) = if n == "return" {
            (self.current_return_type.clone()?, false)
        } else {
            let ty = self.type_of_local(id)?.clone();
            // An extent name is never hidden: no variable can have its name.
            let ranged = self.is_a_parameter(id) || self.extent_homes.contains_key(n);
            (ty, ranged)
        };
        match ty {
            Type::Scalar(e) if e.int_bits().is_some() && e != ElementType::Bool => {
                Some((e, ranged))
            }
            _ => None,
        }
    }

    /// Notes that the type of the name `name` may have changed, so that the proof cache checks
    /// the facts that read it.
    pub(crate) fn mark_prover_type_dirty(&mut self, name: &str) {
        if let Some(cache) = &mut self.proof_cache {
            cache.types.mark_dirty(name);
        }
    }

    /// The first fact of `cache` whose lowering read a type that is not the type now, or
    /// `keep` when there is none before it.
    fn first_fact_with_a_changed_type(&self, cache: &mut ProofCache, mut keep: usize) -> usize {
        let var_type = |var: &hir::prover::Var| {
            self.prover_int_type(&Expr::Identifier(IdentifierExpr {
                name: var.name.clone(),
                span: Span::default(),
                local: var.local,
            }))
        };
        let types = &mut cache.types;
        if cache.cached_return_type != self.current_return_type {
            types.mark_dirty("return");
        }
        if cache.cached_body_values != self.body_values {
            let len = cache.cached_body_values.len().max(self.body_values.len());
            for i in 0..len {
                if cache.cached_body_values.get(i) != self.body_values.get(i) {
                    types.mark_dirty(&format!("$body_{i}"));
                }
            }
        }
        if cache.cached_extent_homes_len != self.extent_homes.len() {
            types.force_recheck_types = true;
        }
        if std::mem::take(&mut types.force_recheck_types) {
            types.dirty_names.clear();
            for (var, (fact, ty)) in &types.id_deps {
                if *fact < keep && var_type(var) != *ty {
                    keep = *fact;
                }
            }
            for dep in &types.other_deps {
                if dep.fact < keep && self.prover_int_type(&dep.expr) != dep.ty {
                    keep = dep.fact;
                }
            }
            return keep;
        }
        for name in std::mem::take(&mut types.dirty_names) {
            for var in types.id_by_name.get(&name).into_iter().flatten() {
                let (fact, ty) = &types.id_deps[var];
                if *fact < keep && var_type(var) != *ty {
                    keep = *fact;
                }
            }
            for &at in types.other_by_name.get(&name).into_iter().flatten() {
                let dep = &types.other_deps[at];
                if dep.fact < keep && self.prover_int_type(&dep.expr) != dep.ty {
                    keep = dep.fact;
                }
            }
        }
        keep
    }

    /// Brings `cache` to the facts of the checker. It keeps the lowering of the first facts that
    /// the cache shares with the checker and whose types did not change, and lowers the rest.
    fn sync_proof_cache(&self, cache: &mut ProofCache) {
        let constraints = &self.consteval.constraints;
        let old_len = cache.entries.len();
        assert_eq!(old_len, cache.facts.len(), "one entry for each cached fact");
        let keep = constraints.shared_prefix_len(&cache.facts).min(old_len);
        let keep = self.first_fact_with_a_changed_type(cache, keep);
        if keep < old_len {
            cache.rollback_to(keep);
        }
        for (at, constraint) in (keep..).zip(constraints.iter_from(keep)) {
            let entry = cache.entry();
            cache.entries.push(entry);
            if read_lost_invariant(constraint).is_some() {
                continue;
            }
            let types = std::cell::RefCell::new(&mut cache.types);
            let type_of = |e: &Expr| {
                if let Expr::Identifier(id) = e {
                    if let Some((_, ty)) = types.borrow().id_deps.get(&hir::prover::Var::of(id)) {
                        return ty.clone();
                    }
                }
                let ty = self.prover_int_type(e);
                types.borrow_mut().record(at, e, &ty);
                ty
            };
            let typed = hir::prover::with_integer_types(constraint, &type_of);
            let mut facts = Vec::new();
            let fact = self.abstract_typed_calls(&typed, &mut cache.calls, &mut facts);
            for fact in std::iter::once(fact).chain(facts) {
                let warnings = self.add_fact_with_ranges(
                    fact,
                    &mut cache.prover,
                    &mut cache.calls,
                    &mut cache.ranges,
                    &type_of,
                );
                cache.warnings.extend(warnings);
            }
        }
        if keep < old_len || constraints.len() > old_len || !cache.facts.same_lineage(constraints) {
            cache.facts.sync_from(constraints, keep);
        }
        assert_eq!(cache.entries.len(), constraints.len());
        cache.cached_return_type = self.current_return_type.clone();
        cache.cached_extent_homes_len = self.extent_homes.len();
        if cache.cached_body_values != self.body_values {
            cache.cached_body_values = self.body_values.clone();
        }
    }

    /// Runs `f` with the prover, the call names, the range facts, and whether the cached facts
    /// had no warnings. What `f` adds to the prover, calls, or ranges is gone afterwards.
    fn with_cached_proof_facts<R>(
        &mut self,
        warn: bool,
        f: impl FnOnce(
            &mut Self,
            &mut hir::prover::SmtProver,
            &mut CallNames,
            &mut RangeFacts,
            bool,
        ) -> R,
    ) -> R {
        let mut cache = self.proof_cache.take().unwrap_or_default();
        self.sync_proof_cache(&mut cache);
        let cached_facts_complete = cache.warnings.is_empty();
        if warn {
            for what in &cache.warnings {
                self.errors.push_warning(format!(
                    "the prover ignores a condition here: it cannot reason about {what}"
                ));
            }
        }
        let prover_cp = cache.prover.checkpoint();
        let calls_cp = cache.calls.checkpoint();
        let ranges_cp = cache.ranges.checkpoint();
        let result = f(
            self,
            &mut cache.prover,
            &mut cache.calls,
            &mut cache.ranges,
            cached_facts_complete,
        );
        cache.prover.rollback(prover_cp);
        cache.calls.rollback(calls_cp);
        cache.ranges.rollback(ranges_cp);
        self.proof_cache = Some(cache);
        result
    }

    /// Adds `fact`, whose calls have names, to `prover`, and returns why each part of it that the
    /// prover cannot read is left out. A part `$all(..)` goes to `ranges`, for each proof to write
    /// out at the numbers that it reads. A part `$any(..)` holds for a number with a new name.
    fn add_fact_with_ranges(
        &self,
        fact: Expr,
        prover: &mut hir::prover::SmtProver,
        calls: &mut CallNames,
        ranges: &mut RangeFacts,
        type_of: hir::prover::IntTypeOf,
    ) -> Vec<String> {
        use crate::hir::check::range_quantifiers::{element_reads, quantifier, Candidate};
        let mut warnings = Vec::new();
        let mut work = vec![fact];
        while let Some(fact) = work.pop() {
            if !crate::hir::check::range_quantifiers::has_a_range(&fact) {
                element_reads(&fact, &mut ranges.reads, None);
                ranges
                    .equal_names
                    .extend(crate::hir::check::range_quantifiers::equal_names(&fact));
                // `(r == a) || (r == c)` about tensors: each element of `r` is that of `a` or `c`.
                let type_of_local = |id: &IdentifierExpr| self.type_of_local(id);
                if let Some(range) =
                    crate::hir::check::element_writes::one_of_any_tensors_as_elements(
                        &fact,
                        &type_of_local,
                    )
                {
                    work.push(range);
                }
                if let Err(what) = prover.add_constraint(&fact, type_of) {
                    warnings.push(what);
                }
                continue;
            }
            if let Expr::LogicalOp(l) = &fact {
                if l.op == LogicalOp::And {
                    work.push(*l.rhs.clone());
                    work.push(*l.lhs.clone());
                    continue;
                }
            }
            match quantifier(&fact) {
                Some(q) if q.all => ranges.quantified.push(fact.clone()),
                Some(q) => {
                    let name = format!("$witness_{}", ranges.witnesses);
                    ranges.witnesses += 1;
                    if let Some(w) = q.witness(&Candidate::named(&name), false) {
                        let typed = hir::prover::with_integer_types(&w, type_of);
                        let mut facts = Vec::new();
                        work.push(self.abstract_typed_calls(&typed, calls, &mut facts));
                        work.extend(facts);
                    }
                }
                // A range under `||` or `!`: the prover says why it cannot read it.
                None => {
                    if let Err(what) = prover.add_constraint(&fact, type_of) {
                        warnings.push(what);
                    }
                }
            }
        }
        warnings
    }

    /// `goal` with each `$all(a, b, v, c)` that it needs, at the top or under `&&` or `||`, for
    /// a number with a new name in `witnesses`: proving it for any number proves it for each one.
    /// A goal `$any(a, b, v, c)` is `false`, with the fact `$all(a, b, v, !c)` in `ranges`: the
    /// facts then contradict each other when one number has `c`.
    fn goal_with_ranges(
        &self,
        goal: Expr,
        ranges: &mut RangeFacts,
        witnesses: &mut Vec<String>,
        calls: &mut CallNames,
        facts: &mut Vec<Expr>,
        top: bool,
    ) -> Expr {
        use crate::hir::check::range_quantifiers::{quantifier, Candidate};
        match quantifier(&goal) {
            Some(q) if q.all => {
                // A goal that a range fact covers but for its last few numbers: the part that
                // the fact covers, and each new number written out. A pass of a loop that writes
                // one more chunk of a tensor proves its invariant so.
                if let Some(split) = extend_a_range_fact(&q, &ranges.quantified) {
                    return self.goal_with_ranges(split, ranges, witnesses, calls, facts, top);
                }
                let name = format!("$witness_{}", ranges.witnesses + witnesses.len());
                witnesses.push(name.clone());
                let Some(each) = q.instance(&Candidate::named(&name)) else {
                    return goal;
                };
                let typed = hir::prover::with_integer_types(&each, &|e| self.prover_int_type(e));
                let each = self.abstract_typed_calls(&typed, calls, facts);
                return self.goal_with_ranges(each, ranges, witnesses, calls, facts, false);
            }
            Some(q) if top => {
                let mut none = goal.clone();
                if let Expr::FunctionCall(c) = &mut none {
                    c.name = "$all".into();
                    c.args[3] = Expr::UnaryOp(UnaryOpExpr {
                        op: UnaryOp::Not,
                        expr: Box::new(q.body.clone()),
                        span: Span::default(),
                    });
                }
                ranges.quantified.push(none);
                return Expr::Identifier(IdentifierExpr::new("false".into(), Span::default()));
            }
            _ => {}
        }
        match goal {
            Expr::LogicalOp(mut l) => {
                l.lhs =
                    Box::new(self.goal_with_ranges(*l.lhs, ranges, witnesses, calls, facts, false));
                l.rhs =
                    Box::new(self.goal_with_ranges(*l.rhs, ranges, witnesses, calls, facts, false));
                Expr::LogicalOp(l)
            }
            goal => goal,
        }
    }

    /// Writes out each fact `$all(a, b, v, c)` of `ranges` for the numbers that the query reads:
    /// for each `t`, `!(a <= t && t < b) || c(t)`. A fact that this writes out can hold a range
    /// too, and the proof writes that one out once more.
    fn write_out_ranges(
        &self,
        ranges: &RangeFacts,
        witnesses: &[String],
        prover: &mut hir::prover::SmtProver,
        calls: &mut CallNames,
    ) -> Vec<String> {
        use crate::hir::check::range_quantifiers::{
            decide, quantifier, reads_of_equal_bases, Candidate, Decided,
        };
        let mut warnings = Vec::new();
        let mut made = 0;
        let reads = reads_of_equal_bases(&ranges.reads, &ranges.equal_names);
        // Two candidates can name one number, as `0` and `0 as usize as i64` do. One instance of
        // each is enough, so a copy does not count toward the limit.
        let mut written = std::collections::HashSet::new();
        let mut level = ranges.quantified.clone();
        let mut more = RangeFacts {
            witnesses: ranges.witnesses + witnesses.len(),
            ..RangeFacts::default()
        };
        for _ in 0..2 {
            for q in level.iter().filter_map(quantifier) {
                let mut candidates = q.candidates(&reads);
                candidates.extend(witnesses.iter().map(|n| Candidate::named(n)));
                for at in &candidates {
                    if made == MAX_RANGE_INSTANCES {
                        return warnings;
                    }
                    let Some(fact) = q.instance(at) else {
                        continue;
                    };
                    let typed =
                        hir::prover::with_integer_types(&fact, &|e| self.prover_int_type(e));
                    let type_of = |e: &Expr| self.prover_int_type(e);
                    let lowered = hir::prover::SmtProver::new().lower_term(&typed, &type_of);
                    if lowered.is_ok_and(|smt| !written.insert(smt)) {
                        continue;
                    }
                    // An instance at a written index is true, and gives the proof nothing. The
                    // check for a repeated instance comes first: `decide` changes `0 <= 0` for
                    // the number `0` but not for `0 as usize as i64`, so two equal instances
                    // would differ after it.
                    let typed = match decide(typed.clone()) {
                        Decided::Value(true) => continue,
                        Decided::Value(false) => typed,
                        Decided::Open(e) => *e,
                    };
                    made += 1;
                    let mut facts = Vec::new();
                    let fact = self.abstract_typed_calls(&typed, calls, &mut facts);
                    for fact in std::iter::once(fact).chain(facts) {
                        let type_of = |e: &Expr| self.prover_int_type(e);
                        warnings.extend(
                            self.add_fact_with_ranges(fact, prover, calls, &mut more, &type_of),
                        );
                    }
                }
            }
            level = std::mem::take(&mut more.quantified);
        }
        warnings
    }

    pub(crate) fn prove_expr(&mut self, expr: &Expr) -> bool {
        self.prove_and_maybe_warn(expr, true, false).is_ok()
    }

    /// `prove_expr` without its warnings, for a proof that the program did not ask for. When such
    /// a proof fails, the checker only loses a fact, and a later proof that needs it warns there.
    fn prove_quietly(&mut self, expr: &Expr) -> bool {
        self.prove_and_maybe_warn(expr, false, false).is_ok()
    }

    /// `prove_expr`. When the proof fails, the values that the solver found for the names of the
    /// program, for which each fact is true and `expr` is false. They are empty when the solver
    /// found none, or when the prover does not have every fact, since the values can make a missing
    /// fact false. A fact about a range is not complete: the prover has it only at some numbers.
    fn prove_or_find_values(&mut self, expr: &Expr) -> Result<(), hir::prover::Values> {
        self.prove_and_maybe_warn(expr, true, true)
    }

    /// Gives E8001 for each `ensures` of the function that the facts do not prove, with the values
    /// that the solver found for which it is false.
    pub(crate) fn prove_ensures(&mut self, function: &str, span: Option<&Span>) {
        for ens in self.consteval.current_ensures.clone() {
            let Err(values) = self.prove_or_find_values(&ens) else {
                continue;
            };
            let error = self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E8001,
                format!(
                    "Function '{function}' cannot prove postcondition (ensures) at compile time"
                ),
                span.map(crate::diagnostic::SourceSpan::from_ast_span),
            );
            if !values.is_empty() {
                let values: Vec<String> =
                    values.iter().map(|(n, v)| format!("{n} = {v}")).collect();
                error.notes.push(crate::diagnostic::Note {
                    message: format!(
                        "the facts that the prover has allow these values, and the postcondition \
                         is false for them: {}",
                        values.join(", ")
                    )
                    .into(),
                    span: None,
                });
            }
        }
    }

    fn prove_and_maybe_warn(
        &mut self,
        expr: &Expr,
        warn: bool,
        values: bool,
    ) -> Result<(), hir::prover::Values> {
        // Loop exits often ask for the condition just assumed at the implicit `break`.
        // A quiet proof can finish there without inspecting unrelated facts or copying the cache.
        if !warn {
            if let Some(fact) = self.consteval.constraints.last() {
                let mut prover = hir::prover::SmtProver::new();
                let type_of = |e: &Expr| self.prover_int_type(e);
                let fact = hir::prover::with_integer_types(fact, &type_of);
                let goal = self.with_local_ids(expr.clone());
                let goal = hir::prover::with_integer_types(&goal, &type_of);
                // Calls need distinct names and their contracts. The normal proof handles them.
                if prover.add_constraint(&fact, &type_of).is_ok() {
                    if let Ok(goal) = prover.lower_term(&goal, &type_of) {
                        if prover.has_fact(&goal) {
                            return Ok(());
                        }
                    }
                }
            }
        }
        self.with_cached_proof_facts(
            warn,
            |this, prover, calls, ranges, cached_facts_complete| {
                let mut facts = Vec::new();
                let goal = this.abstract_calls(expr, calls, &mut facts);
                let mut warnings = Vec::new();
                let type_of = |e: &Expr| this.prover_int_type(e);
                for fact in facts {
                    let left_out = this.add_fact_with_ranges(fact, prover, calls, ranges, &type_of);
                    warnings.extend(left_out);
                }
                let mut witnesses = Vec::new();
                if crate::hir::check::range_quantifiers::has_a_range(&goal)
                    || !ranges.quantified.is_empty()
                {
                    let mut facts = Vec::new();
                    let goal = this.goal_with_ranges(
                        goal,
                        ranges,
                        &mut witnesses,
                        calls,
                        &mut facts,
                        true,
                    );
                    for fact in facts {
                        let left_out =
                            this.add_fact_with_ranges(fact, prover, calls, ranges, &type_of);
                        warnings.extend(left_out);
                    }
                    crate::hir::check::range_quantifiers::element_reads(
                        &goal,
                        &mut ranges.reads,
                        None,
                    );
                    let left_out = this.write_out_ranges(ranges, &witnesses, prover, calls);
                    warnings.extend(left_out);
                    // The prover has a fact about a range only at the numbers that the proof reads.
                    return this.finish_proof(goal, prover, warnings, warn, false);
                }
                let values = values && cached_facts_complete && warnings.is_empty();
                this.finish_proof(goal, prover, warnings, warn, values)
            },
        )
    }

    /// Proves `goal` from the facts of `prover`, and reports `warnings` when `warn` is true. When
    /// `values` is true and the proof fails, gives the values that the solver found.
    fn finish_proof(
        &mut self,
        goal: Expr,
        prover: &mut hir::prover::SmtProver,
        warnings: Vec<String>,
        warn: bool,
        values: bool,
    ) -> Result<(), hir::prover::Values> {
        if warn {
            for what in warnings {
                self.errors.push_warning(format!(
                    "the prover ignores a condition here: it cannot reason about {what}"
                ));
            }
        }

        let before_goal = prover.checkpoint();
        // A goal that is one of the facts needs no solver.
        if let Ok(smt) = prover.lower_term(&goal, &|n| self.prover_int_type(n)) {
            if prover.has_fact(&smt) {
                return Ok(());
            }
        }
        prover.rollback(before_goal);

        // A conjunction keeps a checkpoint before its goal, to prove each part on its own if the
        // solver cannot decide the whole.
        let mut parts = Vec::new();
        conjuncts(&goal, &mut parts);
        let parts = (parts.len() > 1).then(|| parts.into_iter().cloned().collect::<Vec<_>>());
        // To prove `goal` holds under the facts, assert `!goal` and check for unsatisfiability.
        let negated_expr = Expr::UnaryOp(UnaryOpExpr {
            op: UnaryOp::Not,
            expr: Box::new(goal),
            span: Span::default(),
        });
        if prover
            .add_goal(&negated_expr, &|n| self.prover_int_type(n))
            .is_err()
        {
            return Err(Vec::new());
        }

        let answer = if values {
            prover.counterexample()
        } else {
            prover.prove().map(|sat| sat.then(Vec::new))
        };
        match answer {
            // `unsat`: the facts and `!expr` have no solution, so `expr` holds.
            Ok(None) => Ok(()),
            Ok(Some(values)) => Err(values),
            Err(e) => {
                let gave_up = matches!(e, hir::prover::ProveError::NoAnswer(_));
                if let Some(parts) = parts.filter(|_| gave_up) {
                    prover.rollback(before_goal);
                    if parts.iter().all(|part| self.proves_alone(prover, part)) {
                        return Ok(());
                    }
                }
                if warn {
                    self.warn_about_the_solver(&e);
                }
                Err(Vec::new())
            }
        }
    }

    /// Whether `prover`, which has the facts, proves `goal` with a query of its own.
    fn proves_alone(&self, prover: &mut hir::prover::SmtProver, goal: &Expr) -> bool {
        let cp = prover.checkpoint();
        let type_of = |n: &Expr| self.prover_int_type(n);
        if let Ok(smt) = prover.lower_term(goal, &type_of) {
            if prover.has_fact(&smt) {
                prover.rollback(cp);
                return true;
            }
        }
        prover.rollback(cp);
        let negated = Expr::UnaryOp(UnaryOpExpr {
            op: UnaryOp::Not,
            expr: Box::new(goal.clone()),
            span: Span::default(),
        });
        let proved = prover.add_goal(&negated, &type_of).is_ok() && prover.prove() == Ok(false);
        prover.rollback(cp);
        proved
    }

    /// Warns that the solver gave no answer, for a proof that the program needs.
    pub(crate) fn warn_about_the_solver(&mut self, e: &hir::prover::ProveError) {
        match e {
            hir::prover::ProveError::NoSolver(why) => self.errors.warn_no_solver(why.clone()),
            hir::prover::ProveError::NoAnswer(why) => {
                self.errors.push_warning(format!("SMT solver error: {why}"))
            }
        }
    }

    /// Whether the facts prove `goal`, whose sums and comparisons are of exact integers. A
    /// fact that the prover cannot express is left out, and `prove_expr` warns about it.
    pub(crate) fn prove_exact(&mut self, goal: &crate::hir::check::pointer_facts::Exact) -> bool {
        self.try_prove_exact(goal) == Ok(true)
    }

    /// `prove_exact`, with the error of the solver when it gave no answer.
    pub(crate) fn try_prove_exact(
        &mut self,
        goal: &crate::hir::check::pointer_facts::Exact,
    ) -> Result<bool, hir::prover::ProveError> {
        self.with_cached_proof_facts(false, |this, prover, calls, _, _| {
            let mut facts = Vec::new();
            let smt = this.lower_exact(goal, prover, calls, &mut facts);
            for fact in &facts {
                let _ = prover.add_constraint(fact, &|n| this.prover_int_type(n));
            }
            let Some(smt) = smt else {
                return Ok(false);
            };
            if this.holds_by_form(goal, prover, calls, &mut facts) {
                return Ok(true);
            }
            prover.add_smt(format!("(not {smt})"));
            prover.prove().map(|sat| !sat)
        })
    }

    /// Whether `goal` holds by its form, with no solver: each part of an `and`, or one part of an
    /// `or`, holds. A comparison `a <= b` holds when `a` and `b` are the same term, or `a` is `0`
    /// and a fact says that `b` is not negative. The pointer `ensures` of `Vec` hold in this way, so
    /// a program that uses `Vec` needs no solver.
    fn holds_by_form(
        &self,
        goal: &crate::hir::check::pointer_facts::Exact,
        prover: &mut hir::prover::SmtProver,
        calls: &mut CallNames,
        facts: &mut Vec<Expr>,
    ) -> bool {
        use crate::hir::check::pointer_facts::Exact;
        match goal {
            Exact::And(gs) => gs
                .iter()
                .all(|g| self.holds_by_form(g, prover, calls, facts)),
            Exact::Or(gs) => gs
                .iter()
                .any(|g| self.holds_by_form(g, prover, calls, facts)),
            Exact::Le(a, b) => {
                let a = self.lower_exact(a, prover, calls, facts);
                let b = self.lower_exact(b, prover, calls, facts);
                let (Some(a), Some(b)) = (a, b) else {
                    return false;
                };
                a == b
                    || a == "0"
                        && (prover.has_fact(&format!("(>= {b} 0)"))
                            || prover.has_fact(&format!("(<= 0 {b})")))
            }
            Exact::Term(_) | Exact::Sum(_) => false,
        }
    }

    /// Whether `goal` holds, when its form decides it with no solver: each comparison in it
    /// compares two sums with the same terms apart from whole numbers. `None` when the form does
    /// not decide it.
    pub(crate) fn decide_by_form(
        &self,
        goal: &crate::hir::check::pointer_facts::Exact,
    ) -> Option<bool> {
        use crate::hir::check::pointer_facts::Exact;
        let mut prover = hir::prover::SmtProver::new();
        let (mut calls, mut facts) = (CallNames::default(), Vec::new());
        // The terms of a sum that are not whole numbers, sorted, and the total of the numbers.
        type Split = Option<(Vec<String>, i128)>;
        let mut split = |e: &Exact| -> Split {
            let parts = match e {
                Exact::Sum(ts) => ts.as_slice(),
                e => std::slice::from_ref(e),
            };
            let (mut terms, mut total) = (Vec::new(), 0i128);
            for t in parts {
                let Exact::Term(_) = t else {
                    return None;
                };
                let s = self.lower_exact(t, &mut prover, &mut calls, &mut facts)?;
                match s.parse::<i128>() {
                    Ok(n) => total = total.checked_add(n)?,
                    Err(_) => terms.push(s),
                }
            }
            terms.sort();
            Some((terms, total))
        };
        fn decide(goal: &Exact, split: &mut dyn FnMut(&Exact) -> Split) -> Option<bool> {
            match goal {
                // One false part decides an `and`, and one true part decides an `or`, even when
                // another part is unknown.
                Exact::And(gs) | Exact::Or(gs) => {
                    let decisive = matches!(goal, Exact::Or(_));
                    let mut unknown = false;
                    for g in gs {
                        match decide(g, split) {
                            Some(v) if v == decisive => return Some(v),
                            Some(_) => {}
                            None => unknown = true,
                        }
                    }
                    (!unknown).then_some(!decisive)
                }
                Exact::Le(a, b) => {
                    let (a, x) = split(a)?;
                    let (b, y) = split(b)?;
                    (a == b).then_some(x <= y)
                }
                Exact::Term(_) | Exact::Sum(_) => None,
            }
        }
        decide(goal, &mut split)
    }

    fn lower_exact(
        &self,
        goal: &crate::hir::check::pointer_facts::Exact,
        prover: &mut hir::prover::SmtProver,
        calls: &mut CallNames,
        facts: &mut Vec<Expr>,
    ) -> Option<String> {
        use crate::hir::check::pointer_facts::Exact;
        let mut all = |gs: &[Exact], op: &str, empty: &str| -> Option<String> {
            let parts: Option<Vec<String>> = gs
                .iter()
                .map(|g| self.lower_exact(g, prover, calls, facts))
                .collect();
            let parts = parts?;
            Some(if parts.is_empty() {
                empty.to_string()
            } else {
                format!("({op} {})", parts.join(" "))
            })
        };
        match goal {
            Exact::Term(e) => {
                let e = self.abstract_calls(e, calls, facts);
                prover.lower_term(&e, &|n| self.prover_int_type(n)).ok()
            }
            Exact::Sum(ts) => all(ts, "+ 0", "0"),
            Exact::And(gs) => all(gs, "and", "true"),
            Exact::Or(gs) => all(gs, "or", "false"),
            Exact::Le(a, b) => {
                let a = self.lower_exact(a, prover, calls, facts)?;
                let b = self.lower_exact(b, prover, calls, facts)?;
                Some(format!("(<= {a} {b})"))
            }
        }
    }

    /// Run `eval` as one evaluation. Each evaluation that the checker starts counts its calls
    /// from 0, so that the calls of earlier code, in this function or in another, do not count.
    fn evaluation<T>(&self, eval: impl FnOnce() -> T) -> T {
        let nesting = self.consteval.nesting.get();
        if nesting == 0 {
            self.consteval.calls.set(0);
        }
        self.consteval.nesting.set(nesting + 1);
        let result = eval();
        self.consteval.nesting.set(nesting);
        result
    }

    pub(crate) fn eval_expr(
        &self,
        expr: &Expr,
        env: &HashMap<crate::symbol::Symbol, Value>,
    ) -> Option<Value> {
        self.evaluation(|| self.eval_expr_in_evaluation(expr, env))
    }

    fn eval_expr_in_evaluation(
        &self,
        expr: &Expr,
        env: &HashMap<crate::symbol::Symbol, Value>,
    ) -> Option<Value> {
        match expr {
            Expr::Number(NumberExpr {
                written: _,
                value: n_str,
                ty,
                span: _,
            }) => {
                // An integer literal stays an integer. The suffix decides when there is one;
                // without a suffix the spelling does, since a whole number written without a
                // point is an integer everywhere else in the language.
                let is_float = match ty {
                    Some(t) => t.is_float(),
                    None => crate::parser::expr::is_float_literal_spelling(n_str),
                };
                // An integer too big for an i64 has no value. Read as a float it would lose its
                // low digits: `u64::MAX` was worked out as 18446744073709551616.
                if !is_float {
                    return n_str.parse::<i64>().ok().map(Value::Int);
                }
                let value = n_str.parse::<f64>().ok()?;
                ComptimeInterpreter::round_float(value, ty.as_ref()).map(Value::Number)
            }
            // `Reachable<A, B>`: true iff a transfer path exists in the cost graph. Topology
            // variables have already been substituted during monomorphization.
            Expr::TransferPredicate(e) => {
                // `Current` is concrete at this checking site. Passing the surface spelling on
                // to the graph is a compiler bug: the graph deliberately requires a real
                // device topology because a default memory for an unresolved `Current` would
                // be meaningless.
                let from = if matches!(e.from, Topology::Current) {
                    &self.active_topology
                } else {
                    &e.from
                };
                let to = if matches!(e.to, Topology::Current) {
                    &self.active_topology
                } else {
                    &e.to
                };
                let mfrom = self.transfer_cost_graph.default_memory_for(from);
                let mto = self.transfer_cost_graph.default_memory_for(to);
                Some(Value::Bool(
                    self.transfer_cost_graph
                        .transfer_path(&mfrom, &mto)
                        .is_some(),
                ))
            }
            Expr::Identifier(IdentifierExpr {
                local: _,
                name: n,
                span: _,
            }) if n.as_ref() == "true" => Some(Value::Bool(true)),
            Expr::Identifier(IdentifierExpr {
                local: _,
                name: n,
                span: _,
            }) if n.as_ref() == "false" => Some(Value::Bool(false)),

            Expr::Identifier(IdentifierExpr {
                local: _,
                name: n,
                span: _,
            }) => env.get(n.as_ref()).cloned(),
            Expr::BinaryOp(BinaryOpExpr {
                lhs,
                op,
                rhs,
                operand_ty,
                ..
            }) => {
                let l = self.eval_expr(lhs, env)?;
                let r = self.eval_expr(rhs, env)?;
                // Two integers stay integers, so `/` truncates the way the emitted code does
                // and a large value keeps every bit. A result outside the operands' type has no
                // value rather than a wrapped one, which would be baked into the program
                // unnoticed. So has a zero divisor, and the minimum value divided by -1.
                if let (Value::Int(a), Value::Int(b)) = (&l, &r) {
                    let (a, b) = (*a, *b);
                    let range = operand_ty
                        .as_ref()
                        .and_then(ComptimeInterpreter::arithmetic_range)
                        .unwrap_or(crate::hir::comptime_interpreter::I64_RANGE);
                    return match op {
                        BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::Div
                        | BinaryOp::Rem => {
                            ComptimeInterpreter::integer_op(a, b, op, range).map(Value::Int)
                        }
                        // The bit pattern is exact now, but `>>` reads it one way for a
                        // signed type and another for an unsigned one, and this value does
                        // not record which it came from. Left unfolded until it does.
                        BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::Shr => None,
                        BinaryOp::MatMul => None,
                    };
                }
                // Anything else numeric is float arithmetic, an integer mixed with a float
                // included.
                let (a, b) = (l.as_f64()?, r.as_f64()?);
                let round = |x: f64| {
                    ComptimeInterpreter::round_float(x, operand_ty.as_ref()).map(Value::Number)
                };
                match op {
                    BinaryOp::Add => round(a + b),
                    BinaryOp::Sub => round(a - b),
                    BinaryOp::Mul => round(a * b),
                    BinaryOp::Div => round(a / b),
                    BinaryOp::Rem => (b != 0.0).then(|| round(a % b)).flatten(),
                    // A bit pattern read out of an `f64` would not be the bit pattern the
                    // program is talking about. Left unfolded rather than folded wrongly.
                    BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
                    | BinaryOp::Shl
                    | BinaryOp::Shr => None,
                    // MatMul not supported for pure numbers at compile time
                    BinaryOp::MatMul => None,
                }
            }
            Expr::RelationalOp(RelationalOpExpr { lhs, op, rhs, .. }) => {
                let l = self.eval_expr(lhs, env)?;
                let r = self.eval_expr(rhs, env)?;
                // Two integers compare as integers. Comparing them as floats makes every
                // pair past 2^53 look equal.
                if let (Value::Int(a), Value::Int(b)) = (&l, &r) {
                    let (a, b) = (*a, *b);
                    return Some(Value::Bool(match op {
                        RelationalOp::Eq => a == b,
                        RelationalOp::NotEq => a != b,
                        RelationalOp::Lt => a < b,
                        RelationalOp::Gt => a > b,
                        RelationalOp::Le => a <= b,
                        RelationalOp::Ge => a >= b,
                    }));
                }
                if let (Some(a), Some(b)) = (l.as_f64(), r.as_f64()) {
                    return Some(Value::Bool(match op {
                        RelationalOp::Eq => a == b,
                        RelationalOp::NotEq => a != b,
                        RelationalOp::Lt => a < b,
                        RelationalOp::Gt => a > b,
                        RelationalOp::Le => a <= b,
                        RelationalOp::Ge => a >= b,
                    }));
                }
                match (l, r, op) {
                    (Value::Bool(a), Value::Bool(b), RelationalOp::Eq) => Some(Value::Bool(a == b)),
                    (Value::Bool(a), Value::Bool(b), RelationalOp::NotEq) => {
                        Some(Value::Bool(a != b))
                    }
                    (Value::Topology(a), Value::Topology(b), RelationalOp::Eq) => {
                        Some(Value::Bool(self.topologies_equal(&a, &b)))
                    }
                    (Value::Topology(a), Value::Topology(b), RelationalOp::NotEq) => {
                        Some(Value::Bool(!self.topologies_equal(&a, &b)))
                    }
                    _ => None,
                }
            }
            Expr::LogicalOp(LogicalOpExpr {
                lhs,
                op,
                rhs,
                span: _,
            }) => {
                let l = self.eval_expr(lhs, env)?;
                let r = self.eval_expr(rhs, env)?;
                match (l, r, op) {
                    (Value::Bool(a), Value::Bool(b), LogicalOp::And) => Some(Value::Bool(a && b)),
                    (Value::Bool(a), Value::Bool(b), LogicalOp::Or) => Some(Value::Bool(a || b)),
                    _ => None,
                }
            }
            Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Not,
                expr: inner,
                span: _,
            }) => {
                if let Value::Bool(b) = self.eval_expr(inner, env)? {
                    Some(Value::Bool(!b))
                } else {
                    None
                }
            }
            // No value for the one negation that overflows, as for the other operators.
            Expr::UnaryOp(UnaryOpExpr {
                op: UnaryOp::Neg,
                expr: inner,
                span: _,
            }) => match self.eval_expr(inner, env)? {
                Value::Int(i) => i.checked_neg().map(Value::Int),
                Value::Number(n) => Some(Value::Number(-n)),
                _ => None,
            },
            // `[ a, b, c ]`. Every element has to be known, or the whole array is unknown:
            // a half-built array would let a later index read a value that was never there.
            Expr::Array(ArrayExpr { elements, span: _ }) => {
                let mut items = Vec::with_capacity(elements.len());
                for element in elements {
                    items.push(self.eval_expr(element, env)?);
                }
                Some(Value::Array(items))
            }
            // `a[i]`, where both the array and the index are known at compile time. An index
            // past the end gives no value here; `check_indexaccess_expr` reports it.
            Expr::IndexAccess(IndexAccessExpr {
                base,
                index,
                span: _,
            }) => {
                let Value::Array(items) = self.eval_expr(base, env)? else {
                    return None;
                };
                let index_val = self.eval_expr(index, env)?;
                let i = Self::array_index(&index_val, items.len())?;
                Some(items[i].clone())
            }
            Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: _,
                name,
                local,
                type_args,
                args,
                span,
                ..
            }) => {
                // Ignored on purpose: the checker has already instantiated the call and
                // substituted the arguments into the body, so `sort<4>` arrives with its
                // `N` gone. Matching on `None` here was what skipped such a call.
                let _ = type_args;
                let func = match self.callee_body(name.as_ref()) {
                    Some(func) => func,
                    // A closure held in a variable: `add(41)` names the variable, and the
                    // body lives in the `Closure_N_call` the literal generated.
                    None => self.closure_call_body(&IdentifierExpr {
                        local: *local,
                        name: name.clone(),
                        span: *span,
                    })?,
                };
                // A generated closure body takes its captured environment as a first
                // parameter, and the call passes a struct for it. The environment is not a
                // value the evaluator can build, so both are skipped: a body that only uses
                // its own parameters folds, and one that reads a capture finds the name
                // unbound and answers nothing, which is the right answer either way.
                let skip = usize::from(Self::is_closure_body(name.as_ref()));
                let mut local_env = HashMap::new();
                for (i, arg_expr) in args.iter().skip(skip).enumerate() {
                    let arg_val = self.eval_expr(arg_expr, env)?;
                    local_env.insert(func.params.get(i + skip)?.0.clone(), arg_val);
                }
                self.enter_call()?;
                let outer_unsupported = self.consteval.unsupported_stmt.replace(false);
                let mut result = None;
                if let EvalFlow::Return(ret_val) = self.eval_block(&func.body, &mut local_env) {
                    result = ret_val;
                }
                // A body holding a statement the evaluator cannot run has not been run.
                // Answering with what the statements it could run left behind would be a
                // guess, and a guess here is reported as a certainty.
                if self.consteval.unsupported_stmt.get() {
                    result = None;
                }
                self.consteval.unsupported_stmt.set(outer_unsupported);
                self.leave_call();
                result
            }
            // The body of a comptime lambda is a `comptime` block, so evaluating a call to
            // one means evaluating the block: run its statements, then its trailing value.
            Expr::ComptimeBlock(ComptimeBlockExpr {
                stmts,
                ret,
                span: _,
            }) => {
                let mut local_env = env.clone();
                if let EvalFlow::Return(value) = self.eval_block(stmts, &mut local_env) {
                    return value;
                }
                if self.consteval.unsupported_stmt.get() {
                    return None;
                }
                self.eval_expr(ret.as_deref()?, &local_env)
            }
            Expr::IndirectCall(IndirectCallExpr {
                callee,
                args,
                target_func_ty: _,
                span: _,
            }) => self.eval_indirect_call(callee, args, env),
            Expr::Topology(TopologyExpr { top, span: _ }) => {
                if matches!(top, Topology::Current) {
                    Some(Value::Topology(self.active_topology.clone()))
                } else {
                    Some(Value::Topology(top.clone()))
                }
            }
            Expr::If(IfExpr {
                cond,
                then_block,
                else_block,
                span: _,
                is_comptime: _,
            }) => {
                if let Some(Value::Bool(cond_val)) = self.eval_expr(cond, env) {
                    let block = if cond_val {
                        then_block
                    } else if let Some(e) = else_block {
                        e
                    } else {
                        return None;
                    };
                    let mut ret = None;
                    let mut local_env = env.clone();
                    for stmt in block {
                        if let Statement::ExprStmt(ExprStmtStmt {
                            expr: e,
                            has_semi,
                            span: _,
                        }) = stmt
                        {
                            let val = self.eval_expr(e, &local_env);
                            if !*has_semi {
                                ret = val;
                            }
                        } else if let EvalFlow::Return(val) =
                            self.eval_statement(stmt, &mut local_env)
                        {
                            ret = val;
                        }
                    }
                    ret
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// The caller-side variable each argument passed by mutable borrow writes through.
    ///
    /// Two spellings reach the same place. `f(&mut a)` takes the borrow at the call, and
    /// `partition(w, ..)` passes on a borrow the caller already holds. Both are answered
    /// here as the name whose value the callee can change.
    fn mut_borrow_args(func: &Function, args: &[Expr]) -> Vec<(usize, crate::symbol::Symbol)> {
        let mut borrowed = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let Some((_, param_ty)) = func.params.get(i) else {
                continue;
            };
            if !matches!(param_ty, Type::Borrow { is_mut: true, .. }) {
                continue;
            }
            let place = match arg {
                Expr::Borrow(BorrowExpr {
                    expr,
                    is_mut: true,
                    span: _,
                }) => &**expr,
                other => other,
            };
            if let Expr::Identifier(IdentifierExpr {
                local: _,
                name,
                span: _,
            }) = place
            {
                borrowed.push((i, name.clone()));
            }
        }
        borrowed
    }

    /// Run a call for what it writes through its mutable borrows, rather than for a value.
    ///
    /// Answers the new value of each borrowed argument, or `None` when the body could not
    /// be run -- in which case the caller must drop those values rather than keep the ones
    /// from before the call, which the callee has by now overwritten.
    pub(crate) fn eval_call_effects(
        &self,
        call: &FunctionCallExpr,
        env: &HashMap<crate::symbol::Symbol, Value>,
    ) -> Option<Vec<(crate::symbol::Symbol, Value)>> {
        self.evaluation(|| self.eval_call_effects_in_evaluation(call, env))
    }

    fn eval_call_effects_in_evaluation(
        &self,
        call: &FunctionCallExpr,
        env: &HashMap<crate::symbol::Symbol, Value>,
    ) -> Option<Vec<(crate::symbol::Symbol, Value)>> {
        let FunctionCallExpr {
            owner_type_args: _,
            name,
            type_args: None,
            args,
            ..
        } = call
        else {
            return None;
        };
        let func = self.callee_body(name.as_ref())?;
        let borrowed = Self::mut_borrow_args(func, args);
        if borrowed.is_empty() {
            return None;
        }

        // A borrowed argument is bound to the value it names, so the body's writes land on
        // it. Every other argument is passed the ordinary way, by value.
        let mut local_env = HashMap::new();
        for (i, arg_expr) in args.iter().enumerate() {
            let param = func.params.get(i)?.0.clone();
            let arg_val = match borrowed.iter().find(|(at, _)| *at == i) {
                Some((_, place)) => env.get(place.as_ref())?.clone(),
                None => self.eval_expr(arg_expr, env)?,
            };
            local_env.insert(param, arg_val);
        }

        self.enter_call()?;
        let outer_unsupported = self.consteval.unsupported_stmt.replace(false);
        self.eval_block(&func.body, &mut local_env);
        let ran = !self.consteval.unsupported_stmt.get();
        self.consteval.unsupported_stmt.set(outer_unsupported);
        self.leave_call();
        if !ran {
            return None;
        }

        let mut written = Vec::new();
        for (i, place) in borrowed {
            let param = func.params.get(i)?.0.as_ref();
            // The body may itself have dropped the value -- an unknown index, say. Then
            // there is nothing to write back and the caller's copy has to go too.
            written.push((place, local_env.get(param)?.clone()));
        }
        Some(written)
    }

    /// The callee's body for compile-time evaluation.
    ///
    /// The module being compiled goes into the resolution env with its non-generic bodies
    /// stripped, so a function defined alongside the caller has nothing to walk there and is
    /// looked up in the bodies kept for compile-time evaluation instead.
    pub(crate) fn comptime_closure_body(&self, name: &str) -> Option<&Function> {
        self.callee_body(name)
    }

    pub(crate) fn callee_body(&self, name: &str) -> Option<&Function> {
        if let Some(func) = self.env.syntax_functions.get(name) {
            if !func.body.is_empty() {
                return Some(func);
            }
        }
        if let Some(func) = self.env.comptime_bodies.get(name) {
            return Some(func);
        }
        // A function made while checking: a generic instance, or the `Closure_N_call` a
        // closure literal generates. Neither table above has ever heard of the name, and a
        // generic instance's mangled name encodes its arguments, so at most one matches.
        self.mono
            .functions
            .iter()
            .find(|(func, _)| func.name.as_ref() == name)
            .map(|(func, _)| func)
    }

    /// The generated body behind a closure held in a variable. `callee` is the use of the
    /// variable, found by its ID. A call with no ID calls a function, not a variable.
    ///
    /// `let add = | y | comptime { .. }; add(41)` names `add`, which is a value of type
    /// `Closure_N`. What can be run is the `Closure_N_call` the literal generated.
    fn closure_call_body(&self, callee: &IdentifierExpr) -> Option<&Function> {
        callee.local?;
        let Type::Struct(struct_name, _) = self.type_of_local(callee)? else {
            return None;
        };
        self.closure_body_of(struct_name.as_ref())
    }

    /// Whether a name is the body a closure literal generated, whose first parameter is
    /// the captured environment rather than anything the call wrote.
    pub(crate) fn is_closure_body(name: &str) -> bool {
        name.starts_with("Closure_") && name.ends_with("_call")
    }

    /// The generated body for a `Closure_N` type.
    fn closure_body_of(&self, struct_name: &str) -> Option<&Function> {
        if !struct_name.starts_with("Closure_") {
            return None;
        }
        let call_name = format!("{}_call", struct_name);
        self.mono
            .functions
            .iter()
            .find(|(func, _)| func.name.as_ref() == call_name)
            .map(|(func, _)| func)
    }

    /// Run a call through a closure value, which is how `add(41)` reaches the body of
    /// `let add = | y | comptime { .. }`. A comptime lambda is a function that has to fold
    /// where it is called; folding the call is what lets the lambda itself go away.
    fn eval_indirect_call(
        &self,
        callee: &Expr,
        args: &[Expr],
        env: &HashMap<crate::symbol::Symbol, Value>,
    ) -> Option<Value> {
        let Expr::Identifier(callee) = callee else {
            return None;
        };
        let func = self.closure_call_body(callee)?;
        // The first parameter is the captured environment, which the call does not write.
        let skip = func.params.len().checked_sub(args.len())?;
        let mut local_env = HashMap::new();
        for (i, arg_expr) in args.iter().enumerate() {
            local_env.insert(
                func.params[i + skip].0.clone(),
                self.eval_expr(arg_expr, env)?,
            );
        }
        self.enter_call()?;
        let outer_unsupported = self.consteval.unsupported_stmt.replace(false);
        let mut result = None;
        if let EvalFlow::Return(ret_val) = self.eval_block(&func.body, &mut local_env) {
            result = ret_val;
        }
        if self.consteval.unsupported_stmt.get() {
            result = None;
        }
        self.consteval.unsupported_stmt.set(outer_unsupported);
        self.leave_call();
        result
    }

    /// Step one call deeper, or refuse. `None` stops the evaluation; whoever asked for the
    /// value reports it, since the evaluator cannot reach the diagnostics from `&self`.
    fn enter_call(&self) -> Option<()> {
        let calls = self.consteval.calls.get() + 1;
        self.consteval.calls.set(calls);
        if calls > crate::hir::check_state::MAX_COMPTIME_CALLS {
            return None;
        }
        let depth = self.consteval.call_depth.get();
        if depth >= crate::hir::check_state::MAX_CALL_DEPTH {
            self.consteval.depth_exceeded.set(true);
            return None;
        }
        self.consteval.call_depth.set(depth + 1);
        Some(())
    }

    fn leave_call(&self) {
        let depth = self.consteval.call_depth.get();
        self.consteval.call_depth.set(depth.saturating_sub(1));
    }

    /// Report an evaluation that ran past the call limit, and clear the flag so the next one
    /// starts fresh. Called where a value was asked for and a diagnostic can be raised.
    fn report_depth_exceeded(&mut self, span: &Span) {
        if !self.consteval.depth_exceeded.replace(false) {
            return;
        }
        self.consteval.call_depth.set(0);
        if self.speculating {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E8004,
            format!(
                "compile-time evaluation went more than {} calls deep and was stopped. A \
                 recursive function whose base case is never reached is the usual cause.",
                crate::hir::check_state::MAX_CALL_DEPTH
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// A compile-time array index. `None` for a fraction, a negative number, or an index
    /// at or past the end, so none of those can silently read the wrong element.
    pub(crate) fn array_index(value: &Value, len: usize) -> Option<usize> {
        let i = match value {
            Value::Int(i) => {
                if *i < 0 {
                    return None;
                }
                *i as usize
            }
            // A float index is only an index when it is a whole number. Rounding one onto a
            // neighbouring element would read a value the program never asked for.
            Value::Number(n) => {
                if n.fract() != 0.0 || *n < 0.0 {
                    return None;
                }
                *n as usize
            }
            _ => return None,
        };
        if i < len {
            Some(i)
        } else {
            None
        }
    }

    /// Write one element of a compile-time array. `None` when the index, the new value, or
    /// the array itself is not known; the caller then drops the whole array.
    fn eval_array_store(
        &self,
        name: &crate::symbol::Symbol,
        index: &Expr,
        rhs: &Expr,
        env: &mut HashMap<crate::symbol::Symbol, Value>,
    ) -> Option<()> {
        let index_val = self.eval_expr(index, env)?;
        let value = self.eval_expr(rhs, env)?;
        let Some(Value::Array(items)) = env.get_mut(name.as_ref()) else {
            return None;
        };
        let i = Self::array_index(&index_val, items.len())?;
        items[i] = value;
        Some(())
    }

    /// Run every statement of a block, stopping at whatever leaves it early.
    pub(crate) fn eval_block(
        &self,
        stmts: &[Statement],
        env: &mut HashMap<crate::symbol::Symbol, Value>,
    ) -> EvalFlow {
        for stmt in stmts {
            match self.eval_statement(stmt, env) {
                EvalFlow::Normal => {}
                leaves => return leaves,
            }
        }
        EvalFlow::Normal
    }

    /// Count one loop iteration, or refuse. `None` stops the evaluation; whoever asked for
    /// the value reports it, since the evaluator cannot reach the diagnostics from `&self`.
    fn step_loop(&self) -> Option<()> {
        let steps = self.consteval.loop_steps.get();
        if steps >= crate::hir::check_state::MAX_LOOP_STEPS {
            self.consteval.steps_exceeded.set(true);
            return None;
        }
        self.consteval.loop_steps.set(steps + 1);
        Some(())
    }

    /// Run `for <iter> in <iterable> { body }`.
    ///
    /// Only a range over two known integers is run. Anything else -- a tensor, an iterator,
    /// a bound the evaluator cannot compute -- is not something it can walk, so it says so
    /// rather than running some other number of iterations.
    fn eval_for_loop(
        &self,
        iter: &str,
        iterable: &Expr,
        body: &[Statement],
        env: &mut HashMap<crate::symbol::Symbol, Value>,
    ) -> EvalFlow {
        let Expr::Range(range) = iterable else {
            self.consteval.unsupported_stmt.set(true);
            return EvalFlow::Normal;
        };
        let (Some(Value::Int(start)), Some(Value::Int(end))) = (
            self.eval_expr(&range.start, env),
            self.eval_expr(&range.end, env),
        ) else {
            self.consteval.unsupported_stmt.set(true);
            return EvalFlow::Normal;
        };

        // The induction variable shadows any outer binding of the same name, and the outer
        // one is live again after the loop. Put back rather than dropped: dropping it would
        // make a variable the loop never touched unknown from here on.
        let name: crate::symbol::Symbol = iter.to_string().into();
        let shadowed = env.get(name.as_ref()).cloned();
        let mut left = EvalFlow::Normal;

        let mut i = start;
        while i < end {
            if self.step_loop().is_none() {
                break;
            }
            env.insert(name.clone(), Value::Int(i));
            match self.eval_block(body, env) {
                EvalFlow::Normal | EvalFlow::Continue => {}
                EvalFlow::Break => break,
                ret @ EvalFlow::Return(_) => {
                    left = ret;
                    break;
                }
            }
            // A body holding a statement the evaluator cannot run has not been run, so the
            // iterations after this one would be built on a state that never existed.
            if self.consteval.unsupported_stmt.get() {
                break;
            }
            i += 1;
        }

        match shadowed {
            Some(val) => env.insert(name, val),
            None => env.remove(name.as_ref()),
        };
        left
    }

    /// Run `loop { body }`, which ends at a `break` or a `return` and otherwise runs until
    /// the iteration budget stops it.
    fn eval_loop(
        &self,
        body: &[Statement],
        env: &mut HashMap<crate::symbol::Symbol, Value>,
    ) -> EvalFlow {
        loop {
            if self.step_loop().is_none() {
                return EvalFlow::Normal;
            }
            match self.eval_block(body, env) {
                EvalFlow::Normal | EvalFlow::Continue => {}
                EvalFlow::Break => return EvalFlow::Normal,
                ret @ EvalFlow::Return(_) => return ret,
            }
            if self.consteval.unsupported_stmt.get() {
                return EvalFlow::Normal;
            }
        }
    }

    pub(crate) fn eval_statement(
        &self,
        stmt: &Statement,
        env: &mut HashMap<crate::symbol::Symbol, Value>,
    ) -> EvalFlow {
        match stmt {
            Statement::LetDecl(LetDeclStmt {
                local: _,
                name,
                is_mut: _,
                ty_ann: _,
                expr,
                span: _,
            }) => {
                // A binding the evaluator cannot compute has to become unknown. Leaving an
                // older binding of the same name in place would answer later reads with it.
                match self.eval_expr(expr, env) {
                    Some(val) => env.insert(name.clone(), val),
                    None => env.remove(name.as_ref()),
                };
                EvalFlow::Normal
            }
            Statement::Assign(AssignStmt {
                lhs:
                    Expr::Identifier(IdentifierExpr {
                        local: _,
                        name,
                        span: _,
                    }),
                rhs,
                ..
            }) => {
                match self.eval_expr(rhs, env) {
                    Some(val) => env.insert(name.clone(), val),
                    None => env.remove(name.as_ref()),
                };
                EvalFlow::Normal
            }
            // `x op= v` is `x = x op v`. Run as that, so the arithmetic and the overflow
            // rules are the ones `eval_expr` already applies rather than a second copy.
            Statement::CompoundAssign(CompoundAssignStmt {
                lhs, op, rhs, span, ..
            }) => {
                let folded = Expr::BinaryOp(BinaryOpExpr {
                    lhs: Box::new(lhs.clone()),
                    op: op.clone(),
                    rhs: Box::new(rhs.clone()),
                    span: *span,
                    operand_ty: None,
                });
                self.eval_statement(
                    &Statement::Assign(AssignStmt::new(lhs.clone(), folded, *span)),
                    env,
                )
            }
            // `a[i] = v`. If any part of the store is unknown the whole array is dropped:
            // keeping the old contents would report a stale element as a certainty.
            Statement::Assign(AssignStmt {
                lhs:
                    lhs @ Expr::IndexAccess(IndexAccessExpr {
                        base,
                        index,
                        span: _,
                    }),
                rhs,
                ..
            }) => {
                if let Some(root) = Self::place_root(lhs) {
                    // Only a write straight into a variable is carried out. A nested place
                    // like `a[i][j]` is not, so the array it belongs to becomes unknown.
                    let direct = matches!(&**base, Expr::Identifier(_));
                    let stored = direct && self.eval_array_store(root, index, rhs, env).is_some();
                    if !stored {
                        env.remove(root.as_ref());
                    }
                }
                EvalFlow::Normal
            }
            // A `return` ends the body whether or not its value could be computed. Carrying
            // on to the next statement would run code the program does not reach.
            Statement::Return(ReturnStmt { expr, span: _ }) => {
                EvalFlow::Return(expr.as_ref().and_then(|e| self.eval_expr(e, env)))
            }
            Statement::ForLoop(ForLoopStmt {
                local: _,
                iter,
                iterable,
                invariants: _,
                body,
                span: _,
                next_fn: _,
                unroll: _,
                across: _,
            }) => self.eval_for_loop(iter, iterable, body, env),
            Statement::Loop(LoopStmt {
                body,
                invariants: _,
                span: _,
            }) => self.eval_loop(body, env),
            // The program goes on past an assert only when it holds, so a run that cannot
            // show it true gives no value.
            Statement::Assert(assert) => {
                if !matches!(self.eval_expr(&assert.expr, env), Some(Value::Bool(true))) {
                    self.consteval.unsupported_stmt.set(true);
                }
                EvalFlow::Normal
            }
            Statement::Break(_) => EvalFlow::Break,
            Statement::Continue(_) => EvalFlow::Continue,
            // A call written as a statement. It is run only when it writes through a
            // mutable borrow -- that is the whole reason to run something for no value.
            // Anything it borrowed must be dropped when it could not be run, because the
            // callee has by now overwritten what the caller was holding.
            Statement::ExprStmt(ExprStmtStmt {
                expr: Expr::FunctionCall(call),
                has_semi: _,
                span: _,
            }) => {
                let borrowed = match self.callee_body(call.name.as_ref()) {
                    Some(func) => Self::mut_borrow_args(func, &call.args),
                    None => Vec::new(),
                };
                if borrowed.is_empty() {
                    self.consteval.unsupported_stmt.set(true);
                    return EvalFlow::Normal;
                }
                match self.eval_call_effects(call, env) {
                    Some(written) => {
                        for (place, value) in written {
                            env.insert(place, value);
                        }
                    }
                    None => {
                        for (_, place) in borrowed {
                            env.remove(place.as_ref());
                        }
                        self.consteval.unsupported_stmt.set(true);
                    }
                }
                EvalFlow::Normal
            }
            // An `if` written as a statement, which is how a loop body decides anything.
            // The chosen block runs against this environment rather than a copy, so what
            // it writes is still there afterwards, and a `break` inside it reaches the
            // loop. `eval_expr` has its own arm for an `if` used as a *value*, which
            // cannot do either: it answers with a value and keeps its writes to itself.
            Statement::ExprStmt(ExprStmtStmt {
                expr:
                    Expr::If(IfExpr {
                        cond,
                        then_block,
                        else_block,
                        is_comptime: _,
                        span: _,
                    }),
                has_semi: _,
                span: _,
            }) => {
                let Some(Value::Bool(taken)) = self.eval_expr(cond, env) else {
                    self.consteval.unsupported_stmt.set(true);
                    return EvalFlow::Normal;
                };
                if taken {
                    self.eval_block(then_block, env)
                } else if let Some(otherwise) = else_block {
                    self.eval_block(otherwise, env)
                } else {
                    EvalFlow::Normal
                }
            }
            // Anything else: not run. Say so, so the call this body belongs to gives no
            // value rather than a half-executed one.
            _ => {
                self.consteval.unsupported_stmt.set(true);
                EvalFlow::Normal
            }
        }
    }

    fn topologies_equal(&self, a: &Topology, b: &Topology) -> bool {
        match (a, b) {
            (Topology::CPU, Topology::CPU) => true,
            (Topology::CpuAvx512, Topology::CpuAvx512) => true,
            (Topology::CpuNeon, Topology::CpuNeon) => true,
            (Topology::AMX, Topology::AMX) => true,
            (Topology::ANE, Topology::ANE) => true,
            (Topology::GPU(expr_a), Topology::GPU(expr_b)) => self.exprs_equal(expr_a, expr_b),
            (Topology::Current, Topology::Current) => true,
            (Topology::NPU(expr_a), Topology::NPU(expr_b)) => self.exprs_equal(expr_a, expr_b),
            (Topology::AccCore(expr_a), Topology::AccCore(expr_b)) => {
                self.exprs_equal(expr_a, expr_b)
            }
            (Topology::Slice(top_a, start_a, end_a), Topology::Slice(top_b, start_b, end_b)) => {
                self.topologies_equal(top_a, top_b)
                    && self.exprs_equal(start_a, start_b)
                    && self.exprs_equal(end_a, end_b)
            }
            _ => false,
        }
    }

    fn exprs_equal(&self, a: &Expr, b: &Expr) -> bool {
        // Try to evaluate both expressions to see if they result in the same value.
        // For static values like indices, this is much better than AST comparison.
        let empty_env = HashMap::new();
        if let (Some(val_a), Some(val_b)) =
            (self.eval_expr(a, &empty_env), self.eval_expr(b, &empty_env))
        {
            match (val_a, val_b) {
                (Value::Number(na), Value::Number(nb)) => return (na - nb).abs() < 1e-9,
                (Value::Bool(ba), Value::Bool(bb)) => return ba == bb,
                _ => {}
            }
        }

        // Fallback to structural AST matching for things we can't fully evaluate
        match (a, b) {
            (
                Expr::Number(NumberExpr { value: va, .. }),
                Expr::Number(NumberExpr { value: vb, .. }),
            ) => va == vb,
            (
                Expr::Identifier(IdentifierExpr { name: na, .. }),
                Expr::Identifier(IdentifierExpr { name: nb, .. }),
            ) => na == nb,
            _ => false,
        }
    }
}

/// What an expression did up to one point as it runs.
#[derive(Default)]
struct ReadsAndChanges {
    /// The variable of each read up to this point, in order.
    read: Vec<String>,
    /// An expression that the checker cannot look into ran, and it can read each variable.
    unknown_read: bool,
    /// The variables that a call changed after the expression read them.
    read_before_a_change: Vec<String>,
}

/// The type definitions `TypeChecker::type_can_carry_mut_reference` looks through, apart from the
/// rest of the checker so the comptime interpreter's worker thread can ask the same question.
#[derive(Clone, Copy)]
pub(crate) struct MutReferenceTypes<'t> {
    structs: &'t HashMap<crate::symbol::Symbol, &'t StructDecl>,
    enums: &'t HashMap<crate::symbol::Symbol, &'t EnumDecl>,
    generated_structs: &'t [StructDecl],
}

impl MutReferenceTypes<'_> {
    /// Whether a value of this type can carry a mutable reference.
    pub(crate) fn can_carry(&self, ty: &Type) -> bool {
        fn visit(
            types: &MutReferenceTypes<'_>,
            ty: &Type,
            seen: &mut HashSet<crate::symbol::Symbol>,
        ) -> bool {
            match ty {
                Type::Borrow { inner, is_mut, .. } => *is_mut || visit(types, inner, seen),
                Type::Pointer(inner, _, is_mut) => *is_mut || visit(types, inner, seen),
                Type::Ref(inner, _)
                | Type::Verified(inner)
                | Type::Distinct(inner)
                | Type::DisjointRanges(inner)
                | Type::Pinned(inner, _) => visit(types, inner, seen),
                Type::GenericInstance(base, args) => {
                    visit(types, base, seen) || args.iter().any(|arg| visit(types, arg, seen))
                }
                Type::Struct(name, _) | Type::Enum(name, _) => {
                    if !seen.insert(name.clone()) {
                        return false;
                    }
                    let result = types
                        .structs
                        .get(name)
                        .map(|decl| {
                            decl.fields
                                .iter()
                                .any(|(_, field)| visit(types, field, seen))
                        })
                        .or_else(|| {
                            types
                                .generated_structs
                                .iter()
                                .find(|decl| decl.name == *name)
                                .map(|decl| {
                                    decl.fields
                                        .iter()
                                        .any(|(_, field)| visit(types, field, seen))
                                })
                        })
                        .or_else(|| {
                            types.enums.get(name).map(|decl| {
                                decl.variants.iter().any(|(_, payload)| {
                                    payload.as_ref().is_some_and(|fields| {
                                        fields.iter().any(|field| visit(types, field, seen))
                                    })
                                })
                            })
                        })
                        .unwrap_or(false);
                    seen.remove(name);
                    result
                }
                Type::Unknown => true,
                Type::Tensor(..)
                | Type::Scalar(..)
                | Type::Generic(..)
                | Type::Module(..)
                | Type::Simd(..)
                | Type::Function(..)
                | Type::Closure(..)
                | Type::Const(..) => false,
            }
        }

        visit(self, ty, &mut HashSet::new())
    }
}

#[cfg(test)]
mod proof_cache_tests {
    use super::*;

    fn with_checker(test: impl FnOnce(&mut TypeChecker<'_>)) {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        test(&mut TypeChecker::new(&env, &mut worker));
    }

    fn condition(name: &str) -> Expr {
        Expr::Identifier(IdentifierExpr::new(name.into(), Span::default()))
    }

    fn compare(lhs: Expr, op: RelationalOp, rhs: Expr) -> Expr {
        Expr::RelationalOp(RelationalOpExpr::new(
            Box::new(lhs),
            op,
            Box::new(rhs),
            Span::default(),
        ))
    }

    fn number(value: &str) -> Expr {
        Expr::Number(NumberExpr::new(value.into(), None, Span::default()))
    }

    fn binary(lhs: Expr, op: BinaryOp, rhs: Expr) -> Expr {
        Expr::BinaryOp(BinaryOpExpr::new(
            Box::new(lhs),
            op,
            Box::new(rhs),
            Span::default(),
        ))
    }

    fn insert_var(checker: &mut TypeChecker<'_>, name: &str, ty: Type) {
        let local = checker.new_local(name, crate::syntax::LocalKind::Let);
        checker.insert_local(name.into(), ty, local);
    }

    fn overwrite_var_type(checker: &mut TypeChecker<'_>, name: &str, ty: Type) {
        let top = checker.active_topology.clone();
        let local = checker
            .local_of(name)
            .unwrap_or_else(|| checker.new_local(name, crate::syntax::LocalKind::Let));
        let hides = checker
            .scopes
            .last()
            .and_then(|s| s.get(name))
            .map(|v| v.hides.clone())
            .unwrap_or_default();
        Rc::make_mut(checker.scopes.last_mut().unwrap()).insert(
            name.into(),
            crate::hir::env::ScopeVar {
                ty: (ty, top),
                local,
                hides,
            },
        );
    }

    /// The prover of the cache, after the cache took the facts of the checker.
    fn cached_prover(checker: &mut TypeChecker<'_>) -> hir::prover::SmtProver {
        checker.with_cached_proof_facts(false, |_, prover, _, _, _| prover.clone())
    }

    /// Whether the prover of the cache has the fact `name`.
    fn has_condition(prover: &mut hir::prover::SmtProver, name: &str) -> bool {
        let smt = prover.lower_term(&condition(name), &|_| None).unwrap();
        prover.has_fact(&smt)
    }

    /// Checks that the cache holds the query and range facts that a new cache would build for the
    /// checker now.
    fn assert_the_cache_is_up_to_date(checker: &mut TypeChecker<'_>, when: &str) {
        let cached = cached_prover(checker).query_for_tests();
        let cached_ranges = checker
            .proof_cache
            .as_ref()
            .expect("a cache")
            .ranges
            .clone();
        let kept = checker.proof_cache.take();
        let fresh = cached_prover(checker).query_for_tests();
        let fresh_ranges = checker
            .proof_cache
            .as_ref()
            .expect("a cache")
            .ranges
            .clone();
        checker.proof_cache = kept;
        assert_eq!(cached, fresh, "{when}");
        assert_eq!(cached_ranges, fresh_ranges, "{when} (ranges)");
    }

    /// Adds a warning to the cache. The warning stays only while the cache keeps each fact it
    /// lowered so far.
    fn add_marker(checker: &mut TypeChecker<'_>) {
        let cache = checker.proof_cache.as_mut().expect("a cache");
        cache.warnings.push("marker".into());
    }

    fn has_marker(checker: &TypeChecker<'_>) -> bool {
        let cache = checker.proof_cache.as_ref().expect("a cache");
        cache.warnings.iter().any(|w| w == "marker")
    }

    #[test]
    fn a_failed_goal_does_not_become_a_fact_of_the_next_proof() {
        with_checker(|checker| {
            checker.add_fact(condition("a"));
            assert!(!checker.prove_quietly(&condition("b")));
            let not_b = hir::prover::negate(&condition("b"));
            assert!(
                !checker.prove_quietly(&not_b),
                "a previous goal must not change the saved facts"
            );
        });
    }

    #[test]
    fn a_quiet_proof_of_the_newest_fact_needs_no_function_cache() {
        with_checker(|checker| {
            checker.add_fact(condition("a"));
            assert!(checker.prove_quietly(&condition("a")));
            assert!(
                checker.proof_cache.is_none(),
                "the proof must avoid copying all facts"
            );
        });
    }

    #[test]
    fn proof_cache_reuses_appended_facts_and_discards_rewritten_facts() {
        with_checker(|checker| {
            checker.add_fact(condition("a"));
            cached_prover(checker);
            add_marker(checker);
            checker.add_fact(condition("b"));
            let mut prover = cached_prover(checker);
            assert!(
                has_marker(checker),
                "the cache lowered the first fact again"
            );
            assert!(
                has_condition(&mut prover, "b"),
                "the new fact must be lowered"
            );
            checker
                .consteval
                .constraints
                .set(0, Fact::new(condition("c")));
            let mut prover = cached_prover(checker);
            assert!(
                !has_condition(&mut prover, "a"),
                "a rewritten fact must be removed"
            );
        });
    }

    #[test]
    fn proof_cache_discards_facts_after_truncation() {
        with_checker(|checker| {
            checker.add_fact(condition("a"));
            cached_prover(checker);
            checker.consteval.constraints.clear();
            let mut prover = cached_prover(checker);
            assert!(
                !has_condition(&mut prover, "a"),
                "a removed fact must not survive"
            );
        });
    }

    /// The end of a loop takes away the facts of its body. The facts before the loop stay
    /// lowered.
    #[test]
    fn the_end_of_a_loop_keeps_the_facts_before_the_loop() {
        with_checker(|checker| {
            checker.add_fact(condition("before"));
            cached_prover(checker);
            add_marker(checker);
            checker.add_fact(condition("body"));
            cached_prover(checker);
            checker.consteval.constraints.truncate(1);
            checker.add_fact(condition("after"));
            let mut prover = cached_prover(checker);
            assert!(
                has_marker(checker),
                "the cache lowered the facts before the loop again"
            );
            assert!(has_condition(&mut prover, "before"));
            assert!(has_condition(&mut prover, "after"));
            assert!(
                !has_condition(&mut prover, "body"),
                "a fact of the loop body"
            );
            assert_the_cache_is_up_to_date(checker, "after the loop");
        });
    }

    /// A change of the last fact lowers only the last fact again.
    #[test]
    fn a_change_of_the_last_fact_keeps_the_facts_before_it() {
        with_checker(|checker| {
            checker.add_fact(condition("a"));
            checker.add_fact(condition("b"));
            cached_prover(checker);
            add_marker(checker);
            checker.add_fact(condition("c"));
            cached_prover(checker);
            checker
                .consteval
                .constraints
                .set(2, Fact::new(condition("d")));
            let mut prover = cached_prover(checker);
            assert!(
                has_marker(checker),
                "the cache lowered the first two facts again"
            );
            assert!(has_condition(&mut prover, "d"));
            assert!(!has_condition(&mut prover, "c"), "the old last fact");
            assert_the_cache_is_up_to_date(checker, "after a change of the last fact");
        });
    }

    /// A goal changes neither the facts of the cache nor its names of calls: a goal with a call,
    /// a goal that does not lower, a goal with only a bit-vector form, and an exact goal.
    #[test]
    fn a_goal_leaves_the_cache_as_it_was() {
        with_checker(|checker| {
            checker.push_scope();
            for name in ["x", "y"] {
                insert_var(checker, name, Type::Scalar(ElementType::I64));
            }
            checker.add_fact(compare(condition("x"), RelationalOp::Ge, number("0")));
            let before = cached_prover(checker).query_for_tests();
            let state = |checker: &TypeChecker<'_>| {
                let cache = checker.proof_cache.as_ref().unwrap();
                (
                    cache.prover.query_for_tests(),
                    cache.prover.checkpoint(),
                    cache.calls.checkpoint(),
                )
            };
            let start = state(checker);

            let call = Expr::FunctionCall(FunctionCallExpr::new(
                "f".into(),
                None,
                vec![condition("x")],
                Span::default(),
            ));
            let float = Expr::Number(NumberExpr::new("1.5".into(), None, Span::default()));
            let xor = binary(condition("x"), BinaryOp::BitXor, condition("y"));
            for (what, goal) in [
                ("a call", compare(call, RelationalOp::Gt, condition("y"))),
                (
                    "no form",
                    compare(
                        binary(condition("x"), BinaryOp::Add, condition("y")),
                        RelationalOp::Lt,
                        float,
                    ),
                ),
                ("bits", compare(xor, RelationalOp::Eq, number("0"))),
            ] {
                checker.prove_quietly(&goal);
                assert_eq!(state(checker), start, "after a goal with {what}");
            }
            use crate::hir::check::pointer_facts::Exact;
            let exact = Exact::Le(
                Box::new(Exact::Term(Box::new(condition("y")))),
                Box::new(Exact::Term(Box::new(condition("x")))),
            );
            let _ = checker.try_prove_exact(&exact);
            assert_eq!(state(checker), start, "after an exact goal");
            assert_eq!(cached_prover(checker).query_for_tests(), before);
        });
    }

    #[test]
    fn proof_cache_checks_integer_type_dependencies() {
        with_checker(|checker| {
            checker.push_scope();
            let x = checker.new_local("x", crate::syntax::LocalKind::Param);
            checker.insert_local("x".into(), Type::Scalar(ElementType::U8), x);
            checker.record_param(x, Type::Scalar(ElementType::U8));
            let fact = compare(condition("x"), RelationalOp::Ge, number("0"));
            checker.add_fact(fact);
            cached_prover(checker);
            add_marker(checker);
            // A `let` that hides the parameter does not change its range.
            checker.push_scope();
            let inner = checker.new_local("x", crate::syntax::LocalKind::Let);
            checker.insert_local("x".into(), Type::Scalar(ElementType::I64), inner);
            cached_prover(checker);
            assert!(
                has_marker(checker),
                "a hidden parameter keeps its cached range"
            );
            assert_the_cache_is_up_to_date(checker, "after a new name hides the parameter");
            // A new type of the local that the fact names discards the cache.
            let outer = checker.scopes.len() - 2;
            Rc::make_mut(&mut checker.scopes[outer])
                .get_mut("x")
                .expect("the parameter is in its scope")
                .ty
                .0 = Type::Scalar(ElementType::U16);
            checker.mark_prover_type_dirty("x");
            cached_prover(checker);
            assert!(
                !has_marker(checker),
                "a new type of a local must discard the cached facts"
            );
            assert_the_cache_is_up_to_date(checker, "after changing the parameter type");
        });
    }

    /// A fact about `return` uses the return type of the function or closure that it is in.
    #[test]
    fn a_new_return_type_lowers_a_fact_about_return_again() {
        with_checker(|checker| {
            checker.current_return_type = Some(Type::Scalar(ElementType::I32));
            let fact = compare(condition("return"), RelationalOp::Ge, number("0"));
            checker.add_fact(fact);
            cached_prover(checker);
            add_marker(checker);
            checker.current_return_type = Some(Type::Scalar(ElementType::I64));
            cached_prover(checker);
            assert!(!has_marker(checker), "a fact read the old return type");
            assert_the_cache_is_up_to_date(checker, "after the return type changed");
        });
    }

    /// A new variable whose name no fact uses changes nothing that the cache read.
    #[test]
    fn a_new_unrelated_variable_keeps_the_cache() {
        with_checker(|checker| {
            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::U8));
            let fact = compare(condition("x"), RelationalOp::Ge, number("0"));
            checker.add_fact(fact);
            cached_prover(checker);
            add_marker(checker);
            checker.push_scope();
            insert_var(checker, "y", Type::Scalar(ElementType::I64));
            checker.pop_scope();
            cached_prover(checker);
            assert!(
                has_marker(checker),
                "a variable no fact names emptied the cache"
            );
        });
    }

    /// Shadowing a parameter in an inner scope and leaving that scope keeps the cache matching a
    /// fresh cache.
    #[test]
    fn hiding_and_showing_a_parameter_again_keeps_the_cache_up_to_date() {
        with_checker(|checker| {
            checker.push_scope();
            let x = checker.new_local("x", crate::syntax::LocalKind::Param);
            checker.insert_local("x".into(), Type::Scalar(ElementType::U8), x);
            checker.record_param(x, Type::Scalar(ElementType::U8));
            let fact = |name: &str| compare(condition(name), RelationalOp::Ge, number("0"));
            checker.add_fact(fact("x"));
            assert_the_cache_is_up_to_date(checker, "with the parameter");
            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::I64));
            checker.add_fact(fact("x"));
            assert_the_cache_is_up_to_date(checker, "with a variable that hides the parameter");
            checker.pop_scope();
            assert_the_cache_is_up_to_date(checker, "after the scope of the variable");
        });
    }

    /// Two locals of one name with different types stay in the fact list together when an inner
    /// `let` hides an outer variable; the cache tracks each local's type separately for both bare
    /// identifiers and indexed expressions.
    #[test]
    fn two_locals_of_one_name_keep_distinct_cached_types() {
        with_checker(|checker| {
            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::U8));
            insert_var(
                checker,
                "a",
                Type::Tensor(ElementType::U8, vec![Dim::Static(number("4"))], None),
            );
            let add_one = |e: Expr| {
                compare(
                    binary(e, BinaryOp::Add, number("1")),
                    RelationalOp::Ge,
                    number("0"),
                )
            };
            let index0 = |name: &str| {
                Expr::IndexAccess(IndexAccessExpr::new(
                    Box::new(condition(name)),
                    Box::new(number("0")),
                    Span::default(),
                ))
            };
            checker.add_fact(add_one(condition("x")));
            checker.add_fact(add_one(index0("a")));
            assert_the_cache_is_up_to_date(checker, "with outer u8 locals");
            add_marker(checker);

            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::I64));
            insert_var(
                checker,
                "a",
                Type::Tensor(ElementType::I64, vec![Dim::Static(number("4"))], None),
            );
            checker.add_fact(add_one(condition("x")));
            checker.add_fact(add_one(index0("a")));
            assert_the_cache_is_up_to_date(checker, "with inner i64 locals hiding outer u8 locals");
            assert!(
                has_marker(checker),
                "hiding outer non-parameter locals must keep their cached facts"
            );

            checker.pop_scope();
            assert_the_cache_is_up_to_date(checker, "after inner scope closes");
        });
    }

    /// Marking a name dirty invalidates both identifier and index-expression dependencies even
    /// when the fact list itself did not change. Repeated index expressions are stored once.
    #[test]
    fn dirty_name_invalidates_identifier_and_index_dependencies_without_fact_changes() {
        with_checker(|checker| {
            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::U8));
            insert_var(
                checker,
                "a",
                Type::Tensor(ElementType::I32, vec![Dim::Static(number("4"))], None),
            );
            let elem_0 = Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(condition("a")),
                Box::new(number("0")),
                Span::default(),
            ));
            let elem_1 = Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(condition("a")),
                Box::new(number("1")),
                Span {
                    line: 2,
                    column: 1,
                    length: 4,
                    expansion: 0,
                },
            ));
            let x_fact = compare(condition("x"), RelationalOp::Ge, number("0"));
            let a_fact_1 = compare(elem_0, RelationalOp::Ge, number("0"));
            let a_fact_2 = compare(elem_1, RelationalOp::Lt, number("10"));
            checker.add_fact(x_fact);
            checker.add_fact(a_fact_1);
            checker.add_fact(a_fact_2);
            cached_prover(checker);
            assert_eq!(
                checker.proof_cache.as_ref().unwrap().types.other_deps.len(),
                1,
                "element reads of a at different indices and spans share one probe dependency"
            );
            assert_eq!(
                checker.proof_cache.as_ref().unwrap().types.other_keys.len(),
                1
            );

            // Truncating back to before a[0] removes the key from `other_keys` so re-adding it
            // records the dependency again.
            checker.consteval.constraints.truncate(1);
            cached_prover(checker);
            assert!(checker
                .proof_cache
                .as_ref()
                .unwrap()
                .types
                .other_keys
                .is_empty());
            let a_fact_again = compare(
                Expr::IndexAccess(IndexAccessExpr::new(
                    Box::new(condition("a")),
                    Box::new(number("2")),
                    Span::default(),
                )),
                RelationalOp::Ge,
                number("0"),
            );
            checker.add_fact(a_fact_again);
            cached_prover(checker);
            assert_eq!(
                checker.proof_cache.as_ref().unwrap().types.other_deps.len(),
                1,
                "re-adding a[2] after rollback must record the dependency again"
            );

            // Change only the scope type of `a` (facts unchanged), then mark `a` dirty.
            add_marker(checker);
            overwrite_var_type(
                checker,
                "a",
                Type::Tensor(ElementType::I64, vec![Dim::Static(number("4"))], None),
            );
            checker.mark_prover_type_dirty("a");
            cached_prover(checker);
            assert!(
                !has_marker(checker),
                "a changed element type of a[0] must invalidate the cached fact"
            );
            assert_the_cache_is_up_to_date(checker, "after changing tensor element type");

            // Change only the scope type of `x` (facts unchanged), then mark `x` dirty.
            add_marker(checker);
            overwrite_var_type(checker, "x", Type::Scalar(ElementType::I64));
            checker.mark_prover_type_dirty("x");
            cached_prover(checker);
            assert!(
                !has_marker(checker),
                "a changed identifier type must invalidate the cached fact"
            );
            assert_the_cache_is_up_to_date(checker, "after changing identifier type");
        });
    }

    /// Rolling back `CallNames` removes temporary `same_value` entries and restores the counter.
    #[test]
    fn call_names_rollback_removes_same_value_entries() {
        let mut calls = CallNames {
            count: 1,
            ..Default::default()
        };
        calls.same_value.insert("keep(x)".into(), condition("k"));
        calls.added_same_value.push("keep(x)".into());
        let cp = calls.checkpoint();

        calls.count = 3;
        calls.same_value.insert("tmp(y)".into(), condition("t"));
        calls.added_same_value.push("tmp(y)".into());
        assert!(calls.same_value.contains_key("tmp(y)"));

        calls.rollback(cp);
        assert_eq!(calls.count, 1);
        assert!(calls.same_value.contains_key("keep(x)"));
        assert!(!calls.same_value.contains_key("tmp(y)"));
        assert_eq!(calls.checkpoint(), cp);
    }

    /// After more forks than a lineage remembers, the next sync re-attaches the cache lineage
    /// without re-lowering unchanged facts.
    #[test]
    fn stale_lineage_reattaches_after_many_forks() {
        with_checker(|checker| {
            checker.add_fact(condition("a"));
            checker.add_fact(condition("b"));
            cached_prover(checker);
            add_marker(checker);

            // Six push+truncate cycles make five forks, moving past the 4-ancestor window while
            // leaving the same two facts in place.
            for i in 0..6 {
                checker.add_fact(condition(&format!("tmp_{i}")));
                checker.consteval.constraints.truncate(2);
            }
            assert!(
                !checker
                    .proof_cache
                    .as_ref()
                    .unwrap()
                    .facts
                    .same_lineage(&checker.consteval.constraints),
                "the lists no longer share a lineage"
            );

            cached_prover(checker);
            assert!(
                has_marker(checker),
                "unchanged facts must not be lowered again"
            );
            assert!(
                checker
                    .proof_cache
                    .as_ref()
                    .unwrap()
                    .facts
                    .same_lineage(&checker.consteval.constraints),
                "sync must re-attach the current lineage"
            );
        });
    }

    /// A restore puts back the scopes of a snapshot. When no type changed, the cache keeps its
    /// lowered facts; when a scope changed, the cache matches a fresh cache.
    #[test]
    fn a_restore_of_a_snapshot_keeps_the_cache_up_to_date() {
        with_checker(|checker| {
            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::U8));
            let fact = compare(condition("x"), RelationalOp::Ge, number("0"));
            checker.add_fact(fact.clone());
            cached_prover(checker);
            add_marker(checker);
            let snapshot = checker.snapshot();
            checker.restore(snapshot);
            cached_prover(checker);
            assert!(
                has_marker(checker),
                "a restore that changed no type emptied the cache"
            );

            let snapshot = checker.snapshot();
            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::I64));
            checker.add_fact(fact);
            assert_the_cache_is_up_to_date(checker, "before the restore");
            checker.restore(snapshot);
            assert_the_cache_is_up_to_date(checker, "after the restore");
        });
    }

    /// A restore can change a type and no fact: here the cache read the type of `x` after a
    /// direct change of its scope, and the restore puts the old type back.
    #[test]
    fn a_restore_that_changes_only_a_type_lowers_the_facts_again() {
        with_checker(|checker| {
            checker.push_scope();
            let x = checker.new_local("x", crate::syntax::LocalKind::Param);
            checker.insert_local("x".into(), Type::Scalar(ElementType::U8), x);
            checker.record_param(x, Type::Scalar(ElementType::U8));
            let fact = compare(condition("x"), RelationalOp::Ge, number("0"));
            checker.add_fact(fact);
            let snapshot = checker.snapshot();
            overwrite_var_type(checker, "x", Type::Scalar(ElementType::I64));
            checker.proof_cache = None;
            assert_the_cache_is_up_to_date(checker, "with the new type");
            checker.restore(snapshot);
            assert_the_cache_is_up_to_date(checker, "after the restore");
        });
    }

    /// Binary arithmetic expressions cannot produce a scope-dependent type in
    /// `check_expr_type_probe`, so they do not grow `other_deps`.
    #[test]
    fn arithmetic_exprs_do_not_grow_other_type_dependencies() {
        with_checker(|checker| {
            checker.push_scope();
            insert_var(checker, "x", Type::Scalar(ElementType::I64));
            checker.exit_values.push(ElementType::I64);
            let sum = binary(condition("x"), BinaryOp::Add, number("1"));
            let fact = compare(condition("$exit_0"), RelationalOp::Ge, sum);
            checker.add_fact(fact);
            cached_prover(checker);
            let cache = checker.proof_cache.as_ref().expect("a cache");
            assert!(
                cache.types.other_deps.is_empty(),
                "a binary expression has no scope-dependent probe type"
            );
        });
    }

    /// Quantified range facts, element reads, and witness counts roll back when a goal proof ends
    /// and when later facts leave the list.
    #[test]
    fn range_facts_roll_back_for_goals_and_truncated_facts() {
        let range_call = |name: &str, bound: &str, body: Expr| {
            Expr::FunctionCall(FunctionCallExpr::by_the_compiler(
                name.into(),
                vec![number("0"), condition("n"), condition(bound), body],
                Span::default(),
            ))
        };
        let index = |base: &str, idx: &str| {
            Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(condition(base)),
                Box::new(condition(idx)),
                Span::default(),
            ))
        };
        with_checker(|checker| {
            checker.push_scope();
            insert_var(checker, "n", Type::Scalar(ElementType::I64));
            let read0 = compare(index("a", "i"), RelationalOp::Ge, number("0"));
            let eq0 = compare(condition("a"), RelationalOp::Eq, condition("a_alias"));
            let all0 = range_call(
                "$all",
                "$bound_0",
                compare(index("a", "$bound_0"), RelationalOp::Ge, number("0")),
            );
            let any0 = range_call(
                "$any",
                "$bound_1",
                compare(index("a", "$bound_1"), RelationalOp::Eq, number("1")),
            );
            checker.add_fact(read0);
            checker.add_fact(eq0);
            checker.add_fact(all0);
            checker.add_fact(any0);
            cached_prover(checker);
            let saved_ranges = checker
                .proof_cache
                .as_ref()
                .expect("a cache")
                .ranges
                .clone();
            assert_eq!(saved_ranges.quantified.len(), 1);
            assert_eq!(saved_ranges.equal_names.len(), 1);
            assert_eq!(saved_ranges.witnesses, 1);
            assert!(!saved_ranges.reads.is_empty());

            // Goals that push into `ranges.quantified` or `ranges.reads` must not change the
            // cached range facts after each proof ends.
            let any_goal = range_call(
                "$any",
                "$bound_goal",
                compare(index("a", "$bound_goal"), RelationalOp::Eq, number("9")),
            );
            let _ = checker.prove_quietly(&any_goal);
            let read_goal = compare(index("a", "j"), RelationalOp::Eq, number("9"));
            let _ = checker.prove_quietly(&read_goal);
            assert_eq!(
                checker.proof_cache.as_ref().expect("a cache").ranges,
                saved_ranges,
                "goal range state must roll back"
            );

            // Adding more range facts and truncating back must restore the earlier range state.
            let read1 = compare(index("b", "k"), RelationalOp::Ge, number("0"));
            let eq1 = compare(condition("b"), RelationalOp::Eq, condition("b_alias"));
            let all1 = range_call(
                "$all",
                "$bound_2",
                compare(index("b", "$bound_2"), RelationalOp::Ge, number("0")),
            );
            let any1 = range_call(
                "$any",
                "$bound_3",
                compare(index("b", "$bound_3"), RelationalOp::Eq, number("2")),
            );
            checker.add_fact(read1);
            checker.add_fact(eq1);
            checker.add_fact(all1);
            checker.add_fact(any1);
            cached_prover(checker);
            assert_eq!(
                checker
                    .proof_cache
                    .as_ref()
                    .expect("a cache")
                    .ranges
                    .quantified
                    .len(),
                2
            );
            assert_eq!(
                checker
                    .proof_cache
                    .as_ref()
                    .expect("a cache")
                    .ranges
                    .equal_names
                    .len(),
                2
            );
            assert_eq!(
                checker
                    .proof_cache
                    .as_ref()
                    .expect("a cache")
                    .ranges
                    .witnesses,
                2
            );

            checker.consteval.constraints.truncate(4);
            assert_the_cache_is_up_to_date(checker, "after truncating range facts");
            assert_eq!(
                checker.proof_cache.as_ref().expect("a cache").ranges,
                saved_ranges,
                "truncated range state must roll back"
            );
        });
    }

    /// Changing `body_values` re-lowers a cached `$body_N` or `$body_N[k]` fact whose type
    /// changed, and clearing `body_values` when the facts leave the list does not panic.
    #[test]
    fn body_values_change_relowers_cached_body_fact() {
        use crate::hir::env::BodyValue;
        with_checker(|checker| {
            let num_fact = compare(
                binary(condition("$body_0"), BinaryOp::Add, number("1")),
                RelationalOp::Ge,
                number("0"),
            );
            let elem_fact = compare(
                binary(
                    Expr::IndexAccess(IndexAccessExpr::new(
                        Box::new(condition("$body_1")),
                        Box::new(number("0")),
                        Span::default(),
                    )),
                    BinaryOp::Add,
                    number("1"),
                ),
                RelationalOp::Ge,
                number("0"),
            );
            checker.body_values = vec![
                BodyValue::Number(ElementType::I32),
                BodyValue::Elements(ElementType::I32),
            ];
            checker.add_fact(num_fact);
            checker.add_fact(elem_fact);
            assert_the_cache_is_up_to_date(checker, "with i32 $body_0 and $body_1[0]");

            checker.body_values = vec![
                BodyValue::Number(ElementType::I64),
                BodyValue::Elements(ElementType::I64),
            ];
            assert_the_cache_is_up_to_date(checker, "after $body_0 and $body_1 changed to i64");

            checker.body_values.clear();
            checker.consteval.constraints.clear();
            assert_the_cache_is_up_to_date(checker, "after clearing body_values and facts");
        });
    }

    /// A hidden tensor parameter keeps the cached range of its element reads, while changing the
    /// parameter's own element type invalidates the cached range.
    #[test]
    fn hiding_a_tensor_parameter_keeps_its_element_range() {
        with_checker(|checker| {
            let tensor_u8 = Type::Tensor(ElementType::U8, vec![Dim::Static(number("4"))], None);
            let tensor_i64 = Type::Tensor(ElementType::I64, vec![Dim::Static(number("4"))], None);
            checker.push_scope();
            let a = checker.new_local("a", crate::syntax::LocalKind::Param);
            checker.insert_local("a".into(), tensor_u8.clone(), a);
            checker.record_param(a, tensor_u8);
            let elem = Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(condition("a")),
                Box::new(number("0")),
                Span::default(),
            ));
            checker.add_fact(compare(elem, RelationalOp::Ge, number("0")));
            let cached = cached_prover(checker);
            assert!(
                cached.query_for_tests().contains("(- 256 1)"),
                "element of u8 parameter must get its u8 range"
            );
            add_marker(checker);
            // Hiding `a` with an inner local leaves the outer parameter's range intact.
            checker.push_scope();
            insert_var(checker, "a", tensor_i64.clone());
            let after_shadow = cached_prover(checker);
            assert!(
                has_marker(checker),
                "hiding a tensor parameter must keep its cached element range"
            );
            assert!(
                after_shadow.query_for_tests().contains("(- 256 1)"),
                "hidden tensor parameter element must keep its u8 range"
            );
            assert_the_cache_is_up_to_date(checker, "after hiding a tensor parameter");
            checker.pop_scope();

            // Changing the parameter's own element type invalidates the cached range.
            overwrite_var_type(checker, "a", tensor_i64);
            checker.mark_prover_type_dirty("a");
            let after_change = cached_prover(checker);
            assert!(
                !has_marker(checker),
                "changing a tensor parameter type must invalidate its cached element range"
            );
            assert!(
                !after_change.query_for_tests().contains("(- 256 1)"),
                "retyped tensor parameter element must lose its u8 range"
            );
            assert_the_cache_is_up_to_date(checker, "after changing tensor parameter type");
        });
    }

    /// Restoring a snapshot that truncates `tensor_values` and its `$tensor_N` facts leaves the
    /// cache valid without reading removed `tensor_values` entries.
    #[test]
    fn tensor_value_element_cache_survives_snapshot_restore() {
        with_checker(|checker| {
            checker.add_fact(condition("before"));
            cached_prover(checker);
            let snapshot = checker.snapshot();
            checker.tensor_values.push(ElementType::U8);
            let elem = Expr::IndexAccess(IndexAccessExpr::new(
                Box::new(condition("$tensor_0")),
                Box::new(number("0")),
                Span::default(),
            ));
            checker.add_fact(compare(elem, RelationalOp::Ge, number("0")));
            assert_the_cache_is_up_to_date(checker, "with $tensor_0[0]");
            checker.restore(snapshot);
            assert_the_cache_is_up_to_date(checker, "after restoring snapshot before $tensor_0");
        });
    }
}

#[cfg(test)]
mod exit_and_loop_state_tests {
    use super::*;

    /// Checks each function of the last of `modules`, and gives the message of each error and
    /// warning. The modules before it are declarations, such as a machine.
    fn diagnostics_of(modules: &[&str]) -> Vec<String> {
        check_modules(modules).1
    }

    /// Checks each function of the last of `modules`, and gives that module after the check, with
    /// the code and message of each diagnostic. The modules before it are declarations.
    fn check_modules(modules: &[&str]) -> (crate::syntax::Program, Vec<String>) {
        let mut programs: Vec<crate::syntax::Program> = modules
            .iter()
            .map(|src| {
                let tokens = crate::lexer::Lexer::new(src).tokenize();
                crate::parser::Parser::new(&tokens, src)
                    .parse()
                    .expect("the program parses")
            })
            .collect();
        let mut checked = programs.pop().expect("one module at least");
        programs.push(checked.clone());
        let env = GlobalAstEnv::build(&programs);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        for f in &mut checked.functions {
            checker.check_function(f);
        }
        let diagnostics = checker
            .errors
            .inner
            .iter()
            .map(|d| format!("{:?}: {}", d.code, d.message))
            .collect();
        (checked, diagnostics)
    }

    const ITEM: &str = "struct Item { v : i32 }
fn take(i : Item) -> i32 { return i.v; }
";

    fn moves_after_a_move(diagnostics: &[String]) -> Vec<&String> {
        diagnostics
            .iter()
            .filter(|d| d.starts_with("Some(E4001)"))
            .collect()
    }

    /// The control: a second move of `a` is an error.
    #[test]
    fn a_second_move_is_an_error() {
        let src = format!(
            "{ITEM}fn twice() -> i32 {{ let a = Item {{ v : 1 }}; let x = take(a); return take(a) + x; }}"
        );
        assert_eq!(moves_after_a_move(&diagnostics_of(&[&src])).len(), 1);
    }

    /// A block that ends with its `return` or `break` has no code after the exit. The code after
    /// the block still has `a`.
    #[test]
    fn a_block_that_ends_with_an_exit_leaves_a_in_place() {
        let src = format!(
            "{ITEM}fn ends_with_return(c : bool) -> i32 {{
  let a = Item {{ v : 1 }};
  if c {{ return 0; }}
  return take(a);
}}
fn ends_with_break() -> i32 {{
  let a = Item {{ v : 1 }};
  loop {{ break; }}
  return take(a);
}}"
        );
        let diagnostics = diagnostics_of(&[&src]);
        assert!(
            moves_after_a_move(&diagnostics).is_empty(),
            "{diagnostics:#?}"
        );
    }

    /// The statement after the `return` never runs, so its move of `a` must not reach the code
    /// after the block.
    #[test]
    fn a_move_after_a_return_does_not_reach_the_code_after_the_block() {
        let src = format!(
            "{ITEM}fn move_after_return() -> i32 {{
  let a = Item {{ v : 1 }};
  unsafe {{ return 1; take(a); }}
  return take(a);
}}"
        );
        let diagnostics = diagnostics_of(&[&src]);
        assert!(
            moves_after_a_move(&diagnostics).is_empty(),
            "{diagnostics:#?}"
        );
    }

    /// The same when the move is in the value of the block, after the `return`: the value is
    /// checked after the last statement, so the state must be kept also when the `return` is
    /// the last statement.
    #[test]
    fn a_move_in_the_value_after_a_return_does_not_reach_the_code_after_the_block() {
        let src = format!(
            "{ITEM}fn move_in_value_after_return() -> i32 {{
  let a = Item {{ v : 1 }};
  let x = unsafe {{ return 1; take(a) }};
  return take(a) + x;
}}"
        );
        let diagnostics = diagnostics_of(&[&src]);
        assert!(
            moves_after_a_move(&diagnostics).is_empty(),
            "{diagnostics:#?}"
        );
    }

    /// A loop body checks its statements after a `break` too. The borrow that the second
    /// `break` takes out of the loop never happens, so `x` is free to change after the loop.
    #[test]
    fn a_borrow_after_a_break_does_not_leave_the_loop() {
        let src = "fn borrow_after_break() -> i32 {
  let mut x = 1;
  let y = 2;
  let mut r = &y;
  loop {
    break;
    r = &x;
    break;
  }
  x = 5;
  return *r + x;
}";
        let diagnostics = diagnostics_of(&[src]);
        let errors: Vec<&String> = diagnostics
            .iter()
            .filter(|d| d.starts_with("Some(E"))
            .collect();
        assert!(errors.is_empty(), "{diagnostics:#?}");
    }

    /// A run-time loop is not run when compiling. After it, a value that its body did not change
    /// stays known, and its scope shares its shards with the copy from before the loop. A
    /// value that the body changed is not known.
    #[test]
    fn a_run_time_loop_keeps_only_the_values_that_its_body_left_alone() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let far_local = checker.new_local("far", crate::syntax::LocalKind::Let);
        let kept = checker.new_local("kept", crate::syntax::LocalKind::Let);
        let written = checker.new_local("written", crate::syntax::LocalKind::Let);
        let in_body = checker.new_local("in_body", crate::syntax::LocalKind::Let);
        checker.push_scope();
        let far = checker.consteval.env.len() - 1;
        checker
            .consteval
            .scope_values_mut(far)
            .insert(far_local, Value::Int(7));
        checker.push_scope();
        let near = checker.consteval.env.len() - 1;
        checker
            .consteval
            .scope_values_mut(near)
            .insert(kept, Value::Int(1));
        checker
            .consteval
            .scope_values_mut(near)
            .insert(written, Value::Int(2));
        checker.push_releasing_scope();
        let far_before = checker.consteval.env[far].clone();
        assert_eq!(checker.consteval.comptime_depth, 0);
        let before = checker.values_before_a_loop();
        assert!(matches!(before, ValuesBeforeALoop::RunTime(_)));

        // The body: `written = 3`, and a `let` in the scope of the loop.
        checker
            .consteval
            .scope_values_mut(near)
            .insert(written, Value::Int(3));
        let body = checker.consteval.env.len() - 1;
        checker
            .consteval
            .scope_values_mut(body)
            .insert(in_body, Value::Int(4));
        checker.settle_values_after_a_loop(before, |_, _| {
            unreachable!("a run-time loop is not run when compiling")
        });

        let values = &checker.consteval.env;
        assert_eq!(values[far].get(far_local), Some(&Value::Int(7)));
        assert!(values[far].shares_every_shard_with(&far_before));
        assert_eq!(values[near].get(kept), Some(&Value::Int(1)));
        assert_eq!(values[near].get(written), None);
        assert_eq!(values[body].get(in_body), None);
    }

    /// The bounds of a run-time `for` loop are still read from the known values before the body's
    /// writes are forgotten: `n` is 2000 at loop entry even though the body reassigns `n`, so the
    /// loop has 2000 passes, too many to unroll for a register tensor.
    #[test]
    fn the_bounds_of_a_run_time_loop_come_from_the_known_values() {
        let machine =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/fleet/a100-40.vx"))
                .expect("the machine file can be read");
        let src = "fn known_bound(acc : &mut Tensor<f32, [32], Memory::REG>) on Topology::Device -> void {
  let mut n = 2000;
  for i in 0..n {
    n = 1;
    acc[i % 32] = 1.0;
  }
  return;
}";
        let diagnostics = diagnostics_of(&[&machine, src]);
        assert!(
            diagnostics
                .iter()
                .any(|d| d.contains("the loop of 'i' has 2000 passes")),
            "{diagnostics:#?}"
        );
    }

    /// A `let` in a run-time loop body that hides an outer known constant leaves the outer
    /// constant known after the loop.
    #[test]
    fn a_run_time_loop_body_that_shadows_a_known_value_keeps_the_outer_value() {
        let machine =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/fleet/a100-40.vx"))
                .expect("the machine file can be read");
        let src = "fn shadow_in_loop(acc : &mut Tensor<f32, [32], Memory::REG>) on Topology::Device -> void {
  let n = 2000;
  for k in 0..2 {
    let n = 1;
    let _u = k + n;
  }
  for i in 0..n {
    acc[i % 32] = 1.0;
  }
  return;
}";
        let diagnostics = diagnostics_of(&[&machine, src]);
        assert!(
            diagnostics
                .iter()
                .any(|d| d.contains("the loop of 'i' has 2000 passes")),
            "{diagnostics:#?}"
        );
    }

    /// Checking a generic function (which has its own loop) from inside a multi-pass loop body
    /// restores `declared_vars`, `declared_mut_vars` and `used_vars` cleanly
    /// across both passes.
    #[test]
    fn a_generic_call_with_a_loop_inside_a_multi_pass_loop_keeps_snapshots_in_step() {
        let src = "fn id<T>(v : T) -> T {
  let mut k = 0;
  while k < 1 {
    k = k + 1;
  }
  return v;
}
fn caller(c : bool) -> i32 {
  let unused_outer = 9;
  let mut only_read = 3;
  let a = 1;
  let b = 2;
  let mut r = &a;
  let mut acc = 0;
  while c {
    let local = id(acc);
    acc = acc + local + *r;
    r = &b;
  }
  return acc + only_read;
}";
        // Check the four caller tables directly right after the multi-pass `while` loop runs.
        let tokens = crate::lexer::Lexer::new(src).tokenize();
        let mut parsed = crate::parser::Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        let programs = vec![parsed.clone()];
        let env = GlobalAstEnv::build(&programs);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        // The checker reads the variable ID of each use, as for a whole program. The parameter
        // `c` gets the first ID.
        crate::syntax::locals::number_locals(&mut parsed.functions[1]);
        checker.locals = std::mem::take(&mut parsed.functions[1].locals);
        checker.push_scope();
        let c = crate::syntax::LocalId(0);
        checker.insert_local("c".into(), Type::Scalar(ElementType::Bool), c);
        let caller_body = &mut parsed.functions[1].body;
        // Statements 0..=6 are the six `let`s and the `while c` loop; stop before `return`.
        for stmt in &mut caller_body[..7] {
            checker.check_statement(stmt, &Type::Scalar(ElementType::I32), false);
        }
        assert!(
            checker
                .errors
                .inner
                .iter()
                .all(|d| d.level != crate::diagnostic::DiagnosticLevel::Error),
            "{:#?}",
            checker.errors.inner
        );

        let declared_vars: HashSet<&str> = checker
            .declared_vars
            .iter()
            .map(|(n, ..)| n.as_ref())
            .collect();
        for expected in ["unused_outer", "only_read", "a", "b", "r", "acc", "local"] {
            assert!(
                declared_vars.contains(expected),
                "missing `{expected}` in declared_vars: {declared_vars:?}"
            );
        }
        assert!(!declared_vars.contains("k") && !declared_vars.contains("v"));

        let declared_mut: HashSet<&str> = checker
            .declared_mut_vars
            .iter()
            .map(|(n, ..)| n.as_ref())
            .collect();
        for expected in ["only_read", "r", "acc"] {
            assert!(
                declared_mut.contains(expected),
                "missing `{expected}` in declared_mut_vars: {declared_mut:?}"
            );
        }
        assert!(!declared_mut.contains("k"));

        // Each name is one local of `caller`, so its ID is the one with its name.
        let used = |n: &str| {
            (checker.locals.iter().position(|l| l.name.as_ref() == n)).is_some_and(|i| {
                checker
                    .used_vars
                    .contains(&crate::syntax::LocalId(i as u32))
            })
        };
        for expected in ["c", "a", "b", "r", "acc", "local"] {
            assert!(used(expected), "missing `{expected}` in used_vars");
        }
        assert!(!used("unused_outer") && !used("only_read") && !used("k") && !used("v"));

        // End-to-end check through `check_function`: only `unused_outer` (W1001) and `only_read`
        // (W1004) warn, confirming the restored tables reach function-exit checks intact.
        let diagnostics = diagnostics_of(&[src]);
        assert_eq!(diagnostics.len(), 2, "{diagnostics:#?}");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.starts_with("Some(W1001)") && d.contains("unused_outer")),
            "{diagnostics:#?}"
        );
        assert!(
            diagnostics
                .iter()
                .any(|d| d.starts_with("Some(W1004)") && d.contains("only_read")),
            "{diagnostics:#?}"
        );
    }

    /// End-to-end check through `check_let_decl_stmt`: an inner block that shadows a literal
    /// `let` restores the outer number-literal default note and string-literal length after it
    /// closes.
    #[test]
    fn inner_literal_shadowing_restores_outer_literal_tables_end_to_end() {
        let src = "fn c_str_equals(_a : *const u8, _b : *const u8, _n : i64) -> bool {
  return true;
}
fn literal_note_after_shadow(c : bool, y : i64) -> i32 {
  let x = 0;
  if c {
    let x = 1;
    let _u = x;
  }
  return x + y;
}
fn string_compare_after_shadow(c : bool, other : *const u8) -> bool {
  let s = \"ab\";
  if c {
    let s = \"xyz\";
    let _u = s;
  }
  return s == other;
}";
        let tokens = crate::lexer::Lexer::new(src).tokenize();
        let mut checked = crate::parser::Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        let programs = vec![checked.clone()];
        let env = GlobalAstEnv::build(&programs);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        for f in &mut checked.functions {
            checker.check_function(f);
        }
        assert!(
            checker.errors.inner.iter().any(|d| d
                .message
                .contains("`x` is i32 because its `let` has no type and starts from a literal")),
            "{:#?}",
            checker.errors.inner
        );
        let errors: Vec<_> = checker
            .errors
            .inner
            .iter()
            .filter(|d| d.level == crate::diagnostic::DiagnosticLevel::Error)
            .collect();
        assert_eq!(errors.len(), 1, "{:#?}", checker.errors.inner);
        let ret_expr = match checked.functions[2].body.last() {
            Some(Statement::Return(r)) => r.expr.as_ref().expect("return has expression"),
            other => panic!("expected return statement, got {other:?}"),
        };
        match ret_expr {
            Expr::FunctionCall(call) => {
                assert_eq!(call.name.as_ref(), "c_str_equals");
                assert_eq!(call.args.len(), 3);
                match &call.args[2] {
                    Expr::Number(n) => assert_eq!(
                        n.value.as_ref(),
                        "3",
                        "outer `s` has length 2, so bound must be 3 (not inner 4)"
                    ),
                    other => panic!("expected bound number, got {other:?}"),
                }
            }
            other => panic!("expected `s == other` to rewrite to `c_str_equals`, got {other:?}"),
        }
    }

    /// Checks `src` and gives the program after the check, with the code and message of each
    /// diagnostic.
    fn check_program(src: &str) -> (crate::syntax::Program, Vec<String>) {
        check_modules(&[src])
    }

    fn has_e3033(diagnostics: &[String]) -> bool {
        diagnostics.iter().any(|d| d.starts_with("Some(E3033)"))
    }

    /// The last statement of the first function is `return 5` after the check folded it.
    fn assert_returns_five(checked: &crate::syntax::Program) {
        match checked.functions[0].body.last() {
            Some(Statement::Return(r)) => match r.expr.as_ref() {
                Some(Expr::Number(n)) => assert_eq!(n.value.as_ref(), "5"),
                other => panic!("expected `comptime {{ n }}` to fold to 5, got {other:?}"),
            },
            other => panic!("expected a return statement, got {other:?}"),
        }
    }

    /// `let n = v` hides the outer `let n = 5`. A loop with its own `let n = 1` after it must not
    /// make the outer 5 show through, so `comptime { n }` cannot be evaluated.
    #[test]
    fn an_unknown_inner_let_hides_an_outer_constant_after_a_loop() {
        let src = "fn f(v : i32) -> i32 {
  let n = 5;
  if v > 0 {
    let n = v;
    for i in 0..2 { let n = 1; let _u = i + n; }
    return comptime { n };
  }
  return n;
}
fn main() -> i32 { return f(9); }";
        let (_, diagnostics) = check_program(src);
        assert!(has_e3033(&diagnostics), "{diagnostics:#?}");
    }

    /// The inner `let n = v` ends with its block. After the block, `comptime { n }` reads the
    /// outer `n` and gives 5.
    #[test]
    fn an_outer_constant_is_known_again_after_the_block_that_hides_it() {
        let src = "fn f(v : i32) -> i32 {
  let n = 5;
  if v > 0 {
    let n = v;
    for i in 0..2 { let n = 1; let _u = i + n; }
    let _r = n;
  }
  return comptime { n };
}";
        let (checked, diagnostics) = check_program(src);
        assert!(diagnostics.is_empty(), "{diagnostics:#?}");
        assert_returns_five(&checked);
    }

    /// `let n = v` in the same scope as `let n = 5` replaces it, so `n` is not known.
    #[test]
    fn an_unknown_let_in_the_same_scope_hides_an_earlier_constant() {
        let src = "fn f(v : i32) -> i32 {
  let n = 5;
  let n = v;
  return comptime { n };
}";
        let (_, diagnostics) = check_program(src);
        assert!(has_e3033(&diagnostics), "{diagnostics:#?}");
    }

    /// `n = 10` writes the inner `n`. The outer `n` keeps the value 5.
    #[test]
    fn an_assignment_to_an_inner_variable_keeps_the_outer_constant() {
        let src = "fn f(v : i32) -> i32 {
  let n = 5;
  if v > 0 {
    let mut n = v;
    n = 10;
    let _r = n;
  }
  assert(comptime { n } == 5);
  return comptime { n };
}";
        let (checked, diagnostics) = check_program(src);
        assert!(diagnostics.is_empty(), "{diagnostics:#?}");
        assert_returns_five(&checked);
    }

    /// A scope declares `n` with no known value, inside a scope where `n` is 5. Each way to read
    /// the known values finds no value for `n`.
    #[test]
    fn the_known_values_skip_an_outer_constant_behind_an_unknown_variable() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let i32_type = (
            Type::Scalar(ElementType::I32),
            crate::syntax::types::Topology::Current,
        );
        checker.push_scope();
        let outer = checker.scopes.len() - 1;
        let outer_n = checker.new_local("n", crate::syntax::LocalKind::Let);
        let use_of = |local| IdentifierExpr {
            local: Some(local),
            name: "n".into(),
            span: Span::default(),
        };
        Rc::make_mut(&mut checker.scopes[outer]).insert(
            "n".into(),
            crate::hir::env::ScopeVar {
                ty: i32_type.clone(),
                local: outer_n,
                hides: Vec::new(),
            },
        );
        checker
            .consteval
            .scope_values_mut(outer)
            .insert(outer_n, Value::Int(5));
        assert_eq!(checker.const_value_of(&use_of(outer_n)), Some(5));

        // `let n = v`: the name is in the scope, with no compile-time value.
        checker.push_scope();
        let inner = checker.scopes.len() - 1;
        let inner_n = checker.new_local("n", crate::syntax::LocalKind::Let);
        Rc::make_mut(&mut checker.scopes[inner]).insert(
            "n".into(),
            crate::hir::env::ScopeVar {
                ty: i32_type,
                local: inner_n,
                hides: Vec::new(),
            },
        );

        let n = Expr::Identifier(IdentifierExpr {
            local: Some(inner_n),
            name: "n".into(),
            span: Span::default(),
        });
        assert!(checker.consteval_values_for(&n).is_empty());
        assert_eq!(checker.eval_with_known_values(&n), None);
        assert!(!checker.consteval_snapshot().contains_key("n"));
        assert!(!checker.consteval_scopes().contains_key("n"));
        assert_eq!(checker.consteval_scope_of(&use_of(inner_n)), None);
        assert_eq!(
            checker.consteval_scope_of(&use_of(outer_n)),
            Some((outer, outer_n)),
            "the hidden `n` keeps its value"
        );
        assert_eq!(checker.const_value_of(&use_of(inner_n)), None);
        assert_eq!(checker.const_value_of(&use_of(outer_n)), Some(5));
        // A `&mut` of the hidden `n` ends its value. A lookup by name would find the inner one.
        checker.consteval_forget(&use_of(outer_n));
        assert_eq!(checker.consteval_scope_of(&use_of(outer_n)), None);
    }

    /// A checker with `let n : i32 = ..; let n : i64 = ..;` in one scope, inside a scope with
    /// `let m : bool`. It gives the locals of the two `n` and the local of `m`.
    fn a_checker_with_a_hidden_n<'a>(
        env: &'a GlobalAstEnv<'a>,
        worker: &'a mut crate::session::LocalWorkerState,
    ) -> (
        TypeChecker<'a>,
        crate::syntax::LocalId,
        crate::syntax::LocalId,
        crate::syntax::LocalId,
    ) {
        let mut checker = TypeChecker::new(env, worker);
        let current = crate::syntax::types::Topology::Current;
        checker.push_scope();
        let m = checker.new_local("m", crate::syntax::LocalKind::Let);
        let outer = checker.scopes.len() - 1;
        Rc::make_mut(&mut checker.scopes[outer]).insert(
            "m".into(),
            crate::hir::env::ScopeVar {
                ty: (Type::Scalar(ElementType::Bool), current.clone()),
                local: m,
                hides: Vec::new(),
            },
        );
        checker.push_scope();
        let first = checker.new_local("n", crate::syntax::LocalKind::Let);
        let second = checker.new_local("n", crate::syntax::LocalKind::Let);
        let inner = checker.scopes.len() - 1;
        Rc::make_mut(&mut checker.scopes[inner]).insert(
            "n".into(),
            crate::hir::env::ScopeVar {
                ty: (Type::Scalar(ElementType::I64), current.clone()),
                local: second,
                hides: vec![(first, (Type::Scalar(ElementType::I32), current))],
            },
        );
        (checker, first, second, m)
    }

    fn use_of(name: &str, local: Option<crate::syntax::LocalId>) -> IdentifierExpr {
        IdentifierExpr {
            local,
            name: name.into(),
            span: Span::default(),
        }
    }

    /// A use with a local finds that local, also the hidden `n`. A use with no local names no
    /// variable, so it finds nothing.
    #[test]
    fn a_use_finds_the_variable_of_its_local() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let (checker, first, second, m) = a_checker_with_a_hidden_n(&env, &mut worker);
        let type_of = |id: IdentifierExpr| checker.lookup_local(&id).map(|(t, _)| t.clone());
        let i32_type = Some(Type::Scalar(ElementType::I32));
        let i64_type = Some(Type::Scalar(ElementType::I64));
        assert_eq!(type_of(use_of("n", Some(first))), i32_type);
        assert_eq!(type_of(use_of("n", Some(second))), i64_type);
        assert_eq!(
            type_of(use_of("m", Some(m))),
            Some(Type::Scalar(ElementType::Bool))
        );
        assert_eq!(type_of(use_of("k", None)), None);
        assert_eq!(checker.local_of_use(&use_of("n", Some(first))), Some(first));
        assert_eq!(checker.local_of_use(&use_of("k", None)), None);
        // With the index of its scope, which tells whether a closure captures it.
        let at = |id| (checker.local_with_depth(&id)).map(|(l, ty, d)| (l, ty.clone(), d));
        let inner = checker.scopes.len() - 1;
        assert_eq!(
            at(use_of("n", Some(first))),
            Some((first, Type::Scalar(ElementType::I32), inner))
        );
        assert_eq!(at(use_of("k", None)), None);
        assert_eq!(
            at(use_of("m", Some(m))),
            Some((m, Type::Scalar(ElementType::Bool), inner - 1))
        );
        assert_eq!(at(use_of("n", Some(m))), None);
        assert_eq!(
            checker.var_of_use(&use_of("n", Some(first))).local,
            Some(first)
        );
    }

    /// A use with no local while a variable of its name is in scope is a bug in the pass that
    /// made the use, so the compiler stops.
    #[test]
    #[should_panic(expected = "the use of `n` has no variable ID")]
    fn a_use_with_no_local_of_a_variable_stops_the_compiler() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let (checker, ..) = a_checker_with_a_hidden_n(&env, &mut worker);
        checker.lookup_local(&use_of("n", None));
    }

    /// `let mut n = ..; let n = ..;` in one scope. The hidden `n` stays `mut`, and the later `n`
    /// is not.
    #[test]
    fn a_hidden_variable_keeps_its_mut() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let (mut checker, first, second, _) = a_checker_with_a_hidden_n(&env, &mut worker);
        checker.set_mutable(first, true);
        checker.set_mutable(second, false);
        assert!(checker.is_mutable_use(&use_of("n", Some(first))));
        assert!(checker.is_mutable_local(first));
        assert!(!checker.is_mutable_use(&use_of("n", Some(second))));
        assert!(!checker.is_mutable_local(second));
    }

    /// A `match` on a reference binds `n`, and a later `let n = ..;` in the same scope hides it.
    /// The hidden `n` keeps its mark, and the later `n` gets none.
    #[test]
    fn a_hidden_variable_stays_bound_behind_a_reference() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let i32_ty = Type::Scalar(ElementType::I32);
        checker.push_scope();
        let first = checker.new_local("n", crate::syntax::LocalKind::Let);
        checker.insert_local("n".into(), i32_ty.clone(), first);
        Rc::make_mut(&mut checker.borrow.bound_behind_ref).insert(first);
        let second = checker.new_local("n", crate::syntax::LocalKind::Let);
        checker.insert_local("n".into(), i32_ty.clone(), second);
        assert!(checker.is_bound_behind_ref(&use_of("n", Some(first))));
        assert!(!checker.is_bound_behind_ref(&use_of("n", Some(second))));
        // A second check of a binder, as in a loop body, starts its variable with no mark.
        Rc::make_mut(&mut checker.borrow.bound_behind_ref).insert(second);
        checker.insert_local("n".into(), i32_ty, second);
        assert!(!checker.is_bound_behind_ref(&use_of("n", Some(second))));
    }

    /// `n` is moved, and a later `let n = ..;` in the same scope hides it. The move of the hidden
    /// `n` keeps its mark, and the later `n` is not moved.
    #[test]
    fn a_hidden_variable_keeps_its_move() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let i32_ty = Type::Scalar(ElementType::I32);
        checker.push_scope();
        let first = checker.new_local("n", crate::syntax::LocalKind::Let);
        checker.insert_local("n".into(), i32_ty.clone(), first);
        let first_use = use_of("n", Some(first));
        checker.mark_used_keep_drop(&first_use);
        let second = checker.new_local("n", crate::syntax::LocalKind::Let);
        checker.insert_local("n".into(), i32_ty.clone(), second);
        let second_use = use_of("n", Some(second));
        assert!(checker
            .borrow
            .moved_vars
            .contains(&(first, "n".to_string())));
        assert!(checker.is_moved_use(&first_use));
        assert!(!checker.is_moved_use(&second_use));
        // A second check of a binder, as in a loop body, starts its variable with no moves.
        checker.mark_used_keep_drop(&second_use);
        assert!(checker.is_moved_use(&second_use));
        checker.insert_local("n".into(), i32_ty, second);
        assert!(!checker.is_moved_use(&second_use));
        // A new value for the hidden `n` ends only its own move.
        checker.mark_used_keep_drop(&second_use);
        checker.unconsume(&first_use);
        assert!(!checker.is_moved_use(&first_use));
        assert!(checker.is_moved_use(&second_use));
        // A mark through the ID of the hidden `n` marks only that `n`.
        checker.unconsume(&second_use);
        checker.mark_used_keep_drop(&first_use);
        assert!(checker.is_moved_use(&first_use));
        assert!(!checker.is_moved_use(&second_use));
    }

    /// `let p : *const i32 = ..; let p = 0;` in one scope. The pointer value of the hidden `p`
    /// comes from its own type, not from the type of the later `p`.
    #[test]
    fn a_hidden_pointer_gets_its_pointer_value() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let i32_ty = Type::Scalar(ElementType::I32);
        checker.push_scope();
        let first = checker.new_local("p", crate::syntax::LocalKind::Let);
        let pointer = Type::Pointer(Box::new(i32_ty.clone()), None, false);
        checker.insert_local("p".into(), pointer, first);
        let later = checker.new_local("p", crate::syntax::LocalKind::Let);
        checker.insert_local("p".into(), i32_ty, later);
        let zero = Expr::Number(NumberExpr::new("0".into(), None, Span::default()));
        assert!(checker
            .pointer_value_for(&use_of("p", Some(first)), &zero)
            .is_some());
        assert!(checker
            .pointer_value_for(&use_of("p", Some(later)), &zero)
            .is_none());
    }

    /// `let p : *const i32 = ..; let p = 0;` in one scope. The hidden `p` is a pointer, so a
    /// store through it reaches memory that the function does not own. The later `p` is a
    /// number. A name with no ID names no variable.
    #[test]
    fn a_hidden_pointer_is_a_reference_by_its_id() {
        use crate::hir::borrow_cx::BorrowedVar;
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let i32_ty = Type::Scalar(ElementType::I32);
        checker.push_scope();
        let first = checker.new_local("p", crate::syntax::LocalKind::Let);
        let pointer = Type::Pointer(Box::new(i32_ty.clone()), None, false);
        checker.insert_local("p".into(), pointer, first);
        let later = checker.new_local("p", crate::syntax::LocalKind::Let);
        checker.insert_local("p".into(), i32_ty, later);
        let var = |local| BorrowedVar {
            name: "p".into(),
            local,
        };
        assert!(checker.is_reference_var(&var(Some(first))));
        assert!(!checker.is_reference_var(&var(Some(later))));
        assert!(!checker.is_reference_var(&var(None)));
    }

    /// A parameter `p`, and `let p = ..;` in the same scope that hides it. The name finds the
    /// later `p`, which has no entries. The hidden parameter keeps its entries by its ID.
    #[test]
    fn a_hidden_parameter_keeps_its_borrow_entries() {
        use crate::hir::env::RefProvenance;
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let i32_ty = Type::Scalar(ElementType::I32);
        let set_all = |checker: &mut TypeChecker<'_>, local| {
            checker.set_ref_provenance_of(local, Some(RefProvenance::External));
            checker.set_store_target_of(local, Some(RefProvenance::External));
            checker.set_foreign_view(local, Some(None));
        };
        checker.push_scope();
        let param = checker.new_local("p", crate::syntax::LocalKind::Param);
        checker.insert_local("p".into(), i32_ty.clone(), param);
        checker.record_param(param, i32_ty.clone());
        set_all(&mut checker, param);
        let later = checker.new_local("p", crate::syntax::LocalKind::Let);
        checker.insert_local("p".into(), i32_ty.clone(), later);
        assert_eq!(
            checker.current_param_use(&use_of("p", Some(param))),
            Some(&i32_ty)
        );
        assert_eq!(checker.current_param_use(&use_of("p", Some(later))), None);
        assert_eq!(
            checker.binding_ref_provenance_of_use(&use_of("p", Some(later))),
            None
        );
        assert_eq!(
            checker.binding_ref_provenance_of_use(&use_of("p", Some(param))),
            Some(RefProvenance::External)
        );
        assert_eq!(
            checker.binding_store_target_of_use(&use_of("p", Some(later))),
            None
        );
        assert_eq!(
            checker.binding_store_target_of_use(&use_of("p", Some(param))),
            Some(RefProvenance::External)
        );
        assert!(!checker.is_foreign_view_use(&use_of("p", Some(later))));
        assert!(checker.is_foreign_view_use(&use_of("p", Some(param))));
        let b = &checker.borrow;
        assert!(b.current_params.contains_key(&param));
        assert!(b.ref_provenance.contains_key(&param));
        assert!(b.store_targets.contains_key(&param));
        assert!(b.foreign_views.contains_key(&param));
        // A second check of a binder, as in a loop body, starts its variable with no entries.
        set_all(&mut checker, later);
        assert!(checker.is_foreign_view_use(&use_of("p", Some(later))));
        checker.insert_local("p".into(), i32_ty, later);
        assert_eq!(
            checker.binding_ref_provenance_of_use(&use_of("p", Some(later))),
            None
        );
        assert_eq!(
            checker.binding_store_target_of_use(&use_of("p", Some(later))),
            None
        );
        assert!(!checker.is_foreign_view_use(&use_of("p", Some(later))));
    }

    /// A use of `n` that holds the local of `m` names a local that no scope declares as `n`.
    #[test]
    #[should_panic(expected = "which no open scope declares")]
    fn a_use_with_a_local_that_no_scope_declares_stops_the_compiler() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let (checker, _, _, m) = a_checker_with_a_hidden_n(&env, &mut worker);
        let _ = checker.lookup_local(&use_of("n", Some(m)));
    }

    /// `let n = 5; let n = 6;` in one scope. The name reads the second `n`. A use that holds the
    /// ID of the first `n`, as the compiler writes for a hidden variable, reads 5.
    #[test]
    fn a_hidden_variable_keeps_its_value_under_its_id() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.push_scope();
        let scope = checker.scopes.len() - 1;
        let first = checker.new_local("n", crate::syntax::LocalKind::Let);
        let second = checker.new_local("n", crate::syntax::LocalKind::Let);
        Rc::make_mut(&mut checker.scopes[scope]).insert(
            "n".into(),
            crate::hir::env::ScopeVar {
                ty: (
                    Type::Scalar(ElementType::I32),
                    crate::syntax::types::Topology::Current,
                ),
                local: second,
                hides: vec![(
                    first,
                    (
                        Type::Scalar(ElementType::I32),
                        crate::syntax::types::Topology::Current,
                    ),
                )],
            },
        );
        let values = checker.consteval.scope_values_mut(scope);
        values.insert(first, Value::Int(5));
        values.insert(second, Value::Int(6));

        let use_of = |local| IdentifierExpr {
            local,
            name: "n".into(),
            span: Span::default(),
        };
        assert_eq!(
            checker.known_value_of(&use_of(Some(second))),
            Some(&Value::Int(6))
        );
        assert_eq!(
            checker.known_value_of(&use_of(Some(first))),
            Some(&Value::Int(5))
        );
        assert_eq!(checker.consteval_snapshot().get("n"), Some(&Value::Int(6)));
    }

    /// In `for i in 0..i`, the end of the range is the outer `i`, which is 4. The loop variable
    /// hides the outer `i` only in the body, so the loop has the known bounds 0 and 4 and unrolls.
    #[test]
    fn the_end_of_a_range_can_name_an_outer_variable_with_the_name_of_the_loop_variable() {
        let machine =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/fleet/a100-40.vx"))
                .expect("the machine file can be read");
        let src = "fn test(acc : &mut Tensor<f32, [32], Memory::REG>) on Topology::Device -> void {
  let i = 4;
  for i in 0..i {
    for k in 0..2 { let i = 1; let _u = i + k; }
    acc[i] = 1.0;
  }
  return;
}";
        let (checked, diagnostics) = check_modules(&[&machine, src]);
        assert!(diagnostics.is_empty(), "{diagnostics:#?}");
        match &checked.functions[0].body[1] {
            Statement::ForLoop(f) => assert_eq!(f.unroll, Some((0, 4))),
            other => panic!("expected the `for` loop, got {other:?}"),
        }
    }

    /// In the body of `for i in 0..i`, the name `i` is the loop variable, which has no known
    /// value. So `comptime { i }` cannot use the outer `i`, which is 4.
    #[test]
    fn the_loop_variable_hides_an_outer_constant_in_the_body() {
        let src = "fn f() -> i32 {
  let i = 4;
  for i in 0..i {
    return comptime { i };
  }
  return 0;
}";
        let (_, diagnostics) = check_program(src);
        assert!(has_e3033(&diagnostics), "{diagnostics:#?}");
    }

    /// In a `comptime` block, `for i in 0..i` runs from 0 to the outer `i`, which is 4. So the
    /// checker knows that `s` is 0 + 1 + 2 + 3 = 6 after the loop, and it can decide
    /// `if comptime s == 6`. After the loop, `i` is the outer `i` again, so the block gives 10.
    #[test]
    fn a_comptime_loop_reads_an_outer_variable_with_the_name_of_the_loop_variable() {
        let src = "fn f() -> i32 {
  return comptime {
    let i = 4;
    let mut s = 0;
    for i in 0..i { s = s + i; }
    let t = if comptime s == 6 { s } else { 0 };
    i + t
  };
}";
        let (checked, diagnostics) = check_program(src);
        assert!(diagnostics.is_empty(), "{diagnostics:#?}");
        match checked.functions[0].body.last() {
            Some(Statement::Return(r)) => match r.expr.as_ref() {
                Some(Expr::Number(n)) => assert_eq!(n.value.as_ref(), "10"),
                other => panic!("expected the `comptime` block to fold to 10, got {other:?}"),
            },
            other => panic!("expected a return statement, got {other:?}"),
        }
    }

    /// Leaving a scope whose variable drops through a generic `Drop` implementation can check that
    /// `drop` function while `pop_scope` is running. Every per-scope table must already be popped
    /// so the nested `check_function` sees them in step with `scopes`.
    #[test]
    fn a_generic_drop_checked_at_scope_exit_keeps_the_scope_tables_in_step() {
        let src = "struct Boxed<T> { v : T, }
impl<T> Drop for Boxed<T> {
  fn drop(self : &mut Boxed<T>) -> void {
    return;
  }
}
enum Wrap<T> { One(T), Empty }
fn f() -> i32 {
  let x = match make() {
    Wrap<Boxed<i32>>::One(b) => { 1 },
    Wrap<Boxed<i32>>::Empty => { 0 },
  } + 1;
  return x;
}
fn make() -> Wrap<Boxed<i32>> {
  return Wrap<Boxed<i32>>::Empty;
}";
        let (_, diagnostics) = check_program(src);
        assert!(diagnostics.is_empty(), "{diagnostics:#?}");
    }

    /// A write to the first `x` through a use that holds its ID, after a later `let` hides it.
    /// `r` borrows that `x`, so the write is an error (E4009). The name `x` finds the second
    /// `x`, which nothing borrows.
    #[test]
    fn a_write_to_a_hidden_variable_sees_the_borrow_of_that_variable() {
        let src = "fn f() -> i32 {
  let mut x = 1;
  let r = &x;
  let mut x = 2;
  x = 3;
  return *r + x;
}";
        let tokens = crate::lexer::Lexer::new(src).tokenize();
        let mut program = crate::parser::Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        let programs = vec![program.clone()];
        let env = GlobalAstEnv::build(&programs);
        let f = &mut program.functions[0];
        crate::syntax::locals::number_locals(f);
        let Statement::LetDecl(first) = &f.body[0] else {
            panic!("the first statement is `let mut x = 1`");
        };
        let hidden = first.local;
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.locals = std::mem::take(&mut f.locals);
        checker.push_scope();
        // The function uses `r` after the write, at its `return`.
        checker
            .borrow
            .enter_block(TypeChecker::block_uses(&f.body, None));
        for (i, stmt) in f.body[..3].iter_mut().enumerate() {
            checker.borrow.set_stmt(i);
            checker.check_statement(stmt, &Type::Scalar(ElementType::I32), false);
        }
        // The fourth statement is `x = 3`, with a use that holds the ID of the first `x`.
        checker.borrow.set_stmt(3);
        let write = Expr::Identifier(use_of("x", hidden));
        checker.check_assign_while_borrowed(&write, &[], true);
        let errors = &checker.errors.inner;
        let refused = errors
            .iter()
            .filter(|d| d.code == Some(crate::diagnostic::DiagnosticCode::E4009))
            .count();
        assert_eq!(refused, 1, "{errors:#?}");
    }

    /// A `comptime` lambda `step`, then a later `let step = 5` that hides it. A call through
    /// the ID of the first `step` runs the body of the lambda. The name `step` finds the
    /// second `step`, which is a number, not a closure.
    #[test]
    fn a_call_of_a_hidden_closure_finds_its_body_by_id() {
        let src = "fn f() -> i64 {
  let step = |v : i64| comptime { v + 1i64 };
  let step = 5i64;
  return step;
}";
        let tokens = crate::lexer::Lexer::new(src).tokenize();
        let mut program = crate::parser::Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        let programs = vec![program.clone()];
        let env = GlobalAstEnv::build(&programs);
        let f = &mut program.functions[0];
        crate::syntax::locals::number_locals(f);
        let (Statement::LetDecl(first), Statement::LetDecl(second)) = (&f.body[0], &f.body[1])
        else {
            panic!("the first two statements are the two `let`s of `step`");
        };
        let (closure, number) = (first.local, second.local);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.locals = std::mem::take(&mut f.locals);
        checker.push_scope();
        checker
            .borrow
            .enter_block(TypeChecker::block_uses(&f.body, None));
        for (i, stmt) in f.body[..2].iter_mut().enumerate() {
            checker.borrow.set_stmt(i);
            checker.check_statement(stmt, &Type::Scalar(ElementType::I64), false);
        }
        assert!(
            checker.errors.inner.is_empty(),
            "{:#?}",
            checker.errors.inner
        );
        let body = checker.closure_call_body(&use_of("step", closure));
        assert!(body.is_some_and(|func| TypeChecker::is_closure_body(func.name.as_ref())));
        assert!(checker.closure_call_body(&use_of("step", number)).is_none());
        // A call with no ID calls a function `step`, and no function has that name.
        assert!(checker.closure_call_body(&use_of("step", None)).is_none());
    }
}

/// Facts that name two variables of one name: the local 0, and the local 1 that hides it.
#[cfg(test)]
mod facts_of_two_variables_of_one_name {
    use super::*;
    use crate::syntax::LocalId;

    fn int() -> Type {
        Type::Scalar(ElementType::I32)
    }

    /// The checker with two variables `name`, and the facts `fact(0)` and `fact(1)`.
    fn with_two(name: &str, fact: fn(u32) -> Expr, test: impl FnOnce(&mut TypeChecker<'_>)) {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.insert_local(name.into(), int(), LocalId(0));
        checker.push_scope();
        checker.insert_local(name.into(), int(), LocalId(1));
        checker.add_fact(fact(0));
        checker.add_fact(fact(1));
        test(&mut checker);
    }

    fn with_two_xs(test: impl FnOnce(&mut TypeChecker<'_>)) {
        with_two("x", |local| positive(x(local)), test);
    }

    fn named(name: &str, local: u32) -> Expr {
        Expr::Identifier(IdentifierExpr {
            name: name.into(),
            span: Span::default(),
            local: Some(LocalId(local)),
        })
    }

    fn x(local: u32) -> Expr {
        named("x", local)
    }

    fn var(name: &str, local: u32) -> hir::prover::Var {
        hir::prover::Var {
            name: name.into(),
            local: Some(LocalId(local)),
        }
    }

    fn number(n: i64, ty: ElementType) -> Expr {
        Expr::Number(NumberExpr::new(n.to_string(), Some(ty), Span::default()))
    }

    fn compare(lhs: Expr, op: RelationalOp, rhs: Expr) -> Expr {
        Expr::RelationalOp(RelationalOpExpr {
            lhs: Box::new(lhs),
            op,
            rhs: Box::new(rhs),
            span: Span::default(),
            operand_ty: Some(ElementType::I32),
        })
    }

    fn positive(e: Expr) -> Expr {
        compare(e, RelationalOp::Gt, number(0, ElementType::I32))
    }

    /// `a[0]` of the local `local`.
    fn first_of_a(local: u32) -> Expr {
        let zero = number(0, ElementType::USize);
        Expr::IndexAccess(IndexAccessExpr::new(
            Box::new(named("a", local)),
            Box::new(zero),
            Span::default(),
        ))
    }

    fn names(checker: &TypeChecker<'_>, local: u32) -> Vec<bool> {
        (checker.consteval.constraints.iter())
            .map(|fact| fact.mentions_var(&var("x", local)))
            .collect()
    }

    #[test]
    fn an_assignment_renames_the_facts_of_its_own_variable() {
        with_two_xs(|checker| {
            checker.name_the_old_value(&x(1), &int());
            assert_eq!(names(checker, 0), [true, false]);
            assert_eq!(names(checker, 1), [false, false]);
        });
    }

    #[test]
    fn the_end_of_a_scope_ends_the_facts_of_its_own_variables() {
        with_two_xs(|checker| {
            checker.pop_scope();
            assert_eq!(names(checker, 0), [true, false]);
            assert_eq!(names(checker, 1), [false, false]);
            assert!(checker.prove_quietly(&positive(x(0))));
        });
    }

    #[test]
    fn the_end_of_a_loop_renames_its_own_variable() {
        with_two_xs(|checker| {
            let lp = InvariantLoop {
                invariants: Vec::new(),
                scope: 0,
                next: None,
                pass_bases: Vec::new(),
                exit_facts: vec![positive(x(0)), positive(x(1))],
                lost_at: vec![None, None],
                breaks: false,
            };
            let exit = Expr::Identifier(IdentifierExpr::new("$exit_0".into(), Span::default()));
            checker.add_facts_after_a_loop(&lp, &[(var("x", 1), exit)]);
            assert_eq!(names(checker, 0), [true, false, true, false]);
            assert_eq!(names(checker, 1), [false, true, false, false]);
        });
    }

    #[test]
    fn a_copy_of_a_struct_copies_the_facts_of_its_own_variable() {
        with_two_xs(|checker| {
            checker.insert_local("s".into(), int(), LocalId(2));
            checker.copy_the_facts_of_a_struct(&var("x", 1), &"s".into());
            let copies = (checker.consteval.constraints.iter())
                .filter(|fact| fact.mentions_var(&var("s", 2)))
                .count();
            assert_eq!(copies, 1);
        });
    }

    #[test]
    fn a_write_to_a_tensor_copies_the_facts_of_its_own_tensor() {
        let fact = |local| {
            compare(
                first_of_a(local),
                RelationalOp::Eq,
                number(5, ElementType::I32),
            )
        };
        with_two("a", fact, |checker| {
            // `a[1] = a[0] + 1` for the local 1: its facts get a copy about `$tensor_0`.
            let value = Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(first_of_a(1)),
                op: BinaryOp::Add,
                rhs: Box::new(number(1, ElementType::I32)),
                span: Span::default(),
                operand_ty: Some(ElementType::I32),
            });
            let index = [number(1, ElementType::USize)];
            let a = IdentifierExpr {
                local: Some(LocalId(1)),
                name: "a".into(),
                span: Span::default(),
            };
            checker.keep_facts_over_a_write_to(&a, &index, &int(), &value, true, false);
            let copies = (checker.consteval.constraints.iter())
                .filter(|fact| fact.mentions("$tensor_0"))
                .count();
            assert_eq!(copies, 1);
        });
    }

    /// A write through the hidden `a` ends the facts about the memory behind that `a`. The name
    /// `a` finds the other `a`, whose facts stay.
    #[test]
    fn a_change_behind_a_hidden_variable_ends_its_own_facts() {
        let fact = |local| {
            compare(
                first_of_a(local),
                RelationalOp::Eq,
                number(5, ElementType::I32),
            )
        };
        with_two("a", fact, |checker| {
            let hidden = IdentifierExpr {
                local: Some(LocalId(0)),
                name: "a".into(),
                span: Span::default(),
            };
            checker.note_a_change_behind(&hidden);
            let kept = |local| {
                (checker.consteval.constraints.iter()).any(|f| f.mentions_var(&var("a", local)))
            };
            assert!(!kept(0), "the facts behind the hidden `a` end");
            assert!(kept(1), "the facts behind the other `a` stay");
        });
    }
}
