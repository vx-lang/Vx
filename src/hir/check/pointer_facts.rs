//===- pointer_facts.rs - Vx Compiler --------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The raw-pointer facts of a body, and the proof of a pointer `requires` at a call. A pointer
// value is a base and an offset in elements. A fact says that a range of elements at a base is
// in one live allocation (`Valid`), holds values (`Init`), or shares no byte with another range
// (`Apart`). docs/discussions/raw_pointer_facts.md has the design.
//
// Each event that can free memory ends each fact about memory that the body does not name: a
// call with an argument that can free memory, an assignment that drops a value, the drop of a
// local, an `mlir!` block with such an input or a clobber, and a `spawn`. No callee is known to
// keep memory alive yet, so a call that gets a raw pointer is such an event. A call that can free
// memory only through owners, locals that own only memory that the body made, is no event. Each
// ended fact keeps the place and the reason of its event, for the note of E8006. Before a loop
// body, a scan of the body finds its first event, which ends the facts for each pass. After a
// loop, the facts are those that hold at each place where the loop ends.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::hir::check::raw::expr_mentions;
use crate::hir::prover::Var;
use std::collections::HashMap;
use std::rc::Rc;

/// Where the memory of a base is.
#[derive(Clone, Debug, PartialEq)]
enum Memory {
    /// The storage of the local variable `var`. `drops` is true when its type has a drop.
    Local { var: Var, drops: bool },
    /// The elements of the tensor or the `Vec` in the local variable `var`, which the variable
    /// does not hold in its own storage. An event that can free memory can free them.
    Elements { var: Var },
    /// Memory that the body does not name.
    Other,
    /// Memory that lives as long as the program, as the bytes of a string literal. No event
    /// ends a fact about it.
    Static,
}

impl Memory {
    /// Whether this is memory of the local variable `var`: its storage or its elements.
    fn is_of(&self, var: &Var) -> bool {
        matches!(self, Memory::Local { var: v, .. } | Memory::Elements { var: v } if v == var)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Valid,
    Init,
}

/// `Valid` or `Init` for the elements `lo` to `hi - 1` at `base`. Each end is a sum of terms, as
/// an offset is, so that the prover adds them with no wrap.
#[derive(Clone, Debug)]
struct Range {
    id: usize,
    kind: Kind,
    base: usize,
    lo: Vec<Expr>,
    hi: Vec<Expr>,
    /// Whether the checker made this `Init` fact from two others. A later `Init` fact that
    /// touches it grows it in place. The other facts stay, so that the end of an `if` keeps them
    /// when the other branch has them.
    merged: bool,
    /// Whether the program can write the memory. Only a `valid` clause about a `*mut` pointer
    /// reads it. A string literal is in read-only memory. A clause about a `*const` pointer and a
    /// pointer made from `&x` do not give the right to write.
    writable: bool,
}

/// The `len` elements from `lo` at each of two bases share no byte.
#[derive(Clone, Debug)]
struct Apart {
    id: usize,
    first: (usize, Vec<Expr>),
    second: (usize, Vec<Expr>),
    len: Expr,
}

/// A fact that an event ended, with the place and the reason of the event, for the note of
/// E8006.
#[derive(Clone, Debug)]
struct Ended {
    range: Range,
    at: Span,
    why: String,
}

/// A call as the program wrote it, before the check can turn it into another call, such as a
/// method call into a call of its function.
pub(crate) struct WrittenCall {
    /// The name of the function or the method.
    name: Option<crate::symbol::Symbol>,
    /// For a call of a local variable, such as a closure: whether its value can free memory.
    local_can_free: Option<bool>,
    at: Span,
}

/// The facts at the `break`s of a loop that the checker is in.
#[derive(Clone)]
pub(crate) struct LoopExit {
    /// The number of scopes outside the loop body.
    depth: usize,
    at_break: Option<PointerFacts>,
}

/// The raw-pointer state of the code around a body that starts with none of it: a closure body, a
/// task body or the body of another function. It also holds the invariants of the loops around
/// the body, which a `continue` in the body does not reach.
pub(crate) struct OuterPointerState(
    PointerFacts,
    Vec<LoopExit>,
    Vec<String>,
    Rc<PointerFunction>,
    Vec<crate::hir::stmt::InvariantLoop>,
);

/// The function whose body the checker checks.
#[derive(Clone, Default)]
pub(crate) struct PointerFunction {
    /// How a message names the function.
    name: String,
    /// Its pointer `ensures`. Each `return` must prove them. A closure or a task body has none.
    ensures: Vec<Expr>,
    /// The index of the scope that holds the parameters.
    scope: usize,
    /// The parameters that the body assigns or takes a `&mut` to. A closure or a task body
    /// shares it with the function around it.
    params_changed: Rc<std::collections::HashSet<Var>>,
    /// The local variables that can be owners (see `PointerFacts::owners`).
    owner_candidates: std::collections::HashSet<String>,
    /// The type of each parameter, and of `return`, as a pointer clause names them.
    types: Params,
}

/// A pointer value: a base, and an offset in elements that is the exact sum of its terms.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PointerValue {
    base: usize,
    offset: Vec<Expr>,
}

/// What the checker knows about the raw pointers of the body that it checks.
#[derive(Clone, Debug, Default)]
pub(crate) struct PointerFacts {
    /// The memories of each base. A call result can point into other memory and into the local
    /// memory of each variable that an argument points into.
    memory: HashMap<usize, Vec<Memory>>,
    /// The value of each local variable of a raw pointer type.
    entries: HashMap<Var, PointerValue>,
    ranges: Vec<Range>,
    aparts: Vec<Apart>,
    ended: Vec<Ended>,
    /// The value of each call result that a pointer `ensures` is about, with its element type, by
    /// the line and the column of the call.
    results: HashMap<(usize, usize), (PointerValue, Option<Type>)>,
    /// The tasks that a `spawn` started and that no `join()` or end of a `tasks` block ended
    /// yet, by an id and the name of the handle. While one runs, it can free memory, so no fact
    /// about other memory starts.
    tasks: Vec<(usize, Option<Var>, Span)>,
    /// The owners: local variables that own only memory that the body made, and that no pointer
    /// can point into. A call that can free memory only through owners ends no fact.
    owners: std::collections::HashSet<String>,
    /// The variables whose elements can be in another variable now, after a move or a change of
    /// the variable. A closure body or a task body gives them to the code around it.
    moved_elements: Vec<Var>,
    /// The bases that point at the element 0 of their `Memory::Elements`, as the value of
    /// `u.as_mut_ptr()` does. Another base in that memory can point at another element, as the
    /// new base of a pointer that a loop body moves.
    element_starts: std::collections::HashSet<usize>,
}

impl PointerFacts {
    pub(crate) fn entry_of(&self, var: &Var) -> Option<PointerValue> {
        self.entries.get(var).cloned()
    }

    /// Drops the entry of `var` and each fact and entry whose expressions can name it. Called
    /// where the local `var` can change, gets a new value or ends.
    pub(crate) fn forget_var(&mut self, var: &Var) {
        self.entries.remove(var);
        self.retain_terms(|t| !can_name(t, var));
    }

    /// Keeps each fact and each entry whose expressions all satisfy `keep`.
    fn retain_terms(&mut self, keep: impl Fn(&Expr) -> bool) {
        self.entries.retain(|_, v| v.offset.iter().all(&keep));
        let keeps = |r: &Range| r.lo.iter().chain(&r.hi).all(&keep);
        self.ranges.retain(|r| keeps(r));
        self.ended.retain(|e| keeps(&e.range));
        self.aparts.retain(|a| {
            a.first
                .1
                .iter()
                .chain(&a.second.1)
                .chain([&a.len])
                .all(&keep)
        });
    }

    /// Replaces each term of each fact and each entry with `rename` of it.
    fn rename_terms(&mut self, rename: impl Fn(&Expr) -> Expr) {
        let rename = |t: &mut Expr| *t = rename(t);
        for v in self.entries.values_mut() {
            v.offset.iter_mut().for_each(rename);
        }
        for r in self
            .ranges
            .iter_mut()
            .chain(self.ended.iter_mut().map(|e| &mut e.range))
        {
            r.lo.iter_mut().chain(r.hi.iter_mut()).for_each(rename);
        }
        for a in &mut self.aparts {
            let terms = a.first.1.iter_mut().chain(a.second.1.iter_mut());
            terms.chain([&mut a.len]).for_each(rename);
        }
    }

    /// Ends each range that `ends` selects, and records the event for the note of E8006.
    fn end_ranges(&mut self, at: Span, why: &str, ends: impl Fn(&Range, &Memory) -> bool) {
        let memory = &self.memory;
        let (gone, kept) = std::mem::take(&mut self.ranges).into_iter().partition(|r| {
            memory
                .get(&r.base)
                .is_some_and(|ms| ms.iter().any(|m| ends(r, m)))
        });
        self.ranges = kept;
        self.ended.extend(gone.into_iter().map(|range| Ended {
            range,
            at,
            why: why.to_string(),
        }));
    }

    /// An event that can free memory that the body does not name. It also ends `Init` for a
    /// local variable whose type has a drop: the event can move its value out and drop it. No
    /// event ends an `Apart` fact: a free does not change an address.
    fn end_other_memory(&mut self, at: Span, why: &str) {
        self.end_ranges(at, why, |r, memory| match memory {
            Memory::Local { drops, .. } => *drops && r.kind == Kind::Init,
            Memory::Elements { .. } | Memory::Other => true,
            Memory::Static => false,
        });
    }

    /// The storage of the local variable `var` ends.
    fn end_local(&mut self, var: &Var, at: Span, why: &str) {
        self.end_ranges(at, why, |_, memory| memory.is_of(var));
    }

    /// A move takes the value out of the local variable `var`.
    fn end_init_of_local(&mut self, var: &Var, at: Span, why: &str) {
        self.end_ranges(at, why, |r, memory| {
            r.kind == Kind::Init && memory.is_of(var)
        });
    }

    fn has_local(&self, var: &Var) -> bool {
        self.ranges
            .iter()
            .any(|r| (self.memory.get(&r.base)).is_some_and(|ms| ms.iter().any(|m| m.is_of(var))))
    }

    /// The value of `var` can now be in another variable, or `var` can hold another value, as
    /// after a move or a call with `&mut var`. So a pointer into its elements can point into the
    /// elements of another variable.
    fn elements_of_can_move(&mut self, var: &Var) {
        if !self.moved_elements.contains(var) {
            self.moved_elements.push(var.clone());
        }
        for ms in self.memory.values_mut() {
            let elements = |m: &Memory| matches!(m, Memory::Elements { var: v } if v == var);
            if ms.iter().any(elements) && !ms.contains(&Memory::Other) {
                ms.push(Memory::Other);
            }
        }
    }

    /// The facts that hold at the end of both `self` and `other`, each of which started from
    /// the same state.
    pub(crate) fn join(mut self, other: &PointerFacts) -> PointerFacts {
        self.entries
            .retain(|name, v| other.entries.get(name) == Some(v));
        self.ranges
            .retain(|r| other.ranges.iter().any(|o| o.id == r.id));
        self.aparts
            .retain(|a| other.aparts.iter().any(|o| o.id == a.id));
        // A fact that ended in either branch keeps the record of its event.
        for e in &other.ended {
            if !self.ended.iter().any(|s| s.range.id == e.range.id) {
                self.ended.push(e.clone());
            }
        }
        // A base can point into each memory that it can point into in either branch.
        for (base, memory) in &other.memory {
            let mine = self.memory.entry(*base).or_default();
            for m in memory {
                if !mine.contains(m) {
                    mine.push(m.clone());
                }
            }
        }
        for t in &other.tasks {
            if !self.tasks.contains(t) {
                self.tasks.push(t.clone());
            }
        }
        self.owners.retain(|o| other.owners.contains(o));
        (self.element_starts).retain(|b| other.element_starts.contains(b));
        for var in &other.moved_elements {
            if !self.moved_elements.contains(var) {
                self.moved_elements.push(var.clone());
            }
        }
        self
    }
}

/// The functions of `core::ptr` that compute an address and free nothing.
const ADDRESS_FUNCTIONS: [&str; 11] = [
    "offset",
    "offset_mut",
    "add",
    "add_mut",
    "sub",
    "sub_mut",
    "eq",
    "is_null",
    "is_null_mut",
    "null",
    "null_mut",
];

/// `e`, or the value in it when it is an `unsafe` block with only a value, as
/// `unsafe { p as *mut T }`. Such a block has the value of that expression.
fn through_a_value_only_unsafe_block(e: &Expr) -> &Expr {
    match e {
        Expr::UnsafeBlock(UnsafeBlockExpr {
            stmts,
            ret: Some(r),
            ..
        }) if stmts.is_empty() => through_a_value_only_unsafe_block(r),
        e => e,
    }
}

/// The name of the function that the call `name` calls, without its module path and type
/// arguments. An instance of a generic function is named `offset$i64`.
/// Whether `e` can name the local `var`. A name with no ID can be any variable of its name.
fn can_name(e: &Expr, var: &Var) -> bool {
    let mut found = false;
    crate::syntax::visit_expr(e, &mut |e| {
        if let Expr::Identifier(id) = e {
            found |= id.name == var.name
                && (id.local.is_none() || var.local.is_none() || id.local == var.local);
        }
    });
    found
}

fn plain_name(name: &str) -> &str {
    let name = name.split(['<', '$']).next().unwrap_or(name);
    name.rsplit("::").next().unwrap_or(name)
}

/// The element type of the pointer type `ty`.
fn element_of(ty: &Type) -> Option<Type> {
    match ty {
        Type::Pointer(t, ..) => Some((**t).clone()),
        _ => None,
    }
}

/// The element type of the parameter type `ty`, when it is a pointer with no type parameter. A
/// type parameter takes the element type of the argument, so the argument keeps its facts.
fn concrete_element_of(ty: &Type) -> Option<Type> {
    element_of(ty).filter(|t| !t.has_generic_params())
}

/// The parameters of a function, with their types.
type Params = Vec<(crate::symbol::Symbol, Type)>;

/// Whether a `valid` clause about a pointer of the type `ty` says that the program can write the
/// memory: the pointer is a `*mut`.
fn writes_through(ty: &Type) -> bool {
    matches!(ty, Type::Pointer(_, _, true))
}

/// Whether the clause pointer `p`, a parameter or `return`, is a `*mut` in `params`.
fn names_a_mut_pointer(params: &Params, p: &Expr) -> bool {
    matches!(p, Expr::Identifier(id)
        if params.iter().any(|(n, t)| *n == id.name && writes_through(t)))
}

/// A `let` of a loop body: its name, its variable, its written type and its value.
type BodyLet = (String, Option<LocalId>, Option<Type>, Expr);

/// What `body` declares at any depth: each `let`, the variable of each `for`, each variable that
/// a pattern binds and each parameter of a closure.
#[derive(Default)]
struct BodyDeclarations {
    /// The number of declarations of each name.
    counts: HashMap<String, usize>,
    /// The variable of each declaration that has one.
    locals: std::collections::HashSet<LocalId>,
    /// Each `let`.
    lets: Vec<BodyLet>,
}

impl BodyDeclarations {
    fn declare(&mut self, name: &str, local: Option<LocalId>) {
        *self.counts.entry(name.to_string()).or_default() += 1;
        self.locals.extend(local);
    }
}

fn declarations_of_a_body(body: &[Statement]) -> BodyDeclarations {
    fn own(stmts: &[Statement], out: &mut BodyDeclarations) {
        for s in stmts {
            match s {
                Statement::LetDecl(l) => {
                    out.declare(&l.name, l.local);
                    (out.lets).push((
                        l.name.to_string(),
                        l.local,
                        l.ty_ann.clone(),
                        l.expr.clone(),
                    ));
                }
                Statement::ForLoop(l) => {
                    out.declare(&l.iter, l.local);
                    own(&l.body, out);
                }
                Statement::Loop(l) => own(&l.body, out),
                _ => {}
            }
        }
    }
    let mut out = BodyDeclarations::default();
    own(body, &mut out);
    crate::syntax::visit_exprs(body, &mut |e| match e {
        Expr::If(i) => {
            own(&i.then_block, &mut out);
            if let Some(b) = &i.else_block {
                own(b, &mut out);
            }
        }
        Expr::Match(m) => {
            for arm in &m.arms {
                let mut bound = Vec::new();
                crate::hir::check::control::pattern_binders(&arm.pattern, &mut bound);
                for b in bound {
                    out.declare(&b.name, b.local);
                }
                own(&arm.body, &mut out);
            }
        }
        Expr::UnsafeBlock(u) => own(&u.stmts, &mut out),
        Expr::ComptimeBlock(c) => own(&c.stmts, &mut out),
        Expr::TaskBlock(t) => own(&t.stmts, &mut out),
        Expr::SpawnOn(s) => own(&s.stmts, &mut out),
        Expr::Closure(c) => {
            for (i, (n, _)) in c.params.iter().enumerate() {
                out.declare(n, c.param_locals.get(i).copied());
            }
        }
        _ => {}
    });
    out
}

/// The local variables of `body` that can be owners. The body declares each one once, with a
/// `let` of a call. It names each one only as the receiver of a method call, as an argument of a
/// call, as `&v` or `&mut v` there, or as the value that the function returns. So only a call can
/// make a pointer into its memory or put memory into it. No closure, task, `spawn on` region or
/// `mlir!` block names it.
fn owner_candidates(
    body: &[Statement],
    params: &[(crate::symbol::Symbol, Type)],
) -> std::collections::HashSet<String> {
    fn names_in(e: &Expr) -> Vec<String> {
        let mut names = Vec::new();
        crate::syntax::visit_expr(e, &mut |e| {
            if let Expr::Identifier(id) = e {
                names.push(id.name.to_string());
            }
        });
        names
    }
    // Counts each `return v` of `stmts`, and finds each macro statement.
    fn statements(stmts: &[Statement], plain: &mut HashMap<String, usize>, macros: &mut bool) {
        for s in stmts {
            match s {
                Statement::Return(r) => {
                    if let Some(Expr::Identifier(id)) = &r.expr {
                        *plain.entry(id.name.to_string()).or_default() += 1;
                    }
                }
                Statement::ForLoop(l) => statements(&l.body, plain, macros),
                Statement::Loop(l) => statements(&l.body, plain, macros),
                Statement::MacroCall(_) => *macros = true,
                _ => {}
            }
        }
    }
    let BodyDeclarations {
        counts: declared,
        lets,
        ..
    } = declarations_of_a_body(body);
    let mut candidates: std::collections::HashSet<String> = lets
        .into_iter()
        .filter(|(name, _, _, init)| {
            declared.get(name) == Some(&1)
                && matches!(init, Expr::FunctionCall(_) | Expr::MethodCall(_))
                && !params.iter().any(|(p, _)| p.as_ref() == name)
        })
        .map(|(name, ..)| name)
        .collect();
    // Each mention of a name, and each mention in one of the places above.
    let mut all: HashMap<String, usize> = HashMap::new();
    let mut plain: HashMap<String, usize> = HashMap::new();
    let mut ruled_out = Vec::new();
    // The walk does not read the tokens of a macro that is not expanded.
    let mut macros = false;
    let argument = |a: &Expr| match a {
        Expr::Borrow(b) => match &*b.expr {
            Expr::Identifier(id) => Some(id.name.to_string()),
            _ => None,
        },
        Expr::Identifier(id) => Some(id.name.to_string()),
        _ => None,
    };
    statements(body, &mut plain, &mut macros);
    crate::syntax::visit_exprs(body, &mut |e| match e {
        Expr::Identifier(id) => *all.entry(id.name.to_string()).or_default() += 1,
        Expr::FunctionCall(fc) => {
            for name in fc.args.iter().filter_map(argument) {
                *plain.entry(name).or_default() += 1;
            }
        }
        Expr::MethodCall(m) => {
            if let Expr::Identifier(id) = &*m.base {
                *plain.entry(id.name.to_string()).or_default() += 1;
            }
            for name in m.args.iter().filter_map(argument) {
                *plain.entry(name).or_default() += 1;
            }
        }
        Expr::Closure(_) | Expr::InlineMlir(_) => ruled_out.extend(names_in(e)),
        Expr::SpawnOn(_) | Expr::TaskBlock(_) | Expr::ComptimeBlock(_) => {
            ruled_out.extend(names_in(e));
            let stmts = match e {
                Expr::SpawnOn(b) => &b.stmts,
                Expr::TaskBlock(b) => &b.stmts,
                Expr::ComptimeBlock(b) => &b.stmts,
                _ => unreachable!("matched above"),
            };
            statements(stmts, &mut plain, &mut macros);
        }
        Expr::MacroCall(_) => macros = true,
        Expr::If(i) => {
            statements(&i.then_block, &mut plain, &mut macros);
            if let Some(b) = &i.else_block {
                statements(b, &mut plain, &mut macros);
            }
        }
        Expr::Match(m) => {
            for arm in &m.arms {
                statements(&arm.body, &mut plain, &mut macros);
            }
        }
        Expr::UnsafeBlock(u) => statements(&u.stmts, &mut plain, &mut macros),
        _ => {}
    });
    if let Some(Statement::ExprStmt(ExprStmtStmt {
        expr: Expr::Identifier(id),
        has_semi: false,
        ..
    })) = body.last()
    {
        *plain.entry(id.name.to_string()).or_default() += 1;
    }
    if macros {
        return Default::default();
    }
    candidates.retain(|name| all.get(name) == plain.get(name) && !ruled_out.contains(name));
    candidates
}

/// A term of an exact goal for the prover: program values are compared and added as exact
/// integers, while each program value keeps the meaning that its own operations give it.
pub(crate) enum Exact {
    Term(Box<Expr>),
    Sum(Vec<Exact>),
    Le(Box<Exact>, Box<Exact>),
    And(Vec<Exact>),
    Or(Vec<Exact>),
}

fn sum(terms: &[Expr], more: &[&Expr]) -> Exact {
    Exact::Sum(
        terms
            .iter()
            .chain(more.iter().copied())
            .map(|t| term(t.clone()))
            .collect(),
    )
}

fn term(e: Expr) -> Exact {
    Exact::Term(Box::new(e))
}

fn le(a: Exact, b: Exact) -> Exact {
    Exact::Le(Box::new(a), Box::new(b))
}

/// The name of the result of the call at `at` in the facts of its `ensures`. A `let` of the
/// result gives the facts its own name.
fn result_name(at: Span) -> Expr {
    Expr::Identifier(IdentifierExpr {
        local: None,
        name: format!("$result_{}_{}", at.line, at.column).into(),
        span: at,
    })
}

fn zero() -> Expr {
    Expr::Number(NumberExpr {
        written: None,
        value: "0".to_string().into(),
        ty: None,
        span: Span::default(),
    })
}

fn one() -> Expr {
    Expr::Number(NumberExpr {
        written: None,
        value: "1".to_string().into(),
        ty: None,
        span: Span::default(),
    })
}

/// The clause `valid(p, n)`, `initialized(p, n)` or `!overlaps(p, q, n)`, as its function, its
/// pointer arguments and its length.
pub(crate) fn read_clause(e: &Expr) -> Option<(&str, Vec<&Expr>, &Expr)> {
    let call = match e {
        Expr::UnaryOp(u) if u.op == UnaryOp::Not => &*u.expr,
        e => e,
    };
    let Expr::FunctionCall(fc) = call else {
        return None;
    };
    let (pointers, len) = fc.args.split_at(fc.args.len().checked_sub(1)?);
    let name = fc.name.as_ref();
    let want = match name {
        "valid" | "initialized" => 1,
        "overlaps" => 2,
        _ => return None,
    };
    (pointers.len() == want).then(|| (name, pointers.iter().collect(), &len[0]))
}

impl<'a> TypeChecker<'a> {
    fn new_base(&mut self, memory: Memory) -> usize {
        self.new_base_in(vec![memory])
    }

    fn new_base_in(&mut self, memory: Vec<Memory>) -> usize {
        self.pointer_fact_ids += 1;
        self.pointer_facts
            .memory
            .insert(self.pointer_fact_ids, memory);
        self.pointer_fact_ids
    }

    /// The variable that `id` names.
    pub(crate) fn pointer_var_of(&self, id: &IdentifierExpr) -> Var {
        Var {
            name: id.name.clone(),
            local: self.local_of_use(id),
        }
    }

    /// `terms` with the ID of each local that they name, so that a fact keeps its meaning after
    /// a new variable hides one of them.
    fn with_ids(&self, terms: Vec<Expr>) -> Vec<Expr> {
        terms.into_iter().map(|t| self.with_local_ids(t)).collect()
    }

    fn add_range(&mut self, kind: Kind, base: usize, lo: Vec<Expr>, hi: Vec<Expr>, writable: bool) {
        let (lo, hi) = (self.with_ids(lo), self.with_ids(hi));
        if kind == Kind::Init && self.merge_init(base, &lo, &hi) {
            return;
        }
        self.pointer_fact_ids += 1;
        let id = self.pointer_fact_ids;
        self.pointer_facts.ranges.push(Range {
            id,
            kind,
            base,
            lo,
            hi,
            merged: false,
            writable,
        });
    }

    /// Before an assignment to the number `target`, after the prover's facts gave its old value
    /// the new name `old`: the pointer facts name the old value in the same way. A fact that
    /// changes gets a new id, so the end of an `if` keeps it only when both branches have it. A
    /// fact that still names the variable of `target` ends.
    pub(crate) fn pointer_facts_name_the_old_value(&mut self, target: &IdentifierExpr, old: &Expr) {
        // Renames each term that names `var`, and says whether one did.
        fn rename<'e>(
            terms: impl Iterator<Item = &'e mut Expr>,
            var: &Var,
            old: &[(Var, Expr)],
        ) -> bool {
            let mut changed = false;
            for t in terms.filter(|t| can_name(t, var)) {
                *t = crate::hir::prover::substitute_vars(t, old);
                changed = true;
            }
            changed
        }
        let var = self.pointer_var_of(target);
        let old = [(var.clone(), old.clone())];
        let mut ids = self.pointer_fact_ids;
        let facts = &mut self.pointer_facts;
        for v in facts.entries.values_mut() {
            rename(v.offset.iter_mut(), &var, &old);
        }
        let ended = facts.ended.iter_mut().map(|e| &mut e.range);
        for r in facts.ranges.iter_mut().chain(ended) {
            if rename(r.lo.iter_mut().chain(r.hi.iter_mut()), &var, &old) {
                ids += 1;
                r.id = ids;
            }
        }
        for a in facts.aparts.iter_mut() {
            let terms = a.first.1.iter_mut().chain(a.second.1.iter_mut());
            if rename(terms.chain([&mut a.len]), &var, &old) {
                ids += 1;
                a.id = ids;
            }
        }
        self.pointer_fact_ids = ids;
        self.pointer_facts.forget_var(&var);
    }

    /// The facts at the start of the body of `func`: each raw pointer parameter has a base of
    /// its own, and each pointer `requires` is a fact. `valid(p, n)` also says that `n >= 0`.
    /// `param_locals` holds the local of each parameter of `func`.
    pub(crate) fn start_pointer_facts(
        &mut self,
        func: &Function,
        param_locals: &[crate::syntax::LocalId],
    ) {
        self.pointer_facts = PointerFacts::default();
        let well_formed = |e: &&Expr| {
            read_clause(e).is_some()
                && crate::hir::check::pointer_clauses::read_pointer_clause(
                    "",
                    &func.params,
                    &func.return_type,
                    true,
                    e,
                )
                .is_ok()
        };
        self.pointer_function = Rc::new(PointerFunction {
            name: self.clause_owner_name(func),
            ensures: func.ensures.iter().filter(well_formed).cloned().collect(),
            scope: self.scopes.len() - 1,
            params_changed: Rc::new(
                (crate::hir::check::raw::vars_a_body_writes(&func.body).into_iter()).collect(),
            ),
            owner_candidates: owner_candidates(&func.body, &func.params),
            types: func
                .params
                .iter()
                .cloned()
                .chain([("return".into(), func.return_type.clone())])
                .collect(),
        });
        for ((name, ty), local) in func.params.iter().zip(param_locals) {
            if matches!(ty, Type::Pointer(..)) {
                let base = self.new_base(Memory::Other);
                let entry = PointerValue {
                    base,
                    offset: Vec::new(),
                };
                let var = Var {
                    name: name.clone(),
                    local: Some(*local),
                };
                self.pointer_facts.entries.insert(var, entry);
            }
        }
        let base_of = |c: &Self, p: &Expr| match p {
            Expr::Identifier(id) => {
                (c.pointer_facts.entries.get(&c.pointer_var_of(id))).map(|v| v.base)
            }
            _ => None,
        };
        for clause in &func.requires {
            let Some((name, pointers, len)) = read_clause(clause) else {
                continue;
            };
            let bases: Vec<usize> = pointers.iter().filter_map(|p| base_of(self, p)).collect();
            if bases.len() != pointers.len() {
                continue;
            }
            match name {
                "valid" | "initialized" => {
                    let kind = if name == "valid" {
                        Kind::Valid
                    } else {
                        Kind::Init
                    };
                    let writable = names_a_mut_pointer(&func.params, pointers[0]);
                    self.add_range(kind, bases[0], Vec::new(), vec![len.clone()], writable);
                    if kind == Kind::Valid && crate::hir::prover::is_modelled(len) {
                        self.add_fact(Expr::RelationalOp(RelationalOpExpr {
                            lhs: Box::new(len.clone()),
                            op: RelationalOp::Ge,
                            rhs: Box::new(zero()),
                            span: Span::default(),
                            operand_ty: None,
                        }));
                    }
                }
                _ => {
                    self.pointer_fact_ids += 1;
                    let id = self.pointer_fact_ids;
                    let len = self.with_local_ids(len.clone());
                    self.pointer_facts.aparts.push(Apart {
                        id,
                        first: (bases[0], Vec::new()),
                        second: (bases[1], Vec::new()),
                        len,
                    });
                }
            }
        }
    }

    /// The pointer value of `e`, a value of the type `*T` with `T` the type `pointee`.
    fn pointer_value(&mut self, e: &Expr, pointee: Option<&Type>) -> PointerValue {
        let fresh = |c: &mut Self| PointerValue {
            base: c.new_base(Memory::Other),
            offset: Vec::new(),
        };
        // `u.as_ptr()` and `u.as_mut_ptr()` of a tensor or a `Vec` that the body owns point only
        // into the elements of `u`. The `Vec` methods have pointer `ensures`, so their value has a
        // base already, with other memory.
        if let Some(var) = self.owned_elements_of(e) {
            let v = match e {
                Expr::FunctionCall(fc) => (self.pointer_facts.results)
                    .get(&(fc.span.line, fc.span.column))
                    .map(|(v, _)| v.clone()),
                _ => None,
            };
            let v = v.unwrap_or_else(|| fresh(self));
            // A second read of the same call keeps what an event added to the memory since.
            let memory = self.pointer_facts.memory.entry(v.base).or_default();
            if !memory.iter().any(|m| matches!(m, Memory::Elements { .. })) {
                *memory = vec![Memory::Elements { var }];
            }
            if v.offset.is_empty() {
                self.pointer_facts.element_starts.insert(v.base);
            }
            return v;
        }
        match e {
            Expr::FunctionCall(fc)
                if self
                    .pointer_facts
                    .results
                    .contains_key(&(fc.span.line, fc.span.column)) =>
            {
                self.pointer_facts.results[&(fc.span.line, fc.span.column)]
                    .0
                    .clone()
            }
            Expr::Identifier(id) => {
                let var = self.pointer_var_of(id);
                if let Some(v) = self.pointer_facts.entries.get(&var) {
                    return v.clone();
                }
                let v = fresh(self);
                if self.lookup_local(id).is_some() {
                    self.pointer_facts.entries.insert(var, v.clone());
                }
                v
            }
            Expr::FunctionCall(fc) if fc.args.len() == 2 => {
                let negative = match plain_name(fc.name.as_ref()) {
                    "offset" | "offset_mut" | "add" | "add_mut" => false,
                    "sub" | "sub_mut" => true,
                    _ => return fresh(self),
                };
                let mut v = self.pointer_value(&fc.args[0], pointee);
                let count = &fc.args[1];
                if !crate::hir::prover::is_modelled(count) {
                    return fresh(self);
                }
                let count = self.with_local_ids(count.clone());
                v.offset.push(if negative {
                    Expr::UnaryOp(UnaryOpExpr {
                        op: UnaryOp::Neg,
                        expr: Box::new(count),
                        span: Span::default(),
                    })
                } else {
                    count
                });
                v
            }
            // A string literal of `n` bytes is `n` bytes and a NUL, in read-only memory that lives
            // as long as the program: `Valid` and `Init` for its `n` bytes. The NUL is left out, so
            // a length that counts it is an error, and the NUL cannot reach a `String` by mistake.
            Expr::StringLiteral(l) => {
                let base = self.new_base(Memory::Static);
                let len = Expr::Number(NumberExpr::new(
                    l.value.as_ref().len().to_string(),
                    None,
                    Span::default(),
                ));
                self.add_range(Kind::Valid, base, Vec::new(), vec![len.clone()], false);
                self.add_range(Kind::Init, base, Vec::new(), vec![len], false);
                PointerValue {
                    base,
                    offset: Vec::new(),
                }
            }
            // A cast between `*const T` and `*mut T` keeps the value, and so does a cast between
            // pointers to integers of the same width: the count of elements stays the same.
            Expr::AsCast(c) => match (&c.source_ty, &c.target_ty) {
                (Some(Type::Pointer(from, ..)), Type::Pointer(to, ..))
                    if self.same_elements(from, to) =>
                {
                    self.pointer_value(&c.expr, pointee)
                }
                _ => fresh(self),
            },
            Expr::Borrow(b) => self.pointer_to_a_local(&b.expr, pointee, b.is_mut),
            // An `unsafe` block with only a value, as `unsafe { p as *mut T }`.
            Expr::UnsafeBlock(UnsafeBlockExpr {
                stmts,
                ret: Some(r),
                ..
            }) if stmts.is_empty() => self.pointer_value(r, pointee),
            _ => fresh(self),
        }
    }

    /// The variable `u` of `u.as_ptr()` or `u.as_mut_ptr()`, when `u` is a local variable or a
    /// parameter that holds a tensor or a `Vec`, not a reference to one.
    fn owned_elements_of(&self, e: &Expr) -> Option<Var> {
        const METHODS: [&str; 2] = ["as_ptr", "as_mut_ptr"];
        let receiver = match e {
            Expr::MethodCall(m) if METHODS.contains(&m.method_name.as_ref()) => &*m.base,
            // The check turns a method call of a `Vec` into a call of its function.
            _ => match METHODS
                .iter()
                .find_map(|m| self.vec_method_receiver(e, m))?
                .0
            {
                Expr::Borrow(b) => &*b.expr,
                r => r,
            },
        };
        let Expr::Identifier(id) = receiver else {
            return None;
        };
        let (ty, _) = self.lookup_local(id)?;
        (matches!(ty, Type::Tensor(..)) || self.is_the_vec_type_of_std(ty))
            .then(|| self.pointer_var_of(id))
    }

    /// The variables whose memory the write to `place` through the raw pointer variable `p` can
    /// change, when `p` can point only into the memory of local variables, as `*p` and `p[i]`
    /// after `let p = u.as_mut_ptr();` can. `None` when it can point into other memory.
    pub(crate) fn variables_a_raw_pointer_write_can_reach(&self, place: &Expr) -> Option<Vec<Var>> {
        let pointer = match place {
            Expr::Dereference(d) => &*d.expr,
            Expr::IndexAccess(i) => &*i.base,
            _ => return None,
        };
        let Expr::Identifier(id) = pointer else {
            return None;
        };
        if !matches!(self.lookup_local(id), Some((Type::Pointer(..), _))) {
            return None;
        }
        let base = self
            .pointer_facts
            .entries
            .get(&self.pointer_var_of(id))?
            .base;
        let memory = (self.pointer_facts.memory.get(&base)).filter(|ms| !ms.is_empty())?;
        let var = |m: &Memory| match m {
            Memory::Local { var, .. } | Memory::Elements { var } => Some(var.clone()),
            Memory::Other | Memory::Static => None,
        };
        memory.iter().map(var).collect()
    }

    /// The variable `u` and the offset of the raw pointer variable `p` from the element 0 of `u`,
    /// when `p` can point only into the elements of `u`, as after `let p = u.as_mut_ptr();`.
    pub(crate) fn elements_a_pointer_points_into(
        &self,
        p: &IdentifierExpr,
    ) -> Option<(Var, &[Expr])> {
        let value = self.pointer_facts.entries.get(&self.pointer_var_of(p))?;
        if !self.pointer_facts.element_starts.contains(&value.base) {
            return None;
        }
        match self.pointer_facts.memory.get(&value.base)?.as_slice() {
            [Memory::Elements { var }] => Some((var.clone(), &value.offset)),
            _ => None,
        }
    }

    /// A move or a change of the variable `var`, as a call with `&mut var`, can put its elements
    /// in another variable.
    pub(crate) fn pointer_facts_elements_can_move(&mut self, var: &Var) {
        self.pointer_facts.elements_of_can_move(var);
    }

    /// Whether a pointer to `from` and a pointer to `to` count the same elements: the two types
    /// are the same, or they are integers of the same width.
    fn same_elements(&self, from: &Type, to: &Type) -> bool {
        from == to
            || (self.is_assignable(to, from) && self.is_assignable(from, to))
            || matches!((from, to), (Type::Scalar(a), Type::Scalar(b)) if a.is_int_of_the_same_width(b))
    }

    /// The element type of the pointer `e`, for each value that `pointer_value` can keep.
    fn element_type_of(&self, e: &Expr) -> Option<Type> {
        match e {
            Expr::FunctionCall(fc) => {
                let at = (fc.span.line, fc.span.column);
                match self.pointer_facts.results.get(&at) {
                    Some((_, ty)) => ty.clone(),
                    None if ADDRESS_FUNCTIONS.contains(&plain_name(fc.name.as_ref())) => {
                        self.element_type_of(fc.args.first()?)
                    }
                    None => None,
                }
            }
            Expr::Identifier(id) => element_of(&self.lookup_local(id)?.0),
            Expr::StringLiteral(_) => Some(Type::Scalar(ElementType::I8)),
            Expr::AsCast(c) => element_of(&c.target_ty),
            Expr::UnsafeBlock(UnsafeBlockExpr {
                stmts,
                ret: Some(r),
                ..
            }) if stmts.is_empty() => self.element_type_of(r),
            _ => None,
        }
    }

    /// The value `v` of the pointer `e`, where the program uses `e` as a pointer to `to` with no
    /// cast, as in `let f : *mut f32 = raw;`. When the element type changes, the facts would count
    /// other elements. So the value gets a new base with no facts, in the same memory.
    fn as_pointer_to(&mut self, e: &Expr, v: PointerValue, to: Option<&Type>) -> PointerValue {
        let changes = match (self.element_type_of(e), to) {
            (Some(from), Some(to)) => !self.same_elements(&from, to),
            _ => false,
        };
        if !changes {
            return v;
        }
        let memory = self.pointer_facts.memory.get(&v.base).cloned();
        PointerValue {
            base: self.new_base_in(memory.unwrap_or_else(|| vec![Memory::Other])),
            offset: Vec::new(),
        }
    }

    /// A pointer made from `&place`, or from `&mut place` for `is_mut`. When `place` is a local
    /// variable or a field of one, the pointer points at its storage, which holds one value of the
    /// type: `Valid(b, 0, 1)` and `Init(b, 0, 1)`. Only `&mut` gives the right to write it.
    fn pointer_to_a_local(
        &mut self,
        place: &Expr,
        pointee: Option<&Type>,
        is_mut: bool,
    ) -> PointerValue {
        fn root(e: &Expr) -> Option<&IdentifierExpr> {
            match e {
                Expr::Identifier(id) => Some(id),
                Expr::MemberAccess(m) => root(&m.base),
                _ => None,
            }
        }
        let place_ty = self.check_expr_type_probe(place);
        let local = root(place).filter(|r| {
            self.lookup_local(r).is_some_and(|(t, _)| {
                !matches!(t, Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..))
            })
        });
        let Some(id) = local.filter(|_| pointee == Some(&place_ty)) else {
            return PointerValue {
                base: self.new_base(Memory::Other),
                offset: Vec::new(),
            };
        };
        let var_ty = self.lookup_local(id).map(|(t, _)| t.clone());
        let drops = var_ty
            .is_none_or(|t| matches!(t, Type::Generic(..)) || !self.drops_glue(&t).is_empty());
        let memory = Memory::Local {
            var: self.pointer_var_of(id),
            drops,
        };
        let base = self.new_base(memory);
        self.add_range(Kind::Valid, base, Vec::new(), vec![one()], is_mut);
        self.add_range(Kind::Init, base, Vec::new(), vec![one()], is_mut);
        PointerValue {
            base,
            offset: Vec::new(),
        }
    }

    /// `let name = init` or `name = init` gave the variable `var` a new value.
    pub(crate) fn note_pointer_value(&mut self, var: Var, value: Option<PointerValue>) {
        if let Some(v) = value {
            self.pointer_facts.entries.insert(var, v);
        }
    }

    /// `let name = init` declared the candidate `name`, and `binder` is a use of that variable. It
    /// is an owner when it holds a value, and `init` calls a function with no argument that can
    /// free memory, as `Vec<i64>::new()` does. A call reaches the memory of its caller only through
    /// its arguments, so the value owns only new memory.
    pub(crate) fn pointer_facts_note_an_owner(&mut self, binder: &IdentifierExpr, init: &Expr) {
        let name = binder.name.as_ref();
        if !self.pointer_function.owner_candidates.contains(name) {
            return;
        }
        let Expr::FunctionCall(fc) = init else {
            return;
        };
        let holds_a_value = self.lookup_local(binder).is_some_and(|(t, _)| {
            !matches!(
                t,
                Type::Pointer(..)
                    | Type::Borrow { .. }
                    | Type::Ref(..)
                    | Type::Closure(..)
                    | Type::Function(..)
                    | Type::Generic(..)
                    | Type::Unknown
            )
        });
        if !holds_a_value {
            return;
        }
        // The call of a closure gets the closure as its first argument, which can free memory.
        let params = self.call_param_types(fc.name.as_ref(), init);
        let frees = fc.args.iter().enumerate().any(|(i, a)| {
            let param = params.as_ref().and_then(|p| p.get(i));
            self.argument_can_free(a, param)
        });
        if !frees {
            self.pointer_facts.owners.insert(name.to_string());
        }
    }

    /// Whether a value of the type `ty` can point into memory: it holds a reference, a raw
    /// pointer or a type with a drop, at any depth.
    fn type_can_point(&mut self, ty: &Type, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        let parts = match ty {
            Type::Borrow { .. } | Type::Ref(..) => return true,
            Type::Struct(name, _) if name.as_ref() == "void" => return false,
            Type::Struct(name, _) | Type::Enum(name, _) => self.declared_part_types(name, &[]),
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => self.declared_part_types(name, args),
                _ => return true,
            },
            _ => return self.type_can_free(ty, depth),
        };
        self.type_can_free(ty, depth) || parts.iter().any(|t| self.type_can_point(t, depth + 1))
    }

    /// The value of `init` for the variable of the use `target`, when it is a raw pointer.
    /// Computed before the facts about the variable are dropped, because `init` can use the old
    /// value.
    pub(crate) fn pointer_value_for(
        &mut self,
        target: &IdentifierExpr,
        init: &Expr,
    ) -> Option<PointerValue> {
        match self.lookup_local(target).map(|(t, _)| t.clone()) {
            Some(Type::Pointer(pointee, ..)) => {
                let v = self.pointer_value(init, Some(&pointee));
                Some(self.as_pointer_to(init, v, Some(&pointee)))
            }
            _ => None,
        }
    }

    /// Whether a value of the type `ty` can free memory when the program passes it to a call:
    /// it holds a raw pointer or a type with a drop, at any depth.
    pub(crate) fn type_can_free(&mut self, ty: &Type, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        match ty {
            Type::Scalar(_) | Type::Simd(..) | Type::Function(..) | Type::Const(_) => false,
            Type::Pointer(..) | Type::Closure(..) | Type::Generic(..) | Type::Unknown => true,
            Type::Borrow { inner, .. }
            | Type::Ref(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => self.type_can_free(inner, depth + 1),
            Type::Struct(name, _) if name.as_ref() == "void" => false,
            Type::Struct(name, _) | Type::Enum(name, _) => {
                !self.drops_glue(ty).is_empty()
                    || self
                        .declared_part_types(name, &[])
                        .iter()
                        .any(|t| self.type_can_free(t, depth + 1))
            }
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => {
                    !self.drops_glue(ty).is_empty()
                        || self
                            .declared_part_types(name, args)
                            .iter()
                            .any(|t| self.type_can_free(t, depth + 1))
                }
                _ => true,
            },
            Type::Tensor(..) | Type::Module(..) => true,
        }
    }

    /// An event at `at` that can free memory that the body does not name. `why` gives the
    /// event for the note of E8006, such as "the call to 'push'".
    pub(crate) fn pointer_facts_event(&mut self, at: Span, why: impl FnOnce(&Self) -> String) {
        if !self.pointer_facts.ranges.is_empty() {
            let why = self.in_branch(why(self));
            self.pointer_facts.end_other_memory(at, &why);
        }
    }

    /// `why` with the branch of an `if` or the arm of a `match` that the checker is in.
    fn in_branch(&self, why: String) -> String {
        match self.pointer_branches.last() {
            Some(branch) => format!("{why}, {branch}"),
            None => why,
        }
    }

    /// The names of the two branches of `if_expr`, for the note of E8006. The `if` of a `while`
    /// has none: its `else` only leaves the loop.
    pub(crate) fn pointer_branch_names(if_expr: &IfExpr) -> Option<(String, String)> {
        let is_a_while = matches!(
            if_expr.else_block.as_deref(),
            Some([Statement::Break(b)]) if b.span == if_expr.span
        );
        if is_a_while {
            return None;
        }
        Some(match crate::hir::prover::to_source(&if_expr.cond) {
            Some(c) => (
                format!("in the branch where `{c}` is true"),
                format!("in the branch where `{c}` is false"),
            ),
            None => (
                "in the first branch of the `if`".to_string(),
                "in the `else` branch of the `if`".to_string(),
            ),
        })
    }

    /// The name of the `match` arm with the pattern `pattern`, for the note of E8006.
    pub(crate) fn pointer_arm_name(pattern: &Pattern) -> String {
        match pattern {
            Pattern::EnumVariant {
                variant_name: variant,
                ..
            } => format!("in the arm for `{variant}`"),
            Pattern::Wildcard => "in the `_` arm of the `match`".to_string(),
            _ => "in an arm of the `match`".to_string(),
        }
    }

    /// The variables of a scope end. Their storage ends, and the drop of a value of a type with a
    /// drop can free memory.
    pub(crate) fn pointer_facts_end_scope(
        &mut self,
        vars: &HashMap<crate::symbol::Symbol, crate::hir::env::ScopeVar>,
    ) {
        self.pointer_facts_end_storage(vars);
        for (name, v) in vars {
            for (local, _) in v.locals() {
                self.pointer_facts.forget_var(&Var {
                    name: name.clone(),
                    local: Some(local),
                });
            }
        }
    }

    /// The storage of the variables `vars` ends, and the program drops each value of a type with
    /// a drop.
    fn pointer_facts_end_storage(
        &mut self,
        vars: &HashMap<crate::symbol::Symbol, crate::hir::env::ScopeVar>,
    ) {
        let at = self.errors.at;
        let mut dropped: Vec<&str> = Vec::new();
        for (name, scope_var) in vars {
            for (local, ty) in scope_var.locals() {
                let var = Var {
                    name: name.clone(),
                    local: Some(local),
                };
                if self.pointer_facts.has_local(&var) {
                    let why = self.in_branch(format!("the end of the scope of `{name}`"));
                    self.pointer_facts.end_local(&var, at, &why);
                }
                // The drop of an owner frees only memory that the body made.
                let drops = !self.drops_glue(ty).is_empty() || matches!(ty, Type::Generic(..));
                if drops && !self.pointer_facts.owners.contains(name.as_ref()) {
                    dropped.push(name.as_ref());
                }
            }
        }
        if let Some(name) = dropped.iter().min() {
            self.pointer_facts_event(at, |_| {
                format!("the end of the scope of `{name}`, which drops its value")
            });
        }
    }

    /// At a `return` of `value`, or at the end of the body for `None`: E8012 for each pointer
    /// `ensures` that the facts do not prove after the end of the storage of each local variable
    /// and parameter, and their drops. `place` says where, as in "at this `return`".
    pub(crate) fn prove_pointer_ensures(&mut self, value: Option<&Expr>, at: Span, place: &str) {
        if self.pointer_function.ensures.is_empty() || self.speculating {
            return;
        }
        let value = value.map(through_a_value_only_unsafe_block);
        let returned = match value {
            Some(v) if matches!(self.check_expr_type_probe(v), Type::Pointer(..)) => {
                let value = self.pointer_value(v, None);
                let types = &self.pointer_function.types;
                let to = types.iter().find(|(n, _)| n.as_ref() == "return");
                let to = to.and_then(|(_, t)| element_of(t));
                Some(self.as_pointer_to(v, value, to.as_ref()))
            }
            _ => None,
        };
        let saved = self.pointer_facts.clone();
        for i in (self.pointer_function.scope..self.scopes.len()).rev() {
            let vars = Rc::clone(&self.scopes[i]);
            self.pointer_facts_end_storage(&vars);
        }
        let mut names = HashMap::new();
        if let Some(v) = value.filter(|v| crate::hir::prover::is_modelled(v)) {
            names.insert(crate::symbol::Symbol::from("return"), v.clone());
        }
        let function = Rc::clone(&self.pointer_function);
        let PointerFunction {
            name: shown,
            ensures,
            types,
            ..
        } = &*function;
        for clause in ensures {
            let Some((function, pointers, len)) = read_clause(clause) else {
                continue;
            };
            let values: Option<Vec<PointerValue>> = pointers
                .iter()
                .map(|p| match p {
                    Expr::Identifier(id) if id.name.as_ref() == "return" => returned.clone(),
                    p => Some(self.pointer_value(p, None)),
                })
                .collect();
            let m = if expr_mentions(len, "return") && !names.contains_key("return") {
                result_name(at)
            } else {
                crate::hir::prover::substitute_names(len, &names)
            };
            let writable = names_a_mut_pointer(types, pointers[0]);
            let proved = values.as_ref().is_some_and(|v| {
                let goal = self.pointer_goal(function, v, &m, None, writable);
                self.prove_exact(&goal)
            });
            if proved {
                continue;
            }
            let ended = values
                .as_ref()
                .and_then(|v| self.ended_fact_that_proves(function, v, &m, writable));
            let read_only = values
                .as_ref()
                .and_then(|v| self.read_only_note(function, v, &m, writable));
            let error = self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E8012,
                format!(
                    "`{shown}` says `{}`, but the compiler cannot prove it {place}",
                    clause_source(clause)
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
            );
            if let Some((at, why)) = ended {
                error.notes.push(crate::diagnostic::Note {
                    message: format!("a fact that proves it ended at {why}").into(),
                    span: Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                });
            }
            error.notes.extend(read_only);
        }
        self.pointer_facts = saved;
    }

    /// `assume fact;` at `at`: the fact without a proof. Only an `unsafe` block can hold it. The
    /// fact is a pointer clause, or a boolean expression for the prover.
    pub(crate) fn check_assume(&mut self, fact: &Expr, at: Span) {
        if self.unsafe_is_missing() {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E5002,
                "`assume` adds a fact that the compiler does not prove, so it must be in an \
                 `unsafe` block"
                    .to_string(),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
            );
        }
        let what = format!(
            "an `assume` trusts `{}`",
            crate::hir::check::audit::clause_text(fact)
        );
        self.note_trusted(at, what);
        let Some((function, pointers, len)) = read_clause(fact) else {
            if crate::hir::check::pointer_clauses::first_pointer_call(fact).is_some() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E8011,
                    "write the fact of `assume` as one pointer clause, as in `assume valid(p, n)`"
                        .to_string(),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                );
                return;
            }
            let mut fact = fact.clone();
            let ty = self.check_expr_type_flag(&mut fact, false);
            if ty != Type::Scalar(ElementType::Bool) && ty != Type::Unknown {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3003,
                    format!("the fact of `assume` must be a `bool`, but it is `{ty}`"),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                );
            } else if !self.speculating {
                self.add_fact(fact);
            }
            return;
        };
        let mut writable = false;
        for (i, p) in pointers.iter().enumerate() {
            let mut arg = (*p).clone();
            let ty = self.check_expr_type_flag(&mut arg, false);
            if i == 0 {
                writable = writes_through(&ty);
            }
            if !matches!(ty, Type::Pointer(..) | Type::Unknown) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E8011,
                    format!(
                        "`{function}` needs a raw pointer, but `{}` is `{ty}`",
                        crate::hir::prover::to_source(p).unwrap_or_default()
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                );
                return;
            }
        }
        let mut n = len.clone();
        self.check_expr_type_flag(&mut n, false);
        if self.speculating {
            return;
        }
        let values: Vec<PointerValue> = pointers
            .iter()
            .map(|p| self.pointer_value(p, None))
            .collect();
        self.add_pointer_fact(function, &values, len.clone(), writable);
    }

    /// The `spawn` at `at` started a task. Its handle has no name yet.
    pub(crate) fn pointer_facts_task_started(&mut self, at: Span) {
        self.pointer_fact_ids += 1;
        self.pointer_facts
            .tasks
            .push((self.pointer_fact_ids, None, at));
    }

    /// `let name = spawn { .. }`: the task that the `spawn` started has the handle `name`, the
    /// variable `local` of the `let`.
    pub(crate) fn pointer_facts_name_the_task(
        &mut self,
        name: &crate::symbol::Symbol,
        local: Option<crate::syntax::LocalId>,
    ) {
        let var = Var {
            name: name.clone(),
            local,
        };
        if let Some(t) = self
            .pointer_facts
            .tasks
            .iter_mut()
            .rev()
            .find(|t| t.1.is_none())
        {
            t.1 = Some(var);
        }
    }

    /// `handle.join()` ended the task of the local `handle`. A handle of the same name that it
    /// hides names another task, which still runs.
    pub(crate) fn pointer_facts_task_joined(&mut self, handle: &IdentifierExpr) {
        let var = self.pointer_var_of(handle);
        self.pointer_facts
            .tasks
            .retain(|t| t.1.as_ref() != Some(&var));
    }

    /// The ids of the tasks that run, for the start of a `tasks` block.
    pub(crate) fn pointer_facts_running_tasks(&self) -> Vec<usize> {
        self.pointer_facts.tasks.iter().map(|t| t.0).collect()
    }

    /// The end of a `tasks` block, which `running` ran before: each task started in it ended.
    pub(crate) fn pointer_facts_tasks_ended(&mut self, running: &[usize]) {
        self.pointer_facts.tasks.retain(|t| running.contains(&t.0));
    }

    /// `let name = f(..)`: the facts of the `ensures` of `f` call its result `name`. `binder` is a
    /// use of the variable `name`.
    pub(crate) fn pointer_facts_name_the_result(&mut self, binder: &IdentifierExpr, init: &Expr) {
        let Expr::FunctionCall(fc) = crate::syntax::bare_unsafe_value(init) else {
            return;
        };
        let Expr::Identifier(from) = result_name(fc.span) else {
            return;
        };
        let to = Expr::Identifier(IdentifierExpr {
            span: fc.span,
            ..binder.clone()
        });
        let names = HashMap::from([(from.name, to)]);
        let rename = |e: &mut Expr| *e = crate::hir::prover::substitute_names(e, &names);
        for r in &mut self.pointer_facts.ranges {
            r.lo.iter_mut().chain(&mut r.hi).for_each(rename);
        }
        for a in &mut self.pointer_facts.aparts {
            a.first.1.iter_mut().chain(&mut a.second.1).for_each(rename);
            rename(&mut a.len);
        }
    }

    /// A move took the value out of the local variable `var`, or out of a field of it.
    pub(crate) fn pointer_facts_move_out(&mut self, var: Var) {
        self.pointer_facts.elements_of_can_move(&var);
        if self.pointer_facts.has_local(&var) {
            let why = self.in_branch(format!("the move out of `{}`", var.name));
            let at = self.errors.at;
            self.pointer_facts.end_init_of_local(&var, at, &why);
        }
    }

    /// The write `p[k] = x` or `*p = x` gives the element a value, so a pointer `p` at the base
    /// `b` and the offset `j` gets `Init(b, j + k, j + k + 1)`. The compiler trusts the write, as
    /// it trusts the rest of the `unsafe` block. Inside a call, the facts change after the call,
    /// so a write there gives no fact.
    pub(crate) fn pointer_facts_note_a_write(&mut self, place: &Expr) {
        let (pointer, index) = match place {
            Expr::IndexAccess(a) => (&*a.base, Some(&*a.index)),
            Expr::Dereference(d) => (&*d.expr, None),
            _ => return,
        };
        let Expr::Identifier(p) = pointer else {
            return;
        };
        if !self.fact_change_frames.is_empty()
            || !matches!(self.lookup_local(p), Some((Type::Pointer(..), _)))
            || index.is_some_and(|k| !crate::hir::prover::is_modelled(k))
        {
            return;
        }
        let Some(value) = self.pointer_facts.entry_of(&self.pointer_var_of(p)) else {
            return;
        };
        let mut lo = value.offset;
        lo.extend(index.cloned());
        let mut hi = lo.clone();
        hi.push(one());
        self.add_range(Kind::Init, value.base, lo, hi, false);
    }

    /// At the start of a loop: a fact holds in the body only when no pass ends it, so an event
    /// that the body can have ends the facts before the body.
    pub(crate) fn end_pointer_facts_a_loop_can_end(&mut self, body: &[Statement]) {
        // The checker checks the body once. A later statement of the body can put memory from
        // outside into an owner before the next pass, so an owner that the body names stops
        // being one.
        let mut named = std::collections::HashSet::new();
        crate::syntax::visit_exprs(body, &mut |e| {
            if let Expr::Identifier(id) = e {
                named.insert(id.name.to_string());
            }
        });
        self.pointer_facts.owners.retain(|o| !named.contains(o));
        if self.pointer_facts.ranges.is_empty() {
            return;
        }
        if let Some((at, why)) = self.loop_body_event(body) {
            self.pointer_facts_event(at, |_| format!("{why}, in a pass of the loop"));
        }
    }

    /// The start of a body that starts with no raw-pointer fact, no loop and no branch of the code
    /// around it.
    pub(crate) fn pointer_facts_enter_body(&mut self) -> OuterPointerState {
        let params_changed = Rc::clone(&self.pointer_function.params_changed);
        OuterPointerState(
            std::mem::take(&mut self.pointer_facts),
            std::mem::take(&mut self.pointer_loops),
            std::mem::take(&mut self.pointer_branches),
            // A `return` in the body returns from the body, so the function's `ensures` do not
            // apply there.
            std::mem::replace(
                &mut self.pointer_function,
                Rc::new(PointerFunction {
                    params_changed,
                    ..Default::default()
                }),
            ),
            std::mem::take(&mut self.invariant_loops),
        )
    }

    /// The end of a body that `pointer_facts_enter_body` started.
    pub(crate) fn pointer_facts_leave_body(&mut self, outer: OuterPointerState) {
        let OuterPointerState(facts, loops, branches, function, invariant_loops) = outer;
        // The body can move a variable from outside it, or swap it with another one.
        let inner = std::mem::replace(&mut self.pointer_facts, facts);
        for var in &inner.moved_elements {
            self.pointer_facts.elements_of_can_move(var);
        }
        self.pointer_loops = loops;
        self.pointer_branches = branches;
        self.pointer_function = function;
        self.invariant_loops = invariant_loops;
    }

    /// The start of a loop body. `self.scopes` holds the scopes outside the body.
    pub(crate) fn pointer_facts_enter_loop(&mut self) {
        self.pointer_loops.push(LoopExit {
            depth: self.scopes.len(),
            at_break: None,
        });
    }

    /// A `break` leaves the innermost loop, and each scope of the loop body ends there.
    pub(crate) fn pointer_facts_at_break(&mut self) {
        let Some(depth) = self.pointer_loops.last().map(|l| l.depth) else {
            return;
        };
        let before = self.pointer_facts.clone();
        for i in (depth..self.scopes.len()).rev() {
            let vars = Rc::clone(&self.scopes[i]);
            self.pointer_facts_end_scope(&vars);
        }
        let state = std::mem::replace(&mut self.pointer_facts, before);
        let exit = self.pointer_loops.last_mut().expect("checked above");
        exit.at_break = Some(match exit.at_break.take() {
            Some(joined) => joined.join(&state),
            None => state,
        });
    }

    /// After a loop: a fact holds when it holds at each place where the loop ends. A `for` loop
    /// also ends at its head, where `head` holds. A `loop` ends only at a `break`.
    /// `renamed` gives the variable of a `for` loop its value where the loop ended.
    pub(crate) fn pointer_facts_after_a_loop(
        &mut self,
        head: Option<PointerFacts>,
        renamed: Option<(Var, &Expr)>,
    ) {
        let exit = self
            .pointer_loops
            .pop()
            .expect("pushed at the start of the loop");
        let vars = renamed.map(|(var, value)| [(var, value.clone())]);
        let rename = |mut facts: PointerFacts| {
            if let Some(vars) = &vars {
                facts.rename_terms(|t| crate::hir::prover::substitute_vars(t, vars));
            }
            facts
        };
        self.pointer_facts = match (head.map(rename), exit.at_break.map(rename)) {
            (Some(head), Some(at_break)) => head.join(&at_break),
            (Some(state), None) | (None, Some(state)) => state,
            // No path leaves the loop, so no code after it runs.
            (None, None) => PointerFacts::default(),
        };
    }

    /// The value of each raw pointer variable that the pointer clauses of a loop invariant name,
    /// before the start of the loop body ends the facts of the body.
    pub(crate) fn invariant_pointers(&self, clauses: &[Expr]) -> Vec<(Var, PointerValue)> {
        let mut values: Vec<(Var, PointerValue)> = self
            .pointer_facts
            .entries
            .iter()
            .filter(|(var, _)| clauses.iter().any(|c| can_name(c, var)))
            .map(|(var, v)| (var.clone(), v.clone()))
            .collect();
        values.sort_by_key(|(var, _)| (var.name.to_string(), var.local.map(|l| l.0)));
        values
    }

    /// At the start of a loop body: each pointer clause of the invariant adds its facts, as a
    /// `requires` does at the start of a function. `before` holds the values from
    /// `invariant_pointers`. A pointer that the body assigns lost its value, so it gets a new base
    /// with the memory of its base when the loop started. Returns each such pointer with its new
    /// base.
    pub(crate) fn pointer_facts_assume_invariants(
        &mut self,
        clauses: &[Expr],
        before: &[(Var, PointerValue)],
    ) -> Vec<(Var, usize)> {
        let mut pass_bases = Vec::new();
        for (var, value) in before {
            if self.pointer_facts.entries.contains_key(var) {
                continue;
            }
            let memory = self.pointer_facts.memory.get(&value.base).cloned();
            let base = self.new_base_in(memory.unwrap_or_else(|| vec![Memory::Other]));
            let entry = PointerValue {
                base,
                offset: Vec::new(),
            };
            self.pointer_facts.entries.insert(var.clone(), entry);
            pass_bases.push((var.clone(), base));
        }
        for clause in clauses {
            let (function, pointers, len) = read_clause(clause).expect("a pointer clause");
            let values: Vec<PointerValue> = pointers
                .iter()
                .map(|p| self.pointer_value(p, None))
                .collect();
            let writable = writes_through(&self.check_expr_type_probe(pointers[0]));
            self.add_pointer_fact(function, &values, len.clone(), writable);
        }
        pass_bases
    }

    /// Proves the pointer clause `clause` of a loop invariant from the facts here, as at a call.
    /// On a failure, gives the event that ended a fact that would prove it, if there is one.
    pub(crate) fn prove_pointer_clause_here(
        &mut self,
        clause: &Expr,
    ) -> Result<(), Option<(Span, String)>> {
        let (function, pointers, len) = read_clause(clause).expect("a pointer clause");
        let values: Vec<PointerValue> = pointers
            .iter()
            .map(|p| self.pointer_value(p, None))
            .collect();
        let writable = writes_through(&self.check_expr_type_probe(pointers[0]));
        let goal = self.pointer_goal(function, &values, len, None, writable);
        if self.prove_exact(&goal) {
            return Ok(());
        }
        Err(self.ended_fact_that_proves(function, &values, len, writable))
    }

    /// At the end of a pass or at a `continue`: whether the pointer clause `clause` holds for the
    /// next pass. `vars` gives the locals of the body new names, as in the prover's facts. A
    /// variable of a block can hide one of the body, so the new names go by local, not by name. A
    /// pointer that the body assigns must also point into the memory of the base that the pass
    /// started with. Otherwise the next pass could use a fact that a later event does not end.
    pub(crate) fn pointer_clause_holds_in_the_next_pass(
        &mut self,
        clause: &Expr,
        vars: &[(Var, Expr)],
        pass_bases: &[(Var, usize)],
    ) -> bool {
        let here = self.pointer_facts.clone();
        (self.pointer_facts).rename_terms(|t| crate::hir::prover::substitute_vars(t, vars));
        let memory_kept = pass_bases.iter().all(|(var, start)| {
            if !can_name(clause, var) {
                return true;
            }
            let facts = &self.pointer_facts;
            let Some(now) = facts.entries.get(var).map(|v| v.base) else {
                return false;
            };
            match (facts.memory.get(&now), facts.memory.get(start)) {
                _ if now == *start => true,
                (Some(now), Some(start)) => now.iter().all(|m| start.contains(m)),
                _ => false,
            }
        });
        let holds = memory_kept && self.prove_pointer_clause_here(clause).is_ok();
        self.pointer_facts = here;
        holds
    }

    /// The first event that a pass of the loop `body` can have, as its place and its reason.
    /// The body is not checked yet. So the type of an argument comes from the parameter of the
    /// callee, or from the variables before the loop and the `let`s of the body. A value of a type
    /// that the scan does not know can free memory.
    ///
    /// An event of a value whose type the scan does not know comes after the other events,
    /// because the value can have a type with no drop.
    fn loop_body_event(&mut self, body: &[Statement]) -> Option<(Span, String)> {
        let declared = self.types_of_body_variables(body);
        let mut events = Vec::new();
        self.statement_events(body, &declared, &mut events);
        // The fact of an `assume` runs no code.
        let mut in_an_assume = std::collections::HashSet::new();
        crate::syntax::visit_exprs(body, &mut |e| match e {
            Expr::FunctionCall(fc) if fc.name.as_ref() == crate::syntax::stmt::ASSUME => {
                for a in &fc.args {
                    crate::syntax::visit_expr(a, &mut |x| {
                        let at = x.span();
                        if at != Span::default() {
                            in_an_assume.insert((at.line, at.column));
                        }
                    });
                }
            }
            _ => {}
        });
        for s in body {
            // The parser gives some calls no place. Their note gives the line of the statement.
            let first = events.len();
            crate::syntax::visit_exprs(std::slice::from_ref(s), &mut |e| {
                let at = e.span();
                if !in_an_assume.contains(&(at.line, at.column)) {
                    self.expression_events(e, &declared, &mut events)
                }
            });
            for event in &mut events[first..] {
                if event.1 == Span::default() {
                    event.1 = s.span();
                }
            }
        }
        events
            .into_iter()
            .min_by_key(|(unknown, at, _)| (*unknown, at.line, at.column))
            .map(|(_, at, why)| (at, why))
    }

    /// The type of each variable that the loop `body` declares, by its ID, before the body is
    /// checked. The variable of a `let` has the type that the `let` writes, or the type of its
    /// value. Each other one is `Unknown`.
    fn types_of_body_variables(&self, body: &[Statement]) -> HashMap<LocalId, Type> {
        let BodyDeclarations { locals, lets, .. } = declarations_of_a_body(body);
        let mut types: HashMap<LocalId, Type> =
            locals.iter().map(|l| (*l, Type::Unknown)).collect();
        // A value can name the variable of another `let`. So the scan repeats until it finds no
        // new type.
        for _ in 0..lets.len() {
            let mut found = false;
            for (_, local, written, value) in &lets {
                let Some(local) = local.filter(|l| types[l] == Type::Unknown) else {
                    continue;
                };
                let ty = match written {
                    Some(t) => t.clone(),
                    None => self.scan_type(value, &types),
                };
                if ty != Type::Unknown {
                    types.insert(local, ty);
                    found = true;
                }
            }
            if !found {
                break;
            }
        }
        types
    }

    /// The events of the statements of one block, and of the loops in it, that are not in an
    /// expression: a drop, the end of the scope of a `let` whose value has a drop, an assignment
    /// that drops the old value, and the call of `next` in a `for` loop over an iterator.
    fn statement_events(
        &mut self,
        stmts: &[Statement],
        declared: &HashMap<LocalId, Type>,
        events: &mut Vec<(bool, Span, String)>,
    ) {
        for s in stmts {
            match s {
                // The checker writes a drop after it checks a block. So the scan sees one only
                // when the driver checks a body again, for the flat code generator. A drop that
                // only ends the lifetime of a value frees nothing.
                Statement::Drop(d) if !d.ends_lifetime => {
                    let at = self.errors.at;
                    events.push((false, at, format!("the drop of `{}`", d.name)))
                }
                Statement::LetDecl(l) => {
                    let ty = match &l.ty_ann {
                        Some(t) => t.clone(),
                        None => self.scan_type(&l.expr, declared),
                    };
                    if self.scan_type_drops(&ty) {
                        let why = format!(
                            "the end of the scope of `{}`, which drops its value",
                            l.name
                        );
                        events.push((ty == Type::Unknown, l.span, why));
                    }
                }
                Statement::Assign(AssignStmt { lhs, span, .. })
                | Statement::CompoundAssign(CompoundAssignStmt { lhs, span, .. }) => {
                    let ty = self.scan_type(lhs, declared);
                    if self.scan_type_drops(&ty) {
                        let why = "an assignment that drops the old value".to_string();
                        events.push((ty == Type::Unknown, *span, why));
                    }
                }
                Statement::ForLoop(l) => {
                    // A `for` loop over a tensor reads it by index, with no call of `next`.
                    let ty = self.scan_type(&l.iterable, declared);
                    if !matches!(*l.iterable, Expr::Range(_))
                        && !matches!(ty, Type::Tensor(..))
                        && self.type_can_free(&ty, 0)
                    {
                        let why = format!(
                            "the call to 'next' of the `for` loop, which can free memory through \
                             {}",
                            shown_argument(&l.iterable)
                        );
                        events.push((false, l.span, why));
                    }
                    self.statement_events(&l.body, declared, events);
                }
                Statement::Loop(l) => self.statement_events(&l.body, declared, events),
                _ => {}
            }
        }
    }

    /// The events of the expression `e` alone, and of the statements of each block in it.
    fn expression_events(
        &mut self,
        e: &Expr,
        declared: &HashMap<LocalId, Type>,
        events: &mut Vec<(bool, Span, String)>,
    ) {
        let spawn = "the `spawn`, whose task can free memory";
        match e {
            Expr::FunctionCall(fc) => {
                if let Some(why) = self.scan_call_event(fc, declared) {
                    events.push((false, fc.span, why));
                }
            }
            Expr::MethodCall(m) => {
                // The receiver and an argument for a parameter with a written `!frees` free
                // nothing.
                let ty = self.scan_type(&m.base, declared);
                let speculating = std::mem::replace(&mut self.speculating, true);
                let not_freed = self
                    .resolve_method_in_impls(&ty, &m.method_name, &mut HashMap::new())
                    .map_or(0, |(f, _)| {
                        crate::hir::check::pointer_clauses::not_freed_params(&f.params, &f.ensures)
                    });
                self.speculating = speculating;
                let arg = std::iter::once(&*m.base)
                    .chain(&m.args)
                    .enumerate()
                    .find(|&(i, a)| {
                        (i >= 32 || not_freed & (1 << i) == 0)
                            && self.scan_can_free(a, None, declared)
                    })
                    .map(|(_, a)| a);
                if let Some(a) = arg {
                    let why = format!(
                        "the call to '{}', which can free memory through {}",
                        m.method_name,
                        shown_argument(a)
                    );
                    events.push((false, m.span, why));
                }
            }
            Expr::IndirectCall(ic) => {
                let callee = self.scan_type(&ic.callee, declared);
                let params = match &callee {
                    Type::Function(params, ..) => Some(params.clone()),
                    _ => None,
                };
                let why = if params.is_none() && self.type_can_free(&callee, 0) {
                    Some(format!(
                        "the call of the closure {}, which can free memory through what it \
                         captures",
                        shown_argument(&ic.callee)
                    ))
                } else {
                    self.scan_argument_that_can_free(&ic.args, params.as_deref(), 0, declared)
                        .map(|a| {
                            format!(
                                "the call through {}, which can free memory through {a}",
                                shown_argument(&ic.callee)
                            )
                        })
                };
                if let Some(why) = why {
                    events.push((false, ic.span, why));
                }
            }
            Expr::InlineMlir(m)
                if !m.clobbers.is_empty()
                    || m.inputs
                        .iter()
                        .any(|(_, a, _)| self.scan_can_free(a, None, declared)) =>
            {
                let why = "the `mlir!` block, which can free memory".to_string();
                events.push((false, m.span, why));
            }
            Expr::SpawnOn(s) => {
                if let Some(v) = self.region_frees_through(&s.stmts, s.ret.as_deref(), declared) {
                    events.push((false, s.span, region_event(&v)));
                }
            }
            Expr::TaskBlock(t) if t.kind == TaskBlockKind::Spawn => {
                events.push((false, t.span, spawn.to_string()))
            }
            Expr::TaskBlock(t) => self.statement_events(&t.stmts, declared, events),
            Expr::If(i) => {
                self.statement_events(&i.then_block, declared, events);
                if let Some(b) = &i.else_block {
                    self.statement_events(b, declared, events);
                }
            }
            Expr::Match(m) => {
                for arm in &m.arms {
                    self.statement_events(&arm.body, declared, events);
                }
            }
            Expr::UnsafeBlock(u) => self.statement_events(&u.stmts, declared, events),
            // A `comptime` block runs when the program compiles, so its statements drop nothing
            // when the program runs.
            _ => {}
        }
    }

    /// The reason that the call `fc` in a loop body can free memory, if it can.
    fn scan_call_event(
        &mut self,
        fc: &FunctionCallExpr,
        declared: &HashMap<LocalId, Type>,
    ) -> Option<String> {
        let name = fc.name.as_ref();
        if ADDRESS_FUNCTIONS.contains(&plain_name(name)) || name == crate::syntax::stmt::ASSUME {
            return None;
        }
        // A call of a local variable, such as a closure. A variable that the body declares is not
        // in scope yet, so `declared` has its type. A call with no ID calls a function.
        let local = match fc.local {
            Some(l) if self.is_a_local_in_scope(l) => {
                self.lookup_local(&callee_of(fc)).map(|(t, _)| t.clone())
            }
            Some(l) => declared.get(&l).cloned(),
            None => None,
        };
        let params = match &local {
            Some(Type::Function(params, ..)) => Some(params.clone()),
            Some(t) if self.type_can_free(t, 0) => {
                return Some(format!(
                    "the call of the closure `{name}`, which can free memory through what it \
                     captures"
                ));
            }
            Some(_) => None,
            None => self.function_param_types(name),
        };
        let not_freed = if local.is_none() {
            self.not_freed_by(name)
        } else {
            0
        };
        let arg =
            self.scan_argument_that_can_free(&fc.args, params.as_deref(), not_freed, declared)?;
        Some(match local {
            Some(_) => format!("the call through `{name}`, which can free memory through {arg}"),
            None => format!("the call to '{name}', which can free memory through {arg}"),
        })
    }

    /// The first argument of `args` that can free memory, as the program wrote it. An argument
    /// for a parameter in `not_freed`, the `!frees` bits of the callee, frees nothing.
    fn scan_argument_that_can_free(
        &mut self,
        args: &[Expr],
        params: Option<&[Type]>,
        not_freed: u32,
        declared: &HashMap<LocalId, Type>,
    ) -> Option<String> {
        args.iter()
            .enumerate()
            .filter(|(i, _)| *i >= 32 || not_freed & (1 << i) == 0)
            .find(|(i, a)| self.scan_can_free(a, params.and_then(|p| p.get(*i)), declared))
            .map(|(_, a)| shown_argument(a))
    }

    /// Whether the argument `arg` in a loop body that is not checked yet can free memory. The
    /// type of its parameter `param` says it, and a type parameter counts as one that can.
    fn scan_can_free(
        &mut self,
        arg: &Expr,
        param: Option<&Type>,
        declared: &HashMap<LocalId, Type>,
    ) -> bool {
        let ty = match param {
            Some(p) => p.clone(),
            None => self.scan_type(arg, declared),
        };
        self.type_can_free(&ty, 0)
    }

    /// A variable from outside a `spawn on` region, with the statements `stmts` and the value
    /// `ret`, that can free memory. The task of the region reaches the memory of the code around
    /// it only through such a variable. `declared` holds the variables of a loop body that the
    /// checker has not checked yet. A variable that the region declares is not in scope yet.
    pub(crate) fn region_frees_through(
        &mut self,
        stmts: &[Statement],
        ret: Option<&Expr>,
        declared: &HashMap<LocalId, Type>,
    ) -> Option<crate::symbol::Symbol> {
        let mut uses: Vec<IdentifierExpr> = Vec::new();
        let mut note = |e: &Expr| {
            if let Expr::Identifier(id) = e {
                if !uses
                    .iter()
                    .any(|u| u.name == id.name && u.local == id.local)
                {
                    uses.push(id.clone());
                }
            }
        };
        crate::syntax::visit_exprs(stmts, &mut note);
        if let Some(r) = ret {
            crate::syntax::visit_expr(r, &mut note);
        }
        let found = uses.into_iter().find(|id| {
            let outside = (id.local)
                .is_some_and(|l| declared.contains_key(&l) || self.is_a_local_in_scope(l));
            outside && self.scan_can_free(&Expr::Identifier(id.clone()), None, declared)
        });
        found.map(|id| id.name)
    }

    /// Whether the drop of a value of the type `ty` can free memory.
    fn scan_type_drops(&mut self, ty: &Type) -> bool {
        matches!(ty, Type::Unknown | Type::Generic(..)) || !self.drops_glue(ty).is_empty()
    }

    /// The type of `e` in a loop body that is not checked yet, or `Unknown`. `declared` has the
    /// type of each variable of the body.
    fn scan_type(&self, e: &Expr, declared: &HashMap<LocalId, Type>) -> Type {
        let scalar = |t: &Type| matches!(t, Type::Scalar(_));
        let both_scalar = |a: &Expr, b: &Expr| {
            scalar(&self.scan_type(a, declared)) && scalar(&self.scan_type(b, declared))
        };
        match crate::syntax::bare_unsafe_value(e) {
            Expr::Number(n) => Type::Scalar(n.ty.clone().unwrap_or(ElementType::I64)),
            Expr::Identifier(id) => match id.local.and_then(|l| declared.get(&l)) {
                Some(t) => t.clone(),
                None => self.check_expr_type_probe(e),
            },
            Expr::BinaryOp(b) if both_scalar(&b.lhs, &b.rhs) => self.scan_type(&b.lhs, declared),
            Expr::RelationalOp(r) if both_scalar(&r.lhs, &r.rhs) => Type::Scalar(ElementType::Bool),
            Expr::LogicalOp(l) if both_scalar(&l.lhs, &l.rhs) => Type::Scalar(ElementType::Bool),
            Expr::UnaryOp(u) => match self.scan_type(&u.expr, declared) {
                t if scalar(&t) => t,
                _ => Type::Unknown,
            },
            // `offset(p, k)` has the type of `p`.
            Expr::FunctionCall(fc)
                if matches!(
                    plain_name(fc.name.as_ref()),
                    "offset" | "offset_mut" | "add" | "add_mut" | "sub" | "sub_mut"
                ) && !fc.args.is_empty() =>
            {
                self.scan_type(&fc.args[0], declared)
            }
            // A function that is not a variable has the return type that it declares.
            Expr::FunctionCall(fc) if fc.local.is_none() => self.check_expr_type_probe(e),
            Expr::Dereference(d) => match self.scan_type(&d.expr, declared) {
                Type::Pointer(inner, ..) | Type::Borrow { inner, .. } | Type::Ref(inner, _) => {
                    *inner
                }
                _ => Type::Unknown,
            },
            Expr::IndexAccess(ix) => match self.scan_type(&ix.base, declared) {
                Type::Pointer(inner, ..) if scalar(&inner) => *inner,
                Type::Tensor(el, dims, _) if dims.len() <= 1 => Type::Scalar(el),
                _ => Type::Unknown,
            },
            // A block with a value has the type of its last expression.
            Expr::UnsafeBlock(UnsafeBlockExpr { ret: Some(r), .. })
            | Expr::ComptimeBlock(ComptimeBlockExpr { ret: Some(r), .. }) => {
                self.scan_type(r, declared)
            }
            Expr::InlineMlir(m) => m
                .returns
                .clone()
                .unwrap_or_else(|| Type::Struct("void".into(), None)),
            e => {
                let mut names_the_body = false;
                crate::syntax::visit_expr(e, &mut |x| {
                    if let Expr::Identifier(id) = x {
                        names_the_body |= id.local.is_some_and(|l| declared.contains_key(&l));
                    }
                });
                if names_the_body {
                    Type::Unknown
                } else {
                    self.check_expr_type_probe(e)
                }
            }
        }
    }

    /// The call `expr` as the program wrote it, read before the check.
    pub(crate) fn written_call(&mut self, expr: &Expr) -> WrittenCall {
        let (name, at) = match (self.method_call_written.take(), expr) {
            (Some((name, at)), _) => (Some(name), at),
            (None, Expr::FunctionCall(fc)) => (Some(fc.name.clone()), fc.span),
            (None, Expr::MethodCall(m)) => (Some(m.method_name.clone()), m.span),
            (None, e) => (None, e.span()),
        };
        // The parser gives some calls no place, such as `(h.f)()`.
        let at = if at == Span::default() {
            self.errors.at
        } else {
            at
        };
        let local = match expr {
            Expr::FunctionCall(fc) if fc.local.is_some() => {
                self.lookup_local(&callee_of(fc)).map(|(t, _)| t.clone())
            }
            _ => None,
        };
        let local_can_free = local.map(|t| self.type_can_free(&t, 0));
        WrittenCall {
            name,
            local_can_free,
            at,
        }
    }

    /// Runs `events`, and then `changes`, the changes at the same place, as of a call or of a
    /// loop. The changes keep the facts that the events ended, so that the note of E8006 can name
    /// the event, as for a fact about `v.len` and `v.push(1i64)`.
    pub(crate) fn pointer_facts_events_then_changes(
        &mut self,
        events: impl FnOnce(&mut Self),
        changes: impl FnOnce(&mut Self),
    ) {
        let from = self.pointer_facts.ended.len();
        events(self);
        let ended = self.pointer_facts.ended[from..].to_vec();
        changes(self);
        for e in ended {
            if !self
                .pointer_facts
                .ended
                .iter()
                .any(|x| x.range.id == e.range.id)
            {
                self.pointer_facts.ended.push(e);
            }
        }
    }

    /// The owner that the argument `a` is, as `v`, or borrows, as `&v` and `&mut v`.
    fn owner_named_by(&self, a: &Expr) -> Option<String> {
        let e = match a {
            Expr::Borrow(b) => &*b.expr,
            e => e,
        };
        match e {
            Expr::Identifier(id) if self.pointer_facts.owners.contains(id.name.as_ref()) => {
                Some(id.name.to_string())
            }
            _ => None,
        }
    }

    /// A call with the arguments `args` gives a value of the type `result`. Each owner of `args`
    /// stops being one when another argument can free memory, because the call can then put
    /// memory or a pointer from outside into the owner. It also stops when the result can point
    /// into it.
    fn owners_at_a_call(&mut self, args: &[&Expr], result: &Type) {
        let named: Vec<String> = args.iter().filter_map(|a| self.owner_named_by(a)).collect();
        if named.is_empty() {
            return;
        }
        // A number points nowhere.
        let others: Vec<&Expr> = args
            .iter()
            .copied()
            .filter(|a| self.owner_named_by(a).is_none() && !matches!(a, Expr::Number(_)))
            .collect();
        let mut others_can_free = false;
        for a in others {
            let ty = self.check_expr_type_probe(a);
            others_can_free |= self.type_can_free(&ty, 0);
        }
        if others_can_free || self.type_can_point(result, 0) {
            for o in &named {
                self.pointer_facts.owners.remove(o);
            }
        }
    }

    /// After the call `expr` is checked and its value `requires` is proved: prove each pointer
    /// `requires` of the callee in safe code, and then apply the events of the call. `result` is
    /// the type of the value of the call.
    pub(crate) fn pointer_facts_at_call(
        &mut self,
        expr: &Expr,
        written: WrittenCall,
        result: &Type,
    ) {
        let WrittenCall {
            name: written,
            local_can_free,
            at,
        } = written;
        let written = written.as_deref();
        // The receiver of a method call that the check kept, and the function value of an
        // indirect call, are arguments too.
        let (name, args, callee): (&str, &[Expr], Option<&Expr>) = match expr {
            Expr::FunctionCall(fc) => (fc.name.as_ref(), &fc.args, None),
            Expr::MethodCall(m) => (m.method_name.as_ref(), &m.args, Some(&*m.base)),
            Expr::IndirectCall(ic) => ("", &ic.args, Some(&*ic.callee)),
            _ => return,
        };
        if !self.speculating {
            let trusted = self.in_unsafe_block || self.in_unsafe_fn;
            // A clause that a call in `unsafe` code trusts needs the `unsafe` (W1010).
            if self.prove_pointer_requires(name, args, &at, trusted) {
                self.unsafe_op_seen = true;
            }
        }
        if ADDRESS_FUNCTIONS.contains(&plain_name(name)) {
            return;
        }
        let shown = written.unwrap_or(name);
        // A call of a local closure gets the values that the closure captures. Its type does not
        // show them, so the call can free memory.
        let local_call = local_can_free.is_some();
        let why = if local_can_free == Some(true) {
            Some(format!(
                "the call of the closure `{shown}`, which can free memory through what it captures"
            ))
        } else {
            let params = self.call_param_types(name, expr);
            // An argument for a parameter with `!frees` frees nothing in the call.
            let not_freed = match expr {
                Expr::FunctionCall(_) if !local_call => self.not_freed_by(name),
                _ => 0,
            };
            let mut freeing: Vec<&Expr> = callee
                .filter(|c| self.argument_can_free(c, None))
                .into_iter()
                .collect();
            for (i, a) in args.iter().enumerate() {
                if (i >= 32 || not_freed & (1 << i) == 0)
                    && self.argument_can_free(a, params.as_ref().and_then(|p| p.get(i)))
                {
                    freeing.push(a);
                }
            }
            // A call that can free memory only through owners ends no fact.
            let only_owners = freeing.iter().all(|a| self.owner_named_by(a).is_some());
            let through = freeing.first().copied().filter(|_| !only_owners);
            // The check gives a call of a closure the closure value as an argument.
            let is_the_closure = |a: &Expr| match a {
                Expr::Borrow(b) => {
                    matches!(&*b.expr, Expr::Identifier(id) if id.name.as_ref() == shown)
                }
                Expr::Identifier(id) => id.name.as_ref() == shown,
                _ => false,
            };
            let closure = |c: String| {
                format!(
                    "the call of the closure {c}, which can free memory through what it captures"
                )
            };
            through.map(|a| match expr {
                Expr::IndirectCall(ic) if std::ptr::eq(&*ic.callee, a) => {
                    closure(shown_argument(a))
                }
                Expr::IndirectCall(ic) => format!(
                    "the call through {}, which can free memory through {}",
                    shown_argument(&ic.callee),
                    shown_argument(a)
                ),
                _ if local_call && is_the_closure(a) => closure(format!("`{shown}`")),
                _ if local_call => format!(
                    "the call through `{shown}`, which can free memory through {}",
                    shown_argument(a)
                ),
                _ => format!(
                    "the call to '{shown}', which can free memory through {}",
                    shown_argument(a)
                ),
            })
        };
        if let Some(why) = why {
            self.pointer_facts_event(at, |_| why);
        }
        let every: Vec<&Expr> = callee.into_iter().chain(args).collect();
        self.owners_at_a_call(&every, result);
        if !self.speculating && !local_call && matches!(expr, Expr::FunctionCall(_)) {
            self.add_facts_of_ensures(name, args, at, result);
        }
    }

    /// The parameters and the pointer `ensures` of the function `name`, when the checker knows
    /// it: a Vx function, an instance or an `extern` function.
    fn pointer_ensures_of(&self, name: &str) -> Option<(Params, Vec<Expr>)> {
        let clauses = |params: &[(crate::symbol::Symbol, Type)], ret: &Type, ensures: &[Expr]| {
            ensures
                .iter()
                .filter(|e| {
                    read_clause(e).is_some()
                        && crate::hir::check::pointer_clauses::read_pointer_clause(
                            "", params, ret, true, e,
                        )
                        .is_ok()
                })
                .cloned()
                .collect::<Vec<Expr>>()
        };
        let function = self.env.syntax_functions.get(name).copied().or_else(|| {
            self.mono
                .functions
                .iter()
                .find(|(f, _)| f.name.as_ref() == name)
                .map(|(f, _)| f)
        });
        if let Some(f) = function {
            return Some((
                f.params.clone(),
                clauses(&f.params, &f.return_type, &f.ensures),
            ));
        }
        let ext = self.env.externs.iter().find(|e| e.name.as_ref() == name)?;
        let ensures = clauses(&ext.params, &ext.return_type, &ext.ensures);
        Some((ext.params.clone(), ensures))
    }

    /// After the events of the call at `at` to `name`: the facts of its pointer `ensures`. In
    /// each clause, each parameter stands for its argument, and `return` for the result. The
    /// result, of the type `result`, gets a new base.
    fn add_facts_of_ensures(&mut self, name: &str, args: &[Expr], at: Span, result: &Type) {
        let Some((params, clauses)) = self.pointer_ensures_of(name) else {
            return;
        };
        if clauses.is_empty() {
            return;
        }
        let mut names = HashMap::new();
        for (i, ((param, _), arg)) in params.iter().zip(args).enumerate() {
            let arg = crate::hir::prover::without_borrow(arg);
            let value = if crate::hir::prover::is_modelled(arg) {
                arg.clone()
            } else {
                Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: format!("$arg_{}_{}_{i}", at.line, at.column).into(),
                    span: at,
                })
            };
            names.insert(param.clone(), value);
        }
        names.insert("return".into(), result_name(at));
        let is_return =
            |p: &&Expr| matches!(p, Expr::Identifier(id) if id.name.as_ref() == "return");
        let about_the_result = clauses
            .iter()
            .any(|c| read_clause(c).is_some_and(|(_, pointers, _)| pointers.iter().any(is_return)));
        let value = if about_the_result {
            self.call_result_value(args)
        } else {
            None
        };
        if let Some(v) = &value {
            self.pointer_facts
                .results
                .insert((at.line, at.column), (v.clone(), element_of(result)));
        }
        for clause in &clauses {
            let Some((function, pointers, len)) = read_clause(clause) else {
                continue;
            };
            let values: Option<Vec<PointerValue>> = pointers
                .iter()
                .map(|p| match p {
                    Expr::Identifier(id) if id.name.as_ref() == "return" => value.clone(),
                    Expr::Identifier(id) => {
                        let i = params.iter().position(|(n, _)| n == &id.name)?;
                        let arg = args.get(i)?.clone();
                        let v = self.pointer_value(&arg, None);
                        let to = concrete_element_of(&params[i].1);
                        Some(self.as_pointer_to(&arg, v, to.as_ref()))
                    }
                    _ => None,
                })
                .collect();
            let Some(values) = values else {
                continue;
            };
            let n = crate::hir::prover::substitute_names(len, &names);
            let writable = match pointers[0] {
                Expr::Identifier(id) if id.name.as_ref() == "return" => writes_through(result),
                p => names_a_mut_pointer(&params, p),
            };
            self.add_pointer_fact(function, &values, n, writable);
        }
    }

    /// The fact `function(values, n)`, such as `valid(p, n)`, from an `ensures` or an `assume`.
    /// `writable` says whether the program can write the memory.
    fn add_pointer_fact(
        &mut self,
        function: &str,
        values: &[PointerValue],
        n: Expr,
        writable: bool,
    ) {
        if function == "overlaps" {
            self.pointer_fact_ids += 1;
            let id = self.pointer_fact_ids;
            let len = self.with_local_ids(n);
            self.pointer_facts.aparts.push(Apart {
                id,
                first: (values[0].base, values[0].offset.clone()),
                second: (values[1].base, values[1].offset.clone()),
                len,
            });
            return;
        }
        let v = &values[0];
        let kind = if function == "valid" {
            Kind::Valid
        } else {
            Kind::Init
        };
        if kind == Kind::Valid && crate::hir::prover::is_modelled(&n) {
            self.add_fact(Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(n.clone()),
                op: RelationalOp::Ge,
                rhs: Box::new(zero()),
                span: Span::default(),
                operand_ty: None,
            }));
        }
        let other_memory = self
            .pointer_facts
            .memory
            .get(&v.base)
            .is_some_and(|ms| ms.contains(&Memory::Other));
        let lo = v.offset.clone();
        let hi = lo.iter().cloned().chain([n.clone()]).collect();
        if let Some(&(_, _, spawn)) = self.pointer_facts.tasks.last().filter(|_| other_memory) {
            // The fact does not start, and the note of E8006 names the `spawn`.
            self.pointer_fact_ids += 1;
            let range = Range {
                id: self.pointer_fact_ids,
                kind,
                base: v.base,
                lo,
                hi,
                merged: false,
                writable,
            };
            let why = "the `spawn`, whose task can free memory until its `join()`".to_string();
            self.pointer_facts.ended.push(Ended {
                range,
                at: spawn,
                why,
            });
            return;
        }
        self.add_range(kind, v.base, lo, hi, writable);
    }

    /// A new base for the result of a call with the arguments `args`. Its memory is other memory
    /// and the local memory of each variable that an argument can point into. `None` when the
    /// checker does not know where an argument can point.
    fn call_result_value(&mut self, args: &[Expr]) -> Option<PointerValue> {
        let mut memory = vec![Memory::Other];
        for arg in args {
            for m in self.locals_an_argument_reaches(arg)? {
                if !memory.contains(&m) {
                    memory.push(m);
                }
            }
        }
        Some(PointerValue {
            base: self.new_base_in(memory),
            offset: Vec::new(),
        })
    }

    /// The local memory of each variable that the argument `arg` can point into, or `None` when
    /// the checker does not know it. A reference parameter that the body does not assign points
    /// into the memory of the caller.
    fn locals_an_argument_reaches(&mut self, arg: &Expr) -> Option<Vec<Memory>> {
        fn root(e: &Expr) -> Option<&IdentifierExpr> {
            match e {
                Expr::Identifier(id) => Some(id),
                Expr::MemberAccess(m) => root(&m.base),
                _ => None,
            }
        }
        // A number, and arithmetic on numbers, points nowhere.
        if crate::hir::prover::is_modelled(arg) && !matches!(arg, Expr::Identifier(_)) {
            return Some(Vec::new());
        }
        let ty = self.check_expr_type_probe(arg);
        if matches!(ty, Type::Scalar(ref e) if !matches!(e, ElementType::Generic(_)))
            || matches!(ty, Type::Function(..) | Type::Simd(..))
        {
            return Some(Vec::new());
        }
        // The use `id` names the parameter itself, also when a `let` of its name is somewhere in
        // the body.
        let a_caller_reference = |c: &Self, id: &IdentifierExpr| {
            id.local
                .is_some_and(|l| c.borrow.current_params.contains_key(&l))
                && !c.pointer_function.params_changed.contains(&Var::of(id))
                && matches!(c.type_of_local(id), Some(Type::Borrow { .. }))
        };
        match arg {
            Expr::Borrow(b) => {
                let var = root(&b.expr)?;
                if a_caller_reference(self, var) {
                    return Some(Vec::new());
                }
                let var_ty = self.type_of_local(var).cloned()?;
                if matches!(
                    var_ty,
                    Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..)
                ) {
                    return None;
                }
                let drops =
                    matches!(var_ty, Type::Generic(..)) || !self.drops_glue(&var_ty).is_empty();
                Some(vec![Memory::Local {
                    var: self.var_of_use_without_assert(var),
                    drops,
                }])
            }
            Expr::Identifier(id) if a_caller_reference(self, id) => Some(Vec::new()),
            _ if matches!(ty, Type::Pointer(..)) => {
                let v = self.pointer_value(arg, None);
                let memory = self
                    .pointer_facts
                    .memory
                    .get(&v.base)
                    .cloned()
                    .unwrap_or_default();
                Some(memory.into_iter().filter(|m| *m != Memory::Other).collect())
            }
            _ => None,
        }
    }

    /// The parameter types of the function that the call `expr` to `name` calls, when the
    /// checker knows them.
    pub(crate) fn call_param_types(&self, name: &str, expr: &Expr) -> Option<Vec<Type>> {
        let from_type = |t: Type| match t {
            Type::Function(params, ..) | Type::Closure(params, _) => Some(params),
            _ => None,
        };
        match expr {
            Expr::IndirectCall(ic) => from_type(self.check_expr_type_probe(&ic.callee)),
            Expr::FunctionCall(fc) if fc.local.is_some() => {
                from_type(self.lookup_local(&callee_of(fc))?.0.clone())
            }
            Expr::FunctionCall(_) => self.function_param_types(name),
            _ => None,
        }
    }

    /// The parameter types of the function `name`, when the checker knows them.
    fn function_param_types(&self, name: &str) -> Option<Vec<Type>> {
        self.env
            .functions
            .get(name)
            .map(|f| f.2.clone())
            .or_else(|| {
                self.mono
                    .functions
                    .iter()
                    .find(|(f, _)| f.name.as_ref() == name)
                    .map(|(f, _)| f.params.iter().map(|(_, t)| t.clone()).collect())
            })
    }

    /// Whether the argument `arg` can free memory. The type of its parameter `param` says it
    /// when it has no type parameter, because an argument has the type of its parameter.
    fn argument_can_free(&mut self, arg: &Expr, param: Option<&Type>) -> bool {
        match param {
            Some(p) if !p.has_generic_params() => self.type_can_free(p, 0),
            _ => {
                let ty = self.check_expr_type_probe(arg);
                self.type_can_free(&ty, 0)
            }
        }
    }

    /// E8006 for each pointer `requires` of the callee `name` that the facts do not prove. With
    /// `trusted`, for a call in `unsafe` code, each such clause goes in the audit instead, and the
    /// result says whether there is one.
    fn prove_pointer_requires(
        &mut self,
        name: &str,
        args: &[Expr],
        span: &Span,
        trusted: bool,
    ) -> bool {
        let callee = self.env.syntax_functions.get(name).copied().or_else(|| {
            self.mono
                .functions
                .iter()
                .find(|(f, _)| f.name.as_ref() == name)
                .map(|(f, _)| f)
        });
        let Some((params, clauses)) = callee.map(|f| {
            let clauses: Vec<Expr> = f
                .requires
                .iter()
                .filter(|e| read_clause(e).is_some())
                .cloned()
                .collect();
            (f.params.clone(), clauses)
        }) else {
            return false;
        };
        if clauses.is_empty() {
            return false;
        }
        let mut any_trusted = false;
        let mut names = HashMap::new();
        for (i, ((param, _), arg)) in params.iter().zip(args).enumerate() {
            let value = if crate::hir::prover::is_modelled(arg) {
                arg.clone()
            } else {
                Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: format!("$arg_{}_{}_{i}", span.line, span.column).into(),
                    span: *span,
                })
            };
            names.insert(param.clone(), value);
        }
        let arg_of = |p: &Expr| match p {
            Expr::Identifier(id) => {
                let i = params.iter().position(|(n, _)| n == &id.name)?;
                Some((args.get(i)?, &params[i].1))
            }
            _ => None,
        };
        for clause in &clauses {
            let Some((function, pointers, len)) = read_clause(clause) else {
                continue;
            };
            let Some(values): Option<Vec<PointerValue>> = pointers
                .iter()
                .map(|p| {
                    let (a, param) = arg_of(p)?;
                    let v = self.pointer_value(a, None);
                    Some(self.as_pointer_to(a, v, concrete_element_of(param).as_ref()))
                })
                .collect()
            else {
                continue;
            };
            let m = crate::hir::prover::substitute_names(len, &names);
            let writable = names_a_mut_pointer(&params, pointers[0]);
            let goal = self.pointer_goal(function, &values, &m, None, writable);
            let proof = self.try_prove_exact(&goal);
            if proof == Ok(true) {
                continue;
            }
            if trusted {
                let what = format!(
                    "a call in `unsafe` code trusts `{}` of `{}`, which the compiler cannot prove",
                    clause_source(clause),
                    self.shown_callee(name)
                );
                self.note_trusted(*span, what);
                any_trusted = true;
                continue;
            }
            let ended = self.ended_fact_that_proves(function, &values, &m, writable);
            let lost = match ended {
                Some(_) => None,
                None => self.note_of_a_lost_invariant(|c| c.prove_exact(&goal)),
            };
            let read_only = self.read_only_note(function, &values, &m, writable);
            if let Err(e) = &proof {
                self.warn_about_the_solver(e);
            }
            let error = self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E8006,
                format!(
                    "this call to '{}' may not meet its precondition `{}`: the compiler cannot \
                     prove it from what is known here",
                    self.shown_callee(name),
                    clause_source(clause)
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
            if let Some((at, why)) = ended {
                error.notes.push(crate::diagnostic::Note {
                    message: format!("a fact that proves it ended at {why}").into(),
                    span: Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                });
            }
            error.notes.extend(lost);
            error.notes.extend(read_only);
        }
        any_trusted
    }

    /// The last event that ended a fact that would prove the clause, as its place and reason.
    fn ended_fact_that_proves(
        &mut self,
        function: &str,
        values: &[PointerValue],
        m: &Expr,
        writable: bool,
    ) -> Option<(Span, String)> {
        let ended: Vec<Ended> = self
            .pointer_facts
            .ended
            .iter()
            .filter(|e| values.iter().any(|v| v.base == e.range.base))
            .cloned()
            .collect();
        ended.into_iter().rev().find_map(|e| {
            let goal = self.pointer_goal(function, values, m, Some(&e.range), writable);
            // The fact held, so its range was not negative. A change at its event can hide that.
            let negative = le(sum(&e.range.hi, &[&one()]), sum(&e.range.lo, &[]));
            self.prove_exact(&Exact::Or(vec![negative, goal]))
                .then_some((e.at, e.why))
        })
    }

    /// For an error about `valid` of a `*mut` pointer (`writable`): a note when the facts prove
    /// the clause only for a read.
    fn read_only_note(
        &mut self,
        function: &str,
        values: &[PointerValue],
        m: &Expr,
        writable: bool,
    ) -> Option<crate::diagnostic::Note> {
        if function != "valid" || !writable {
            return None;
        }
        let goal = self.pointer_goal(function, values, m, None, false);
        self.prove_exact(&goal).then(|| crate::diagnostic::Note {
            message: "the compiler knows only that the program can read this memory, as for a \
                      string literal or `&x`. `valid` for a `*mut` pointer needs memory that the \
                      program can write"
                .into(),
            span: None,
        })
    }

    /// The callee `name` as the program wrote it: an instance of a generic function, such as
    /// `sum$i64`, is shown as `sum`, and a method, such as `Rng$fill_f32`, as `Rng::fill_f32`.
    pub(crate) fn shown_callee(&self, name: &str) -> String {
        match name.split_once('$') {
            Some((first, _)) if self.env.generic_functions.contains_key(first) => first.to_string(),
            Some((ty, method))
                if !method.contains('$')
                    && (self.env.structs.contains_key(ty) || self.env.enums.contains_key(ty)) =>
            {
                format!("{ty}::{method}")
            }
            _ => name.to_string(),
        }
    }

    /// Before a new fact `Init(base, lo, hi)`: whether another `Init` fact of the base takes its
    /// place. A fact that covers the new range does. So does a fact whose range touches or
    /// overlaps it: the two become one merged fact, from the lower `lo` to the higher `hi`. Then
    /// no chain of three facts forms, and a goal needs at most two facts.
    ///
    /// The solver answers only a few questions for each new fact, so a function with many writes
    /// takes time linear in their number. A question that the form of its ranges decides needs no
    /// solver. A merge that the limit misses only leaves two facts where one could be.
    fn merge_init(&mut self, base: usize, lo: &[Expr], hi: &[Expr]) -> bool {
        let mut same: Vec<Range> = self
            .pointer_facts
            .ranges
            .iter()
            .filter(|r| r.kind == Kind::Init && r.base == base)
            .cloned()
            .collect();
        // A merged fact grows in place, so it comes first. Then the newest facts come first.
        same.sort_by_key(|r| (!r.merged, std::cmp::Reverse(r.id)));
        let holds = |c: &mut Self, goal: Exact| {
            c.decide_by_form(&goal)
                .unwrap_or_else(|| c.prove_exact(&goal))
        };
        let at_most = |a: &[Expr], b: &[Expr]| le(sum(a, &[]), sum(b, &[]));
        let below = |a: &[Expr], b: &[Expr]| le(sum(a, &[&one()]), sum(b, &[]));
        // Each way to take the new fact's place needs the two ranges to touch, when neither range
        // is negative. A fact that may not touch it needs no more questions. Only the first few
        // facts that need the solver for this question get it.
        let mut solver_questions = 4;
        let touches: Vec<bool> = same
            .iter()
            .map(|r| {
                let touch = Exact::And(vec![at_most(&r.lo, hi), at_most(lo, &r.hi)]);
                let goal = Exact::Or(vec![touch, below(hi, lo), below(&r.hi, &r.lo)]);
                self.decide_by_form(&goal).unwrap_or_else(|| {
                    solver_questions > 0 && {
                        solver_questions -= 1;
                        self.prove_exact(&goal)
                    }
                })
            })
            .collect();
        let same: Vec<Range> = same
            .into_iter()
            .zip(touches)
            .filter_map(|(r, touches)| touches.then_some(r))
            .collect();
        for r in &same {
            if holds(
                self,
                Exact::And(vec![at_most(&r.lo, lo), at_most(hi, &r.hi)]),
            ) {
                return true;
            }
        }
        for r in same {
            let new_after = [at_most(&r.lo, lo), at_most(lo, &r.hi), at_most(&r.hi, hi)];
            let new_before = [at_most(lo, &r.lo), at_most(&r.lo, hi), at_most(hi, &r.hi)];
            let new_covers = [at_most(lo, &r.lo), at_most(&r.hi, hi)];
            let (new_lo, new_hi) = if holds(self, Exact::And(new_after.into())) {
                (r.lo.clone(), hi.to_vec())
            } else if holds(self, Exact::And(new_before.into())) {
                (lo.to_vec(), r.hi.clone())
            } else if holds(self, Exact::And(new_covers.into())) {
                (lo.to_vec(), hi.to_vec())
            } else {
                continue;
            };
            self.pointer_fact_ids += 1;
            let merged = Range {
                id: self.pointer_fact_ids,
                kind: Kind::Init,
                base,
                lo: new_lo,
                hi: new_hi,
                merged: true,
                writable: false,
            };
            let ranges = &mut self.pointer_facts.ranges;
            match ranges.iter_mut().find(|f| f.id == r.id && f.merged) {
                Some(f) => *f = merged,
                None => ranges.push(merged),
            }
            return true;
        }
        false
    }

    /// The goal that proves `valid`, `initialized` or `!overlaps` for the pointer values
    /// `values` and the length `m`, from one fact or two. `extra` is one more range to use. With
    /// `writable`, `valid` uses only facts about memory that the program can write.
    fn pointer_goal(
        &self,
        function: &str,
        values: &[PointerValue],
        m: &Expr,
        extra: Option<&Range>,
        writable: bool,
    ) -> Exact {
        let facts = &self.pointer_facts;
        let ranges = || facts.ranges.iter().chain(extra);
        let within = |r: &Range, v: &PointerValue| {
            Exact::And(vec![
                le(sum(&r.lo, &[]), sum(&v.offset, &[])),
                le(sum(&v.offset, &[m]), sum(&r.hi, &[])),
            ])
        };
        match function {
            "valid" | "initialized" => {
                let kind = if function == "valid" {
                    Kind::Valid
                } else {
                    Kind::Init
                };
                let v = &values[0];
                let mine: Vec<&Range> = ranges()
                    .filter(|r| r.kind == kind && r.base == v.base)
                    .filter(|r| kind == Kind::Init || !writable || r.writable)
                    .collect();
                let mut goals: Vec<Exact> = mine.iter().map(|r| within(r, v)).collect();
                // Two facts: the first holds the start, and the second the end. `Init` ranges
                // can touch. `Valid` ranges must share an element, because two allocations can
                // sit next to each other.
                for a in &mine {
                    for b in mine.iter().filter(|b| b.id != a.id) {
                        let joins = match kind {
                            Kind::Init => le(sum(&b.lo, &[]), sum(&a.hi, &[])),
                            Kind::Valid => le(sum(&b.lo, &[&one()]), sum(&a.hi, &[])),
                        };
                        goals.push(Exact::And(vec![
                            le(sum(&a.lo, &[]), sum(&v.offset, &[])),
                            le(sum(&a.lo, &[]), sum(&b.lo, &[])),
                            joins,
                            le(sum(&v.offset, &[m]), sum(&b.hi, &[])),
                        ]));
                    }
                }
                // Zero elements hold values. `valid(p, 0)` still says that `p` is not null.
                if kind == Kind::Init {
                    goals.push(le(term(m.clone()), term(zero())));
                }
                Exact::And(vec![le(term(zero()), term(m.clone())), Exact::Or(goals)])
            }
            _ => {
                let (a, b) = (&values[0], &values[1]);
                let mut goals = vec![le(term(m.clone()), term(zero()))];
                if a.base == b.base {
                    for r in ranges().filter(|r| r.kind == Kind::Valid && r.base == a.base) {
                        goals.push(Exact::And(vec![
                            within(r, a),
                            within(r, b),
                            Exact::Or(vec![
                                le(sum(&a.offset, &[m]), sum(&b.offset, &[])),
                                le(sum(&b.offset, &[m]), sum(&a.offset, &[])),
                            ]),
                        ]));
                    }
                }
                for apart in &facts.aparts {
                    for (x, y) in [(a, b), (b, a)] {
                        if apart.first.0 == x.base && apart.second.0 == y.base {
                            let window = |(_, lo): &(usize, Vec<Expr>), v: &PointerValue| {
                                Exact::And(vec![
                                    le(sum(lo, &[]), sum(&v.offset, &[])),
                                    le(sum(&v.offset, &[m]), sum(lo, &[&apart.len])),
                                ])
                            };
                            goals.push(Exact::And(vec![
                                window(&apart.first, x),
                                window(&apart.second, y),
                            ]));
                        }
                    }
                }
                Exact::Or(goals)
            }
        }
    }
}

/// The event of a `spawn on` region whose task can free memory through the variable `v`, for the
/// note of E8006.
pub(crate) fn region_event(v: &str) -> String {
    format!("the `spawn on` region, whose task can free memory through `{v}`")
}

/// The argument `e` as the program wrote it, for the note of E8006.
fn shown_argument(e: &Expr) -> String {
    fn text(e: &Expr) -> Option<String> {
        match e {
            Expr::Borrow(b) => {
                let mutable = if b.is_mut { "mut " } else { "" };
                Some(format!("&{mutable}{}", text(&b.expr)?))
            }
            Expr::Dereference(d) => Some(format!("*{}", text(&d.expr)?)),
            Expr::AsCast(c) => text(&c.expr),
            e => crate::hir::prover::to_source(e),
        }
    }
    text(crate::syntax::bare_unsafe_value(e))
        .map_or_else(|| "an argument".to_string(), |t| format!("`{t}`"))
}

/// The clause as the program wrote it, for an error.
pub(crate) fn clause_source(e: &Expr) -> String {
    let Some((function, pointers, len)) = read_clause(e) else {
        return String::new();
    };
    let args: Vec<String> = pointers
        .iter()
        .copied()
        .chain(std::iter::once(len))
        .map(|a| crate::hir::prover::to_source(a).unwrap_or_else(|| "..".to_string()))
        .collect();
    let not = if function == "overlaps" { "!" } else { "" };
    format!("{not}{function}({})", args.join(", "))
}

/// The variable that the call `fc` calls through, such as a closure, as a use with its ID.
fn callee_of(fc: &FunctionCallExpr) -> IdentifierExpr {
    IdentifierExpr {
        local: fc.local,
        name: fc.name.clone(),
        span: fc.span,
    }
}
