//===- check submodule - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// One expression family's type checks, split out of the former 5000-line `hir/expr.rs` along the
// `check_expr_type_flag` dispatch seam. An additional
// `impl TypeChecker` block; moves only, zero logic change. Reaches the shared types and helpers via
// `use super::super::*`, exactly as `expr.rs` uses `use super::*`.
//
// A transfer is checked in phases, one function each: resolve the edge, pick the lowering that
// runs on it, record the route and the traffic it moves, discharge the seam obligation, and give
// the result its new type. `check_transfer_expr` is the order they run in.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::hir::check::tasks::{TaskLevel, TaskRun};
use crate::hir::check_state::MemoryCopy;
use crate::hir::decl_check::DeviceEnd;
use crate::syntax::types::transfer_token_inner as token_inner;

/// What resolving a transfer's edge produced: where the value is, where it is going, the route
/// the hardware takes between them, and what that route costs. Every later phase reads it.
pub(crate) struct ResolvedEdge {
    /// The type of the value being moved.
    pub inner_ty: Type,
    pub source_mem: MemorySpace,
    pub target_mem: MemorySpace,
    /// The device holding the source or target value, when it belongs to a topology with `count:`.
    pub source_device: DeviceEnd,
    pub target_device: DeviceEnd,
    /// Every space the value passes through, source first. More than two means the transfer is
    /// staged, and gets rewritten into a chain of single hops.
    pub path: Vec<MemorySpace>,
    /// The cost graph's total for the route, which is the reachability cost rather than the
    /// bandwidth-derived one below.
    pub graph_cost: u32,
    /// Bytes this transfer moves, when the tile's shape is statically known.
    pub moved_bytes: Option<u64>,
    /// The bandwidth-derived (roofline) cost, with the unit it is in and which declaration it
    /// came from. Set when the declarations supply a rate for this edge; `graph_cost` is what
    /// the router used either way.
    pub derived_cost: Option<u64>,
    pub derived_unit: Option<crate::syntax::RatePer>,
    pub cost_source: Option<crate::report::CostSource>,
}

/// A tensor that a type places in a memory.
struct PlacedTensor {
    elem: ElementType,
    dims: Vec<Dim>,
    /// The copy of the memory that holds it.
    copy: MemoryCopy,
    /// The device that the placement names, or `None` when it names only a memory.
    device: Option<Topology>,
}

/// What `collect_single_lets` gathers: how many times the function declares each name, and
/// each `let` that has no `mut`.
#[derive(Default)]
struct SingleLets {
    declarations: std::collections::HashMap<String, usize>,
    lets: std::collections::HashMap<String, Option<u64>>,
}

impl SingleLets {
    fn declare(&mut self, name: &str) {
        *self.declarations.entry(name.to_string()).or_default() += 1;
    }

    /// Declare the names of one block of statements, and of the loops in it. This function
    /// does not follow a block inside an expression. The caller finds each of those.
    fn declare_block(&mut self, stmts: &[Statement]) {
        for s in stmts {
            match s {
                Statement::LetDecl(l) => {
                    self.declare(l.name.as_ref());
                    if !l.is_mut {
                        self.lets
                            .insert(l.name.as_ref().to_string(), whole_number(&l.expr));
                    }
                }
                Statement::ForLoop(f) => {
                    self.declare(&f.iter);
                    self.declare_block(&f.body);
                }
                Statement::Loop(l) => self.declare_block(&l.body),
                // These hold no statements and declare no name.
                Statement::Return(_)
                | Statement::ExprStmt(_)
                | Statement::Assign(_)
                | Statement::CompoundAssign(_)
                | Statement::Assert(_)
                | Statement::Break(_)
                | Statement::Continue(_)
                | Statement::MacroCall(_)
                | Statement::Drop(_)
                | Statement::Error(_) => {}
            }
        }
    }
}

/// The whole number that a literal such as `42` or `42.0` states. `largest_exact_whole_number`
/// says if a tensor element holds this number as the literal states it.
fn whole_number(e: &Expr) -> Option<u64> {
    let Expr::Number(n) = e else { return None };
    let text = n.value.as_ref();
    if let Ok(whole) = text.parse::<u64>() {
        return Some(whole);
    }
    if !crate::syntax::types::is_float_literal_spelling(text) {
        return None;
    }
    // An f64 holds each whole number up to 2^53.
    const F64_EXACT_WHOLE_MAX: f64 = (1u64 << 53) as f64;
    let value = text.parse::<f64>().ok()?;
    (value.fract() == 0.0 && (0.0..=F64_EXACT_WHOLE_MAX).contains(&value)).then_some(value as u64)
}

/// The largest whole number `n` for which an element of type `elem` holds each whole number
/// from 0 to `n` with no rounding. A float literal above it can round to the value of another
/// literal, so its digits do not say which value the element holds. `None` for a type that
/// does not hold 0, or that does not hold numbers.
fn largest_exact_whole_number(elem: &ElementType) -> Option<u64> {
    // For a float type, 2 to the power of the number of bits in its significand.
    match elem {
        ElementType::F64 => Some(1 << 53),
        ElementType::F32 => Some(1 << 24),
        ElementType::F16 => Some(1 << 11),
        ElementType::BF16 => Some(1 << 8),
        ElementType::F8E4M3 => Some(1 << 4),
        ElementType::F8E5M2 => Some(1 << 3),
        ElementType::F4E2M1 => Some(1 << 2),
        // The compiler refuses an integer literal that does not fit its type.
        ElementType::I4
        | ElementType::U4
        | ElementType::I8
        | ElementType::U8
        | ElementType::I16
        | ElementType::U16
        | ElementType::I32
        | ElementType::U32
        | ElementType::I64
        | ElementType::U64
        | ElementType::I128
        | ElementType::U128
        | ElementType::I256
        | ElementType::U256
        | ElementType::USize => Some(u64::MAX),
        // This type holds only powers of two, so it does not hold 0.
        ElementType::F8E8M0 => None,
        ElementType::Bool | ElementType::Generic(_) => None,
    }
}

/// The blocks of statements that `e` holds itself. The blocks inside its sub-expressions are
/// not in the list: `visit_expr` reaches each of those expressions.
fn own_blocks(e: &Expr) -> Vec<&[Statement]> {
    match e {
        Expr::If(i) => std::iter::once(i.then_block.as_slice())
            .chain(i.else_block.as_deref())
            .collect(),
        Expr::Match(m) => m.arms.iter().map(|arm| arm.body.as_slice()).collect(),
        Expr::UnsafeBlock(b) => vec![&b.stmts],
        Expr::ComptimeBlock(b) => vec![&b.stmts],
        Expr::SpawnOn(b) => vec![&b.stmts],
        Expr::TaskBlock(b) => vec![&b.stmts],
        // These hold no statements.
        Expr::Identifier(_)
        | Expr::EnumVariant(_)
        | Expr::Number(_)
        | Expr::StringLiteral(_)
        | Expr::Transfer(_)
        | Expr::TransferPredicate(_)
        | Expr::FunctionCall(_)
        | Expr::IndirectCall(_)
        | Expr::Array(_)
        | Expr::MemberAccess(_)
        | Expr::IndexAccess(_)
        | Expr::MethodCall(_)
        | Expr::BinaryOp(_)
        | Expr::RelationalOp(_)
        | Expr::LogicalOp(_)
        | Expr::UnaryOp(_)
        | Expr::Borrow(_)
        | Expr::Dereference(_)
        | Expr::StructInit(_)
        | Expr::MemorySpace(_)
        | Expr::Topology(_)
        | Expr::Range(_)
        | Expr::Grad(_)
        | Expr::Vjp(_)
        | Expr::Jvp(_)
        | Expr::VecMacro(_)
        | Expr::Closure(_)
        | Expr::MacroCall(_)
        | Expr::AsCast(_)
        | Expr::Print(_)
        | Expr::Println(_)
        | Expr::SizeOf(_)
        | Expr::InlineMlir(_) => Vec::new(),
    }
}

/// Whether one of `stmts` is a `return`, or is a loop with a `return` in its body.
fn block_has_a_return(stmts: &[Statement]) -> bool {
    stmts.iter().any(|s| match s {
        Statement::Return(_) => true,
        Statement::ForLoop(l) => block_has_a_return(&l.body),
        Statement::Loop(l) => block_has_a_return(&l.body),
        _ => false,
    })
}

/// Adds the name of each `let` in `s` to `names`, at any depth.
fn add_let_names(s: &Statement, names: &mut std::collections::HashSet<String>) {
    // The `let`s of one block and of the loops in it. A block inside an expression is a
    // block that `visit_exprs` finds.
    fn of_block(stmts: &[Statement], names: &mut std::collections::HashSet<String>) {
        for s in stmts {
            match s {
                Statement::LetDecl(l) => {
                    names.insert(l.name.as_ref().to_string());
                }
                Statement::ForLoop(l) => of_block(&l.body, names),
                Statement::Loop(l) => of_block(&l.body, names),
                _ => {}
            }
        }
    }
    let s = std::slice::from_ref(s);
    of_block(s, names);
    crate::syntax::visit_exprs(s, &mut |e| {
        for block in own_blocks(e) {
            of_block(block, names);
        }
    });
}

/// Whether `s` has a `return` inside it, at any depth. For a `return` statement, the answer
/// is about the value it returns. A `return` in the body of a closure counts too, although it
/// leaves only the closure.
fn has_a_return_inside(s: &Statement) -> bool {
    let mut found = false;
    let mut look = |e: &Expr| found |= own_blocks(e).into_iter().any(block_has_a_return);
    match s {
        Statement::Return(r) => {
            if let Some(value) = &r.expr {
                crate::syntax::visit_expr(value, &mut look);
            }
        }
        _ => {
            crate::syntax::visit_exprs(std::slice::from_ref(s), &mut look);
            found |= block_has_a_return(std::slice::from_ref(s));
        }
    }
    found
}

impl<'a> TypeChecker<'a> {
    /// Best-effort label for the buffer crossing a seam, taken from the transferred
    /// operand (an identifier, a borrow of one, or the base of a chained transfer).
    /// Used to instantiate the per-buffer obligation with the program's real name so
    /// distinct buffers produce distinct, localized diagnostics.
    pub(crate) fn buffer_label(e: &Expr) -> String {
        Self::buffer_name(e).unwrap_or("buffer").to_string()
    }

    /// The variable that a transferred operand names, when it names one. An operand such as a
    /// call has no variable, so the compiler does not know its value.
    pub(crate) fn buffer_name(e: &Expr) -> Option<&str> {
        match e {
            Expr::Identifier(id) => Some(id.name.as_ref()),
            Expr::Transfer(t) => Self::buffer_name(&t.expr),
            Expr::Borrow(b) => Self::buffer_name(&b.expr),
            _ => None,
        }
    }

    /// Source span of the transferred operand. The parser leaves transfer/method-call
    /// nodes with a default span, but the operand identifier carries a real one — using
    /// it lets each seam in a multi-stage pipeline be localized to its own statement.
    pub(crate) fn buffer_span(e: &Expr) -> Option<Span> {
        match e {
            Expr::Identifier(id) => Some(id.span),
            Expr::Transfer(t) => Self::buffer_span(&t.expr),
            Expr::Borrow(b) => Self::buffer_span(&b.expr),
            _ => None,
        }
    }

    /// Pre-scan a statement block for unconditional `assert(var == const)` facts that a
    /// consumer requires of `var`. It excludes closure bodies, short-circuited logical right
    /// operands, and loop bodies; branch facts are retained only when every branch agrees.
    ///
    /// A `return` can end the function before the statements after it. After a statement with
    /// a `return` inside it, an assert is a fact only about a name that a later `let` declares.
    /// Each run that reaches that `let` also reaches the assert.
    pub(crate) fn collect_assert_contracts(
        stmts: &[Statement],
        out: &mut std::collections::HashMap<String, u64>,
    ) {
        // The names that the block declares after its last statement with a `return` inside
        // it. `None` while the block has no such statement.
        let mut declared_after_return: Option<std::collections::HashSet<String>> = None;
        for s in stmts {
            // No run reaches the statements after a `return` statement.
            let ends_the_block = matches!(s, Statement::Return(_));
            // A statement with a `return` inside it gives no facts. Some runs leave the
            // function there, so they do not reach the asserts after it.
            if has_a_return_inside(s) {
                if ends_the_block {
                    break;
                }
                declared_after_return = Some(std::collections::HashSet::new());
                continue;
            }
            let mut facts = std::collections::HashMap::new();
            match s {
                Statement::Assert(a) => Self::collect_assert_condition(&a.expr, &mut facts),
                Statement::LetDecl(l) => Self::scan_expr_for_asserts(&l.expr, &mut facts),
                Statement::ExprStmt(e) => Self::scan_expr_for_asserts(&e.expr, &mut facts),
                Statement::Return(r) => {
                    if let Some(e) = &r.expr {
                        Self::scan_expr_for_asserts(e, &mut facts);
                    }
                }
                Statement::ForLoop(f) => {
                    Self::scan_expr_for_asserts(&f.iterable, &mut facts);
                    for invariant in &f.invariants {
                        Self::collect_assert_condition(invariant, &mut facts);
                    }
                }
                Statement::Assign(a) => {
                    Self::scan_expr_for_asserts(&a.lhs, &mut facts);
                    Self::scan_expr_for_asserts(&a.rhs, &mut facts);
                }
                Statement::CompoundAssign(a) => {
                    Self::scan_expr_for_asserts(&a.lhs, &mut facts);
                    Self::scan_expr_for_asserts(&a.rhs, &mut facts);
                }
                Statement::Loop(l) => {
                    for invariant in &l.invariants {
                        Self::collect_assert_condition(invariant, &mut facts);
                    }
                }
                // These statements have no evaluated child expression or statement block.
                Statement::Break(_)
                | Statement::Continue(_)
                | Statement::Drop(_)
                | Statement::Error(_) => {}
                // Macro expansion happens before type checking, so no macro body remains here.
                Statement::MacroCall(_) => {}
            }
            if let Some(declared) = &mut declared_after_return {
                // A run can leave at the `return` between an earlier `let` and this
                // statement, so an assert here is not a fact about that `let`.
                add_let_names(s, declared);
                facts.retain(|name, _| declared.contains(name));
            }
            out.extend(facts);
            if ends_the_block {
                break;
            }
        }
    }

    /// Collect facts established by an assertion or loop invariant. An asserted conjunction
    /// establishes both operands; an asserted disjunction establishes neither operand alone.
    fn collect_assert_condition(e: &Expr, out: &mut std::collections::HashMap<String, u64>) {
        Self::extract_eq_const(e, out);
        match e {
            Expr::LogicalOp(logical) if logical.op == LogicalOp::And => {
                Self::collect_assert_condition(&logical.lhs, out);
                Self::collect_assert_condition(&logical.rhs, out);
            }
            Expr::LogicalOp(logical) => Self::scan_expr_for_asserts(&logical.lhs, out),
            _ => Self::scan_expr_for_asserts(e, out),
        }
    }

    /// Merge only facts established by every branch. A branch which may not run cannot impose an
    /// unconditional consumer contract.
    fn collect_shared_contracts(
        branches: &[&[Statement]],
        out: &mut std::collections::HashMap<String, u64>,
    ) {
        let Some((first, remaining)) = branches.split_first() else {
            return;
        };
        let mut shared = std::collections::HashMap::new();
        Self::collect_assert_contracts(first, &mut shared);
        for branch in remaining {
            let mut branch_contracts = std::collections::HashMap::new();
            Self::collect_assert_contracts(branch, &mut branch_contracts);
            shared.retain(|name, value| branch_contracts.get(name) == Some(value));
        }
        out.extend(shared);
    }

    /// Descend through a topology's index expressions. Topology nodes occur in ordinary
    /// expressions as well as transfer predicates and spawn targets.
    fn scan_topology_for_asserts(
        topology: &Topology,
        out: &mut std::collections::HashMap<String, u64>,
    ) {
        match topology {
            Topology::NPU(index)
            | Topology::AccCore(index)
            | Topology::GPU(index)
            | Topology::Custom(_, Some(index)) => {
                Self::scan_expr_for_asserts(index, out);
            }
            Topology::Slice(base, start, end) => {
                Self::scan_topology_for_asserts(base, out);
                Self::scan_expr_for_asserts(start, out);
                Self::scan_expr_for_asserts(end, out);
            }
            Topology::CPU
            | Topology::AMX
            | Topology::ANE
            | Topology::CpuAvx512
            | Topology::CpuNeon
            | Topology::Custom(_, None)
            | Topology::Current => {}
        }
    }

    /// Descend through expressions which may contain a consumer assert in a nested block.
    /// Closures are deliberately skipped: creating a closure does not execute its body, so an
    /// assertion within it is not a contract imposed by this consumer.
    pub(crate) fn scan_expr_for_asserts(
        e: &Expr,
        out: &mut std::collections::HashMap<String, u64>,
    ) {
        match e {
            Expr::SpawnOn(s) => {
                Self::scan_topology_for_asserts(&s.top, out);
                Self::collect_assert_contracts(&s.stmts, out);
                if let Some(r) = &s.ret {
                    Self::scan_expr_for_asserts(r, out);
                }
            }
            Expr::UnsafeBlock(b) => {
                Self::collect_assert_contracts(&b.stmts, out);
                if let Some(r) = &b.ret {
                    Self::scan_expr_for_asserts(r, out);
                }
            }
            Expr::TaskBlock(b) => {
                Self::collect_assert_contracts(&b.stmts, out);
                if let Some(r) = &b.ret {
                    Self::scan_expr_for_asserts(r, out);
                }
            }
            Expr::ComptimeBlock(b) => {
                Self::collect_assert_contracts(&b.stmts, out);
                if let Some(r) = &b.ret {
                    Self::scan_expr_for_asserts(r, out);
                }
            }
            Expr::If(i) => {
                Self::scan_expr_for_asserts(&i.cond, out);
                if let Some(eb) = &i.else_block {
                    Self::collect_shared_contracts(&[&i.then_block, eb], out);
                }
            }
            Expr::Match(m) => {
                Self::scan_expr_for_asserts(&m.expr, out);
                let branches = m
                    .arms
                    .iter()
                    .map(|arm| arm.body.as_slice())
                    .collect::<Vec<_>>();
                Self::collect_shared_contracts(&branches, out);
            }
            Expr::Transfer(t) => Self::scan_expr_for_asserts(&t.expr, out),
            Expr::EnumVariant(v) => {
                for payload in v.payload.iter().flatten() {
                    Self::scan_expr_for_asserts(payload, out);
                }
            }
            Expr::FunctionCall(c) => {
                for arg in &c.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
            }
            Expr::IndirectCall(c) => {
                Self::scan_expr_for_asserts(&c.callee, out);
                for arg in &c.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
            }
            Expr::Array(a) => {
                for element in &a.elements {
                    Self::scan_expr_for_asserts(element, out);
                }
            }
            Expr::MemberAccess(m) => Self::scan_expr_for_asserts(&m.base, out),
            Expr::IndexAccess(i) => {
                Self::scan_expr_for_asserts(&i.base, out);
                Self::scan_expr_for_asserts(&i.index, out);
            }
            Expr::MethodCall(c) => {
                Self::scan_expr_for_asserts(&c.base, out);
                for arg in &c.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
            }
            Expr::BinaryOp(b) => {
                Self::scan_expr_for_asserts(&b.lhs, out);
                Self::scan_expr_for_asserts(&b.rhs, out);
            }
            Expr::RelationalOp(r) => {
                Self::scan_expr_for_asserts(&r.lhs, out);
                Self::scan_expr_for_asserts(&r.rhs, out);
            }
            Expr::LogicalOp(l) => {
                Self::scan_expr_for_asserts(&l.lhs, out);
                // The right operand of `&&` and `||` may not run, so its assertions cannot
                // establish a consumer contract.
            }
            Expr::UnaryOp(u) => Self::scan_expr_for_asserts(&u.expr, out),
            Expr::Borrow(b) => Self::scan_expr_for_asserts(&b.expr, out),
            Expr::Dereference(d) => Self::scan_expr_for_asserts(&d.expr, out),
            Expr::StructInit(s) => {
                for (_, field) in &s.fields {
                    Self::scan_expr_for_asserts(field, out);
                }
            }
            Expr::Range(r) => {
                Self::scan_expr_for_asserts(&r.start, out);
                Self::scan_expr_for_asserts(&r.end, out);
            }
            Expr::Grad(g) => {
                for arg in &g.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
            }
            Expr::Vjp(v) => {
                for arg in &v.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
                Self::scan_expr_for_asserts(&v.cotangent, out);
            }
            Expr::Jvp(j) => {
                for arg in &j.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
                Self::scan_expr_for_asserts(&j.tangent, out);
            }
            Expr::VecMacro(v) => {
                for element in &v.elements {
                    Self::scan_expr_for_asserts(element, out);
                }
            }
            Expr::AsCast(c) => Self::scan_expr_for_asserts(&c.expr, out),
            Expr::Print(p) => {
                for arg in &p.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
            }
            Expr::Println(p) => {
                for arg in &p.args {
                    Self::scan_expr_for_asserts(arg, out);
                }
            }
            Expr::InlineMlir(i) => {
                for (_, input, _) in &i.inputs {
                    Self::scan_expr_for_asserts(input, out);
                }
                for clobber in &i.clobbers {
                    Self::scan_expr_for_asserts(clobber, out);
                }
            }
            // A closure body is deferred until the closure is invoked, so it is not a consumer
            // contract at the point where the closure expression is evaluated.
            Expr::Closure(_) => {}
            Expr::TransferPredicate(t) => {
                Self::scan_topology_for_asserts(&t.from, out);
                Self::scan_topology_for_asserts(&t.to, out);
            }
            Expr::Topology(t) => Self::scan_topology_for_asserts(&t.top, out),
            Expr::Identifier(_)
            | Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::MemorySpace(_)
            | Expr::MacroCall(_)
            | Expr::SizeOf(_) => {}
        }
    }

    /// Recognize `ident == N` (or `N == ident`) with N a small non-negative integer,
    /// recording `ident -> N`. This is the conclusion of the boundary contract: the
    /// value the consumer asserts the buffer holds after the seam.
    pub(crate) fn extract_eq_const(e: &Expr, out: &mut std::collections::HashMap<String, u64>) {
        let Expr::RelationalOp(b) = e else { return };
        if b.op != RelationalOp::Eq {
            return;
        }
        let pair = match (&*b.lhs, &*b.rhs) {
            (Expr::Identifier(i), Expr::Number(n)) => Some((i, n)),
            (Expr::Number(n), Expr::Identifier(i)) => Some((i, n)),
            _ => None,
        };
        let Some((i, n)) = pair else { return };
        // Any whole number that fits `u64` is a valid value-contract payload (the seam field
        // is `VAL_BITS = 64` wide).
        if let Some(v) = whole_number(&Expr::Number(n.clone())) {
            out.insert(i.name.as_ref().to_string(), v);
        }
    }

    /// Pre-scan a function for the names that mean one value in all of it: the function
    /// declares the name one time, with a `let` that has no `mut`. A `let` of the same name in
    /// another block, a parameter of the function or of a closure, a generic parameter, a loop
    /// variable and a `match` binding are all other declarations. Each name maps to the whole
    /// number that its `let` gives it, when the initializer is a whole-number literal. This
    /// number is what the producer of a seam establishes. The caller removes the names of the
    /// top-level constants, which this scan does not see.
    pub(crate) fn collect_single_lets(
        func: &Function,
    ) -> std::collections::HashMap<String, Option<u64>> {
        let mut found = SingleLets::default();
        for (name, _) in &func.params {
            found.declare(name.as_ref());
        }
        for generic in &func.generics {
            found.declare(generic.name());
        }
        found.declare_block(&func.body);
        // `visit_exprs` reaches every expression at any depth. `declare_block` follows the
        // loops of each block.
        crate::syntax::visit_exprs(&func.body, &mut |e| {
            match e {
                Expr::Match(m) => {
                    let mut names = Vec::new();
                    for arm in &m.arms {
                        crate::hir::check::control::pattern_names(&arm.pattern, &mut names);
                    }
                    for name in &names {
                        found.declare(name.as_ref());
                    }
                }
                Expr::Closure(c) => {
                    for (name, _) in &c.params {
                        found.declare(name.as_ref());
                    }
                }
                _ => {}
            }
            for block in own_blocks(e) {
                found.declare_block(block);
            }
        });
        found.lets.retain(|name, _| found.declarations[name] == 1);
        found.lets
    }

    /// Whether `device` can represent `elem` at all, per its `dtypes:` list. E6026.
    ///
    /// The capacity check asks whether a value fits; this asks whether the machine can hold that
    /// kind of value in the first place. Both read a declared property of a device and compare a
    /// placement against it, which is why they are called from the same four positions.
    ///
    /// Silent unless the topology declares `dtypes:`. Undeclared is permissive by construction --
    /// a machine file that says nothing about element types constrains nothing.
    pub(crate) fn check_element_type(
        &mut self,
        elem: &ElementType,
        device: &Topology,
        context: &str,
        span: Option<crate::diagnostic::SourceSpan>,
    ) {
        // An un-substituted generic is not an element type yet; the instantiated body is checked.
        if matches!(elem, ElementType::Generic(_)) {
            return;
        }
        let Some(declared) = self.declared_dtypes(device) else {
            return;
        };
        if declared.contains(elem) {
            return;
        }
        let listed = declared
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E6026,
            format!(
                "{context} has element type {elem}, which {} cannot represent; it declares [{}]",
                device.display_name(),
                listed
            ),
            span,
        );
    }

    /// E6026 for a value placed in `space`. It asks `device`, the device that the placement
    /// names. A placement that names only a memory asks the topology whose `memory:` it is. When
    /// several topologies share that memory, no single device is asked.
    fn check_placed_element_type(
        &mut self,
        elem: &ElementType,
        device: Option<&Topology>,
        space: &MemorySpace,
        context: &str,
        span: Option<crate::diagnostic::SourceSpan>,
    ) {
        let device = match device {
            Some(device) => device.clone(),
            None => match self.transfer_cost_graph.owning_topology(space) {
                Ok(owner) => owner,
                Err(_) => return,
            },
        };
        self.check_element_type(elem, &device, context, span);
    }

    /// E6026 for an element type used *inside* the active region, asked of that region's device.
    ///
    /// The placement checks see only values that were placed. A value built inside a region
    /// is not placed, so this check covers it.
    pub(crate) fn check_element_type_in_active_region(
        &mut self,
        elem: &ElementType,
        context: &str,
        span: &crate::syntax::Span,
    ) {
        let device = self.active_topology.clone();
        self.check_element_type(
            elem,
            &device,
            context,
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// E6026 for every element type `ty` names, reported at `span`.
    ///
    /// One report per statement and element type: the same expression is checked more than
    /// once (a probe, a second look at a loop's iterable), and one mistake in one statement
    /// should not arrive as several errors.
    pub(crate) fn check_type_element_types_in_active_region(
        &mut self,
        ty: &Type,
        context: &str,
        span: &crate::syntax::Span,
        statement: &crate::syntax::Span,
    ) {
        for elem in self.element_types_of(ty) {
            let key = (statement.line, statement.column, elem.clone());
            if self.region_element_reports.insert(key) {
                self.check_element_type_in_active_region(&elem, context, span);
            }
        }
    }

    /// The `dtypes:` list of `device`, when it declares one.
    pub(crate) fn declared_dtypes(&self, device: &Topology) -> Option<&'a [ElementType]> {
        let graph: &'a crate::arch::TransferCostGraph = self.transfer_cost_graph;
        graph
            .descriptor(&device.kind())
            .and_then(|desc| desc.dtypes.as_deref())
    }

    /// The declared fields of the struct `ty` names, from this module, a generated
    /// instantiation, or an import -- the same three places a struct literal is resolved.
    #[allow(clippy::type_complexity)]
    fn struct_fields_of(
        &self,
        ty: &Type,
    ) -> Option<(
        Vec<crate::symbol::Symbol>,
        Vec<(crate::symbol::Symbol, Type)>,
    )> {
        let name = match ty {
            Type::Struct(name, _) => name,
            Type::GenericInstance(base, _) => match &**base {
                Type::Struct(name, _) => name,
                _ => return None,
            },
            _ => return None,
        };
        if let Some(decl) = self.env.structs.get(name) {
            let generics = decl.generics.iter().map(|g| g.name().into()).collect();
            return Some((generics, decl.fields.clone()));
        }
        if let Some(decl) = self.mono.generated_structs.iter().find(|s| &s.name == name) {
            let generics = decl.generics.iter().map(|g| g.name().into()).collect();
            return Some((generics, decl.fields.clone()));
        }
        self.worker
            .global
            .registry
            .struct_fields_of(ty)
            .map(|fields| (fields.generics.clone(), fields.fields.clone()))
    }

    /// The data element types a type names: its own when it is a scalar, its element when it is
    /// a tensor or vector, the types its wrappers hold, the arguments of a generic instance, and
    /// the fields of a struct. A struct built in a region is not placed, so no placement check
    /// sees its fields. The fields are followed here instead.
    pub(crate) fn element_types_of(&self, ty: &Type) -> Vec<ElementType> {
        let mut out = Vec::new();
        let mut stack = vec![ty.clone()];
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        while let Some(t) = stack.pop() {
            match t {
                // `usize` is an index, not data. A region forms indices to address anything at
                // all, and every target has them, so no `dtypes:` list answers whether a region
                // may count or compare them. Its width is the target's, not the program's
                // choice. A tensor or vector of `usize` is data, and stays checked below.
                Type::Scalar(ElementType::USize) => {}
                Type::Scalar(e) | Type::Simd(e, _) | Type::Tensor(e, _, None) => out.push(e),
                // These name the device that holds the value, and the placement checks ask
                // that device. Asking the region's device instead would report against a
                // machine the value never touches.
                Type::Tensor(_, _, Some(_)) | Type::Pinned(..) => {}
                Type::Ref(inner, _)
                | Type::Verified(inner)
                | Type::Distinct(inner)
                | Type::DisjointRanges(inner)
                | Type::Borrow { inner, .. }
                | Type::Pointer(inner, _, _) => stack.push(*inner),
                Type::Struct(..) | Type::GenericInstance(..) => {
                    let args = match &t {
                        Type::GenericInstance(_, args) => args.clone(),
                        _ => Vec::new(),
                    };
                    if seen.insert(t.to_string()) {
                        if let Some((generics, fields)) = self.struct_fields_of(&t) {
                            let mapping: std::collections::HashMap<_, Type> =
                                generics.into_iter().zip(args.iter().cloned()).collect();
                            stack
                                .extend(fields.iter().map(|(_, field)| field.substitute(&mapping)));
                        }
                    }
                    if let Type::GenericInstance(base, args) = t {
                        if !matches!(base.as_ref(), Type::Struct(..)) {
                            stack.push(*base);
                        }
                        stack.extend(args);
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// If a statically-shaped `Tensor<elem, dims>` placed in `space` exceeds that space's
    /// declared `capacity` (after granule rounding), emit E6009. No-op for a dynamic shape, an
    /// undeclared space, or a space with no `capacity`.
    pub(crate) fn check_capacity(
        &mut self,
        elem: &ElementType,
        dims: &[Dim],
        copy: &MemoryCopy,
        context: &str,
        span: &Span,
    ) {
        self.check_capacity_of(elem, dims, copy, context, span, true, 1)
    }

    /// A channel of tensors in a memory with a capacity holds up to `n` of them, from the
    /// `channel(n)` call until both of its ends drop. The check cannot bound how many are in the
    /// channel at a time, so it counts all `n` at the call, as a tile of the caller.
    pub(crate) fn count_channel_room(&mut self, t: &Type, n: &Expr, span: &Span) {
        let h = crate::hir::memory::MemoryHierarchy::build(self.env.memories.values().copied());
        let bounded: Vec<_> = self
            .placed_tensors(t)
            .into_iter()
            .filter(|placed| {
                h.descriptor(&placed.copy.space)
                    .is_some_and(|d| d.capacity.is_some())
            })
            .collect();
        if bounded.is_empty() {
            return;
        }
        if !self.traffic.channel_rooms.contains(span) {
            self.traffic.channel_rooms.push(*span);
        }
        let room = match n {
            Expr::Number(num) => num.value.parse::<i64>().ok(),
            e => self.extent_value(e),
        };
        for placed in bounded {
            let PlacedTensor {
                elem, dims, copy, ..
            } = placed;
            match room {
                Some(room) if room >= 1 => {
                    let context = format!("the room of this channel, {room} of `{t}`,");
                    self.check_capacity_of(&elem, &dims, &copy, &context, span, true, room as u64);
                }
                _ => self.report_channel_room_not_known(&copy.space, t, span),
            }
        }
    }

    /// E6040: the room of a channel of tensors in `space` is not known at compile time.
    fn report_channel_room_not_known(&mut self, space: &MemorySpace, t: &Type, span: &Span) {
        if self.speculating {
            return;
        }
        let overcommit = self.env.memories.values().any(|m| {
            m.overcommit && crate::syntax::MemorySpace::from_name(m.name.as_ref()) == *space
        });
        let msg = format!(
            "this channel holds `{t}`, which lives in memory space '{}', and its room is not \
             known at compile time. The channel can hold that many tensors at once, so the \
             working set of '{}' has no bound. Give `channel` a constant room",
            space.name(),
            space.name()
        );
        let at = Some(crate::diagnostic::SourceSpan::from_ast_span(span));
        if overcommit {
            self.errors.warn(
                crate::diagnostic::DiagnosticCode::W1028,
                format!(
                    "{msg}. This is allowed because '{}' is `overcommit`",
                    space.name()
                ),
                at,
            );
        } else {
            self.errors
                .error_with_code(crate::diagnostic::DiagnosticCode::E6040, msg, at);
        }
    }

    /// E6041: the room of a channel is counted in the function that calls `channel`, until that
    /// function returns. So such a function cannot give an end of the channel to its caller.
    pub(crate) fn refuse_a_returned_channel_end(&mut self, return_type: &Type) {
        let rooms = std::mem::take(&mut self.traffic.channel_rooms);
        if rooms.is_empty() || self.speculating || !Self::holds_a_channel_end(return_type) {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E6041,
            format!(
                "'{}' makes a channel of tensors in a memory with a capacity, and returns an \
                 end of a channel. The room of the channel is counted in the function that calls \
                 `channel`, only until it returns. Make the channel in the function that uses \
                 its ends",
                self.current_function
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&rooms[0])),
        );
    }

    /// Whether `ty` holds a `Sender` or a `Receiver`.
    fn holds_a_channel_end(ty: &Type) -> bool {
        match ty {
            Type::GenericInstance(base, args) => {
                Self::is_channel_end(base) || args.iter().any(Self::holds_a_channel_end)
            }
            Type::Struct(..) => Self::is_channel_end(ty),
            _ => false,
        }
    }

    pub(crate) fn is_channel_end_type(ty: &Type) -> bool {
        match ty {
            Type::GenericInstance(base, _) => Self::is_channel_end(base),
            other => Self::is_channel_end(other),
        }
    }

    /// `Sender<T>` or `Receiver<T>` of `std::sync::channel`. Each holds a pointer to the room of
    /// its channel, which `channel` counts, and no `T` of its own.
    fn is_channel_end(ty: &Type) -> bool {
        matches!(ty, Type::Struct(n, _)
            if matches!(n.split('<').next(), Some("Sender" | "Receiver")))
    }

    /// E6031: a static shape that folds to a negative extent, or to more bytes than 64 bits hold.
    /// The size is known and wrong, so it is an error rather than an unverified size (W1029).
    /// Returns whether the shape was refused.
    pub(crate) fn refuse_unrepresentable_shape(
        &mut self,
        elem: &ElementType,
        dims: &[Dim],
        span: &Span,
    ) -> bool {
        use crate::hir::memory::StaticSize;
        let why = match crate::hir::memory::static_tensor_size(elem, dims) {
            StaticSize::NegativeExtent => "one of its extents is negative",
            StaticSize::Overflows => {
                "its size is more than 2^63 - 1 bytes, the most an allocation can ask for"
            }
            StaticSize::Bytes(_) | StaticSize::NotConstant => return false,
        };
        // The extents as they fold, so `[N - 2 * N]` shows the number it comes to.
        let extents = dims
            .iter()
            .map(|d| match crate::hir::memory::static_extent(d) {
                Some(v) => v.to_string(),
                None => "?".to_string(),
            })
            .collect::<Vec<_>>()
            .join(", ");
        let message = format!("`Tensor<{elem}, [{extents}]>` cannot be allocated: {why}");
        // One tensor is checked where it is made and again at each transfer; say it once.
        let said = self.errors.inner.iter().any(|d| {
            d.code == Some(crate::diagnostic::DiagnosticCode::E6031) && d.message == message
        });
        if !self.speculating && !said {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E6031,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
        true
    }

    /// Report an error at `span` once. The checker visits some nodes twice, such as a transfer
    /// that a method call becomes.
    fn report_once(
        &mut self,
        code: crate::diagnostic::DiagnosticCode,
        message: String,
        span: &Span,
    ) {
        let said = self
            .errors
            .inner
            .iter()
            .any(|d| d.code.as_ref() == Some(&code) && d.message == message);
        if !self.speculating && !said {
            self.errors.error_with_code(
                code,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
    }

    /// `copies`: how many tensors of this shape the placement holds.
    #[allow(clippy::too_many_arguments)]
    fn check_capacity_of(
        &mut self,
        elem: &ElementType,
        dims: &[Dim],
        copy: &MemoryCopy,
        context: &str,
        span: &Span,
        record: bool,
        copies: u64,
    ) {
        if self.refuse_unrepresentable_shape(elem, dims, span) {
            return;
        }
        let space = &copy.space;
        let sized = {
            let h = crate::hir::memory::MemoryHierarchy::build(self.env.memories.values().copied());
            let Some(decl) = h.descriptor(space) else {
                return;
            };
            let Some(crate::syntax::ByteSize(cap)) = decl.capacity else {
                return;
            };
            let Some(raw) = crate::hir::memory::static_tensor_bytes(elem, dims) else {
                // A parameter, a return type, a struct field or a raw pointer makes no tensor.
                // The code that makes the tensor gets the check, or this warning.
                if !record {
                    return;
                }
                // A dynamic (non-literal) shape placed in a capacity-bounded space cannot be
                // capacity-checked (E6009/E6010) — warn rather than skip silently, so the user knows
                // the placement is unverified. We are past the `capacity` guard above, so there
                // genuinely was a bound to check against; and only monomorphized bodies reach here
                // (`check_function` skips generic templates), so a non-literal dim is a true runtime
                // value, not an un-substituted const generic. See W1029.
                let dyn_note = dims
                    .iter()
                    .enumerate()
                    .find(|(_, d)| d.literal().is_none())
                    .map(|(i, d)| match d {
                        Dim::Static(Expr::Identifier(id)) => {
                            format!("dimension {i} is the runtime value '{}'", id.name)
                        }
                        Dim::Dyn(_) => format!("dimension {i} is a run-time extent"),
                        _ => format!("dimension {i} is not a compile-time constant"),
                    })
                    .unwrap_or_else(|| "the shape is not statically known".to_string());
                self.errors
                    .warn(
                        crate::diagnostic::DiagnosticCode::W1029,
                        format!(
                            "capacity of '{}' not verified — {context} has a dynamic shape",
                            space.name()
                        ),
                        None,
                    )
                    .notes
                    .push(crate::diagnostic::Note {
                        message: dyn_note.into(),
                        span: None,
                    });
                return;
            };
            let rounded = crate::hir::memory::granule_round(raw, decl.granule.map(|g| g.0))
                .saturating_mul(copies);
            (rounded, cap)
        };
        let (rounded, cap) = sized;
        // A tile of f32 in shared memory or in registers, with a row for each subgroup, which a
        // lane matmul may keep in registers. The checker knows that only at the end of the
        // function.
        let shared_tile = {
            let h = crate::hir::memory::MemoryHierarchy::build(self.env.memories.values().copied());
            let shared = h.descriptor(space).is_some_and(|d| {
                matches!(
                    d.scope,
                    Some(
                        crate::syntax::Scope::Sm
                            | crate::syntax::Scope::Cta
                            | crate::syntax::Scope::Thread
                    )
                )
            });
            let sizes: Option<Vec<u64>> = dims
                .iter()
                .map(|d| d.literal().and_then(|v| v.parse::<u64>().ok()))
                .collect();
            sizes
                .filter(|_| shared && copies == 1)
                .map(|s| (elem.clone(), s))
        };
        let may_be_registers = record
            && self.traffic.tile_holder.is_some()
            && shared_tile
                .as_ref()
                .is_some_and(|(e, s)| *e == ElementType::F32 && s.len() == 3);
        let mut held_e6009 = None;
        // Precise per-tile check: a single tile larger than the whole space is always wrong.
        if rounded > cap {
            let message = format!(
                "{context} needs {rounded} bytes but memory space '{}' has capacity {cap} bytes",
                space.name()
            );
            // The room of a channel is at the `channel` call.
            let at = (copies > 1).then(|| crate::diagnostic::SourceSpan::from_ast_span(span));
            // Machine-readable form of the same verdict, for `--diagnostics-json` (#282).
            let facts = crate::diagnostic::DiagnosticFacts::Capacity {
                space: space.name(),
                required_bytes: rounded,
                available_bytes: cap,
                tiles: None,
            };
            if may_be_registers {
                held_e6009 = Some(crate::hir::check_state::HeldE6009 {
                    message,
                    span: at,
                    facts,
                });
            } else {
                self.errors
                    .error_with_code(crate::diagnostic::DiagnosticCode::E6009, message, at)
                    .facts = Some(facts);
            }
        }
        if !record {
            return;
        }
        // Record for the cumulative (working-set) budget check at end of function, keyed by
        // *where the placement is written* rather than by the name it is bound to.
        //
        // The binding name collapsed two placements that shared one, which is a legal program:
        // shadowing is deliberate here, and nothing releases the tile the shadowed name held. So
        // `let s = ..; let s = ..;` recorded one tile of the later size, understating the working
        // set and reporting a resident-set figure that was the last placement's size rather than
        // the peak (Vx#443).
        //
        // A source position is the identity that survives the thing that goes wrong with a
        // counter: `check_capacity` has no `speculating` guard, unlike `record_staging_route`
        // beside it, so a node checked twice must land on the same key both times. A counter mints
        // a fresh one per visit and would inflate the sum; a span does not move.
        // Whatever the key is, it has to be the *same* on every visit to one placement. The
        // checker walks some nodes twice -- a method-call transfer is checked once as written and
        // again after it is rewritten into a call, both times with `speculating` false -- and
        // `check_capacity` has no guard against that, unlike `record_staging_route` beside it. A
        // counter mints a fresh key per visit and turns one 3 MiB tile into two.
        let key = if span.line != 0 || span.column != 0 {
            format!(
                "@{}:{}:{}:{}",
                span.line, span.column, span.length, span.expansion
            )
        } else if let Some(name) = self.current_assignment_target.name() {
            // A synthesized placement carrying no position: fall back to the binding, which is
            // what this keyed on before and is stable across the second visit. Two shadowed
            // placements that *both* lack a position still collapse, exactly as they did before.
            name.to_owned()
        } else {
            self.traffic.placement_site += 1;
            format!("@site{}", self.traffic.placement_site)
        };
        // Order is assigned once per placement. A node the checker visits twice keeps the
        // position it had the first time, so a re-check cannot make one tile look like two
        // that straddle a block boundary.
        // A tile nobody reads is released where it is made, so it never joins the residency of
        // anything placed after it. Giving it a scope of its own says exactly that: no later
        // placement has this chain as a prefix, so no later peak counts it.
        let never_read = !self.traffic.consumed_by_transfer
            && match self.current_assignment_target.name() {
                Some(name) => !self.borrow.is_variable_ever_read(name),
                None => false,
            };
        let mut scope = self.traffic.scope_chain.clone();
        if never_read {
            self.traffic.next_scope_id += 1;
            scope.push(self.traffic.next_scope_id);
        }
        let tiles = self
            .traffic
            .memory_placements
            .entry(copy.clone())
            .or_default();
        let (order, end) = match tiles.get(&key) {
            Some(existing) => (existing.order, existing.end),
            None => {
                self.traffic.placement_order += 1;
                (self.traffic.placement_order, None)
            }
        };
        tiles.insert(
            key,
            crate::hir::check_state::Placement {
                bytes: rounded,
                scope,
                order,
                tasks: self.tasks.task_chain(),
                holder: self.traffic.tile_holder.clone(),
                end,
                shared_tile,
                held_e6009,
            },
        );
    }

    /// A statement that moves a tensor out of its variable ends the tile of the variable after
    /// the statement. Only a move in the block of the tile ends it: a move in one arm of an `if`
    /// leaves the tensor in place on the other arm.
    pub(crate) fn end_moved_tiles(&mut self) {
        let moved = std::mem::take(&mut self.traffic.moved_out);
        let end = self.traffic.placement_order + 1;
        for (name, scope, tasks) in moved {
            for tiles in self.traffic.memory_placements.values_mut() {
                let latest = tiles
                    .values_mut()
                    .filter(|p| p.holder.as_deref() == Some(name.as_str()))
                    .max_by_key(|p| p.order);
                if let Some(p) = latest {
                    if p.end.is_none() && p.scope == scope && p.tasks == tasks {
                        p.end = Some(end);
                    }
                }
            }
        }
    }

    /// Record a resolved call for the cross-call capacity fold: which function, from inside
    /// which open blocks, at what point in program order. Mirrors `check_capacity`'s discipline
    /// exactly -- no `speculating` guard, span-keyed so a node checked twice lands on the same
    /// record, first visit's program order kept.
    pub(crate) fn record_call_edge(&mut self, callee: &str, span: &crate::syntax::Span) {
        let key = format!(
            "@{}:{}:{}:{}:{}",
            span.line, span.column, span.length, span.expansion, callee
        );
        if self.traffic.call_sites.contains_key(&key) {
            return;
        }
        self.traffic.placement_order += 1;
        self.traffic.call_sites.insert(
            key,
            crate::hir::check_state::CallSite {
                callee: callee.to_string(),
                scope: self.traffic.scope_chain.clone(),
                order: self.traffic.placement_order,
                span: *span,
                in_closure: self.traffic.closure_depth > 0,
                tasks: self.tasks.task_chain(),
            },
        );
    }

    /// Cumulative budget check: for each memory space, the sum of the tiles a function places
    /// there (its working set) must fit `capacity`. This catches the collective overflow that
    /// the per-tile check (E6009) misses -- e.g. Q/K/V in SMEM or S/P/O in TMEM summing past the
    /// on-chip budget. Conservative (assumes all placed tiles coexist), so a space declared
    /// `overcommit` downgrades the error (E6010) to a warning (W1028). Clears the per-function
    /// placement map. Only fires when >1 tile shares a space (a lone tile is E6009's job).
    pub(crate) fn check_cumulative_capacity(&mut self) {
        let placements = std::mem::take(&mut self.traffic.memory_placements);
        let call_sites = std::mem::take(&mut self.traffic.call_sites);
        self.traffic.placement_site = 0;
        // The function's capacity summary, built alongside the checks: its own per-space peak
        // and what stays resident across each call. The cross-call fold reads these after
        // every body is done; since it reads only summaries, the per-function phase stays
        // parallel.
        let mut calls: Vec<crate::hir::check_state::CallSite> = call_sites.into_values().collect();
        calls.sort_by_key(|c| c.order);
        let mut summary = crate::hir::check::capacity_fold::FnCapacitySummary {
            name: self.current_function.clone(),
            file: self.errors.file.clone(),
            self_peak: std::collections::BTreeMap::new(),
            calls: calls
                .iter()
                .map(|c| crate::hir::check::capacity_fold::CallEdge {
                    callee: c.callee.clone(),
                    live: std::collections::BTreeMap::new(),
                    span: c.span,
                    others: Vec::new(),
                })
                .collect(),
        };
        let ended = self.ended_tasks().clone();
        // The calls of the other tasks that run at the same time as each call, by group of tasks.
        // In a group, the calls in one place of the nested `tasks` blocks run one after the other.
        // `at_the_same_time` finds nothing for a call outside every `tasks` block, so only the
        // calls inside one are compared. A long function with no `tasks` block compares none.
        let in_tasks: Vec<usize> = (0..calls.len())
            .filter(|&i| !calls[i].tasks.is_empty())
            .collect();
        for &k in &in_tasks {
            let c = &calls[k];
            type Place = Vec<(usize, Option<usize>)>;
            type Group = (
                crate::hir::check::capacity_fold::TaskGroup,
                std::collections::BTreeMap<Place, Vec<usize>>,
            );
            let mut groups: std::collections::BTreeMap<(usize, Option<usize>, bool), Group> =
                Default::default();
            for &j in &in_tasks {
                let other = &calls[j];
                for o in at_the_same_time(&c.tasks, c.order, &other.tasks, other.order, &ended) {
                    let place: Place = other.tasks[o.level + 1..]
                        .iter()
                        .map(|l| (l.block, l.run.map(|r| r.task)))
                        .collect();
                    groups
                        .entry((o.level, o.task, o.other_copies))
                        .or_insert_with(|| {
                            (
                                crate::hir::check::capacity_fold::TaskGroup {
                                    copies: o.copies,
                                    spawn: o.spawn,
                                    parts: Vec::new(),
                                },
                                Default::default(),
                            )
                        })
                        .1
                        .entry(place)
                        .or_default()
                        .push(j);
                }
            }
            summary.calls[k].others = groups
                .into_values()
                .map(|(mut g, parts)| {
                    g.parts = parts.into_values().collect();
                    g
                })
                .collect();
        }
        let h = crate::hir::memory::MemoryHierarchy::build(self.env.memories.values().copied());
        // (copy of the memory, total, cap, tile_count, overcommit, granule)
        let mut violations: Vec<(MemoryCopy, u64, u64, usize, bool, Option<u64>)> = Vec::new();
        // Sorted, because `placements` is a `HashMap` and Rust randomises its hasher per process.
        // Iterating it directly made `resident_sets` -- and therefore `--diagnostics-json` --
        // come out in a different order on every run: the same compiler on the same input emitted
        // `HBM` before `L2` once and after it the next time. That is a user-visible
        // nondeterminism in the machine-readable artifact downstream tools consume, and it broke
        // byte-reproducibility of the frozen predictions, which is where it was
        // found. Diagnostics are also emitted in this order, so it decided their order too.
        // Each device of a topology with `count:` has its own copy of the memory, so each copy
        // has its own working set.
        let mut placements: Vec<_> = placements.iter().collect();
        placements.sort_by_key(|(copy, _)| copy.name());
        for (copy, tiles) in placements {
            let space = &copy.space;
            let Some(decl) = h.descriptor(space) else {
                continue;
            };
            let Some(crate::syntax::ByteSize(cap)) = decl.capacity else {
                continue;
            };
            // A granule'd sub-space consumes the *granule-rounded* size per tile (SS3): a 1-byte
            // tile still occupies a whole granule, so the true working set rounds each tile up.
            let granule = decl.granule.as_ref().map(|g| g.0).filter(|g| *g > 0);
            // The peak, not the sum. Walk the placements in program order; at each one the
            // tiles still occupying the space are those placed earlier in a block that is still
            // open -- that is, whose scope chain is a prefix of this one. A tile in a sibling
            // block was released when that block closed and is not among them.
            //
            // A function whose placements all sit in one block is unaffected: every chain is a
            // prefix of every other, so the peak is the sum, which is what those tiles really do.
            let mut placed: Vec<(u64, &Vec<u32>, usize)> = tiles
                .values()
                .map(|p| {
                    (
                        crate::hir::memory::granule_round(p.bytes, granule),
                        &p.scope,
                        p.order,
                    )
                })
                .collect();
            let tile_tasks: std::collections::HashMap<usize, &Vec<TaskLevel>> =
                tiles.values().map(|p| (p.order, &p.tasks)).collect();
            // Whether the tile placed at `placed` is still there at `at`.
            let ends: std::collections::HashMap<usize, usize> = tiles
                .values()
                .filter_map(|p| p.end.map(|e| (p.order, e)))
                .collect();
            let not_ended = |placed: usize, at: usize| ends.get(&placed).is_none_or(|&e| at < e);
            placed.sort_by_key(|&(_, _, order)| order);
            // The bytes of the tiles of other tasks that run at the same time as code at `order`
            // in `chain` and `scope`, and how many tiles that is. Each tile counts once for each
            // copy of its task, also when its task places it after another one in the same task
            // ends. The prefix test of the caller already counts one copy of some of them.
            let mut not_known: Option<crate::syntax::Span> = None;
            let mut of_other_tasks = |chain: &[TaskLevel], scope: &Vec<u32>, order: usize| {
                let (mut bytes, mut count) = (0u64, 0usize);
                for &(b, sc, ord) in &placed {
                    let in_scope = ord <= order && sc.len() <= scope.len() && scope.starts_with(sc);
                    for o in at_the_same_time(chain, order, tile_tasks[&ord], ord, &ended) {
                        match o.copies {
                            Some(n) => {
                                let n = if in_scope && !o.other_copies {
                                    n.saturating_sub(1)
                                } else {
                                    n
                                };
                                bytes = bytes.saturating_add(b.saturating_mul(n));
                                count += n as usize;
                            }
                            None => not_known = not_known.or(o.spawn),
                        }
                    }
                }
                (bytes, count)
            };
            let mut total: u64 = 0;
            let mut peak_tiles = 0usize;
            let mut held_at_calls: Vec<u64> = Vec::new();
            for (i, &(_, scope, ord)) in placed.iter().enumerate() {
                let in_scope = placed[..=i].iter().filter(|(_, earlier, e_ord)| {
                    earlier.len() <= scope.len()
                        && scope.starts_with(earlier)
                        && not_ended(*e_ord, ord)
                });
                let (others, other_count) = of_other_tasks(tile_tasks[&ord], scope, ord);
                let live: u64 = in_scope.clone().map(|&(b, _, _)| b).sum::<u64>() + others;
                if live > total {
                    total = live;
                    peak_tiles = in_scope.count() + other_count;
                }
            }
            for c in &calls {
                held_at_calls.push(of_other_tasks(&c.tasks, &c.scope, c.order).0);
            }
            if let Some(spawn) = not_known {
                crate::hir::check::capacity_fold::report_task_count_not_known(
                    &mut self.errors,
                    &copy.name(),
                    decl.overcommit,
                    &spawn,
                );
            }
            let tile_count = peak_tiles.max(1);
            if total > 0 {
                summary.self_peak.insert(copy.name(), total);
            }
            // What is still resident when each call transfers control: every tile placed
            // earlier in program order whose block is still open -- the same prefix test the
            // peak walk uses, evaluated at the call instead of at a placement.
            for (k, c) in calls.iter().enumerate() {
                // A call from a closure body happens wherever the closure is called. What is
                // resident at any point is at most the function's peak.
                if c.in_closure {
                    if total > 0 {
                        summary.calls[k].live.insert(copy.name(), total);
                    }
                    continue;
                }
                // A tile of another task that runs at the same time is resident too, also when
                // the task places it later in program order.
                let held: u64 = placed
                    .iter()
                    .filter(|(_, sc, ord)| {
                        *ord < c.order
                            && sc.len() <= c.scope.len()
                            && c.scope.starts_with(sc)
                            && not_ended(*ord, c.order)
                    })
                    .map(|&(b, _, _)| b)
                    .sum::<u64>()
                    + held_at_calls[k];
                if held > 0 {
                    summary.calls[k].live.insert(copy.name(), held);
                }
            }
            // Record the working set whether or not it violates. An *admitted* program emits no
            // capacity diagnostic, so without this its resident set would be absent from the JSON
            // record -- and the resident total is what a downstream consumer needs to compute the
            // utilization an engine must be given (#285). A verdict alone does not carry it.
            self.traffic.resident_sets.push(crate::report::ResidentSet {
                space: space.clone(),
                device: copy.device.clone(),
                total_bytes: total,
                capacity_bytes: cap,
                tiles: tile_count,
                overcommit: decl.overcommit,
            });
            // The cumulative *diagnostic* stays gated on >1 tile: a lone oversized tile is
            // E6009's job, and reporting it twice would double-count in the record.
            if total > cap && tile_count > 1 {
                violations.push((
                    copy.clone(),
                    total,
                    cap,
                    tile_count,
                    decl.overcommit,
                    granule,
                ));
            }
        }
        if !summary.self_peak.is_empty() || !summary.calls.is_empty() {
            self.traffic.capacity_summaries.push(summary);
        }
        for (copy, total, cap, count, overcommit, granule) in violations {
            let space = &copy.space;
            let rounded_note = match granule {
                Some(g) => format!(" (each rounded up to the {g}-byte granule)"),
                None => String::new(),
            };
            let msg = format!(
                "the working set placed in memory space {} ({} tiles){} sums to {} bytes, over \
                 its {} byte capacity",
                MemoryCopy::quoted(&copy.name()),
                count,
                rounded_note,
                total,
                cap
            );
            // The same working-set numbers in machine-readable form, on whichever of the two
            // codes this space's `overcommit` selects (#282).
            let facts = crate::diagnostic::DiagnosticFacts::Capacity {
                space: copy.name(),
                required_bytes: total,
                available_bytes: cap,
                tiles: Some(count),
            };
            if overcommit {
                self.errors
                    .warn(
                        crate::diagnostic::DiagnosticCode::W1028,
                        format!("{msg}; allowed because '{}' is `overcommit`", space.name()),
                        None,
                    )
                    .facts = Some(facts);
            } else {
                self.errors
                    .error_with_code(
                        crate::diagnostic::DiagnosticCode::E6010,
                        format!("{msg}; place fewer/smaller tiles or declare it `overcommit`"),
                        None,
                    )
                    .facts = Some(facts);
            }
        }
    }

    /// Whether a memory space is declared `managed: cached` (hardware-coherent), so an implicit
    /// cross-space use of a value there — or a relaxed transfer into it — is safe. Undeclared
    /// spaces are treated as `explicit` (the strict default), preserving the older behavior.
    /// Whether the fleet may run `top` on a worker of another node (`offload: true`). Such a
    /// worker does not share this node's memory, so `managed: cached` does not reach it. A
    /// built-in device has no declaration to mark, and a manifest can send it anywhere, so it
    /// counts as one. The host does not.
    pub(crate) fn topology_offloads(&self, top: &Topology) -> bool {
        match top {
            Topology::Custom(name, _) => self
                .env
                .topologies
                .get(name)
                .is_none_or(|d| d.descriptor.offload),
            Topology::Slice(inner, ..) => self.topology_offloads(inner),
            // The host runs the program itself, so its own code reads its own memory.
            Topology::CPU | Topology::CpuAvx512 | Topology::CpuNeon => false,
            _ => true,
        }
    }

    pub(crate) fn space_is_cached(&self, space: &MemorySpace) -> bool {
        self.env.memories.values().any(|d| {
            d.managed == crate::syntax::Management::Cached
                && MemorySpace::from_name(d.name.as_ref()) == *space
        })
    }

    /// The memory space a value of type `ty` actually lives in: a `Ref`'s space, a `Pinned`'s
    /// topology default space, else the space of `fallback_top` (the binding's topology). Used
    /// to find the space whose `managed` policy governs an implicit cross-space use.
    pub(crate) fn value_memory_space(&self, ty: &Type, fallback_top: &Topology) -> MemorySpace {
        // A placed tensor names its space outright, which is the whole point of
        // carrying a placement -- read it before falling back to deriving one from
        // a topology. Without this arm a transferred tensor reported the binding's
        // space instead of its own, and the visibility diagnostic that depends on
        // this stopped firing.
        if let Some(p) = ty.placement() {
            return p.space.clone();
        }
        match ty {
            Type::Ref(_, mem) => mem.clone(),
            Type::Pinned(_, topo) if !matches!(topo, Topology::Current) => {
                self.transfer_cost_graph.default_memory_for(topo)
            }
            _ if !matches!(fallback_top, Topology::Current) => {
                self.transfer_cost_graph.default_memory_for(fallback_top)
            }
            _ => MemorySpace::CPUDRAM,
        }
    }

    /// Walk a declared type for a `Ref`/`Pinned` tensor bound to a capacity-bearing space and
    /// check it fits. Used on `let` annotations.
    ///
    /// A `let` annotation is the one placement position not reachable from the declaration tables,
    /// which is why the check that a placement names a real place is also called from here.
    /// The space a placement occupies, derived from the half the source actually wrote.
    ///
    /// Never reads the derived half. That half is filled in by name resolution, which one
    /// frontend runs before the checker and the other after, and which never runs at all for a
    /// placement the checker mints mid-check -- so what a checker rule finds there is whatever
    /// the parser guessed. For `Topology::Dev` the guess is the like-named `Memory::Dev`, which
    /// no declaration mentions: reading it checked a tensor against a space that does not exist
    /// while the space the declaration gives went unchecked.
    pub(crate) fn placement_space(&self, p: &crate::syntax::Placement) -> MemorySpace {
        self.transfer_cost_graph.placement_space(p)
    }

    /// Every placed tensor a type carries.
    ///
    /// Descends the wrappers, so a placement inside `Verified<..>`, `&..` or `*const ..` is found
    /// rather than only the outermost one. A tensor that states its own placement takes it; a
    /// wrapper's location applies only to a tensor that states none.
    fn placed_tensors(&self, ty: &Type) -> Vec<PlacedTensor> {
        let mut out = Vec::new();
        self.collect_placed_tensors(ty, &mut out);
        out
    }

    fn collect_placed_tensors(&self, ty: &Type, out: &mut Vec<PlacedTensor>) {
        let placed = |e: &ElementType, d: &[Dim], space, copy_of, device| PlacedTensor {
            elem: e.clone(),
            dims: d.to_vec(),
            copy: MemoryCopy {
                space,
                device: copy_of,
            },
            device,
        };
        let before = out.len();
        match ty {
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Pointer(inner, _, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => self.collect_placed_tensors(inner, out),
            // A channel end holds no tensor: `channel` counts the room of the channel.
            Type::GenericInstance(base, _) if Self::is_channel_end(base) => return,
            Type::GenericInstance(base, args) => {
                self.collect_placed_tensors(base, out);
                for a in args {
                    self.collect_placed_tensors(a, out);
                }
            }
            _ => {}
        }
        if let (Some(p), Some((e, d))) = (ty.placement(), Self::tensor_of(ty)) {
            let space = self.placement_space(p);
            let device = match p.written() {
                crate::syntax::Written::Device => Some(p.topology.clone()),
                crate::syntax::Written::Space => None,
            };
            out.push(placed(e, d, space, self.device_copy(&p.topology), device));
            return;
        }
        // A wrapper states the location for a tensor that does not state one itself.
        if out.len() == before {
            match ty {
                Type::Ref(inner, mem) => {
                    if let Some((e, d)) = Self::tensor_of(inner) {
                        out.push(placed(e, d, mem.clone(), None, None));
                    }
                }
                Type::Pinned(inner, top) if !matches!(top, Topology::Current) => {
                    if let Some((e, d)) = Self::tensor_of(inner) {
                        let space = self.transfer_cost_graph.default_memory_for(top);
                        let copy_of = self.device_copy(top);
                        out.push(placed(e, d, space, copy_of, Some(top.clone())));
                    }
                }
                _ => {}
            }
        }
    }

    /// The declaration of the memory space that `p` places a tensor in, if the program has one.
    fn space_decl(&self, p: &crate::syntax::Placement) -> Option<&crate::syntax::MemoryDecl> {
        let space = self.placement_space(p);
        self.env
            .memories
            .values()
            .find(|m| m.name.as_ref() == space.name())
            .copied()
    }

    /// The alignment that a tensor placed by `p` has: its `aligned(N)`, or the `alignment:` of its
    /// space, whichever is larger. 0 when neither says.
    pub(crate) fn alignment_of(&self, p: &crate::syntax::Placement) -> u64 {
        let least = self
            .space_decl(p)
            .and_then(|m| m.alignment.as_ref())
            .map_or(0, |a| a.0);
        p.alignment.unwrap_or(0).max(least)
    }

    /// Each `aligned(N)` in `ty` is in a space whose storage the compiler lays out, and is at
    /// least the `alignment:` of that space (E6034).
    fn check_alignments_in(&mut self, ty: &Type, context: &str, span: &Span) {
        match ty {
            Type::Borrow { inner, .. }
            | Type::Pointer(inner, ..)
            | Type::Ref(inner, _)
            | Type::Pinned(inner, _) => self.check_alignments_in(inner, context, span),
            Type::GenericInstance(base, args) => {
                self.check_alignments_in(base, context, span);
                for a in args {
                    self.check_alignments_in(a, context, span);
                }
            }
            Type::Tensor(_, _, Some(p)) => {
                let Some(n) = p.alignment else {
                    return;
                };
                let space = self.placement_space(p).name();
                let decl = self.space_decl(p);
                let laid_out = decl.is_some_and(|m| {
                    matches!(
                        m.scope,
                        Some(
                            crate::syntax::Scope::Sm
                                | crate::syntax::Scope::Cta
                                | crate::syntax::Scope::Thread
                        )
                    )
                });
                let least = decl.and_then(|m| m.alignment.as_ref()).map_or(0, |a| a.0);
                let message = if !laid_out {
                    Some(format!(
                        "{context}: `aligned({n})` needs a space whose storage the compiler lays \
                         out, one declared with `scope: sm`, `cta` or `thread`, and '{space}' is not"
                    ))
                } else if n < least {
                    Some(format!(
                        "{context}: `aligned({n})` is less than the `alignment: {least} B` of \
                         '{space}', which every tensor there has"
                    ))
                } else {
                    None
                };
                if let Some(message) = message {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E6034,
                        message,
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
            _ => {}
        }
    }

    pub(crate) fn check_type_placement(&mut self, ty: &Type, context: &str, span: &Span) {
        self.check_placement_of_type(ty, context, span, true)
    }

    /// [`Self::check_type_placement`] for a *declared* position -- a parameter, a return type, a
    /// struct field -- which states where a tensor lives without materializing one here: the
    /// caller allocates it. The per-tile question ("this tensor cannot fit in that space at all")
    /// is answerable and wrong to skip, but counting it against this function's working set would
    /// bill the tile to the wrong frame.
    pub(crate) fn check_declared_type_placement(&mut self, ty: &Type, context: &str, span: &Span) {
        self.check_placement_of_type(ty, context, span, false)
    }

    fn check_placement_of_type(&mut self, ty: &Type, context: &str, span: &Span, record: bool) {
        // A raw pointer, such as the room of a channel, points at tensors that it does not hold.
        let record = record && !matches!(ty, Type::Pointer(..));
        self.report_unheld_placements(ty, context);
        self.check_alignments_in(ty, context, span);
        for t in self.placed_tensors(ty) {
            self.check_capacity_of(&t.elem, &t.dims, &t.copy, context, span, record, 1);
            self.check_placed_element_type(
                &t.elem,
                t.device.as_ref(),
                &t.copy.space,
                context,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_seam_hop(
        &mut self,
        src: &MemorySpace,
        dst: &MemorySpace,
        relaxed: bool,
        buffer: &str,
        producer_val: Option<u64>,
        required: Option<(&str, u64)>,
        float_elements: bool,
        span: Span,
    ) {
        use crate::hir::seam::{AbsState, Cell, Solver, Transfer, Verdict};

        // The value contract needs both values: the value the producer establishes is the
        // premise, and the value the consumer asserts is the conclusion.
        let value_contract = producer_val.zip(required.map(|(_, value)| value));

        // A relaxed transfer into a `managed: cached` space is safe — hardware coherence
        // keeps the buffer visible, so the transfer behaves like a synchronizing transfer.
        // It has only a value contract to discharge.
        let relaxed_into_cached = relaxed && self.space_is_cached(dst);
        if relaxed_into_cached && value_contract.is_none() {
            return;
        }
        let relaxed = relaxed && !relaxed_into_cached;

        // Reached state at the producer side: the transferred buffer is established, with
        // the given value.
        let reached = |value: u64| AbsState {
            cells: vec![(buffer.to_string(), Cell::constant(value))],
        };
        let transfer = if relaxed {
            // Relaxed escape hatch: the published buffer loses its visibility guarantee.
            Transfer::Relaxed {
                published: vec![buffer.to_string()],
            }
        } else {
            Transfer::Sync
        };
        let consumed = [buffer.to_string()];

        // Lazily spawn the persistent solver on the first seam (one-time cost), then
        // reuse it for every seam so the per-seam timing is solving, not process startup.
        if self.seam.solver.is_none() {
            let init = std::time::Instant::now();
            self.seam.solver = Some(Solver::new());
            self.seam.init_time += init.elapsed();
        }
        let solver = self.seam.solver.as_mut().unwrap();

        let start = std::time::Instant::now();
        let verdict = match value_contract {
            Some((produced, required)) => {
                solver.check_seam_value(&reached(produced), &transfer, buffer, required)
            }
            // Without both values there is no value to reason about, so the check is only
            // about visibility. That obligation does not read the value of the cell.
            None => solver.check_seam_buffers(&reached(0), &transfer, &consumed),
        };
        self.seam.check_time += start.elapsed();
        self.seam.checks += 1;

        match verdict {
            Ok(Verdict::Accept) => {}
            Ok(Verdict::Reject { counterexample }) => {
                // A message shows a number the way the program writes it for this buffer.
                let number = |value: u64| {
                    if float_elements {
                        format!("{value}.0")
                    } else {
                        value.to_string()
                    }
                };
                let message = if relaxed {
                    format!(
                        "relaxed transfer of '{}' across the {} -> {} seam violates \
                         the boundary contract{}: the buffer carries no synchronizing \
                         release, so a consumer may read it stale",
                        buffer,
                        src.name(),
                        dst.name(),
                        match required.map(|(_, value)| value).or(producer_val) {
                            Some(v) => format!(" ('{buffer}' == {})", number(v)),
                            None => String::new(),
                        }
                    )
                } else {
                    // A synchronizing transfer keeps the buffer visible, so the value contract
                    // is the only obligation that can fail on it.
                    let (Some(produced), Some((target, required))) = (producer_val, required)
                    else {
                        panic!(
                            "the seam check refused a synchronizing transfer of '{buffer}' \
                             that has no value contract"
                        );
                    };
                    let (produced, required) = (number(produced), number(required));
                    format!(
                        "the transfer of '{buffer}' across the {} -> {} seam violates the \
                         boundary contract. '{buffer}' is {produced}, so '{target}' is \
                         {produced} after the transfer. The program asserts '{target}' == \
                         {required}, so this assert always fails",
                        src.name(),
                        dst.name()
                    )
                };
                if !self.speculating {
                    self.errors
                        .error_with_code(
                            crate::diagnostic::DiagnosticCode::E6004,
                            message,
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                        )
                        .notes
                        .push(crate::diagnostic::Note {
                            message: format!(
                                "seam obligation is satisfiable; z3 counterexample: {}",
                                counterexample
                            )
                            .into(),
                            span: None,
                        });
                }
            }
            Err(e) => {
                // An obligation that could not be discharged is not a discharged one. This site
                // used to warn and carry on, which meant a machine with no solver *accepted* the
                // programs a machine with one rejects -- the same fail-open Vx#374 closed at the
                // declaration site, left open at the transfer site that `--verify-seams` drives.
                // E6004 was also the wrong code to say it with: that code means the contract was
                // shown to be violated, and nothing here was shown at all.
                if !self.speculating {
                    let msg = format!(
                        "the seam obligation for '{buffer}' across the {} -> {} hop was NOT \
                         verified: {e}",
                        src.name(),
                        dst.name()
                    );
                    if crate::hir::solver::unverified_allowed() {
                        self.errors.warn(
                            crate::diagnostic::DiagnosticCode::W1031,
                            msg,
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                        );
                    } else {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6024,
                            msg,
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                        );
                    }
                }
            }
        }
    }

    /// The device that holds the operand of a transfer, when it is one device of a topology with
    /// more than one device.
    fn source_device_of(&self, expr: &Expr, inner_ty: &Type) -> DeviceEnd {
        if let Expr::Transfer(inner_t) = expr {
            inner_t
                .device
                .as_ref()
                .map_or(DeviceEnd::None, |d| self.device_end(d))
        } else if let Some(p) = inner_ty.placement() {
            self.device_end(&p.topology)
        } else if let Type::Pinned(_, top) = inner_ty {
            self.device_end(top)
        } else {
            DeviceEnd::None
        }
    }

    fn format_memory_place(space: &MemorySpace, device: &DeviceEnd) -> String {
        match device {
            DeviceEnd::Fixed(device) => format!("{} of {device}", space.name()),
            DeviceEnd::Runtime(top) => format!("{} of a '{top}' device", space.name()),
            DeviceEnd::None => space.name(),
        }
    }

    fn is_same_place(
        source_mem: &MemorySpace,
        source_device: &DeviceEnd,
        target_mem: &MemorySpace,
        target_device: &DeviceEnd,
    ) -> bool {
        source_mem == target_mem
            && match (source_device, target_device) {
                (DeviceEnd::None, DeviceEnd::None) => true,
                (DeviceEnd::Fixed(a), DeviceEnd::Fixed(b)) => a == b,
                _ => false,
            }
    }

    fn is_integer_index_type(ty: &Type) -> bool {
        match ty {
            Type::Scalar(e) => e.int_bits().is_some() && *e != ElementType::Bool,
            Type::Verified(inner) => Self::is_integer_index_type(inner),
            _ => false,
        }
    }

    /// Type-check the device index expression of a transfer target (`Topology::Gpu[i]`).
    /// Returns `false` when the index is undefined or not an integer.
    fn check_transfer_device_index(&mut self, device: &mut Topology, span: &Span) -> bool {
        let label = device.display_name();
        let mut ok = true;
        let mut check_one = |checker: &mut Self, expr: &mut Expr| {
            let ty = checker.check_expr_type_flag(expr, false);
            if ty == Type::Unknown {
                ok = false;
            } else if !Self::is_integer_index_type(&ty) {
                let message = format!(
                    "`transfer(.., {label})` has a non-integer device index of type `{ty}`"
                );
                checker.report_once(crate::diagnostic::DiagnosticCode::E6025, message, span);
                ok = false;
            }
        };
        match device {
            Topology::NPU(expr)
            | Topology::AccCore(expr)
            | Topology::GPU(expr)
            | Topology::Custom(_, Some(expr)) => check_one(self, expr),
            Topology::Slice(_, start, end) => {
                check_one(self, start);
                check_one(self, end);
            }
            Topology::CPU
            | Topology::AMX
            | Topology::ANE
            | Topology::CpuAvx512
            | Topology::CpuNeon
            | Topology::Custom(_, None)
            | Topology::Current => {}
        }
        ok
    }

    /// Resolve where this transfer starts, where it ends, and how the hardware gets from one to
    /// the other. Reports the edge's own diagnostics on the way: capacity, and a host memory
    /// nothing declared. `None` when no route exists at all.
    fn resolve_transfer_edge(&mut self, t: &mut TransferExpr) -> Option<ResolvedEdge> {
        // `transfer(x, Topology::X[i])` moves the value into the memory of that device. A memory
        // that several devices have does not say which device gets the value.
        let mut index_ok = true;
        if let Some(device) = &mut t.device {
            if *device == Topology::Current {
                *device = self.active_topology.clone();
            }
            if let Some(why) = self.declared_device_problem(device) {
                let message = format!("`transfer(.., {device})` names no device: {why}");
                self.report_once(crate::diagnostic::DiagnosticCode::E6025, message, &t.span);
            }
            index_ok = self.check_transfer_device_index(device, &t.span);
            t.space = self.transfer_cost_graph.default_memory_for(device);
        } else if let Some(why) = self.memory_of_several_devices(&t.space) {
            let message = format!(
                "`transfer(.., Memory::{})` names no location: {why}",
                t.space.name()
            );
            self.report_once(crate::diagnostic::DiagnosticCode::E6025, message, &t.span);
        }
        let prev = self.allow_cross_topology;
        self.allow_cross_topology = true;
        // Anything placed while checking this operand is a hop feeding this transfer, so it has
        // a reader whether or not the binding this chain lands in is ever read.
        let prev_consumed = self.traffic.consumed_by_transfer;
        self.traffic.consumed_by_transfer = true;
        // `transfer(&x, ..)` copies `x` before it returns, so the borrow ends there. The `let`
        // that takes the copy holds no borrow of `x`.
        let copies_a_borrow = !t.is_async && matches!(&*t.expr, Expr::Borrow(_));
        let before = copies_a_borrow.then(|| {
            let target = self.current_assignment_target.clone();
            if let AssignmentTarget::BorrowHolder { name, .. } = &target {
                self.current_assignment_target = AssignmentTarget::ValueOnly(name.clone());
            }
            (target, self.borrow.snapshot())
        });
        // `transfer_async(&x, ..)` copies `x` before it returns when `x` is in host memory. The
        // type of `x` tells that, so the borrow ends after the check, with the token holding none.
        let async_borrows =
            (t.is_async && matches!(&*t.expr, Expr::Borrow(_))).then(|| self.borrow.snapshot());
        let inner_ty = self.check_expr_type_flag(&mut t.expr, false);
        if let Some((target, borrows)) = before {
            self.end_unheld_borrows_since(&borrows);
            self.current_assignment_target = target;
        }
        self.traffic.consumed_by_transfer = prev_consumed;
        self.allow_cross_topology = prev;
        if !index_ok {
            return None;
        }
        // A transfer of a borrowed tensor copies the tensor it points to, and the owner keeps it.
        let shared_borrow = matches!(&inner_ty, Type::Borrow { inner, is_mut: false, .. }
            if matches!(**inner, Type::Tensor(..)));
        let inner_ty = match inner_ty {
            Type::Borrow { inner, .. } if matches!(*inner, Type::Tensor(..)) => *inner,
            other => other,
        };

        // Extract source memory space, preferring exact space from an inner transfer if present
        let source_mem = if let Expr::Transfer(inner_t) = &*t.expr {
            inner_t.space.clone()
        } else if let Some(space) = inner_ty.placement().map(|p| self.placement_space(p)) {
            // A placed tensor names the space it is in. While `transfer` produced
            // `Pinned`, a transferred value matched an arm below and the fallback saw
            // only genuinely host-resident values; with the placement unread it called
            // this one host memory and computed the edge from CPU_DRAM, inserting a
            // redundant staging hop into the region. A placement written as a declared
            // device gets its space from the declaration, not from the parser's guess.
            space
        } else {
            match &inner_ty {
                Type::Ref(_, mem) => mem.clone(),
                // A value pinned on a *declared* custom topology lives in the memory its
                // descriptor names (`Topology RubinCPX { memory: Memory::GDDR7 }`) -- resolving
                // through the descriptor, or the declared GDDR7->HBM4 edge is missed and the
                // handoff reports "no hardware path" (#253). Only an undeclared custom topology
                // falls back to the like-named space (`Memory::Foo` <-> `Topology::Foo`), the
                // sub-space placement case (SMEM/TMEM), which has no descriptor.
                Type::Pinned(_, top @ Topology::Custom(name, _)) => {
                    if self.transfer_cost_graph.descriptor(&top.kind()).is_some() {
                        self.transfer_cost_graph.default_memory_for(top)
                    } else {
                        MemorySpace::from_name(name.as_ref())
                    }
                }
                Type::Pinned(_, top) => self.transfer_cost_graph.default_memory_for(top),
                _ => MemorySpace::CPUDRAM,
            }
        };
        let source_device = self.source_device_of(&t.expr, &inner_ty);
        // From GPU memory, or the host memory of another device, the copy can read `x` until the
        // `wait`, so the token holds the borrow until then.
        if let Some(borrows) = async_borrows {
            if source_mem == MemorySpace::CPUDRAM && matches!(source_device, DeviceEnd::None) {
                let token = self.current_assignment_target.borrower();
                self.end_borrows_since(&borrows, token.as_deref());
            }
        }
        let target_mem = t.space.clone();
        let target_device = t
            .device
            .as_ref()
            .map_or(DeviceEnd::None, |d| self.device_end(d));
        let same_place =
            Self::is_same_place(&source_mem, &source_device, &target_mem, &target_device);
        // Any same-space transfer not provably on one device (different fixed devices, a runtime
        // index, or one unnamed end) must route through another space instead of costing 0.
        let cross_device = source_mem == target_mem && !same_place;
        t.shared = !cross_device
            && shared_borrow
            && self
                .transfer_cost_graph
                .is_shared_edge(&source_mem, &target_mem);
        // `transfer(&v, M)` of a view made from a `*const` pointer: nothing can write `v`.
        let source_place = match &*t.expr {
            Expr::Borrow(b) => &*b.expr,
            e => e,
        };
        t.read_only_source = t.shared && self.const_pointer_in_place(source_place).is_some();
        t.source_borrowed_for_call = t.shared && self.borrowed_for_the_call(source_place);

        // Capacity: a statically-shaped tensor transferred into a declared space must fit.
        if let Some((e, d)) = Self::tensor_of(&inner_ty) {
            // `TransferExpr` carries no position of its own, so the buffer it moves supplies
            // one: distinct per `transfer(..)` written in the source, and the same on a
            // second visit to the same node.
            let placement_span = Self::buffer_span(&t.expr).unwrap_or(t.span);
            let copy = MemoryCopy {
                space: target_mem.clone(),
                device: t.device.as_ref().and_then(|d| self.device_copy(d)),
            };
            self.check_capacity(e, d, &copy, "transferred tensor", &placement_span);
            self.check_placed_element_type(
                e,
                t.device.as_ref(),
                &target_mem,
                "transferred tensor",
                Some(crate::diagnostic::SourceSpan::from_ast_span(
                    &placement_span,
                )),
            );
        }

        // Bandwidth-derived roofline cost (bytes / bandwidth along the hierarchy). When the
        // memory declarations make it computable it becomes the transfer's cost (emitted on
        // `vx.transfer`); otherwise the fixed cost-graph value is kept. This does not touch
        // reachability/seam, which still use `transfer_path` below.
        // Two ways a hop's cost can be known, and exactly one applies per edge (E6013): a
        // bandwidth declared on the *link* (`transfer A -> B : 64 GB/s`), or the roofline
        // derived from the endpoints' own bandwidths along the containment tree. The link rate
        // is checked first because it exists precisely where the containment walk cannot help
        // -- a host<->device hop whose endpoints do not nest.
        // How many bytes this transfer moves. Recorded, not just consumed: a harvested cost is
        // uninterpretable without the size it is a cost *of*, and S4's freeze artifact is this
        // record.
        let moved_bytes: Option<u64> = Self::tensor_of(&inner_ty)
            .and_then(|(e, d)| crate::hir::memory::static_tensor_bytes(e, d));

        // Same-space transfers do not read a self-edge link rate: a same-device copy is local,
        // and a cross-device transfer stages through another space until peer links exist.
        let link_bw = if source_mem == target_mem {
            None
        } else {
            self.transfer_cost_graph.link_rate(&source_mem, &target_mem)
        };
        let shared = source_mem != target_mem
            && self
                .transfer_cost_graph
                .is_shared_edge(&source_mem, &target_mem);
        let derived: Option<crate::hir::memory::DerivedCost> = moved_bytes.and_then(|bytes| {
            if shared {
                return Some(crate::hir::memory::DerivedCost {
                    value: 0,
                    per: crate::syntax::RatePer::Second,
                });
            }
            link_bw
                .and_then(|bw| {
                    crate::hir::memory::hop_cost(bytes, bw)
                        .map(|value| crate::hir::memory::DerivedCost { value, per: bw.per })
                })
                .or_else(|| {
                    crate::hir::memory::MemoryHierarchy::build(self.env.memories.values().copied())
                        .derived_transfer_cost(&source_mem, &target_mem, bytes)
                })
        });
        let derived_cost = derived.map(|d| d.value);
        let derived_unit = derived.map(|d| d.per);
        let cost_source = derived.map(|_| {
            if shared {
                crate::report::CostSource::Shared
            } else if link_bw.is_some() {
                crate::report::CostSource::LinkRate
            } else {
                crate::report::CostSource::Containment
            }
        });

        let mut path_result = if cross_device {
            self.transfer_cost_graph
                .transfer_path_via_other_space(&source_mem)
        } else {
            self.transfer_cost_graph
                .transfer_path(&source_mem, &target_mem)
        };

        // Sub-spaces have no transfer edges of their own (SMEM/TMEM); a transfer into or
        // between them is reachable via their enclosing device spaces. If there is no direct
        // path, resolve each endpoint to itself-or-a-`within:`-ancestor and take the first
        // reachable pairing -- a sibling->sibling move meets at their common parent. See
        // subspace_scheduling.md §2.3.
        if path_result.is_none() && !cross_device {
            let hierarchy =
                crate::hir::memory::MemoryHierarchy::build(self.env.memories.values().copied());
            let sources: Vec<MemorySpace> = std::iter::once(source_mem.clone())
                .chain(hierarchy.ancestors(&source_mem))
                .collect();
            let targets: Vec<MemorySpace> = std::iter::once(target_mem.clone())
                .chain(hierarchy.ancestors(&target_mem))
                .collect();
            'outer: for s in &sources {
                for t in &targets {
                    if let Some(p) = self.transfer_cost_graph.transfer_path(s, t) {
                        path_result = Some(p);
                        break 'outer;
                    }
                }
            }
        }

        if path_result.is_none() {
            if !self.speculating {
                // E6002 is this diagnostic's code, and it used to carry none: the
                // code was declared and emitted nowhere, so the compiler could not
                // produce it while the behaviour it names was already refused here.
                // Spaces print by name rather than by `{:?}`, which rendered a
                // declared one as `Custom("Island")`.
                let err = self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6002,
                    format!(
                        "Cannot transfer from {} to {}: no hardware path exists",
                        Self::format_memory_place(&source_mem, &source_device),
                        Self::format_memory_place(&target_mem, &target_device)
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&t.span)),
                );
                if cross_device && self.transfer_cost_graph.has_self_edge(&source_mem) {
                    err.notes.push(crate::diagnostic::Note {
                        message: format!(
                            "a self-edge on '{}' does not declare a peer link between devices yet",
                            source_mem.name()
                        )
                        .into(),
                        span: None,
                    });
                }
            }
            return None;
        }

        // A seam with the host on one end is reasoning about a host, so
        // there had better be one. `--machine` describes an accelerator and
        // says nothing about the machine it hangs off, and `Memory::CPU_DRAM`
        // otherwise arrives from the built-ins with no declaration at all --
        // so this edge was being costed against a source nobody described.
        //
        // Only when a machine model is present: without one this is an
        // ordinary native build, not a fleet-level question, and demanding
        // a host file would be noise.
        if !self.speculating {
            let touches_host =
                source_mem == MemorySpace::CPUDRAM || target_mem == MemorySpace::CPUDRAM;
            let host_declared = self
                .env
                .memories
                .values()
                .any(|m| m.name.as_ref() == "CPU_DRAM");
            let machine_declared = self
                .env
                .memories
                .values()
                .any(|m| matches!(m.scope, Some(crate::syntax::Scope::Device)));
            if touches_host && machine_declared && !host_declared {
                self.errors
                    .error_with_code(
                        crate::diagnostic::DiagnosticCode::E6014,
                        format!(
                            "this program stages through host memory, but no host was declared: \
                             the transfer {:?} -> {:?} has an end nothing describes",
                            source_mem, target_mem
                        ),
                        None,
                    )
                    .notes
                    .push(crate::diagnostic::Note {
                        message: "pass --host <file> to name the host, or --host default for \
                                  the machine compiling this. `--machine` describes the \
                                  accelerator only."
                            .into(),
                        span: None,
                    });
            }
        }
        let (graph_cost, path) = path_result.unwrap();
        Some(ResolvedEdge {
            inner_ty,
            source_mem,
            target_mem,
            source_device,
            target_device,
            path,
            graph_cost,
            moved_bytes,
            derived_cost,
            derived_unit,
            cost_source,
        })
    }

    /// The tile shape a type declares, when every extent is a literal. `None` for anything
    /// whose shape is only known at run time, which is what makes a lowering unemittable.
    fn static_shape(ty: &Type) -> Option<Vec<u64>> {
        let (_, dims, _) = Self::as_tensor_operand(ty)?;
        let mut out = Vec::new();
        for d in dims {
            out.push(d.literal()?.parse::<u64>().ok()?);
        }
        Some(out)
    }

    /// The tile a lowering declares must be the tile actually being transferred -- same shape,
    /// same element type. A lowering is chosen by edge, so nothing else ties the two together,
    /// and the primitives read their extents from the declaration: a smaller declared tile copies
    /// part of the site's tile and leaves the rest uninitialised, a larger one stores past the end.
    ///
    /// Records the lowering on the site when they agree, which is what makes codegen inline it.
    fn record_emittable_lowering(
        &mut self,
        t: &mut TransferExpr,
        edge: &ResolvedEdge,
        decl_src: &Type,
        decl_dst: &Type,
        topology: &str,
    ) {
        let source_mem = edge.source_mem.clone();
        let target_mem = edge.target_mem.clone();
        let inner_ty = &edge.inner_ty;
        // The declared tile shape must be the shape actually being
        // transferred. A lowering is chosen per EDGE, so nothing
        // else ties the two together -- and the primitives read
        // their extents from the declaration. Declaring a smaller
        // tile than the site's copies part of it and reads the rest
        // back uninitialised; declaring a larger one stores past
        // the end. Both were reproduced, the second as a SIGSEGV.
        let site_dims = Self::as_tensor_operand(inner_ty)
            .map(|(_, dims, _)| dims.clone())
            .map(|dims| {
                dims.iter()
                    .map(|d| d.literal().and_then(|v| v.parse::<u64>().ok()))
                    .collect::<Option<Vec<u64>>>()
            });
        // BOTH tiles, not just the source. The destination's declared
        // shape is what `raw::extent(dst)` folds to and what the
        // primitives delinearize against, so a lowering declaring an
        // [8,8] destination for a [2,2] site emitted 64 stores into a
        // 4-element buffer -- admitted, with `written_bytes: 256`
        // published beside `bytes: 16`.
        // Both are statically shaped: that is one of the conditions that made this lowering
        // emittable in the first place.
        let src_shape = Self::static_shape(decl_src).expect("an emittable source tile has a shape");
        let dst_shape =
            Self::static_shape(decl_dst).expect("an emittable destination tile has a shape");
        let declared = (src_shape == dst_shape).then(|| src_shape.clone());
        if src_shape != dst_shape {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E6023,
                format!(
                    "impl transfer {} -> {} declares a {:?} source and a {:?} destination; a \
                     transfer moves a tile, so both sides are the same shape",
                    source_mem.name(),
                    target_mem.name(),
                    src_shape,
                    dst_shape
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&t.span)),
            );
        }
        // Element types too: edge selection does not look at them,
        // and a mismatch reaches MLIR as a bare verifier failure
        // ("result type matches element type of 'memref'") on a
        // program the checker accepted.
        let site_elem = Self::as_tensor_operand(inner_ty).map(|(e, _, _)| e.clone());
        let decl_elem = Self::as_tensor_operand(decl_src).map(|(e, _, _)| e.clone());
        if let (Some(se), Some(de)) = (&site_elem, &decl_elem) {
            if se != de {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6023,
                    format!(
                        "impl transfer {} -> {} declares {:?} tiles \
                             but this transfer moves a {:?} tile; a \
                             lowering is chosen by edge, so its declared \
                             element type must be the one it is given",
                        source_mem.name(),
                        target_mem.name(),
                        de,
                        se
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&t.span)),
                );
            }
        }
        match (site_dims, declared) {
            (Some(Some(site)), Some(decl)) if site != decl => {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6023,
                    format!(
                        "impl transfer {} -> {} declares {:?} tiles \
                             but this transfer moves a {:?} tile; a \
                             lowering is chosen by edge, so its declared \
                             shape must be the shape it is given",
                        source_mem.name(),
                        target_mem.name(),
                        decl,
                        site
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&t.span)),
                );
            }
            // The site's tile has no statically known shape, so nothing
            // relates it to the lowering's declared one. Emission would
            // splice the DECLARED extents and strides against a runtime
            // ?x? buffer: a [2,2] lowering on a 3x3 tile copies 4 of 9
            // elements and scatters them to (i/2)*3 + i%2 instead of i.
            // E6023 exists to prevent exactly that mismatch; falling
            // through here let the unknown-shape case past it.
            //
            // Refusing the LOWERING, not the program: the builtin copy
            // moves a dynamically shaped tile correctly, so declining to
            // emit is a silent, correct fallback rather than an error.
            (Some(None), Some(decl)) => {
                if !self.speculating {
                    self.errors.push_warning(format!(
                        "impl transfer {} -> {} declares {:?} tiles but \
                             this transfer's tile has no statically known \
                             shape, so nothing relates the two; the builtin \
                             copy is used instead. Emitting the body would \
                             splice the declared extents and strides against \
                             a runtime-shaped buffer",
                        source_mem.name(),
                        target_mem.name(),
                        decl
                    ));
                }
            }
            _ => {
                t.lowering = Some((source_mem.clone(), target_mem.clone(), topology.to_string()));
            }
        }
    }

    /// Pick the user-written lowering that runs on this edge, if one both exists and can be
    /// emitted, and record it on the site. Codegen then inlines that body in place of the
    /// builtin copy; the builtin, with its barrier, stays the fallback for everything else.
    ///
    /// Emittable means exactly one method whose two parameters are the source and destination
    /// tiles. The body's own obligations -- E6015, E6019, E6021 and E6022 -- were discharged
    /// when the impl block itself was checked.
    ///
    /// Only single hops reach here. Each hop of a staged route re-enters the check and is
    /// matched on its own.
    fn select_transfer_lowering(&mut self, t: &mut TransferExpr, edge: &ResolvedEdge) {
        let source_mem = edge.source_mem.clone();
        let target_mem = edge.target_mem.clone();
        // Which machine's lowering runs here. Candidates are the lowerings for this
        // edge; the topology in force at the site picks among them.
        //
        // If the active topology declares this edge itself, its own declarations are
        // the whole answer: its lowering if it wrote one, the builtin if it did not.
        // A machine that declined to implement its edge did not delegate the choice
        // to whoever else implemented a like-named edge -- a peer's body may lean on
        // capabilities (a copy engine) the active machine never declared, so
        // borrowing it is not a default, it is a different machine's code. The
        // review reproduced exactly that: one machine's double-read body silently
        // counted (and would have been inlined) for a spawn on the machine next to
        // it (Vx#353).
        //
        // The fallback below exists for sites on NO machine that owns this edge --
        // a host edge is moved from the host, so `transfer(a, Memory::GPU_HBM)` in
        // `main` runs with the CPU active while implementing an edge that belongs
        // to the device. There a single candidate is unambiguous and is taken; only
        // several candidates with nothing to pick among them is refused.
        let candidates: Vec<&crate::syntax::TransferImplDecl> = self
            .env
            .transfer_impls
            .iter()
            .filter(|li| li.from == source_mem && li.to == target_mem)
            .copied()
            .collect();
        let active = self.active_topology.display_name();
        let active_declares_edge = self
            .env
            .topologies
            .values()
            .find(|d| d.name.as_ref() == active)
            .map(|d| {
                d.descriptor
                    .transfers
                    .iter()
                    .any(|e| e.from == source_mem && e.to == target_mem)
            })
            .unwrap_or(false);
        let chosen = candidates
            .iter()
            .find(|li| li.topology.display_name() == active)
            .or(if !active_declares_edge && candidates.len() == 1 {
                candidates.first()
            } else {
                None
            })
            .copied();
        if chosen.is_none() && !active_declares_edge && candidates.len() > 1 {
            let names: Vec<String> = candidates
                .iter()
                .map(|li| li.topology.display_name().to_string())
                .collect();
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E6015,
                format!(
                    "the edge {} -> {} is implemented by {} ({}), and none of them is \
                     the topology in force here ({}); which lowering should run is \
                     ambiguous -- perform this transfer inside a `spawn on` for the \
                     machine that owns it",
                    source_mem.name(),
                    target_mem.name(),
                    names.len(),
                    names.join(", "),
                    active
                ),
                None,
            );
        }
        if let Some(li) = chosen {
            // EXACTLY two parameters, both tiles. A third parameter has
            // nothing to bind to at the site: it would resolve against
            // whatever the caller happens to have under that name and let
            // the lowering write into a buffer it never named (the contract's
            // no-side-effects constraint), or fail to resolve at all. Reproduced both ways before
            // this said `==`.
            // The destination must be SM-scoped. That is the one edge kind
            // emission handles: the site becomes a shared-memory allocation
            // the body fills in place. On any other edge the builtin still
            // runs -- the plugin's device copy, or the host alloc+copy --
            // and the body would run *beside* it: the same bytes moved
            // twice, and on a real GPU a host store through a device
            // pointer. Reproduced on three edges before this gate existed.
            let dst_is_sm = self
                .env
                .memories
                .values()
                .find(|d| crate::syntax::MemorySpace::from_name(d.name.as_ref()) == target_mem)
                .and_then(|d| d.scope)
                == Some(crate::syntax::Scope::Sm);
            // The destination is the one the body writes, so it is the one
            // declared `&mut`. Positional binding alone let a lowering
            // written `fn move_tile(dst, src)` read the empty tile and
            // clobber the source, silently.
            let ordered = li.methods.len() == 1
                && li.methods[0].params.len() == 2
                && !matches!(li.methods[0].params[0].1, Type::Borrow { is_mut: true, .. })
                && matches!(li.methods[0].params[1].1, Type::Borrow { is_mut: true, .. });
            // The body must be written against the `raw::` primitives. The
            // whole-body contract -- the trailing barrier, the early-return
            // refusal, the async discipline -- is SKIPPED for a body with no
            // `raw::` call (see raw.rs), because such bodies predate
            // the primitives and are carried, not emitted. Emitting one anyway
            // took both halves of that bargain: the site is marked
            // `user_lowered`, so VxLowering skips the builtin copy AND its
            // barrier on the stated grounds that "its own trailing
            // raw::barrier() is the synchronization (checked, E6021)" -- while
            // E6021 never ran. Probed: a body filling `dst[i][d] = src[i][d]`
            // emitted a synchronizing sm transfer with no barrier from either
            // source, and a nested `return 7` in such a body spliced
            // `vx.return` into the middle of the kernel region.
            //
            // Carried-but-not-emitted is the older contract; this restores it.
            let uses_raw = li
                .methods
                .iter()
                .any(|f| crate::hir::check::raw::body_uses_raw(&f.body));
            let emittable = li.methods.len() == 1
                && li.methods[0].params.len() == 2
                && li.methods[0]
                    .params
                    .iter()
                    .all(|(_, ty)| Self::static_shape(ty).is_some())
                && ordered
                && uses_raw
                && dst_is_sm;
            if !emittable && !self.speculating {
                self.errors.push_warning(format!(
                    "impl transfer {} -> {} exists but is not emitted here: \
                     a lowering needs exactly one method taking exactly two \
                     statically-shaped tiles -- the source, then the \
                     destination held by `&mut` -- a body written against the \
                     `raw::` primitives, and a destination space \
                     declared `scope: sm`{}. The builtin copy is used instead",
                    source_mem.name(),
                    target_mem.name(),
                    if dst_is_sm {
                        ""
                    } else {
                        " (this one is not sm-scoped)"
                    }
                ));
            } else if emittable {
                // Copied out of the declaration first: it is borrowed from the environment, and
                // the checks below report against the checker.
                let decl_src = li.methods[0].params[0].1.clone();
                let decl_dst = li.methods[0].params[1].1.clone();
                let topology = li.topology.display_name().to_string();
                self.record_emittable_lowering(t, edge, &decl_src, &decl_dst, &topology);
            }
        }
    }

    /// Record the resolved hop for the accept side of `--diagnostics-json`: the route, what it
    /// costs, and how much traffic it moves. Only single hops are recorded -- a staged route is
    /// rewritten into a chain that each record themselves, so recording it whole would count the
    /// same movement twice.
    fn record_staging_route(&mut self, t: &TransferExpr, edge: &ResolvedEdge) {
        if self.speculating {
            return;
        }
        let source_mem = edge.source_mem.clone();
        let target_mem = edge.target_mem.clone();
        let inner_ty = &edge.inner_ty;
        let moved_bytes = edge.moved_bytes;
        let derived_cost = edge.derived_cost;
        let derived_unit = edge.derived_unit;
        let cost_source = edge.cost_source;
        // The figure the machine file *declared* for this edge, not the weight the
        // router happened to use. Since an edge may now decline to declare a cost
        // (leaving it to the endpoints' bandwidths), its routing weight is 1 — and
        // reporting that 1 here would put a number nobody wrote into the record a
        // measurement campaign harvests.
        let declared_cost = self
            .transfer_cost_graph
            .declared_edge_cost(&source_mem, &target_mem);
        // Derived traffic (#353). The builtin copy reads the whole tile
        // from the source space and writes it into the target: one pass, no
        // amplification, exact by construction. A hop whose body a user
        // supplied is counted from that body instead, and a hop whose
        // size is not statically known is not counted at all -- an
        // uncountable movement is reported as uncountable, never as zero.
        let (traffic, traffic_absent_reason) = match (moved_bytes, &t.lowering) {
            (Some(b), None) => (
                Some(crate::report::Traffic {
                    per_space: vec![
                        crate::report::SpaceTraffic {
                            space: source_mem.clone(),
                            read_bytes: b,
                            written_bytes: 0,
                        },
                        crate::report::SpaceTraffic {
                            space: target_mem.clone(),
                            read_bytes: 0,
                            written_bytes: b,
                        },
                    ],
                    source: crate::report::TrafficSource::BuiltinCopy,
                    exact: true,
                }),
                None,
            ),
            (None, _) => (
                None,
                Some("the transferred tile has no statically known size".to_string()),
            ),
            // A user lowering's traffic is counted from the body that will
            // actually run, not from the tile size the builtin would have
            // moved: that difference is the whole point -- a body that reads
            // the source twice reports twice the reads, with nobody declaring
            // anything (#353).
            (Some(_), Some((_, _, topo))) => {
                // Look up the lowering sema CHOSE, topology included. Matching on
                // the edge alone would count the body of whichever machine's
                // lowering happened to be first in the list.
                let li = self.env.transfer_impls.iter().find(|li| {
                    li.from == source_mem
                        && li.to == target_mem
                        && li.topology.display_name() == *topo
                });
                match li {
                    Some(li) => {
                        // Sub-byte elements are refused, not rounded. Rounding
                        // i4 up to a byte made a FAITHFUL copy of a 2x2 i4
                        // tile report 4 bytes against a 2-byte tile -- a ratio
                        // of 2.0, numerically identical to the amplification
                        // factor that is this stage's evidence that a plan is
                        // wasteful. A figure indistinguishable from the thing
                        // it exists to detect is worse than no figure.
                        let elem_bytes = Self::as_tensor_operand(inner_ty)
                            .and_then(|(e, _, _)| crate::hir::memory::element_bits(e))
                            .filter(|bits| bits % 8 == 0)
                            .map(|bits| bits / 8);
                        match elem_bytes {
                            None => (
                                None,
                                Some(
                                    "the tile's element type is not a whole \
                                     number of bytes, so its movement cannot \
                                     be counted in bytes"
                                        .to_string(),
                                ),
                            ),
                            Some(elem_bytes) => {
                                let m = &li.methods[0];
                                match self.derive_lowering_traffic(
                                    &m.body,
                                    elem_bytes,
                                    &m.params,
                                    &source_mem,
                                    &target_mem,
                                ) {
                                    Ok(t) => (Some(t), None),
                                    Err(why) => (None, Some(why)),
                                }
                            }
                        }
                    }
                    None => (
                        None,
                        Some("the matched lowering could not be found".to_string()),
                    ),
                }
            }
        };
        self.traffic
            .staging_routes
            .push(crate::report::StagingRoute {
                path: edge.path.clone(),
                source_device: edge.source_device.fixed_name().map(str::to_string),
                target_device: edge.target_device.fixed_name().map(str::to_string),
                traffic,
                traffic_absent_reason,
                edge_costs: vec![declared_cost],
                total_cost: edge.graph_cost,
                bytes: moved_bytes,
                cost_source,
                derived_cost,
                derived_unit,
                // Only a containment route composes anything -- a link rate is one leg.
                // Read from the destination, which is where the fill mechanism lives.
                composition: (cost_source == Some(crate::report::CostSource::Containment)).then(
                    || {
                        self.env
                            .memories
                            .values()
                            .find(|d| {
                                crate::syntax::MemorySpace::from_name(d.name.as_ref()) == target_mem
                            })
                            .map(|d| d.crossing)
                            .unwrap_or_default()
                    },
                ),
            });
    }

    /// Discharge the per-seam local-completeness / soundness obligation for one transfer
    /// hop `src -> dst` (see "Precision at the Boundary" and `crate::hir::seam`).
    ///
    /// The footprint is the actual `buffer` crossing this seam. Because tensor *contents*
    /// are opaque, the obligation tracks the coarsest abstraction — definite (`CONST`) vs
    /// possibly-stale (`TOP`): the producer establishes the buffer (definite), a
    /// synchronizing transfer is the identity (obligation `unsat` => ACCEPT), and a relaxed
    /// transfer sends the published buffer to `TOP`, so a consumer can read it stale
    /// (`sat` => REJECT, with a concrete counterexample naming the buffer). This is the
    /// per-buffer instance of the paper's `post /\ ~conclusion` schema; the value-contract
    /// form (`flag => data`) is the message-passing worked example (`seam::check_seam`).
    ///
    /// `bound` is the name of the `let` that this transfer initializes, when it is the whole
    /// initializer. When the pre-scans know the number the buffer holds and the number an
    /// assert requires of `bound`, the obligation is the stronger value contract.
    fn discharge_seam_obligation(
        &mut self,
        t: &TransferExpr,
        edge: &ResolvedEdge,
        relaxed: bool,
        bound: Option<&str>,
    ) {
        let source_mem = edge.source_mem.clone();
        let target_mem = edge.target_mem.clone();
        let span = Self::buffer_span(&t.expr).unwrap_or(t.span);
        let buffer = Self::buffer_label(&t.expr);
        // A literal says which value an element holds only up to this number.
        let elem = match &edge.inner_ty {
            Type::Tensor(elem, ..) => Some(elem),
            _ => None,
        };
        let largest_exact = elem.and_then(largest_exact_whole_number);
        let float_elements = elem.is_some_and(|elem| elem.is_float());
        let exact = |value: &u64| largest_exact.is_some_and(|largest| *value <= largest);
        // The premise: the number the producer gives the buffer.
        let producer_val = Self::buffer_name(&t.expr)
            .and_then(|name| self.seam.single_lets.get(name).copied().flatten())
            .filter(exact);
        // The conclusion: the number the consumer asserts of the name this transfer
        // initializes. An assert on a name with a second declaration can be about another
        // value, so it says nothing here.
        let required = bound
            .filter(|name| self.seam.single_lets.contains_key(*name))
            .and_then(|name| Some((name, *self.seam.contracts.get(name)?)))
            .filter(|(_, value)| exact(value));
        // A hop over a *declared* `relaxed` edge is relaxed too, not just the caller's
        // `*_relaxed` intrinsic escape hatch: route it through the same seam obligation so a
        // declared relaxed transfer gets the per-buffer E6004 at the use site, not only the
        // blunt declaration-time W1027. A relaxed hop anywhere in a staged multi-hop
        // route taints that hop, since each single hop re-enters this check.
        let hop_relaxed = self
            .transfer_cost_graph
            .is_relaxed_edge(&source_mem, &target_mem);
        self.run_seam_hop(
            &source_mem,
            &target_mem,
            relaxed || hop_relaxed,
            &buffer,
            producer_val,
            required,
            float_elements,
            span,
        );
    }

    /// Rewrite a staged transfer into a chain of single-hop transfers, one per edge on the route,
    /// then check the chain. Each hop re-enters `check_transfer_expr` and is costed, lowered and
    /// discharged on its own.
    fn stage_multi_hop(
        &mut self,
        expr: &mut Expr,
        edge: ResolvedEdge,
        relaxed: bool,
        consume: bool,
    ) -> Type {
        let ResolvedEdge {
            path, target_mem, ..
        } = edge;
        let Expr::Transfer(t) = std::mem::replace(
            expr,
            Expr::Number(NumberExpr::new("0".to_string(), None, Span::default())),
        ) else {
            unreachable!()
        };
        let mut current_expr = *t.expr;
        let path_len = path.len();
        for intermediate_space in path.into_iter().skip(1).take(path_len - 2) {
            current_expr = Expr::Transfer(TransferExpr {
                expr: Box::new(current_expr),
                space: intermediate_space,
                device: None,
                cost: None,
                lowering: None,
                is_async: false,
                shared: false,
                read_only_source: false,
                source_borrowed_for_call: false,
                span: t.span,
            });
        }
        // Only the last hop gives the token of `transfer_async`, and only the last hop is into the
        // memory of the device that the transfer names.
        *expr = Expr::Transfer(TransferExpr {
            expr: Box::new(current_expr),
            space: target_mem,
            device: t.device,
            cost: None,
            lowering: None,
            is_async: t.is_async,
            shared: false,
            read_only_source: false,
            source_borrowed_for_call: false,
            span: t.span,
        });
        // Propagate the relaxed marker so each rewritten single-hop transfer is checked with the
        // right transfer function.
        self.seam.pending_relaxed = relaxed;
        self.check_transfer_expr(expr, consume)
    }

    pub(crate) fn check_transfer_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        // Whether this transfer is a relaxed escape hatch (set by the caller, e.g. the
        // `to_device_relaxed` method arm). Consumed here so it does not leak to siblings.
        let relaxed = std::mem::take(&mut self.seam.pending_relaxed);
        // The name this transfer gives its value to: the transfer is the whole initializer of
        // a `let`. A transfer inside the initializer, such as an argument of a call, is not.
        // The addresses match because each rewrite of a transfer replaces `*expr` in place.
        // A rewrite that moves the initializer loses the name, and with it the value check.
        let address = std::ptr::from_ref::<Expr>(expr) as usize;
        let bound = self
            .seam
            .binding
            .as_ref()
            .filter(|(initializer, _)| *initializer == address)
            .map(|(_, name)| name.clone());

        let Expr::Transfer(t) = expr else {
            unreachable!()
        };
        // No route means no transfer, so the type is poisoned rather than faked as a plausible
        // f32 tensor that later stages would reason about.
        let Some(edge) = self.resolve_transfer_edge(t) else {
            return Type::Unknown;
        };

        let same_place = Self::is_same_place(
            &edge.source_mem,
            &edge.source_device,
            &edge.target_mem,
            &edge.target_device,
        );
        if same_place && !self.speculating {
            self.errors.warn(
                crate::diagnostic::DiagnosticCode::W1022,
                format!(
                    "the value is already in {}; this transfer only makes a copy",
                    Self::format_memory_place(&edge.target_mem, &edge.target_device)
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&t.span)),
            );
        }
        let target = Self::format_memory_place(&edge.target_mem, &edge.target_device);
        self.note_transfer_in_a_loop(&t.expr, target, &t.span);
        if edge.path.len() > 2 {
            return self.stage_multi_hop(expr, edge, relaxed, consume);
        }

        // A single hop is the unit everything below is stated for: which lowering runs on it,
        // what it costs, and the obligation crossing it.
        let single_hop = edge.path.len() == 2;
        if single_hop {
            self.select_transfer_lowering(t, &edge);
        }
        // Record the bandwidth-derived roofline cost when the hierarchy provides one; otherwise
        // leave it unset, so a transfer with no bandwidth behind it emits no `cost` attribute.
        t.cost = edge.derived_cost;
        self.record_staging_route(t, &edge);
        if single_hop && self.seam.verify {
            self.discharge_seam_obligation(t, &edge, relaxed, bound.as_deref());
        }

        self.transfer_result_type(expr, edge.inner_ty, &edge.target_mem, consume)
    }

    /// Which topology a value living in `space` is pinned on. Every memory space maps to
    /// one, so this is total.
    fn pinned_topology_for(space: &MemorySpace) -> Topology {
        match space {
            MemorySpace::NPUHBM => Topology::NPU(Box::new(Expr::Number(NumberExpr {
                written: None,
                value: "0".into(),
                ty: Some(ElementType::I32),
                span: Span::default(),
            }))),
            MemorySpace::LocalSRAM => Topology::AccCore(Box::new(Expr::Number(NumberExpr {
                written: None,
                value: "0".into(),
                ty: Some(ElementType::I32),
                span: Span::default(),
            }))),
            MemorySpace::NicRam | MemorySpace::RemoteHbm => {
                Topology::NPU(Box::new(Expr::Number(NumberExpr {
                    written: None,
                    value: "0".into(),
                    ty: Some(ElementType::I32),
                    span: Span::default(),
                })))
            }
            MemorySpace::GpuHbm => Topology::gpu(0),
            MemorySpace::CPUDRAM => Topology::CPU,
            // A value in a user-defined memory space is pinned on the like-named
            // custom topology (naming convention: Memory::Foo <-> Topology::Foo).
            MemorySpace::Custom(name) => Topology::Custom(name.clone(), None),
        }
    }

    /// The type a transfer produces: the value's own type, restated in the space it now
    /// lives in. Called once the edge has been resolved and its obligations discharged.
    fn transfer_result_type(
        &mut self,
        expr: &mut Expr,
        inner_ty: Type,
        target_mem: &MemorySpace,
        consume: bool,
    ) -> Type {
        // `transfer(x, Topology::X[i])` gives a tensor on that device, in its memory.
        let device = match &*expr {
            Expr::Transfer(t) => t.device.clone(),
            _ => None,
        };
        let placement = match &device {
            Some(device) => {
                let mut p = Placement::on(device.clone());
                p.space = target_mem.clone();
                p
            }
            None => Placement::in_space(target_mem.clone(), Self::pinned_topology_for(target_mem)),
        };
        match inner_ty {
            Type::Ref(base_ty, _) => Type::Ref(base_ty, target_mem.clone()),
            // A dynamic tensor re-homes exactly as a statically shaped one does; only the
            // capacity check differs, and that is what W1029 reports (Vx#399).
            //
            // The result is a *placed tensor*, the same type a declaration produces. It used to
            // be `Pinned<Tensor, Topology>`, which is the older wrapper shape from before Vx#429
            // folded placement into the tensor type -- so `transfer(x, Memory::NPU_HBM)` and
            // `Tensor<f16, [n, n], Memory::NPU_HBM>` were two different types for the same fact
            // and would not assign to one another. `Pinned` also carries only a topology, so the
            // space the transfer named was not recorded on the value at all.
            Type::Tensor(el, dims, _) => Type::Tensor(el, dims, Some(placement)),
            // A copy has the same values, so it is still `Distinct`.
            Type::Distinct(inner) if matches!(*inner, Type::Tensor(..)) => {
                let Type::Tensor(el, dims, _) = *inner else {
                    unreachable!("matched above")
                };
                Type::Distinct(Box::new(Type::Tensor(el, dims, Some(placement))))
            }
            Type::DisjointRanges(inner) if matches!(*inner, Type::Tensor(..)) => {
                let Type::Tensor(el, dims, _) = *inner else {
                    unreachable!("matched above")
                };
                Type::DisjointRanges(Box::new(Type::Tensor(el, dims, Some(placement))))
            }
            Type::Verified(_inner) => {
                if let Expr::Transfer(t) = expr {
                    let inner_pinned = self.check_expr_type_flag(&mut t.expr, consume);
                    Type::Verified(Box::new(inner_pinned))
                } else {
                    unreachable!()
                }
            }
            Type::Pinned(base, _) => Type::Pinned(
                base,
                device.unwrap_or_else(|| Self::pinned_topology_for(target_mem)),
            ),
            // An error already reported made this value's type unknown.
            Type::Unknown => Type::Unknown,
            _ => {
                if !self.speculating {
                    self.errors.push(format!(
                        "Cannot transfer non-reference type: {:?}",
                        inner_ty
                    ));
                }
                Type::Unknown
            }
        }
    }

    /// Does the topology have memory of its own, so the host cannot free what it allocates?
    fn is_device_topology(&self, top: &Topology) -> bool {
        let top = if *top == Topology::Current {
            &self.active_topology
        } else {
            top
        };
        *top != Topology::Current
            && self.transfer_cost_graph.default_memory_for(top)
                != self.transfer_cost_graph.default_memory_for(&Topology::CPU)
    }

    /// `let t = spawn on(Topology::GPU) { let mut x = Tensor<f32>([n]); ..; x };` makes a
    /// tensor on the device and hands it out, and the host cannot free what a device allocates.
    /// So `x` is made before the region instead, in the device's memory, and the region writes
    /// into it. The function then owns it like any placed tensor and frees it on the device.
    /// A region this cannot rewrite gets E6030.
    pub(crate) fn hoist_spawn_allocations(&self, stmts: &mut Vec<Statement>) {
        let mut i = 0;
        while i < stmts.len() {
            // Only a region that hands out a name needs the walk over the statements before it.
            let declared_before = name_a_spawn_yields(&stmts[i]).is_some_and(|name| {
                (stmts[..i].iter()).any(|s| matches!(s, Statement::LetDecl(l) if l.name == *name))
            });
            if !declared_before {
                if let Some(made) = self.spawn_allocation(&mut stmts[i]) {
                    stmts.insert(i, made);
                    i += 1;
                }
            }
            i += 1;
        }
    }

    /// Takes the tensor out of the region `stmt` binds, as a `let` placing it in the
    /// region's memory, when the region hands it out and nothing stops the move.
    fn spawn_allocation(&self, stmt: &mut Statement) -> Option<Statement> {
        let Statement::LetDecl(l) = stmt else {
            return None;
        };
        let Expr::SpawnOn(spawn) = &mut l.expr else {
            return None;
        };
        let Some(Expr::Identifier(id)) = spawn.ret.as_deref() else {
            return None;
        };
        let name = id.name.to_string();
        if !self.is_device_topology(&spawn.top) || self.lookup(&name).is_some() {
            return None;
        }
        let declares =
            |s: &Statement| matches!(s, Statement::LetDecl(d) if d.name.as_ref() == name);
        if spawn.stmts.iter().filter(|s| declares(s)).count() != 1 {
            return None;
        }
        let at = spawn.stmts.iter().position(declares)?;
        let Statement::LetDecl(made) = &spawn.stmts[at] else {
            return None;
        };
        // `unsafe { Tensor<..>::uninit() }` is the same allocation; the `unsafe` stays on it.
        let init = crate::syntax::bare_unsafe_value(&made.expr);
        let is_constructor = matches!(init, Expr::FunctionCall(c)
            if c.name.as_ref() == "Tensor" || c.name.as_ref().starts_with("Tensor::"));
        // The size must not use anything the region computes before it.
        let uses_region_value = spawn.stmts[..at].iter().any(|s| {
            matches!(s, Statement::LetDecl(d)
                if crate::hir::check::raw::expr_mentions(init, d.name.as_ref()))
        });
        if !is_constructor || made.ty_ann.is_some() || uses_region_value {
            return None;
        }
        let top = if spawn.top == Topology::Current {
            self.active_topology.clone()
        } else {
            spawn.top.clone()
        };
        let memory = self.transfer_cost_graph.default_memory_for(&top);
        let Statement::LetDecl(mut made) = spawn.stmts.remove(at) else {
            unreachable!("checked above");
        };
        let span = made.span;
        made.expr = Expr::Transfer(crate::syntax::expr::TransferExpr::new(
            Box::new(made.expr),
            memory,
            span,
        ));
        Some(Statement::LetDecl(made))
    }

    pub(crate) fn check_spawnon_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let unused = std::mem::replace(&mut self.value_unused, false);
        match expr {
            Expr::SpawnOn(SpawnOnExpr {
                top,
                stmts,
                ret,
                span,
                arrivals,
                max_registers,
                split: _,
            }) => {
                let spawn_span = *span;
                let mut actual_top = top.clone();
                if actual_top == Topology::Current {
                    if !self.speculating {
                        self.errors.warn(
                            crate::diagnostic::DiagnosticCode::W1023,
                            "`spawn on(Topology::Current)` runs the region where the code \
                             around it already runs, so the `spawn` changes nothing"
                                .to_string(),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                        );
                    }
                    actual_top = self.active_topology.clone();
                }

                if let Some(regs) = max_registers {
                    // `operand_type` checks a copy of an operand speculatively and keeps its
                    // errors, so these two are guarded like the warning above: a spawn inside an
                    // expression reports each error once.
                    if !self.speculating {
                        // The code generators read the topology that the program wrote.
                        // `Topology::Current` makes no new kernel, so there is nothing to give
                        // the budget to.
                        if *top == Topology::Current {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E6043,
                                "`max_registers` needs a `spawn on(...)` that makes a new kernel, \
                                 and `Topology::Current` makes none; write the topology the kernel \
                                 runs on"
                                    .to_string(),
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                            );
                        } else {
                            if *regs == 0 || *regs > 255 {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E6044,
                                    format!(
                                        "`max_registers` must be between 1 and 255, got {regs}"
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                                );
                            }
                            let declared: std::collections::HashMap<
                                crate::symbol::Symbol,
                                crate::arch::TopologyDescriptor,
                            > = self
                                .env
                                .topologies
                                .iter()
                                .map(|(name, t)| (name.clone(), t.descriptor.clone()))
                                .collect();
                            let (arch, _, _) = crate::arch::topology_arch_and_chip(top, &declared);
                            if arch.as_deref() != Some("nvptx64") {
                                let target_desc = match arch {
                                    Some(a) => format!("arch `{a}`"),
                                    None => "no `arch:`".to_string(),
                                };
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E6043,
                                    format!(
                                        "Only an NVIDIA GPU target (`arch: nvptx64`) takes \
                                         `max_registers`, but `{top}` has {target_desc}"
                                    ),
                                    Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                                );
                            }
                        }
                    }
                }
                // Code after the `across` nest runs once, in the last pass to end. That pass
                // knows it is the last from a count in the region's own memory.
                if crate::hir::check::across::code_after_the_nest(stmts)
                    || crate::hir::check::across::code_of_a_group(stmts)
                {
                    // The lanes of the pass learn that it was the last through shared memory.
                    let shared = self
                        .env
                        .memories
                        .values()
                        .filter(|d| {
                            matches!(
                                d.scope,
                                Some(crate::syntax::Scope::Cta | crate::syntax::Scope::Sm)
                            )
                        })
                        .map(|d| d.name.as_ref().to_string())
                        .min()
                        .map(|n| crate::syntax::MemorySpace::from_name(&n));
                    let count = self.transfer_cost_graph.default_memory_for(&actual_top);
                    *arrivals = Some((count, shared));
                }

                let no_device = self.declared_device_problem(&actual_top);
                if let Some(why) = &no_device {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E6025,
                        format!("`spawn on({actual_top})` names no device: {why}"),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                    );
                } else if let Some(why) = self.device_with_no_gpu(&actual_top) {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E6042,
                        format!("`spawn on({actual_top})`: {why}"),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                    );
                }

                // Typo-safety for the open topology set: a user-defined topology with no
                // registered descriptor (not declared via `Topology <Name> { ... }` and not
                // registered by a plugin) is often a misspelled built-in. Warn; it still
                // compiles with host-like placement.
                if let (Topology::Custom(name, _), None) = (&actual_top, &no_device) {
                    if self
                        .transfer_cost_graph
                        .descriptor(&crate::syntax::TopologyKind::Custom(name.clone()))
                        .is_none()
                    {
                        self.errors.warn(
                            crate::diagnostic::DiagnosticCode::W1025,
                            format!(
                                "unknown topology '{}': not declared (`Topology {} {{ ... }}`) \
                                 or registered by a plugin; defaulting to host-like placement",
                                name, name
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                        );
                    }
                }

                // A non-constant device index resolves to no instance, so dispatch falls back to
                // index 0 -- every `GPU[i]` spawn lands on device 0. That used to be silent, which
                // in a fleet program reads as "8 devices" while meaning "device 0, eight times".
                // Vx models one representative device per declared kind (#284), so this is a
                // modelling boundary the program has crossed, not a compiler shortcoming.
                if let Some(idx) = crate::arch::non_constant_index(&actual_top) {
                    let what = match idx {
                        Expr::Identifier(id) => format!("the runtime value '{}'", id.name),
                        _ => "a runtime expression".to_string(),
                    };
                    self.errors.warn(
                        crate::diagnostic::DiagnosticCode::W1030,
                        format!(
                            "device index of '{}' is {}, not a compile-time constant; it cannot \
                             select a device instance and falls back to index 0, so every such \
                             spawn targets the same device",
                            actual_top.display_name(),
                            what
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&spawn_span)),
                    );
                }

                // Validate topology index expressions BEFORE switching context,
                // since the index (e.g., NPU[i]) refers to variables in the
                // outer scope.
                match &mut actual_top {
                    Topology::NPU(expr) | Topology::AccCore(expr) => {
                        let _ty = self.check_expr_type(expr);
                    }
                    Topology::Slice(_, start, end) => {
                        let _t1 = self.check_expr_type(start);
                        let _t2 = self.check_expr_type(end);
                    }
                    Topology::GPU(e) | Topology::Custom(_, Some(e)) => {
                        let _t = self.check_expr_type(e);
                    }
                    // No index expression to validate.
                    Topology::CPU
                    | Topology::AMX
                    | Topology::ANE
                    | Topology::CpuAvx512
                    | Topology::CpuNeon
                    | Topology::Custom(_, None)
                    | Topology::Current => {}
                }

                let prev_top = self.active_topology.clone();
                let prev_device_spawn = self.device_spawn;
                if self.runs_on_a_device(&actual_top) {
                    self.device_spawn = Some(spawn_span);
                }
                self.set_active_topology(actual_top.clone());

                *top = actual_top;

                // The region's tiles are released at its end now that the free follows the
                // tile's lifetime rather than the block's dominance.
                self.push_releasing_scope();

                // The placed values this region can see, captured BEFORE its body is checked
                // (#353). Checking mutates the scopes it reads -- a call that consumes a
                // placed tensor moves it out -- so a live lookup afterwards finds nothing and
                // the region silently reports no traffic. Probed and reproduced.
                let placed_outer = self.placed_names_snapshot();

                // The region's value goes to the enclosing function, as a return does. A
                // variable the region made is moved into a `$value` inside it, so the region
                // does not drop it; see `check_unsafeblock_expr` for the same rewrite.
                let mut kept_inside = false;
                if let Some(Expr::Identifier(id)) = ret.as_deref() {
                    let made_here = stmts.iter().any(|st| {
                        matches!(st, crate::syntax::Statement::LetDecl(l) if l.name == id.name)
                    });
                    if made_here {
                        kept_inside = true;
                        let value =
                            crate::syntax::Statement::LetDecl(crate::syntax::stmt::LetDeclStmt {
                                local: None,
                                name: "$value".into(),
                                is_mut: false,
                                ty_ann: None,
                                expr: Expr::Identifier(id.clone()),
                                span: id.span,
                            });
                        let span = id.span;
                        stmts.push(value);
                        *ret = Some(Box::new(Expr::Identifier(
                            crate::syntax::expr::IdentifierExpr {
                                local: None,
                                name: "$value".into(),
                                span,
                            },
                        )));
                    }
                }

                self.drops_enter_spawn();
                if let Some(v) =
                    self.region_frees_through(stmts, ret.as_deref(), &Default::default())
                {
                    self.pointer_facts_event(*span, |_| {
                        crate::hir::check::pointer_facts::region_event(&v)
                    });
                }
                let outer_pointers = self.pointer_facts_enter_body();
                self.check_expr_block(stmts, ret.as_deref(), consume);
                self.pointer_facts_leave_body(outer_pointers);
                // Checked once the region's own frame is closed, so a variable from outside that
                // the region hands out moves in the enclosing function.
                self.drops_exit_spawn();

                let mut ret_ty = Type::Struct("void".into(), None); // default void-like type
                let has_ret = ret.is_some();
                let ret_span = ret.as_deref().map(|r| r.span());
                if let Some(r) = ret {
                    // The parser reads a trailing `if` as the region's value; a region used as
                    // a statement does not use it.
                    self.value_unused = unused;
                    ret_ty = self.check_expr_type_flag(r, consume);
                }
                // The result may be a value that was never bound to a name, and an untyped
                // literal there was skipped by the expression check.
                if self.active_device_declares_dtypes {
                    if let Some(ret_span) = ret_span {
                        let statement = self.errors.at;
                        let span = if ret_span.line != 0 {
                            ret_span
                        } else {
                            statement
                        };
                        if span.line != 0 {
                            self.check_type_element_types_in_active_region(
                                &ret_ty,
                                "this region's result",
                                &span,
                                &statement,
                            );
                        }
                    }
                }
                // A variable from outside the region is handed out as the same buffer.
                let hands_out_outside =
                    !kept_inside && matches!(ret.as_deref(), Some(Expr::Identifier(_)));
                // A device cannot hand the host a tensor it allocated; see
                // `hoist_spawn_allocations` for the ones the compiler makes before the region.
                if !hands_out_outside
                    && matches!(ret_ty, Type::Tensor(..))
                    && self.is_device_topology(top)
                    && !self.speculating
                {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E6030,
                        "this `spawn` region makes a tensor on the device and hands it out, but \
                         the compiler cannot make it before the region; hand out a variable, \
                         create it with \
                         `Tensor<..>(..)`, `::new()` or `unsafe { ..::uninit() }`, without a type \
                         annotation, with a size known before the region and a name not already \
                         in use, or make it before the region yourself"
                            .to_string(),
                        ret.as_deref()
                            .map(|r| crate::diagnostic::SourceSpan::from_ast_span(&r.span())),
                    );
                }

                // What this region moves, counted from its own accesses (#353). Here,
                // BEFORE the scope pops, because the body's free names -- the placed tensors
                // it was given -- resolve through the enclosing function's live scopes.
                //
                // Not while speculating: a probe re-checks the same node, and a second record
                // for one `spawn` would double it in the published set.
                if !self.speculating {
                    let (traffic, by_buffer, reason) =
                        match self.derive_spawn_traffic(stmts, ret.as_deref(), &placed_outer) {
                            Ok((t, b)) => (Some(t), b, None),
                            Err(why) => (None, Vec::new(), Some(why)),
                        };
                    let function = self.current_function.clone();
                    self.traffic
                        .spawn_regions
                        .push(crate::report::SpawnRegionTraffic {
                            function,
                            topology: self.active_topology.display_name(),
                            traffic,
                            by_buffer,
                            traffic_absent_reason: reason,
                        });
                }

                self.pop_scope();

                self.set_active_topology(prev_top);
                self.device_spawn = prev_device_spawn;

                // The result of a device kernel is located ON that device: return
                // `Pinned<ret_ty, d>` so reading it on another topology re-triggers the USE
                // rule (visibility or an explicit transfer) instead of being silently treated
                // as host-local. A void spawn (no result) has nothing to locate; a result the
                // body already produced as `Pinned<..>` is already located, so don't re-wrap.
                // Nor a tensor from outside the region: it is where it was, and keeps its type
                // so the variable it moves to owns it and drops it.
                if has_ret
                    && !matches!(ret_ty, Type::Pinned(..))
                    && !(hands_out_outside && matches!(ret_ty, Type::Tensor(..)))
                {
                    Type::Pinned(Box::new(ret_ty), (*top).clone())
                } else {
                    ret_ty
                }
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }
}

/// The type of `transfer_async(x, M)`: a token of the placed tensor `placed`.
pub(crate) fn token_of(placed: Type) -> Type {
    if placed == Type::Unknown {
        return Type::Unknown;
    }
    Type::GenericInstance(Box::new(Type::Struct("Token".into(), None)), vec![placed])
}

impl TypeChecker<'_> {
    /// `t.wait()` on a token of `transfer_async`: it takes the token, and its value is the placed
    /// tensor. The code generators copy at the `transfer_async`, so the wait is the value.
    pub(crate) fn check_token_wait(&mut self, expr: &mut Expr) -> Option<Type> {
        let Expr::MethodCall(m) = &*expr else {
            return None;
        };
        if m.method_name.as_ref() != "wait" || !m.args.is_empty() {
            return None;
        }
        let probe = self.check_expr_type_probe(&m.base);
        let probe = match &*m.base {
            Expr::Transfer(t) if t.is_async => Type::GenericInstance(
                Box::new(Type::Struct("Token".into(), None)),
                vec![Type::Unknown],
            ),
            _ => probe,
        };
        token_inner(&probe)?;
        let copy = crate::syntax::types::is_copy_token(&probe);
        let Expr::MethodCall(m) = std::mem::replace(
            expr,
            Expr::Number(crate::syntax::NumberExpr::new(
                "0".to_string(),
                None,
                Span::default(),
            )),
        ) else {
            unreachable!("matched above")
        };
        // The token of a lane copy waits at `lanes::copy_wait`, where the copy ends on a GPU.
        if copy {
            *expr = Expr::FunctionCall(crate::syntax::expr::FunctionCallExpr::new(
                "lanes::copy_wait".into(),
                None,
                vec![*m.base],
                m.span,
            ));
            return Some(self.check_expr_type_flag(expr, true));
        }
        let mut base = *m.base;
        let ty = self.check_expr_type_flag(&mut base, true);
        if let Expr::Identifier(id) = &base {
            self.consume(id.name.as_ref());
        }
        *expr = base;
        Some(token_inner(&ty).cloned().unwrap_or(Type::Unknown))
    }

    /// `t.copy_end()` on a token of `transfer_async`: a source of `select` that is ready when the
    /// copy ended. It is `copy_end_at(t.as_ptr() as *const void in M)` from `std::sync::select`,
    /// so it borrows the token, and `t.wait()` still comes after it.
    pub(crate) fn check_token_copy_end(&mut self, expr: &mut Expr) -> Option<Type> {
        let Expr::MethodCall(m) = &*expr else {
            return None;
        };
        if m.method_name.as_ref() != "copy_end" || !m.args.is_empty() {
            return None;
        }
        let probe = self.check_expr_type_probe(&m.base);
        let Some(Type::Tensor(_, _, place)) = token_inner(&probe) else {
            return None;
        };
        let known = self.env.generic_functions.contains_key("copy_end_at")
            || (self.worker.global.registry.fn_sigs)
                .contains_key(&crate::symbol::Symbol::from("copy_end_at"));
        if !known {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E2002,
                "`copy_end` on a token needs `import std::sync::select`".to_string(),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&m.span)),
            );
            return Some(Type::Unknown);
        }
        let address = Type::Pointer(
            Box::new(Type::Struct("void".into(), None)),
            place.clone(),
            false,
        );
        let Expr::MethodCall(m) = std::mem::replace(
            expr,
            Expr::Number(crate::syntax::NumberExpr::new(
                "0".to_string(),
                None,
                Span::default(),
            )),
        ) else {
            unreachable!("matched above")
        };
        let pointer = Expr::MethodCall(crate::syntax::expr::MethodCallExpr::new(
            m.base,
            "as_ptr".into(),
            None,
            Vec::new(),
            m.span,
        ));
        let cast = Expr::AsCast(crate::syntax::expr::AsCastExpr {
            expr: Box::new(pointer),
            target_ty: address,
            source_ty: None,
            span: m.span,
        });
        *expr = Expr::FunctionCall(crate::syntax::expr::FunctionCallExpr::by_the_compiler(
            "copy_end_at".into(),
            vec![cast],
            m.span,
        ));
        Some(self.check_expr_type_flag(expr, true))
    }

    /// A `let` of `name` that holds a token: it must be waited before its scope ends.
    pub(crate) fn note_token_let(&mut self, name: &crate::symbol::Symbol, span: Span) {
        if self.speculating {
            return;
        }
        let is_token = self
            .lookup(name.as_ref())
            .is_some_and(|(ty, _)| token_inner(ty).is_some());
        if is_token {
            self.tokens.push((name.clone(), span, self.scopes.len()));
        }
    }

    /// The scope that ends now: each token of it that no `.wait()` took is E6036.
    pub(crate) fn check_tokens_waited(&mut self) {
        let depth = self.scopes.len();
        let ending: Vec<_> = self
            .tokens
            .iter()
            .filter(|(_, _, d)| *d == depth)
            .cloned()
            .collect();
        self.tokens.retain(|(_, _, d)| *d != depth);
        for (name, span, _) in ending {
            if !self.is_moved(name.as_ref()) {
                self.report_dropped_token(&name, &span, "its scope ends");
            }
        }
    }

    /// `name = ..` gives a token variable a new value: the old token must be waited first.
    pub(crate) fn check_token_overwrite(&mut self, lhs: &Expr, span: &Span) {
        let Expr::Identifier(id) = lhs else {
            return;
        };
        let is_token = self
            .lookup(id.name.as_ref())
            .is_some_and(|(ty, _)| token_inner(ty).is_some());
        if is_token && !self.is_moved(id.name.as_ref()) {
            self.report_dropped_token(&id.name, span, "this assignment gives it a new value");
        }
    }

    fn report_dropped_token(&mut self, name: &crate::symbol::Symbol, span: &Span, when: &str) {
        if self.speculating {
            return;
        }
        let copy = self
            .lookup(name.as_ref())
            .is_some_and(|(ty, _)| crate::syntax::types::is_copy_token(ty));
        let message = if copy {
            format!(
                "the copy token '{name}' is dropped with no `.wait()` when {when}, so the copy \
                 may not be done. Call `{name}.wait()`"
            )
        } else {
            format!(
                "the transfer token '{name}' is dropped with no `.wait()` when {when}, so the copy \
                 may not be done. Call `{name}.wait()`, which gives the placed tensor"
            )
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E6036,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }
}

/// Code at position `b_order` in the `tasks` blocks and tasks `b` that can run at the same time
/// as code at `a_order` in `a`. Each item is one group of tasks that `b` is in, with its count of
/// copies. Two tasks of one block run at the same time. The code of a block runs at the same time
/// as each task that it started before. The other tasks of a `spawn` in a loop run at the same
/// time as each other. A join that always runs ends its task.
fn at_the_same_time(
    a: &[TaskLevel],
    a_order: usize,
    b: &[TaskLevel],
    b_order: usize,
    ended: &std::collections::HashMap<usize, usize>,
) -> Vec<Overlap> {
    #[cfg(test)]
    COMPARED.with(|n| n.set(n.get() + 1));
    let started = |x: &TaskRun, order: usize| order.min(x.start);
    // Code at `order` runs while the task `x` runs: after the task starts, and before a join ends
    // it.
    let during = |x: &TaskRun, x_order: usize, order: usize| {
        started(x, x_order) < order && ended.get(&x.task).is_none_or(|&end| order < end)
    };
    let one_ends_first = |p: &TaskRun, q: &TaskRun| {
        let ends_before =
            |x: &TaskRun, y: &TaskRun| ended.get(&x.task).is_some_and(|&e| e <= y.start);
        ends_before(p, q) || ends_before(q, p)
    };
    let mut found = Vec::new();
    for (level, (x, y)) in a.iter().zip(b).enumerate() {
        if x.block != y.block {
            break;
        }
        let group = |run: Option<TaskRun>, copies: Option<u64>, other_copies: bool| Overlap {
            level,
            task: run.map(|r| r.task),
            other_copies,
            copies,
            spawn: run.map(|r| r.spawn),
        };
        match (x.run, y.run) {
            (Some(p), Some(q)) if p.task != q.task => {
                if !one_ends_first(&p, &q) {
                    found.push(group(Some(q), q.copies, false));
                }
                break;
            }
            (Some(p), Some(_)) => {
                if p.copies != Some(1) {
                    found.push(group(Some(p), p.copies.map(|n| n.saturating_sub(1)), true));
                }
            }
            (None, Some(q)) => {
                if during(&q, b_order, a_order) {
                    found.push(group(Some(q), q.copies, false));
                }
                break;
            }
            (Some(p), None) => {
                if during(&p, a_order, b_order) {
                    found.push(group(None, Some(1), false));
                }
                break;
            }
            (None, None) => {}
        }
    }
    found
}

/// A group of tasks that [`at_the_same_time`] found.
struct Overlap {
    /// The index of the shared `tasks` block in the chain.
    level: usize,
    /// `None` is the code of the block.
    task: Option<usize>,
    /// The other tasks of the same `spawn` in a loop, not a sibling task.
    other_copies: bool,
    /// How many of the group run at once. `None` when it is not known at compile time.
    copies: Option<u64>,
    spawn: Option<crate::syntax::Span>,
}

/// The name that `stmt` hands out of a `spawn` region, as `x` in `let t = spawn on(..) { ..; x };`.
fn name_a_spawn_yields(stmt: &Statement) -> Option<&crate::symbol::Symbol> {
    let Statement::LetDecl(l) = stmt else {
        return None;
    };
    let Expr::SpawnOn(spawn) = &l.expr else {
        return None;
    };
    match spawn.ret.as_deref() {
        Some(Expr::Identifier(id)) => Some(&id.name),
        _ => None,
    }
}

#[cfg(test)]
thread_local! {
    /// The number of pairs of calls that `at_the_same_time` compared, for the tests.
    static COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::env::{GlobalAstEnv, TypeChecker};
    use crate::lexer::Lexer;
    use crate::parser::Parser;

    /// Checks `src`, and gives the number of pairs of calls that the capacity check compared.
    fn pairs_compared(src: &str) -> usize {
        let tokens = Lexer::new(src).tokenize();
        let mut program = Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        let program_arr = [program.clone()];
        let env = GlobalAstEnv::build(&program_arr);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        COMPARED.with(|n| n.set(0));
        for f in &mut program.functions {
            checker.check_function(f);
        }
        assert_eq!(checker.errors.error_count(), 0, "the program type checks");
        COMPARED.with(|n| n.get())
    }

    /// `main` calls `add` once for each of `n` lines, after `before`.
    fn calls_add(before: &str, n: usize) -> String {
        let calls: String = (0..n).map(|i| format!("  t = add(t, {i});\n")).collect();
        format!(
            "fn add(a : i64, b : i64) -> i64 {{\n  return a + b;\n}}\n\
             fn main() -> i32 {{\n{before}  let mut t : i64 = 0;\n{calls}  return 0;\n}}\n"
        )
    }

    /// No call runs at the same time as another, so the check compares no pair. Each pair cost
    /// time, so a function with many calls took time that grows with the square of their count.
    #[test]
    fn a_function_with_no_tasks_block_compares_no_calls() {
        assert_eq!(pairs_compared(&calls_add("", 50)), 0);
    }

    /// The three calls in the `tasks` block make 3 × 3 pairs. The 40 calls after it make none.
    #[test]
    fn only_the_calls_in_a_tasks_block_are_compared() {
        let block = "  let mut x : i64 = 0;\n  let mut y : i64 = 0;\n  tasks {\n    \
                     spawn {\n      x = add(1, 2);\n    };\n    \
                     spawn {\n      y = add(3, 4);\n    };\n    \
                     let _z = add(5, 6);\n  }\n";
        assert_eq!(pairs_compared(&calls_add(block, 40)), 9);
    }
}
