//===- across_lanes.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the lanes of a block share, for the rules of #252 that keep every lane at each barrier:
// which code only lane 0 runs (L5), and which values are the same for every lane (L8).
//
//===----------------------------------------------------------------------===//

use crate::arch::LevelKind;
use crate::hir::flatten::is_tensor_alloc_call;
use crate::syntax::stmt::{ForLoopStmt, Statement};
use crate::syntax::{Expr, Span};
use std::collections::HashSet;

/// The index and active subgroup trip count of a `for w in 0..N across subgroups` loop that gives
/// each subgroup one pass at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubgroupOwner {
    pub iter: crate::syntax::LocalId,
    pub trips: u64,
}

/// The row of a tile that the code of a subgroup alone writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubgroupRow {
    /// `tile[w]`, where `w` is the index of the subgroup loop.
    Index(crate::syntax::LocalId),
    /// The whole tile in a single-subgroup loop (`width == 1`), plus its one-pass loop index when
    /// `tile[w]` also names the subgroup's own row.
    Whole {
        one_pass_index: Option<crate::syntax::LocalId>,
    },
}

impl SubgroupRow {
    /// The subgroup row for a `LevelKind::Subgroups` loop of `width` subgroups, given whether
    /// each subgroup runs at most one pass (`once`).
    pub(crate) fn for_loop(width: u64, iter: crate::syntax::LocalId, once: bool) -> Self {
        if width == 1 {
            Self::Whole {
                one_pass_index: once.then_some(iter),
            }
        } else {
            Self::Index(iter)
        }
    }

    pub(crate) fn is_whole(&self) -> bool {
        matches!(self, Self::Whole { .. })
    }

    /// The same row with any caller `LocalId` removed, for an inlined body whose local IDs belong
    /// to another function.
    pub(crate) fn without_local(self) -> Option<Self> {
        match self {
            Self::Index(_) => None,
            Self::Whole { .. } => Some(Self::Whole {
                one_pass_index: None,
            }),
        }
    }

    /// Whether `e` is the row of the subgroup, `t` or `t[w]`, in a subgroup loop whose index `w`
    /// is the number of the subgroup (`once`).
    pub(crate) fn is_subgroup_row(row: Option<&Self>, once: bool, e: &Expr) -> bool {
        if !once {
            return false;
        }
        if Self::row_number(row, e) == Some(0) {
            return true;
        }
        match (row, e) {
            (
                Some(Self::Whole {
                    one_pass_index: Some(w),
                }),
                Expr::IndexAccess(r),
            ) => {
                matches!(&*r.base, Expr::Identifier(_))
                    && matches!(&*r.index, Expr::Identifier(id) if id.local == Some(*w))
            }
            _ => false,
        }
    }

    /// When `e` is a row of a tile that the code of this subgroup alone writes, the number that
    /// tells it from the other rows of the subgroup: 0 for `t` or `t[w]`, and `c + 1` for
    /// `t[c]` or `t[w][c]` with a literal `c`.
    pub(crate) fn row_number(row: Option<&Self>, e: &Expr) -> Option<u64> {
        let is_own_row = |e: &Expr| match (row, e) {
            (Some(Self::Whole { .. }), Expr::Identifier(_)) => true,
            (Some(Self::Index(w)), Expr::IndexAccess(r)) => {
                matches!(&*r.base, Expr::Identifier(_))
                    && matches!(&*r.index, Expr::Identifier(id) if id.local == Some(*w))
            }
            _ => false,
        };
        if is_own_row(e) {
            return Some(0);
        }
        match e {
            Expr::IndexAccess(r) if is_own_row(&r.base) => match &*r.index {
                Expr::Number(n) => n.value.parse::<u64>().ok().map(|c| c + 1),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Whether `f` iterates over a range starting at literal `0`.
pub(crate) fn range_starts_at_zero(f: &ForLoopStmt) -> bool {
    matches!(
        &*f.iterable,
        Expr::Range(r) if matches!(&*r.start, Expr::Number(n) if &*n.value == "0")
    )
}

/// The subgroup owner of `f` in a block of `block_lanes` lanes, when `f` iterates over `0..N`
/// with `N >= 1` and gives each subgroup one pass at most.
pub(crate) fn subgroup_owner(f: &ForLoopStmt, block_lanes: u64) -> Option<SubgroupOwner> {
    let a = f.across.as_ref()?;
    if a.kind != Some(LevelKind::Subgroups) {
        return None;
    }
    let lanes = a.subgroup_lanes?;
    let width = crate::hir::flatten::across::across_width(f)?;
    let trips = crate::hir::flatten::across::literal_zero_trip(f)?;
    let once = trips >= 1
        && width >= 1
        && crate::hir::flatten::across::one_pass_each(f, width, lanes, block_lanes);
    once.then(|| f.local.map(|iter| SubgroupOwner { iter, trips }))
        .flatten()
}

/// Whether the condition or value that chooses among `blocks` must be uniform across the lanes
/// of the block or subgroup: a branch holds an `across` loop or a lane routine, or `strict_ifs`
/// is set and a branch jumps out of a loop that holds one.
pub(crate) fn branch_needs_uniform(blocks: &[&[Statement]], strict_ifs: bool) -> bool {
    for b in blocks {
        if b.iter().any(holds_across) {
            return true;
        }
        if strict_ifs {
            let mut jumps = false;
            visit_stmts(b, &mut |s| {
                jumps |= matches!(
                    s,
                    Statement::Break(_) | Statement::Continue(_) | Statement::Return(_)
                );
            });
            if jumps {
                return true;
            }
        }
    }
    false
}

/// The `mlir!` block with `threads : N` that `s` is, as `let x = mlir!(..)` or a statement of its
/// own, alone or in an `unsafe` block. Every thread of the threadgroup runs it.
pub(crate) fn threadgroup_block(s: &Statement) -> Option<&crate::syntax::expr::InlineMlirExpr> {
    let e = match s {
        Statement::LetDecl(l) => &l.expr,
        Statement::ExprStmt(e) => &e.expr,
        _ => return None,
    };
    match e {
        Expr::InlineMlir(m) if m.threads.is_some() => Some(m),
        Expr::UnsafeBlock(b) => match (b.stmts.as_slice(), b.ret.as_deref()) {
            ([], Some(Expr::InlineMlir(m))) if m.threads.is_some() => Some(m),
            ([only], None) => threadgroup_block(only),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `s` holds an `across` loop, a lane reduction, a lane copy, a lane matmul or an `mlir!`
/// block with `threads` at any depth. Every lane of the block or the subgroup must get to each of
/// them.
pub(crate) fn holds_across(s: &Statement) -> bool {
    use crate::hir::check::lanes;
    let mut found = false;
    visit_stmts(std::slice::from_ref(s), &mut |s| {
        found |= threadgroup_block(s).is_some()
            || match s {
                Statement::ForLoop(f) => f.across.is_some(),
                Statement::LetDecl(l) => lanes::bare_lanes_call(&l.expr).is_some(),
                Statement::ExprStmt(e) => lanes::bare_lanes_call(&e.expr).is_some(),
                Statement::Assign(a) => {
                    lanes::lane_matmul(a).is_some()
                        || lanes::next_copy(a).is_some()
                        || lanes::bare_lanes_call(&a.rhs).is_some()
                }
                Statement::CompoundAssign(c) => lanes::bare_lanes_call(&c.rhs).is_some(),
                Statement::Return(r) => r
                    .expr
                    .as_ref()
                    .is_some_and(|e| lanes::bare_lanes_call(e).is_some()),
                _ => false,
            };
    });
    found
}

/// Calls `f` on each statement in `stmts`, at any depth.
pub(crate) fn visit_stmts(stmts: &[Statement], f: &mut dyn FnMut(&Statement)) {
    for s in stmts {
        f(s);
        match s {
            Statement::ForLoop(l) => visit_stmts(&l.body, f),
            Statement::Loop(l) => visit_stmts(&l.body, f),
            _ => {}
        }
        for b in expr_blocks(s) {
            visit_stmts(b, f);
        }
    }
}

/// The blocks of the outermost `if`, `match` and `unsafe` expressions in `s`. A walk of each
/// block finds the blocks inside it.
fn expr_blocks(s: &Statement) -> Vec<&[Statement]> {
    let mut blocks = Vec::new();
    match s {
        Statement::LetDecl(l) => outer_blocks(&l.expr, &mut blocks),
        Statement::ExprStmt(e) => outer_blocks(&e.expr, &mut blocks),
        Statement::Assign(a) => {
            outer_blocks(&a.lhs, &mut blocks);
            outer_blocks(&a.rhs, &mut blocks);
        }
        Statement::CompoundAssign(c) => {
            outer_blocks(&c.lhs, &mut blocks);
            outer_blocks(&c.rhs, &mut blocks);
        }
        Statement::Return(r) => {
            if let Some(e) = &r.expr {
                outer_blocks(e, &mut blocks);
            }
        }
        Statement::Assert(a) => outer_blocks(&a.expr, &mut blocks),
        Statement::ForLoop(l) => outer_blocks(&l.iterable, &mut blocks),
        _ => {}
    }
    blocks
}

/// Adds the blocks of the outermost `if`, `match` and `unsafe` expressions in `e` to `blocks`.
/// The condition of an `if`, the value that a `match` tests and the last value of an `unsafe` block
/// are not statements of a block, so the walk looks for blocks in them too.
fn outer_blocks<'a>(e: &'a Expr, blocks: &mut Vec<&'a [Statement]>) {
    crate::syntax::visit_expr_pruned(e, &mut |e| match e {
        Expr::If(i) => {
            outer_blocks(&i.cond, blocks);
            blocks.push(&i.then_block);
            blocks.extend(i.else_block.as_deref());
            false
        }
        Expr::Match(m) => {
            outer_blocks(&m.expr, blocks);
            blocks.extend(m.arms.iter().map(|a| a.body.as_slice()));
            false
        }
        Expr::UnsafeBlock(b) => {
            blocks.push(&b.stmts);
            if let Some(r) = &b.ret {
                outer_blocks(r, blocks);
            }
            false
        }
        _ => true,
    });
}

/// Every expression in `stmts`, at any depth.
fn visit_all_exprs(stmts: &[Statement], f: &mut dyn FnMut(&Expr)) {
    crate::syntax::visit_exprs(stmts, f);
}

/// The first name in `stmts` that is in `names`, with where it is read.
pub(crate) fn reads_any(stmts: &[Statement], names: &HashSet<String>) -> Option<(String, Span)> {
    let mut found = None;
    visit_all_exprs(stmts, &mut |e| {
        if let Expr::Identifier(id) = e {
            if found.is_none() && names.contains(id.name.as_ref()) {
                found = Some((id.name.as_ref().to_string(), id.span));
            }
        }
    });
    found
}

/// The first name in `e` that is in `names`.
pub(crate) fn expr_reads_any(e: &Expr, names: &HashSet<String>) -> Option<(String, Span)> {
    let mut found = None;
    crate::syntax::visit_expr(e, &mut |e| {
        if let Expr::Identifier(id) = e {
            if found.is_none() && names.contains(id.name.as_ref()) {
                found = Some((id.name.as_ref().to_string(), id.span));
            }
        }
    });
    found
}

/// How an access in a lane loop reaches an element that belongs to its lane alone
/// (docs/lane_reductions.md). The device copy of a kernel can keep such elements in the
/// registers of the lane.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LaneOwn {
    /// `t[w][..][l]`, where `w` is the number of the subgroup.
    Subgroup,
    /// `t[..][l]`, where one block, or one subgroup, has all of `t`.
    Whole,
}

impl LaneOwn {
    /// The value of the `vx.lane_own` attribute.
    pub(crate) fn name(self) -> &'static str {
        match self {
            LaneOwn::Subgroup => "subgroup",
            LaneOwn::Whole => "whole",
        }
    }
}

/// The `LaneOwn` of `ix`, an element access in a lane loop whose index `lane` is the lane: its
/// last index is `lane`, and under it is a tensor `e` for which `own(e)` says how the subgroup or
/// the block has it. The indices between them may be anything.
pub(crate) fn lane_own_access(
    ix: &crate::syntax::expr::IndexAccessExpr,
    lane: crate::syntax::LocalId,
    own: impl Fn(&Expr) -> Option<LaneOwn>,
) -> Option<LaneOwn> {
    if !matches!(&*ix.index, Expr::Identifier(id) if id.local == Some(lane)) {
        return None;
    }
    let mut e = &*ix.base;
    loop {
        if let Some(form) = own(e) {
            return Some(form);
        }
        match e {
            Expr::IndexAccess(r) => e = &r.base,
            _ => return None,
        }
    }
}

/// The root name of an assignment's target: `a` of `a`, `a[i]` and `a.f`.
fn root(e: &Expr) -> Option<&str> {
    match e {
        Expr::Identifier(id) => Some(id.name.as_ref()),
        Expr::IndexAccess(ix) => root(&ix.base),
        Expr::MemberAccess(m) => root(&m.base),
        _ => None,
    }
}

/// What a stretch of code between lane loops does (L5).
pub(crate) struct Stretch {
    /// It writes memory, or a name that it does not declare, so lane 0 runs it.
    pub writes: bool,
    /// The names that it declares, but not its tensors, which are memory of the block.
    pub values: HashSet<String>,
    /// The names that it assigns.
    pub assigned: HashSet<String>,
}

pub(crate) fn stretch(stmts: &[Statement]) -> Stretch {
    let mut declared = HashSet::new();
    let mut values = HashSet::new();
    let mut tensors = HashSet::new();
    let mut writes = false;
    let mut assigned = HashSet::new();
    visit_stmts(stmts, &mut |s| match s {
        Statement::LetDecl(l) => {
            let name = l.name.as_ref().to_string();
            match crate::syntax::bare_unsafe_value(&l.expr) {
                Expr::FunctionCall(fc) if is_tensor_alloc_call(fc) => {
                    // A tensor with values written into it; `uninit` writes none.
                    writes |= fc.name.as_ref() != "Tensor::uninit";
                    tensors.insert(name.clone());
                }
                _ => {
                    values.insert(name.clone());
                }
            }
            declared.insert(name);
        }
        Statement::ForLoop(f) => {
            declared.insert(f.iter.clone());
        }
        Statement::Assign(a) => note_target(&a.lhs, &mut writes, &mut assigned),
        Statement::CompoundAssign(a) => note_target(&a.lhs, &mut writes, &mut assigned),
        _ => {}
    });
    // Only the statements at the top of the stretch declare names that later code can read.
    let top: HashSet<String> = stmts
        .iter()
        .filter_map(|s| match s {
            Statement::LetDecl(l) => Some(l.name.as_ref().to_string()),
            _ => None,
        })
        .collect();
    values.retain(|v| top.contains(v));
    writes |= assigned.iter().any(|a| !declared.contains(a));
    // A call that is not pure, a print or an `mlir!` block may write, so lane 0 runs it once.
    visit_all_exprs(stmts, &mut |e| match e {
        Expr::FunctionCall(fc) => {
            writes |= !crate::hir::check::parallel::parallel_pure_call(&fc.name)
                && !is_tensor_alloc_call(fc)
                && !fc.name.as_ref().starts_with("lanes::")
        }
        Expr::Print(_)
        | Expr::Println(_)
        | Expr::InlineMlir(_)
        | Expr::MethodCall(_)
        | Expr::IndirectCall(_) => writes = true,
        Expr::Borrow(b) => writes |= b.is_mut,
        _ => {}
    });
    Stretch {
        writes,
        values,
        assigned,
    }
}

/// Whether lane 0 alone runs the stretch `part` (L5): it writes memory, or it reads a name in
/// `lane0`, which only lane 0 has. Then `lane0` gains the names that the stretch sets. When every
/// lane runs it, each name that it declares is a new value, which every lane has.
pub(crate) fn runs_on_lane0(part: &[Statement], lane0: &mut HashSet<String>) -> bool {
    let st = stretch(part);
    let on_lane0 = st.writes || reads_any(part, lane0).is_some();
    if on_lane0 {
        lane0.extend(st.values);
        lane0.extend(st.assigned);
    } else {
        lane0.retain(|n| !st.values.contains(n));
    }
    on_lane0
}

/// Where the stretch of `stmts` that starts at `start` ends: before the next statement that holds
/// an `across` loop. The `let`s at the start of a stretch that are not `mut`, write nothing and
/// read no name in `lane0` make a stretch of their own. So every lane has their values, even when
/// the code after them writes memory and runs on lane 0.
pub(crate) fn stretch_end(stmts: &[Statement], start: usize, lane0: &HashSet<String>) -> usize {
    let every_lane = |s: &Statement| {
        matches!(s, Statement::LetDecl(l) if !l.is_mut)
            && !holds_across(s)
            && !runs_on_lane0(std::slice::from_ref(s), &mut lane0.clone())
    };
    let mut i = start;
    while i < stmts.len() && every_lane(&stmts[i]) {
        i += 1;
    }
    if i > start {
        return i;
    }
    while i < stmts.len() && !holds_across(&stmts[i]) {
        i += 1;
    }
    i
}

/// The names that only lane 0 has after `stmts` in the code of a level, which start as `lane0`.
fn lane0_after(stmts: &[Statement], lane0: &mut HashSet<String>) {
    let mut i = 0;
    while i < stmts.len() {
        if holds_across(&stmts[i]) {
            lane0_after_holder(&stmts[i], lane0);
            i += 1;
            continue;
        }
        let start = i;
        i = stretch_end(stmts, start, lane0);
        runs_on_lane0(&stmts[start..i], lane0);
    }
}

/// `lane0_after` for `s`, a statement that holds an `across` loop. A plain loop or an `if` passes
/// on what lane 0 alone sets in its code. An `across` loop does not: a name that it sets is its own.
pub(crate) fn lane0_after_holder(s: &Statement, lane0: &mut HashSet<String>) {
    match s {
        Statement::ForLoop(f) if f.across.is_some() => {}
        Statement::ForLoop(f) => *lane0 = lane0_in_loop(&f.body, lane0),
        Statement::Loop(l) => *lane0 = lane0_in_loop(&l.body, lane0),
        _ => {
            // Any one of the blocks may run.
            let before = lane0.clone();
            for b in expr_blocks(s) {
                let mut after = before.clone();
                lane0_after(b, &mut after);
                lane0.extend(after);
            }
        }
    }
}

/// The names that only lane 0 has at the start of each turn of a loop with `body`, from `lane0`
/// before the loop. Lane 0 alone may set a name late in one turn, and the next turn reads it.
pub(crate) fn lane0_in_loop(body: &[Statement], lane0: &HashSet<String>) -> HashSet<String> {
    let mut entry = lane0.clone();
    loop {
        let mut after = entry.clone();
        lane0_after(body, &mut after);
        let known = entry.len();
        entry.extend(after);
        if entry.len() == known {
            return entry;
        }
    }
}

fn note_target(lhs: &Expr, writes: &mut bool, assigned: &mut HashSet<String>) {
    match lhs {
        Expr::Identifier(id) => {
            assigned.insert(id.name.as_ref().to_string());
        }
        // An element or a field is memory, which every lane sees after the barrier.
        _ => *writes = true,
    }
}

/// Why `e` may not be the same for every lane, or `None`. `uniform` says which names are, and
/// `fixed` says which tensors no plain write changes while the region runs. An element of such a
/// tensor is the same for every lane when its index is.
pub(crate) fn not_uniform(
    e: &Expr,
    uniform: &dyn Fn(&str) -> bool,
    fixed: &dyn Fn(&crate::syntax::expr::IdentifierExpr) -> bool,
) -> Option<(String, Span)> {
    // Every lane gets the same result from a lane reduction.
    if crate::hir::check::lanes::bare_lanes_call(e).is_some() {
        return None;
    }
    let mut why = None;
    crate::syntax::visit_expr(e, &mut |e| {
        if why.is_some() {
            return;
        }
        match e {
            Expr::Identifier(id) if !uniform(id.name.as_ref()) => {
                why = Some((format!("`{}` is not one of these", id.name), id.span));
            }
            Expr::IndexAccess(ix) if !element_of(ix).is_some_and(fixed) => {
                why = Some((
                    "it reads memory, which a lane may see at another time".to_string(),
                    ix.span,
                ));
            }
            Expr::FunctionCall(fc)
                if !crate::hir::check::parallel::parallel_pure_call(&fc.name) =>
            {
                why = Some((format!("it calls `{}`", fc.name), fc.span));
            }
            Expr::MethodCall(_) | Expr::IndirectCall(_) | Expr::InlineMlir(_) => {
                why = Some(("it makes a call".to_string(), e.span()));
            }
            _ => {}
        }
    });
    why
}

/// The tensor that `ix` reads an element of, when its base is a name or an element of one.
fn element_of(ix: &crate::syntax::IndexAccessExpr) -> Option<&crate::syntax::expr::IdentifierExpr> {
    match &*ix.base {
        Expr::Identifier(id) => Some(id),
        Expr::IndexAccess(inner) => element_of(inner),
        _ => None,
    }
}

/// The names of the tensors that `stmts` write an element of.
pub(crate) fn written_tensors(stmts: &[Statement]) -> HashSet<String> {
    let mut names = HashSet::new();
    visit_stmts(stmts, &mut |s| match s {
        Statement::Assign(a) if !matches!(a.lhs, Expr::Identifier(_)) => {
            names.extend(root(&a.lhs).map(str::to_string));
        }
        Statement::CompoundAssign(a) if !matches!(a.lhs, Expr::Identifier(_)) => {
            names.extend(root(&a.lhs).map(str::to_string));
        }
        _ => {}
    });
    names
}

/// Why the initial value of a `let` before the nest of blocks may write memory, or `None`.
pub(crate) fn may_write(e: &Expr) -> Option<Span> {
    let mut at = None;
    crate::syntax::visit_expr(e, &mut |e| {
        if at.is_some() {
            return;
        }
        match e {
            Expr::FunctionCall(fc)
                if !crate::hir::check::parallel::parallel_pure_call(&fc.name) =>
            {
                at = Some(fc.span)
            }
            Expr::Borrow(b) if b.is_mut => at = Some(b.span),
            Expr::MethodCall(_)
            | Expr::IndirectCall(_)
            | Expr::InlineMlir(_)
            | Expr::Print(_)
            | Expr::Println(_)
            | Expr::If(_)
            | Expr::Match(_)
            | Expr::UnsafeBlock(_)
            | Expr::SpawnOn(_)
            | Expr::TaskBlock(_)
            | Expr::Closure(_) => at = Some(e.span()),
            _ => {}
        }
    });
    at
}
