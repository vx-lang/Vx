//===- loop_borrows.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//! The borrows that one pass of a loop leaves for its next pass.
//!
//! One check of a loop body sees one pass. But `r = v.get_ref(0)` at the end of the body leaves
//! a borrow of `v` in `r`, and the next pass starts with it. A `v.push(..)` at the start of the
//! body is then an error that the one check does not see.
//!
//! So the checker checks the body again, with the same borrow rules:
//!
//! 1. Before the first check, `check_block_as` copies the body and the state of the checker.
//! 2. The first check tells which borrows a variable from before the loop holds at the end of
//!    the body and at each `continue`. The next pass starts with these borrows.
//! 3. `check_the_later_passes` puts the copied state back, adds those borrows, and checks a
//!    copy of the body again. It keeps the borrow errors of that check and nothing else.
//! 4. It repeats step 3 while a check leaves a borrow that no check before it left.
//!
//! A copy in the body can move such a borrow one variable along in each pass
//! (`c = b; b = a; a = &x;`). One more check for each step of the chain is too slow: a body
//! with 800 such copies took 160 s to check that way, and 0.2 s with no loop. So the first
//! check also writes a log (`LoopBorrowLog`) of each copy, each assignment that ends the borrows
//! of a variable, each `continue`, and where each group of branches and each inner loop starts
//! and ends. `borrows_that_copies_carry_on` walks that log to find where the copies
//! can move a borrow. The walk applies no borrow rule and reports no error. It only tells
//! which borrows the next check starts with.

use super::super::*;
use crate::hir::env::{BorrowRecord, Holder};
use std::collections::{HashMap, HashSet};

/// The carried borrows that each holder has at one point of the walk over the log. Each entry
/// is the borrowed variable and the record of the borrow.
type ActiveCarried = HashMap<Holder, Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>>;
/// What makes two carried borrows the same one: the borrowed variable, the holder, whether the
/// borrow is mutable, the path inside the borrowed variable, and whether it goes through a
/// reference.
type CarriedKey = (
    crate::hir::borrow_cx::BorrowedVar,
    Option<Holder>,
    bool,
    Vec<String>,
    bool,
);

/// One entry of a [`LoopBorrowLog`], in the order in which the checker checked the body.
#[derive(Clone)]
pub(crate) enum LoopEvent {
    /// An assignment gave the holder a new value, so the borrows it held end.
    KillHolder(Holder),
    /// `to` got a copy of the borrows of `from`, as in `b = a`. `to_depth` is the depth of the
    /// scope that declares `to`.
    Copy {
        from: Holder,
        to: Holder,
        to_depth: usize,
    },
    /// A group of branches starts: an `if`, a `match`, or an inner loop.
    BranchStart,
    /// The next branch of the group starts. `prev_ended_early` says that the branch before it
    /// ended in `return`, `break` or `continue`, so it does not reach the code after the group.
    BranchNext { prev_ended_early: bool },
    /// The group ends. `last_ended_early` is as `prev_ended_early` above, for the last branch.
    BranchEnd { last_ended_early: bool },
    /// The body of a loop inside this one starts.
    InnerLoopStart,
    /// The body of that loop ends.
    InnerLoopEnd,
    /// A `continue`. Outside an inner loop it is of this loop: the next pass starts with what
    /// is held here.
    Continue,
}

/// The log of one loop body. A body inside another loop writes to the log of each loop around
/// it too, because its events are part of their bodies. In the log of an outer loop, the events
/// of an inner loop are between `InnerLoopStart` and `InnerLoopEnd`.
#[derive(Clone)]
pub(crate) struct LoopBorrowLog {
    /// The count of scopes outside the loop. A holder declared at a larger depth is a variable
    /// of the body.
    pub(crate) outer_depth: usize,
    pub(crate) events: Vec<LoopEvent>,
    /// Whether `events` has a `Copy`. With none, a carried borrow stays with its holder.
    pub(crate) has_copies: bool,
}

/// What the check of one pass of a loop body gives to the check of the next pass.
pub(crate) struct LoopPassEnd {
    /// The borrows that the pass leaves for the next pass.
    pub(crate) left: Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>,
    /// The body ends in `return`, `break` or `continue`, so no pass reaches its end.
    pub(crate) terminated: bool,
    pub(crate) log: LoopBorrowLog,
}

/// An open group of branches during a walk over the log.
struct OpenBranches {
    /// What was active before the group. Each branch starts from it.
    before: ActiveCarried,
    /// What is active at the end of each branch that reaches the code after the group.
    reaching: Vec<ActiveCarried>,
}

fn carried_key(base: &crate::hir::borrow_cx::BorrowedVar, record: &BorrowRecord) -> CarriedKey {
    (
        base.clone(),
        record.borrower.clone(),
        record.is_mut,
        record.path.clone(),
        record.through_reference,
    )
}

/// Adds the borrow to `list` unless the list has the same one. Returns whether it was added.
fn push_unique_carried(
    list: &mut Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>,
    base: crate::hir::borrow_cx::BorrowedVar,
    record: BorrowRecord,
) -> bool {
    let exists = list
        .iter()
        .any(|(b, r)| b == &base && r.same_borrow(&record));
    if !exists {
        list.push((base, record));
    }
    !exists
}

/// What is active after a group of branches: each borrow that is active at the end of one of
/// them.
fn merge_active_branches(branches: Vec<ActiveCarried>) -> ActiveCarried {
    let mut merged: ActiveCarried = HashMap::new();
    for branch in branches {
        for (holder, items) in branch {
            let entry = merged.entry(holder).or_default();
            for (base, record) in items {
                push_unique_carried(entry, base, record);
            }
        }
    }
    merged
}

/// Walks `events` in the order of the log, from the borrows in `active`. It applies each event
/// that changes who holds what: an assignment ends the borrows of its holder, a copy gives
/// them to another holder, and a group of branches joins what its branches leave.
///
/// The walk must not find a borrow that no pass can leave, because the next check starts with
/// what it finds. It can miss one: a later check of the body then finds it. Inside an inner
/// loop, the walk skips copies and branches, and still drops each holder that an assignment
/// kills. Untouched holders keep their borrows across the inner loop.
///
/// `at_continue` gets what is active at each `continue` of the loop that owns the log. Returns
/// what is active at the end of the body.
fn walk_loop_events(
    events: &[LoopEvent],
    mut active: ActiveCarried,
    mut at_continue: impl FnMut(&ActiveCarried),
) -> ActiveCarried {
    let mut stack: Vec<OpenBranches> = Vec::new();
    let mut inner_loops = 0usize;
    for event in events {
        match event {
            LoopEvent::InnerLoopStart => inner_loops += 1,
            LoopEvent::InnerLoopEnd => {
                assert!(
                    inner_loops > 0,
                    "the loop log ends an inner loop that is not open"
                );
                inner_loops -= 1;
            }
            LoopEvent::KillHolder(key) => {
                active.remove(key);
            }
            _ if inner_loops > 0 => {}
            LoopEvent::Copy { from, to, to_depth } => {
                if let Some(items) = active.get(from).cloned() {
                    let entry = active.entry(to.clone()).or_default();
                    for (base, mut record) in items {
                        // A variable does not hold a borrow of itself.
                        if base.name.as_ref() == to.name && base.local == to.local {
                            continue;
                        }
                        record.borrower = Some(to.clone());
                        record.scope_depth = *to_depth;
                        push_unique_carried(entry, base, record);
                    }
                }
            }
            LoopEvent::BranchStart => stack.push(OpenBranches {
                before: active.clone(),
                reaching: Vec::new(),
            }),
            LoopEvent::BranchNext { prev_ended_early } => {
                let group = stack
                    .last_mut()
                    .expect("the loop log has a branch with no open group of branches");
                let ended = std::mem::replace(&mut active, group.before.clone());
                if !prev_ended_early {
                    group.reaching.push(ended);
                }
            }
            LoopEvent::BranchEnd { last_ended_early } => {
                let OpenBranches { mut reaching, .. } = stack
                    .pop()
                    .expect("the loop log ends a group of branches that is not open");
                if !last_ended_early {
                    reaching.push(std::mem::take(&mut active));
                }
                active = merge_active_branches(reaching);
            }
            LoopEvent::Continue => at_continue(&active),
        }
    }
    assert!(
        stack.is_empty() && inner_loops == 0,
        "the loop log ends inside a branch or a loop"
    );
    active
}

impl<'a> TypeChecker<'a> {
    /// Adds to `out` each borrow in `active` that a variable from before the loop holds, and
    /// whose type can hold a reference.
    fn collect_outer_borrows(
        &self,
        active: &ActiveCarried,
        outer_depth: usize,
        out: &mut Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>,
    ) {
        for (holder, items) in active {
            if self
                .outer_type_of_holder(holder, outer_depth)
                .is_some_and(|t| self.type_can_hold_reference(t))
            {
                out.extend(items.iter().cloned());
            }
        }
    }

    /// The type of `holder` when it is a variable from before the loop: a variable of the first
    /// `outer_depth` scopes, also a hidden one.
    fn outer_type_of_holder(&self, holder: &Holder, outer_depth: usize) -> Option<&Type> {
        let local = holder.local?;
        (self.scopes.iter().take(outer_depth))
            .find_map(|s| s.get(holder.name.as_str())?.of_local(local))
            .map(|(ty, _)| ty)
    }

    /// The length of each open loop log now, for [`Self::forget_new_borrows_of_tracked`].
    pub(crate) fn loop_log_mark(&self) -> Vec<usize> {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return Vec::new();
        }
        self.borrow
            .loop_logs
            .iter()
            .map(|log| log.events.len())
            .collect()
    }

    /// `BorrowCx::forget_new_borrows_of`, and removes copies to `holder` logged since `mark`.
    pub(crate) fn forget_new_borrows_of_tracked(
        &mut self,
        holder: &Holder,
        before: &crate::hir::borrow_cx::BorrowTable,
        mark: &[usize],
    ) {
        let holder_depth = self.holder_depth_of(holder);
        self.borrow
            .forget_new_borrows_of(holder, holder_depth.unwrap_or(0), before);
        if self.speculating || mark.is_empty() {
            return;
        }
        if holder_depth.is_none() {
            return;
        }
        for (log, &start) in self.borrow.loop_logs.iter_mut().zip(mark.iter()) {
            if start >= log.events.len() {
                continue;
            }
            let before_len = log.events.len();
            let mut idx = 0usize;
            log.events.retain(|event| {
                let keep =
                    idx < start || !matches!(event, LoopEvent::Copy { to, .. } if to == holder);
                idx += 1;
                keep
            });
            if log.events.len() != before_len {
                log.has_copies = log
                    .events
                    .iter()
                    .any(|e| matches!(e, LoopEvent::Copy { .. }));
            }
        }
    }

    /// Opens the log of the loop whose body the checker enters. Returns false when the checker
    /// is not in a loop that it tracks, and then opens none.
    pub(crate) fn start_loop_borrow_log(&mut self) -> bool {
        let Some(outer_depth) = self.borrow.loop_exits.last().map(|l| l.outer_depth) else {
            return false;
        };
        self.borrow.loop_logs.push(LoopBorrowLog {
            outer_depth,
            events: Vec::new(),
            has_copies: false,
        });
        true
    }

    /// `BorrowCx::copy_borrows`, with a `Copy` event in the log of each open loop.
    pub(crate) fn copy_borrows_tracked(&mut self, from: &Holder, to: &Holder, scope_depth: usize) {
        self.borrow.copy_borrows(from, to, scope_depth);
        self.record_loop_copy(from, to);
    }

    /// `BorrowCx::copy_borrows_through`, with a `Copy` event for each variable it reached.
    pub(crate) fn copy_borrows_through_tracked(
        &mut self,
        from: &Holder,
        to: &Holder,
        scope_depth: usize,
    ) {
        let reached = self.borrow.copy_borrows_through(from, to, scope_depth);
        for var in reached {
            self.record_loop_copy(&var, to);
        }
    }

    /// `BorrowCx::copy_borrows_through_to`, with a `Copy` event for each variable it reached
    /// when a variable holds the copy.
    pub(crate) fn copy_borrows_through_to_tracked(
        &mut self,
        from: &Holder,
        to: Option<&Holder>,
        scope_depth: usize,
    ) {
        let reached = self.borrow.copy_borrows_through_to(from, to, scope_depth);
        if let Some(holder) = to {
            for var in reached {
                self.record_loop_copy(&var, holder);
            }
        }
    }

    /// Same as [`Self::copy_borrows_through_to_tracked`], marking copied paths inexact (`[*]`)
    /// for a reference returned from a call.
    pub(crate) fn copy_borrows_through_to_coarsened_tracked(
        &mut self,
        from: &Holder,
        to: Option<&Holder>,
        scope_depth: usize,
    ) {
        let reached = self
            .borrow
            .copy_borrows_through_to_coarsened(from, to, scope_depth);
        if let Some(holder) = to {
            for var in reached {
                self.record_loop_copy(&var, holder);
            }
        }
    }

    /// Logs that `to` got the borrows of `from`.
    fn record_loop_copy(&mut self, from: &Holder, to: &Holder) {
        if self.speculating || self.borrow.loop_logs.is_empty() || from == to {
            return;
        }
        if self.holder_depth_of(from).is_none() {
            return;
        }
        let name = to.name.as_str();
        let to_depth = self.holder_depth_of(to).unwrap_or(self.scopes.len());
        let is_pending = self
            .borrow
            .pending_lets
            .iter()
            .any(|(p, d)| p.may_be_used_as(name, to.local) && *d == to_depth);
        let ty = |v: &crate::hir::env::ScopeVar| match to.local {
            Some(local) => v.of_local(local).map(|(ty, _)| ty.clone()),
            None => Some(v.ty.0.clone()),
        };
        if !is_pending
            && to_depth > 0
            && (self.scopes.get(to_depth - 1))
                .and_then(|s| ty(s.get(name)?))
                .is_some_and(|t| !self.type_can_hold_reference(&t))
        {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.has_copies = true;
            log.events.push(LoopEvent::Copy {
                from: from.clone(),
                to: to.clone(),
                to_depth,
            });
        }
    }

    /// Logs that an assignment ended the borrows that `holder` held.
    pub(crate) fn record_loop_kill_holder(&mut self, holder: &Holder) {
        if self.speculating || self.borrow.loop_logs.is_empty() || holder.local.is_none() {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::KillHolder(holder.clone()));
        }
    }

    /// Logs the start of a group of branches. See [`LoopEvent::BranchStart`].
    pub(crate) fn record_loop_branch_start(&mut self) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::BranchStart);
        }
    }

    /// Logs the start of the next branch of a group. See [`LoopEvent::BranchNext`].
    pub(crate) fn record_loop_branch_next(&mut self, prev_ended_early: bool) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::BranchNext { prev_ended_early });
        }
    }

    /// Logs the end of a group of branches. See [`LoopEvent::BranchEnd`].
    pub(crate) fn record_loop_branch_end(&mut self, last_ended_early: bool) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::BranchEnd { last_ended_early });
        }
    }

    /// Logs, for each loop around it, that the body of an inner loop starts.
    pub(crate) fn record_inner_loop_start(&mut self) {
        if self.speculating {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::InnerLoopStart);
        }
    }

    /// Logs, for each loop around it, that the body of an inner loop ends.
    pub(crate) fn record_inner_loop_end(&mut self) {
        if self.speculating {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::InnerLoopEnd);
        }
    }

    /// A `break` ends the innermost loop. Each borrow that a variable from before the loop holds
    /// here reaches the code after the loop. A variable of the body with the same name as the
    /// holder or as the borrowed variable does not hide it.
    pub(crate) fn note_borrows_at_break(&mut self) {
        let Some(outer_depth) = self.borrow.loop_exits.last().map(|l| l.outer_depth) else {
            return;
        };
        let held = self.borrows_of_outer_holders(outer_depth);
        let exits = self.borrow.loop_exits.last_mut().expect("checked above");
        exits.borrows_at_break.extend(held);
    }

    /// The borrows now that a variable of the first `outer_depth` scopes holds, such as a
    /// variable from before a loop or a `tasks` block. A borrow of a variable of the body is
    /// not one of them.
    pub(crate) fn borrows_of_outer_holders(
        &self,
        outer_depth: usize,
    ) -> Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)> {
        self.borrow
            .borrows_of_variables(|base| !self.is_a_variable_of_the_body(base, outer_depth))
            .into_iter()
            .filter(|(_, r)| self.holder_is_outer(r, outer_depth))
            .collect()
    }

    /// Whether `var` is a variable of an open scope after the first `outer_depth`: a scope of
    /// the body. A variable of the same name from before the body is another variable.
    fn is_a_variable_of_the_body(
        &self,
        var: &crate::hir::borrow_cx::BorrowedVar,
        outer_depth: usize,
    ) -> bool {
        let Some(local) = var.local else {
            return false;
        };
        let body = self.scopes.get(outer_depth..).unwrap_or_default();
        (body.iter()).any(|s| s.values().any(|v| v.locals().any(|(l, _)| l == local)))
    }

    /// Whether a variable from before the loop holds the borrow `record`. While the body checks
    /// the value of a `let` of the holder's name, the depth of the borrow tells which of the two
    /// holds it.
    fn holder_is_outer(&self, record: &BorrowRecord, outer_depth: usize) -> bool {
        let Some(holder) = record.borrower.as_ref() else {
            return false;
        };
        match self.holder_depth_of(holder) {
            Some(d) if d <= outer_depth => true,
            Some(_) => record.scope_depth <= outer_depth,
            None => false,
        }
    }

    /// A `continue` starts the next pass of the innermost loop. Logs it, and keeps each borrow
    /// that a variable from before the loop holds here: the next pass starts with it.
    pub(crate) fn note_borrows_at_continue(&mut self) {
        let Some(outer_depth) = self.borrow.loop_exits.last().map(|l| l.outer_depth) else {
            return;
        };
        if !self.speculating {
            for log in &mut self.borrow.loop_logs {
                log.events.push(LoopEvent::Continue);
            }
        }
        let held = self.outer_held_borrows(outer_depth);
        let exits = self.borrow.loop_exits.last_mut().expect("checked above");
        exits.borrows_at_continue.extend(held);
    }

    /// The borrows now, of a variable from before the loop, that a variable from before the
    /// loop holds. A variable of the body with the same name does not hide them.
    fn outer_held_borrows(
        &self,
        outer_depth: usize,
    ) -> Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)> {
        self.borrows_of_outer_holders(outer_depth)
            .into_iter()
            .filter(|(base, r)| {
                let base_outer = (base.local)
                    .is_some_and(|l| self.is_a_local_of_the_first_scopes(l, outer_depth));
                let can_hold = (r.borrower.as_ref())
                    .and_then(|holder| self.outer_type_of_holder(holder, outer_depth))
                    .is_some_and(|t| self.type_can_hold_reference(t));
                base_outer && can_hold
            })
            .collect()
    }

    /// The borrows of `carried_list` by holder, as a walk over the log starts with them.
    fn seed_active_from_list(
        &self,
        carried_list: &[(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)],
        outer_depth: usize,
    ) -> ActiveCarried {
        let mut active: ActiveCarried = HashMap::new();
        for (base, record) in carried_list {
            let Some(holder) = &record.borrower else {
                continue;
            };
            if !(holder.local).is_some_and(|l| self.is_a_local_of_the_first_scopes(l, outer_depth))
            {
                continue;
            }
            let entry = active.entry(holder.clone()).or_default();
            push_unique_carried(entry, base.clone(), record.clone());
        }
        active
    }

    /// The check of one pass of the innermost loop body ends. Closes its log, and takes the
    /// borrows that the pass leaves for the next pass: the ones that a variable from before the
    /// loop holds at the end of the body, unless the body `terminated`, and at each `continue`.
    /// A borrow in `before`, the borrows at the start of the body, is not one of them.
    pub(crate) fn end_loop_pass(
        &mut self,
        terminated: bool,
        before: &crate::hir::borrow_cx::BorrowTable,
    ) -> LoopPassEnd {
        let log = self.borrow.loop_logs.pop().expect("opened for this body");
        let mut left = Vec::new();
        if !terminated {
            left.extend(self.outer_held_borrows(log.outer_depth));
        }
        if let Some(exits) = self.borrow.loop_exits.last_mut() {
            left.extend(std::mem::take(&mut exits.borrows_at_continue));
        }
        left.retain(|(base, record)| !before.get(base).is_some_and(|l| l.contains(record)));
        LoopPassEnd {
            left,
            terminated,
            log,
        }
    }

    /// The first check of a loop body ended with `first`. While a check leaves a borrow for the
    /// next pass that the checks before it did not, checks the body again, from `body_before`
    /// and `state_before`, with all those borrows held from the start.
    ///
    /// These checks keep their borrow errors and nothing else. After them, the state of the
    /// checker is the one after the first check, plus the borrows that leave the loop in a
    /// later pass.
    pub(crate) fn check_the_later_passes(
        &mut self,
        root: usize,
        body_before: Vec<Statement>,
        state_before: Box<crate::hir::checker_snapshot::CheckerSnapshot>,
        first: LoopPassEnd,
        return_type: &Type,
        header: crate::hir::stmt::LoopHeader,
    ) {
        use crate::diagnostic::{Diagnostic, DiagnosticCode as Code};
        let same = |a: &Diagnostic, b: &Diagnostic| {
            a.code == b.code && a.source_span == b.source_span && a.message == b.message
        };
        let mut known: HashSet<CarriedKey> = HashSet::new();
        let mut carried: Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)> = Vec::new();
        let mut errors: Vec<Diagnostic> = Vec::new();
        let mut leaving: Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)> = Vec::new();
        // The state after the first check, and the variables through which a call in any pass
        // stored a borrow in memory of the caller. The caller holds such a borrow in each later
        // pass and after the loop.
        let mut after_first = None;
        let mut held_until_return = self.borrow.held_until_return.clone();
        let mut pass = first;
        loop {
            let mut left = std::mem::take(&mut pass.left);
            for (_, record) in &mut left {
                record.carried_from = None;
                // `q[j]` in one pass and `q[j]` in the next can be different rows.
                crate::hir::places::forget_terms(&mut record.path);
            }
            left.retain(|(base, record)| known.insert(carried_key(base, record)));
            if left.is_empty() {
                break;
            }
            if pass.log.has_copies {
                left = self.borrows_that_copies_carry_on(&pass, left, &mut known);
            }
            for (base, mut record) in left {
                record.carried_from = Some(root);
                carried.push((base, record));
            }
            after_first.get_or_insert_with(|| Box::new(self.snapshot_since(&state_before)));
            self.restore((*state_before).clone());
            self.borrow
                .held_until_return
                .extend(held_until_return.iter().cloned());
            for (base, record) in &carried {
                self.borrow.record_again(base, record.clone());
            }
            let checked = self.errors.inner.len();
            let mut body = body_before.clone();
            let Some(next) = self.check_block_once(&mut body, return_type, Some(header)) else {
                break;
            };
            pass = next;
            held_until_return.extend(self.borrow.held_until_return.iter().cloned());
            for error in self.errors.inner.drain(checked..) {
                let is_a_borrow_error = matches!(
                    error.code,
                    Some(Code::E4002 | Code::E4003 | Code::E4004 | Code::E4007 | Code::E4009)
                );
                if is_a_borrow_error && !errors.iter().any(|e| same(e, &error)) {
                    errors.push(error);
                }
            }
            if let Some(exits) = self.borrow.loop_exits.last() {
                leaving.extend(exits.borrows_at_break.iter().cloned());
            }
        }
        let Some(state_after_first) = after_first else {
            return;
        };
        self.restore(*state_after_first);
        self.borrow.held_until_return.extend(held_until_return);
        for error in errors {
            if !self.errors.inner.iter().any(|e| same(e, &error)) {
                self.errors.inner.push(error);
            }
        }
        // A `for` loop can end before a pass starts, with all that the pass before it left.
        if header.evaluates.is_some() {
            leaving.extend(carried);
        }
        for (_, record) in &mut leaving {
            record.carried_from = None;
        }
        self.borrow.add_back(leaving);
    }

    /// A pass that starts with a carried borrow in `a` can copy it to `b` (`b = a`), and `b`
    /// then carries it into the pass after that. Returns `left`, the borrows that a pass left,
    /// with each such borrow that is not in `known`, and adds them to `known`.
    ///
    /// This walks the log of the pass, and does not check the body again for each step of a
    /// copy: a chain of 200 copies would need 200 checks of the body. Each round walks from
    /// only the borrows that the round before it added. This gives the same result as a walk
    /// from all of them, because each event treats each borrow by itself.
    fn borrows_that_copies_carry_on(
        &self,
        pass: &LoopPassEnd,
        left: Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)>,
        known: &mut HashSet<CarriedKey>,
    ) -> Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)> {
        let outer_depth = pass.log.outer_depth;
        let mut all = left.clone();
        let mut added = left;
        while !added.is_empty() {
            let seed = self.seed_active_from_list(&added, outer_depth);
            let mut found: Vec<(crate::hir::borrow_cx::BorrowedVar, BorrowRecord)> = Vec::new();
            let at_end = walk_loop_events(&pass.log.events, seed, |active| {
                self.collect_outer_borrows(active, outer_depth, &mut found)
            });
            if !pass.terminated {
                self.collect_outer_borrows(&at_end, outer_depth, &mut found);
            }
            found.retain(|(base, record)| known.insert(carried_key(base, record)));
            all.extend(found.iter().cloned());
            added = found;
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Before the loop, `let x = 2` hides the first `x`, which `r` borrows. In the loop body,
    /// `s` from before the loop borrows `z`, a variable of the body. An exit of the loop keeps
    /// the borrow of the first `x`, and not the borrow of `z`.
    #[test]
    fn a_loop_exit_keeps_the_borrow_of_a_hidden_variable_from_before_the_loop() {
        let src = "fn f() -> i32 {
  let mut x = 1;
  let r = &x;
  let w = 0;
  let mut s = &w;
  let x = 2;
  let z = 3;
  s = &z;
  return *r + *s + x + z;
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
        let first_x = first.local;
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.locals = std::mem::take(&mut f.locals);
        checker.push_scope();
        // The function uses `r` and `s` after the loop body, at its `return`.
        checker
            .borrow
            .enter_block(TypeChecker::block_uses(&f.body, None));
        let outer_depth = checker.scopes.len();
        for (i, stmt) in f.body[..7].iter_mut().enumerate() {
            // The last two statements are in the scope of a loop body.
            if i == 5 {
                checker.push_scope();
            }
            checker.borrow.set_stmt(i);
            checker.check_statement(stmt, &Type::Scalar(ElementType::I32), false);
        }
        let held = checker.borrows_of_outer_holders(outer_depth);
        assert!(
            held.iter()
                .any(|(base, r)| base.local == first_x && r.holder_name() == Some("r")),
            "{held:#?}"
        );
        assert!(
            !held.iter().any(|(base, _)| base.name.as_ref() == "z"),
            "{held:#?}"
        );
    }
}
