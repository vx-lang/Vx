//===- loop_borrows.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A pass of a loop body can leave a borrow in a variable declared before the loop.
// The next pass then starts with that borrow active. Instead of predicting borrows
// from untyped syntax before checking the body, we record each borrow check during
// the real check of the body, collect the outer borrows that reach the next pass
// (from the end of the body and from every `continue`), and replay those checks
// against the carried borrows.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::hir::borrow_cx::BlockUses;
use crate::hir::env::BorrowRecord;
use crate::symbol::Symbol;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

type HolderKey = (Symbol, usize);
type ActiveCarried = HashMap<HolderKey, Vec<(Symbol, BorrowRecord)>>;

/// A borrow-checking operation performed during pass 1 of a loop body.
pub(crate) enum LoopAccessKind {
    Borrow { is_mut: bool },
    BorrowOtherElement { copy_tokens: HashSet<String> },
    Assign { place: String, joined: Vec<String> },
    Access,
    Move,
}

/// An event recorded during pass 1 of a loop body so pass 2 can replay borrow checks
/// against borrows carried from pass 1.
pub(crate) enum LoopEvent {
    Access {
        base: Symbol,
        path: Vec<String>,
        kind: LoopAccessKind,
        span: Span,
        liveness_tail: Vec<(Rc<BlockUses>, usize)>,
    },
    /// `holder = rhs` overwrote `holder` without reading it.
    KillHolder(HolderKey),
    /// `to` copied borrows held by `from`.
    Copy {
        from: HolderKey,
        to: HolderKey,
    },
    BranchStart,
    BranchNext {
        prev_ended_early: bool,
    },
    BranchEnd {
        last_ended_early: bool,
        exhaustive: bool,
    },
}

/// Recorded pass-1 events for one enclosing loop body.
pub(crate) struct LoopBorrowLog {
    pub(crate) root: usize,
    pub(crate) outer_depth: usize,
    pub(crate) events: Vec<LoopEvent>,
    /// Stores made through an outer reference variable in pass 1, as `(ref_var, base, record)`.
    /// If pass 1 later retargets `ref_var` to another outer variable `h2`, pass 2 stores there.
    pub(crate) stores_through_refs: Vec<(Symbol, Symbol, BorrowRecord)>,
    pub(crate) has_copies: bool,
}

struct ActiveBranchFrame {
    before: ActiveCarried,
    reaching: Vec<ActiveCarried>,
}

fn push_unique_carried(
    list: &mut Vec<(Symbol, BorrowRecord)>,
    base: Symbol,
    record: BorrowRecord,
) -> bool {
    let exists = list.iter().any(|(b, r)| {
        b == &base
            && r.borrower_name == record.borrower_name
            && r.is_mut == record.is_mut
            && r.path == record.path
    });
    if !exists {
        list.push((base, record));
    }
    !exists
}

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

impl<'a> TypeChecker<'a> {
    /// Start recording pass-1 events for the loop body at `root`.
    pub(crate) fn start_loop_borrow_log(&mut self, root: usize) {
        let Some(outer_depth) = self.borrow.loop_exits.last().map(|l| l.outer_depth) else {
            return;
        };
        self.borrow.loop_logs.push(LoopBorrowLog {
            root,
            outer_depth,
            events: Vec::new(),
            stores_through_refs: Vec::new(),
            has_copies: false,
        });
    }

    /// Copy borrows from `from` to `to` and log the edge for enclosing loops.
    pub(crate) fn copy_borrows_tracked(&mut self, from: &str, to: &str, scope_depth: usize) {
        self.borrow.copy_borrows(from, to, scope_depth);
        self.record_loop_copy(from, to);
    }

    /// Copy borrows reachable through `from` to `to` and log every edge for enclosing loops.
    pub(crate) fn copy_borrows_through_tracked(
        &mut self,
        from: &str,
        to: &str,
        scope_depth: usize,
    ) {
        let reached = self.borrow.copy_borrows_through(from, to, scope_depth);
        for var in reached {
            self.record_loop_copy(&var, to);
        }
    }

    fn record_loop_copy(&mut self, from: &str, to: &str) {
        if self.speculating || self.borrow.loop_logs.is_empty() || from == to {
            return;
        }
        let Some(from_depth) = Self::holder_depth(&self.scopes, &self.pending_lets, from) else {
            return;
        };
        let to_depth =
            Self::holder_depth(&self.scopes, &self.pending_lets, to).unwrap_or(self.scopes.len());
        let from_key: HolderKey = (from.into(), from_depth);
        let to_key: HolderKey = (to.into(), to_depth);
        for log in &mut self.borrow.loop_logs {
            log.has_copies = true;
            log.events.push(LoopEvent::Copy {
                from: from_key.clone(),
                to: to_key.clone(),
            });
        }
    }

    /// Record a store of `record` on `base` made through reference variable `ref_var`.
    pub(crate) fn record_loop_store_through_ref(
        &mut self,
        ref_var: &str,
        base: &str,
        record: &BorrowRecord,
    ) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        let Some(ref_depth) = Self::holder_depth(&self.scopes, &self.pending_lets, ref_var) else {
            return;
        };
        let Some(base_depth) = Self::holder_depth(&self.scopes, &self.pending_lets, base) else {
            return;
        };
        for log in &mut self.borrow.loop_logs {
            if ref_depth <= log.outer_depth && base_depth <= log.outer_depth {
                log.stores_through_refs
                    .push((ref_var.into(), base.into(), record.clone()));
            }
        }
    }

    /// Record a borrow-checking operation on `base` for every enclosing loop whose
    /// scope encloses `base`.
    pub(crate) fn record_loop_access(
        &mut self,
        base: &str,
        path: &[String],
        kind: LoopAccessKind,
        span: &Span,
    ) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        let Some(base_depth) = Self::holder_depth(&self.scopes, &self.pending_lets, base) else {
            return;
        };
        let n = self.borrow.loop_logs.len();
        for idx in 0..n {
            let (root, outer_depth) = {
                let log = &self.borrow.loop_logs[idx];
                (log.root, log.outer_depth)
            };
            if base_depth > outer_depth {
                continue;
            }
            let liveness_tail = self.borrow.liveness_tail(root);
            let cloned_kind = match &kind {
                LoopAccessKind::Borrow { is_mut } => LoopAccessKind::Borrow { is_mut: *is_mut },
                LoopAccessKind::BorrowOtherElement { copy_tokens } => {
                    LoopAccessKind::BorrowOtherElement {
                        copy_tokens: copy_tokens.clone(),
                    }
                }
                LoopAccessKind::Assign { place, joined } => LoopAccessKind::Assign {
                    place: place.clone(),
                    joined: joined.clone(),
                },
                LoopAccessKind::Access => LoopAccessKind::Access,
                LoopAccessKind::Move => LoopAccessKind::Move,
            };
            self.borrow.loop_logs[idx].events.push(LoopEvent::Access {
                base: base.into(),
                path: path.to_vec(),
                kind: cloned_kind,
                span: *span,
                liveness_tail,
            });
        }
    }

    /// Record that `holder` was overwritten without being read, ending any carried borrow
    /// it held on this path.
    pub(crate) fn record_loop_kill_holder(&mut self, holder: &str) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        let Some(depth) = Self::holder_depth(&self.scopes, &self.pending_lets, holder) else {
            return;
        };
        let key: HolderKey = (holder.into(), depth);
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::KillHolder(key.clone()));
        }
    }

    pub(crate) fn record_loop_branch_start(&mut self) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::BranchStart);
        }
    }

    pub(crate) fn record_loop_branch_next(&mut self, prev_ended_early: bool) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::BranchNext { prev_ended_early });
        }
    }

    pub(crate) fn record_loop_branch_end(&mut self, last_ended_early: bool, exhaustive: bool) {
        if self.speculating || self.borrow.loop_logs.is_empty() {
            return;
        }
        for log in &mut self.borrow.loop_logs {
            log.events.push(LoopEvent::BranchEnd {
                last_ended_early,
                exhaustive,
            });
        }
    }

    /// A `continue` starts the next pass of the innermost loop. Each active borrow held by a
    /// variable from before the loop reaches that next pass.
    pub(crate) fn note_borrows_at_continue(&mut self) {
        let Some(outer_depth) = self.borrow.loop_exits.last().map(|l| l.outer_depth) else {
            return;
        };
        let held = self.outer_held_borrows(outer_depth);
        let exits = self.borrow.loop_exits.last_mut().expect("checked above");
        exits.borrows_at_continue.extend(held);
    }

    fn outer_type_of(&self, name: &str, outer_depth: usize) -> Option<&Type> {
        self.scopes
            .iter()
            .take(outer_depth)
            .rev()
            .find_map(|s| s.get(name).map(|(t, _)| t))
    }

    /// Active borrows whose holder was declared at or outside `outer_depth`.
    fn outer_held_borrows(&self, outer_depth: usize) -> Vec<(Symbol, BorrowRecord)> {
        self.borrow
            .added_since(&HashMap::new())
            .into_iter()
            .filter(|(base, r)| {
                let base_outer =
                    Self::holder_depth(&self.scopes, &self.pending_lets, base.as_ref())
                        .is_some_and(|d| d <= outer_depth);
                let holder_outer = r.borrower_name.as_deref().is_some_and(|n| {
                    let can_hold = self
                        .outer_type_of(n, outer_depth)
                        .is_some_and(|t| self.type_can_hold_reference(t));
                    if !can_hold {
                        return false;
                    }
                    match Self::holder_depth(&self.scopes, &self.pending_lets, n) {
                        Some(d) if d <= outer_depth => true,
                        Some(_) => r.scope_depth <= outer_depth,
                        None => false,
                    }
                });
                base_outer && holder_outer
            })
            .collect()
    }

    fn seed_active_from_list(&self, carried_list: &[(Symbol, BorrowRecord)]) -> ActiveCarried {
        let mut active: ActiveCarried = HashMap::new();
        for (base, record) in carried_list {
            let Some(holder) = record.borrower_name.as_deref() else {
                continue;
            };
            let Some(depth) = Self::holder_depth(&self.scopes, &self.pending_lets, holder) else {
                continue;
            };
            let entry = active.entry((holder.into(), depth)).or_default();
            push_unique_carried(entry, base.clone(), record.clone());
        }
        active
    }

    /// Finish pass 1 for the loop body at `root` and replay recorded accesses against all
    /// outer borrows carried into pass 2.
    pub(crate) fn finish_loop_borrow_log(
        &mut self,
        root: usize,
        terminated: bool,
        borrows_before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) {
        let Some(log) = self.borrow.loop_logs.pop() else {
            return;
        };
        debug_assert_eq!(log.root, root);
        let outer_depth = log.outer_depth;

        let mut carried_list: Vec<(Symbol, BorrowRecord)> = Vec::new();
        if !terminated {
            carried_list.extend(self.outer_held_borrows(outer_depth));
        }
        if let Some(exits) = self.borrow.loop_exits.last_mut() {
            carried_list.extend(std::mem::take(&mut exits.borrows_at_continue));
        }

        // If pass 1 retargeted an outer reference `hr` to another outer variable `h2` (leaving a
        // carried `&mut` borrow of `h2` held by `hr`), any store made through `hr` in pass 1 will
        // land in `h2` on pass 2.
        if !log.stores_through_refs.is_empty() {
            let mut ref_targets: HashMap<String, Vec<String>> = HashMap::new();
            for (target, record) in &carried_list {
                if record.is_mut {
                    if let Some(borrower) = &record.borrower_name {
                        ref_targets
                            .entry(borrower.clone())
                            .or_default()
                            .push(target.to_string());
                    }
                }
            }
            for (ref_var, base, record) in &log.stores_through_refs {
                let mut seen: HashSet<String> = HashSet::new();
                let mut pending = vec![ref_var.to_string()];
                while let Some(name) = pending.pop() {
                    if !seen.insert(name.clone()) {
                        continue;
                    }
                    if let Some(targets) = ref_targets.get(&name) {
                        for target in targets {
                            pending.push(target.clone());
                            if self
                                .lookup(target)
                                .is_some_and(|(t, _)| self.type_can_hold_reference(t))
                            {
                                let mut forwarded = record.clone();
                                forwarded.borrower_name = Some(target.clone());
                                forwarded.scope_depth =
                                    self.borrow_scope_depth(Some(target.as_str()));
                                carried_list.push((base.clone(), forwarded));
                            }
                        }
                    }
                }
            }
        }

        if carried_list.is_empty() {
            return;
        }

        // Propagate carried borrows across recorded copy edges (`h.r = g.r`, `let t = g.r; h.r = t`)
        // to a fixed point. Newly reached outer borrows are also recorded in `self.borrow` so
        // enclosing loops and code after this loop see them.
        if log.has_copies {
            let mut changed = true;
            while changed {
                changed = false;
                let mut active = self.seed_active_from_list(&carried_list);
                let mut branch_stack: Vec<ActiveBranchFrame> = Vec::new();
                let mut new_outer: Vec<(Symbol, BorrowRecord)> = Vec::new();
                for event in &log.events {
                    match event {
                        LoopEvent::KillHolder(key) => {
                            if !self.borrow.held_until_return.contains(key.0.as_ref()) {
                                active.remove(key);
                            }
                        }
                        LoopEvent::Copy { from, to } => {
                            let Some(items) = active.get(from).cloned() else {
                                continue;
                            };
                            let mut copied_items: Vec<(Symbol, BorrowRecord)> = Vec::new();
                            for (base, record) in items {
                                if base == to.0 {
                                    continue;
                                }
                                let mut copied = record;
                                copied.borrower_name = Some(to.0.to_string());
                                copied.scope_depth = to.1;
                                copied_items.push((base, copied));
                            }
                            let entry = active.entry(to.clone()).or_default();
                            for (base, copied) in copied_items {
                                push_unique_carried(entry, base.clone(), copied.clone());
                                if to.1 <= outer_depth
                                    && !carried_list.iter().any(|(b, r)| {
                                        b == &base
                                            && r.borrower_name == copied.borrower_name
                                            && r.is_mut == copied.is_mut
                                            && r.path == copied.path
                                    })
                                {
                                    push_unique_carried(&mut new_outer, base, copied);
                                }
                            }
                        }
                        LoopEvent::BranchStart => {
                            branch_stack.push(ActiveBranchFrame {
                                before: active.clone(),
                                reaching: Vec::new(),
                            });
                        }
                        LoopEvent::BranchNext { prev_ended_early } => {
                            if let Some(frame) = branch_stack.last_mut() {
                                if !prev_ended_early {
                                    frame.reaching.push(active);
                                }
                                active = frame.before.clone();
                            }
                        }
                        LoopEvent::BranchEnd {
                            last_ended_early,
                            exhaustive,
                        } => {
                            if let Some(mut frame) = branch_stack.pop() {
                                if !last_ended_early {
                                    frame.reaching.push(active);
                                }
                                if !exhaustive {
                                    frame.reaching.push(frame.before);
                                }
                                active = merge_active_branches(frame.reaching);
                            }
                        }
                        LoopEvent::Access { .. } => {}
                    }
                }
                if !new_outer.is_empty() {
                    changed = true;
                    for (base, record) in &new_outer {
                        self.borrow.record(base.as_ref(), record.clone());
                    }
                    carried_list.extend(new_outer);
                }
            }
        }

        // Drop records already active before the loop (pass 1 already checked against those).
        let mut newly_carried: Vec<(Symbol, BorrowRecord)> = Vec::new();
        for (base, mut record) in carried_list {
            let already_before = borrows_before
                .get(&base)
                .is_some_and(|list| list.contains(&record));
            if already_before {
                continue;
            }
            record.carried_from = Some(root);
            push_unique_carried(&mut newly_carried, base, record);
        }
        if newly_carried.is_empty() {
            return;
        }

        let mut active = self.seed_active_from_list(&newly_carried);
        let mut branch_stack: Vec<ActiveBranchFrame> = Vec::new();
        for event in log.events {
            match event {
                LoopEvent::KillHolder(key) => {
                    if !self.borrow.held_until_return.contains(key.0.as_ref()) {
                        active.remove(&key);
                    }
                }
                LoopEvent::Copy { from, to } => {
                    let Some(items) = active.get(&from).cloned() else {
                        continue;
                    };
                    let entry = active.entry(to.clone()).or_default();
                    for (base, mut record) in items {
                        if base == to.0 {
                            continue;
                        }
                        record.borrower_name = Some(to.0.to_string());
                        record.scope_depth = to.1;
                        record.carried_from = Some(root);
                        push_unique_carried(entry, base, record);
                    }
                }
                LoopEvent::BranchStart => {
                    branch_stack.push(ActiveBranchFrame {
                        before: active.clone(),
                        reaching: Vec::new(),
                    });
                }
                LoopEvent::BranchNext { prev_ended_early } => {
                    if let Some(frame) = branch_stack.last_mut() {
                        if !prev_ended_early {
                            frame.reaching.push(active);
                        }
                        active = frame.before.clone();
                    }
                }
                LoopEvent::BranchEnd {
                    last_ended_early,
                    exhaustive,
                } => {
                    if let Some(mut frame) = branch_stack.pop() {
                        if !last_ended_early {
                            frame.reaching.push(active);
                        }
                        if !exhaustive {
                            frame.reaching.push(frame.before);
                        }
                        active = merge_active_branches(frame.reaching);
                    }
                }
                LoopEvent::Access {
                    base,
                    path,
                    kind,
                    span,
                    liveness_tail,
                } => {
                    let mut live: Vec<&BorrowRecord> = Vec::new();
                    for ((holder, depth), items) in &active {
                        let has_base = items.iter().any(|(b, _)| b == &base);
                        if !has_base {
                            continue;
                        }
                        let is_live = if *depth <= outer_depth {
                            self.borrow.carried_borrow_live_at(
                                holder.as_ref(),
                                root,
                                &liveness_tail,
                            )
                        } else {
                            self.borrow
                                .local_borrow_live_at(holder.as_ref(), &liveness_tail)
                        };
                        if !is_live {
                            continue;
                        }
                        for (b, record) in items {
                            if b == &base {
                                live.push(record);
                            }
                        }
                    }
                    if live.is_empty() {
                        continue;
                    }
                    self.replay_loop_access(&base, &path, &kind, &span, &live);
                }
            }
        }
    }

    fn replay_loop_access(
        &mut self,
        base: &Symbol,
        path: &[String],
        kind: &LoopAccessKind,
        span: &Span,
        live: &[&BorrowRecord],
    ) {
        let name = base.as_ref();
        match kind {
            LoopAccessKind::Borrow { is_mut } => {
                let mut conflict_reported = false;
                for b in live {
                    if !crate::hir::places::paths_may_alias(path, &b.path) {
                        continue;
                    }
                    if b.is_mut {
                        conflict_reported = true;
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4004,
                            format!(
                                "Cannot borrow '{}' because it is already borrowed as mutable.{}",
                                name,
                                self.held_by_note(b, name)
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                        break;
                    }
                }
                if !conflict_reported && *is_mut {
                    if let Some(b) = live
                        .iter()
                        .find(|b| !b.is_mut && crate::hir::places::paths_may_alias(path, &b.path))
                    {
                        conflict_reported = true;
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4003,
                            format!(
                                "Cannot borrow '{}' as mutable because it is also borrowed as immutable.{}",
                                name,
                                self.held_by_note(b, name)
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                }
                if conflict_reported {
                    self.drop_access_error_for(name, span);
                }
            }
            LoopAccessKind::BorrowOtherElement { copy_tokens } => {
                let other_element = live.iter().any(|b| {
                    b.is_mut
                        && !b
                            .borrower_name
                            .as_ref()
                            .is_some_and(|n| copy_tokens.contains(n))
                        && !crate::hir::places::paths_may_alias(path, &b.path)
                        && path
                            .iter()
                            .zip(&b.path)
                            .find(|(x, y)| x != y)
                            .is_some_and(|(x, y)| x.starts_with('[') && y.starts_with('['))
                });
                if other_element {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4004,
                        format!(
                            "Cannot borrow an element of '{name}' as mutable while another element of \
                             it is borrowed as mutable. Two `&mut` borrows into one value are not \
                             supported yet; finish with the first before taking the second."
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
            LoopAccessKind::Assign { place, joined } => {
                let shared = live
                    .iter()
                    .find(|b| {
                        !b.is_mut
                            && b.borrower_name.as_deref().is_some_and(|n| {
                                !joined
                                    .iter()
                                    .any(|t| n.split('/').next() == Some(t.as_str()))
                            })
                            && crate::hir::places::paths_may_alias(path, &b.path)
                    })
                    .map(|b| self.held_by_note(b, name));
                if let Some(note) = shared {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4009,
                        format!(
                            "`{place}` is assigned while it is borrowed, and the borrow is used after the \
                             assignment.{note}"
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
            LoopAccessKind::Access => {
                if let Some(b) = live
                    .iter()
                    .find(|b| b.is_mut && crate::hir::places::paths_may_alias(path, &b.path))
                {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4002,
                        format!(
                            "Cannot access '{}' because it is mutably borrowed.{}",
                            name,
                            self.held_by_note(b, name)
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                    );
                }
            }
            LoopAccessKind::Move => {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E4007,
                    format!(
                        "`{name}` is moved while it is borrowed, and the borrow is used after the move"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
        }
    }
}
