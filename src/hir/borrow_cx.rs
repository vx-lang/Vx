//! Borrow-checking state whose coherence the frontend depends on: the active borrow records and the
//! per-block liveness that decides which of them are dead (NLL). The rest of the frontend reads
//! borrow records only through this module.
//!
//! The point of the module boundary is that `active_borrows` is **private** — no code outside this file
//! can read it. The only conflict-check read path is [`BorrowCx::live_borrows`], which sweeps dead
//! borrows first, so a *new* access path physically cannot forget the sweep the way `check_borrow_expr`
//! once did (#276): "remember to sweep" is now a type-system guarantee, not a convention. Save/restore
//! and scope bookkeeping go through the other methods.
//!
//! Per-worker, owned by value inside `TypeChecker` — no shared state and no lock, so it composes with
//! the parallel pipeline's phase-3 isolation invariant.

use crate::hir::env::{BorrowRecord, RefProvenance};
use crate::symbol::Symbol;
use crate::syntax::Type;
use std::collections::{HashMap, HashSet};

/// The active borrow table plus the NLL liveness that keeps it honest, and the rest of the frontend's
/// borrow/move-checking state (moves, reference provenance, current parameters). See the module docs.
pub(crate) struct BorrowCx {
    /// `variable -> its borrow records`. **Private**: readable for a conflict check only via
    /// [`Self::live_borrows`], which sweeps dead borrows before returning.
    active_borrows: HashMap<Symbol, Vec<BorrowRecord>>,
    /// The borrow table from before each expression statement around this point, innermost
    /// last. The end of each statement puts its table back.
    pub(crate) before_statements: Vec<HashMap<Symbol, Vec<BorrowRecord>>>,
    /// What each open block names and declares (NLL). The innermost block is `.last()`.
    block_liveness: Vec<BlockUses>,
    /// The statement index currently being checked, one entry per open block. Innermost is `.last()`.
    current_stmt_idx: Vec<usize>,
    /// Whether borrow-conflict checks are suppressed (e.g. while typing a member-access receiver,
    /// which must not itself trip the borrow rules it is only being read to resolve).
    pub(crate) skip_borrow_check: bool,
    /// Moved/consumed linear locals, one `HashSet` per lexical scope, kept in lock-step with
    /// `TypeChecker::scopes` (pushed/popped together). Innermost is `.last()`; starts with one scope
    /// so a top-level `consume` always has a slot to mark.
    pub(crate) moved_vars: Vec<HashSet<String>>,
    /// The bindings declared `mut`, one set per lexical scope, kept in step with `moved_vars`.
    /// Every other binding is read-only.
    pub(crate) mutable_vars: Vec<HashSet<String>>,
    /// The names that a `match` on a reference bound to a part of the value behind it, one set
    /// per lexical scope, kept in step with `moved_vars`. They do not own their values.
    pub(crate) bound_behind_ref: Vec<HashSet<String>>,
    /// Provenance of each reference-typed *local* binding (#243): does it root in caller memory
    /// (`External`) or a function-local slot (`Local`)? Reset per function.
    pub(crate) ref_provenance: HashMap<Symbol, RefProvenance>,
    /// For each local that holds a `&mut` to something that can hold a reference: where a
    /// write through it lands. `Local(depth)` is the block of the variable it points at, and
    /// `External` is memory the caller owns. Reset per function.
    pub(crate) store_targets: HashMap<Symbol, RefProvenance>,
    /// For each local bound to `&mut v`: the variable `v`, and the block depth of the local.
    /// A store through the local is then a store into `v`. Reset per function.
    pub(crate) store_target_vars: HashMap<Symbol, (Symbol, usize)>,
    /// Parameters (name -> declared type) of the function currently being checked (#243). Reset per
    /// function; lets the return-escape analysis tell a caller-owned reference parameter apart from a
    /// local binding of the same reference type.
    pub(crate) current_params: HashMap<Symbol, Type>,
    /// The moves and borrows recorded at the exits of each open loop, innermost last.
    pub(crate) loop_exits: Vec<LoopExits>,
    /// How many of `loop_exits` are around the closure being checked. A `break` or `continue`
    /// in the closure needs a loop inside the closure.
    pub(crate) loops_outside_the_closure: usize,
    /// Every borrower each variable has had in the function, kept after the borrow ends: a
    /// drop point is after the last use of all of them.
    borrowers_ever: HashMap<String, HashSet<String>>,
    /// The borrows of variables that a newer `let` of the same name hides: the depth of the
    /// new variable's scope, the name, and the records.
    shadowed: Vec<(usize, Symbol, Vec<BorrowRecord>)>,
    /// Where each owned tensor is dropped. See `check/drops.rs`.
    pub(crate) drops: crate::hir::check::drops::DropFrames,
    /// The borrows that an assignment stored in its holder during the statement being checked,
    /// `w.r = a.get_ref(0)` inside a call's argument. A call whose result goes to another part of
    /// that holder, `w.n = f(..)`, keeps them.
    stored: Vec<(Symbol, BorrowRecord)>,
    /// The tasks that have started and that nothing has joined yet. A task holds its borrows
    /// until then, also where no statement names it. See `check/tasks.rs`.
    running_tasks: HashSet<String>,
    /// The reference parameters through which a call stored a borrow. The caller can read the
    /// stored reference after the function returns, so their borrows never end. Reset per
    /// function.
    pub(crate) held_until_return: HashSet<String>,
    /// The borrows that `r = v` ended, because `r` took a new value. Reset per function.
    pub(crate) ended_by_assignment: Vec<(Symbol, BorrowRecord)>,
    /// What each view variable (`let r = q[i]`) borrows. Reset per function.
    pub(crate) views: HashMap<Symbol, crate::hir::check::views::View>,
    /// The variables bound to a view of memory from a raw pointer (`tensor_view_1d`,
    /// `tensor_view_2d`), with where
    /// that pointer points. Reset per function.
    pub(crate) foreign_views: HashMap<Symbol, Option<crate::hir::env::RefProvenance>>,
    /// The variables bound to a view of memory from a `*const` pointer. Nothing can write
    /// through them. Reset per function.
    pub(crate) const_views: HashSet<Symbol>,
    /// The tensors each view-making `let` may be part of, keyed by the `let`'s position. The
    /// traffic count reads it after the `let`'s scope has closed.
    pub(crate) view_owners_by_let: HashMap<crate::syntax::Span, Vec<String>>,
    /// The calls whose arguments the checker is checking now, innermost last.
    pub(crate) held_by_calls: Vec<HeldByCall>,
    /// For each call whose operands the checker is checking now, innermost last: the
    /// variables that the call uses after the current operand. Those are the later arguments,
    /// the receiver and the function that the call calls.
    pub(crate) used_later_by_calls: Vec<HashSet<String>>,
}

/// What a call uses after its arguments run, so an argument must not assign it. Each place is
/// a variable, the index of its scope in `TypeChecker::scopes`, and a path in it.
#[derive(Default)]
pub(crate) struct HeldByCall {
    /// The place that the call runs on: `g[0]` in `g[0].push(..)`. For the index of a tensor,
    /// the tensor.
    pub(crate) receiver: Option<(String, usize, Vec<String>)>,
    /// True for the index of a tensor, which is not a call.
    pub(crate) is_index: bool,
    /// What the receiver and the earlier arguments borrow for the call, with no variable to
    /// hold the borrow: `v` in `show(v.get_ref(0), ..)`.
    pub(crate) borrows: Vec<(String, usize, Vec<String>)>,
}

/// What the borrow checker needs to know about a block to decide when a borrow made in or
/// before it ends.
#[derive(Default)]
pub(crate) struct BlockUses {
    /// The index of the last statement in the block that names each variable.
    pub(crate) last_use: HashMap<Symbol, usize>,
    /// The variables the block declares. Nothing outside the block can name them.
    pub(crate) declared: HashSet<Symbol>,
    /// A loop body runs again after its last statement.
    pub(crate) is_loop: bool,
    /// For each statement, and the block's value after them: the variables it reads, and the
    /// variable it gives a new value without reading it (`r = &y`, `let r = ..`).
    pub(crate) reads: Vec<HashSet<Symbol>>,
    pub(crate) assigns: Vec<Option<Symbol>>,
}

/// The moves and borrows that leave a loop or reach its next pass.
#[derive(Default)]
pub(crate) struct LoopExits {
    pub(crate) at_break: Option<Vec<HashSet<String>>>,
    pub(crate) at_continue: Option<Vec<HashSet<String>>>,
    /// What the function changed before the loop. While the loop is checked, `changed_vars`
    /// holds only what the loop changes.
    pub(crate) changed_before: HashSet<String>,
    /// The count of passes when it is known at compile time: a `for` over a constant range.
    pub(crate) passes: Option<u64>,
    /// `placement_order` when the loop starts. A task that a pass starts runs during the later
    /// passes too.
    pub(crate) order: usize,
    /// The number of open scopes outside this loop's body.
    pub(crate) scopes_outside: usize,
    /// The block index of this loop's body in `BorrowCx::blocks`, set when the body begins.
    pub(crate) body_block: usize,
    /// The borrows recorded at each reachable `break`, `continue`, or end of the loop body.
    pub(crate) borrows: Vec<(LoopEdge, ScopedBorrow)>,
    /// Each `(owner, holder)` pair that `carried_borrow_seeds` predicted for this loop. Read by
    /// [`Self::borrows_after`] to tell seeded predictions from unseeded copies and calls.
    pub(crate) seeded_borrows: Vec<(Symbol, String)>,
}

#[derive(Clone, PartialEq)]
enum BorrowOwner {
    Visible(Symbol),
    Shadowed { shadow_slot: usize, name: Symbol },
}

#[derive(Clone, PartialEq)]
pub(crate) struct ScopedBorrow {
    owner: BorrowOwner,
    record: BorrowRecord,
}

impl ScopedBorrow {
    fn visible_owner_and_holder(&self) -> Option<(&str, &str)> {
        let BorrowOwner::Visible(owner) = &self.owner else {
            return None;
        };
        Some((owner, self.record.borrower_name.as_deref()?))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum BorrowScopeView {
    CurrentScope,
    LeavingToScopeDepth(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopEdge {
    Break,
    NextPass,
}

impl LoopExits {
    /// Returns the seeded `(owner, holder)` pairs whose carried borrow reached no `break`.
    fn seeds_missing_at_every_break(&self) -> HashSet<(&str, &str)> {
        let mut missing: HashSet<_> = self
            .seeded_borrows
            .iter()
            .map(|(owner, holder)| (owner.as_ref(), holder.as_str()))
            .collect();
        for (edge, borrow) in &self.borrows {
            if *edge == LoopEdge::Break && borrow.record.carried_from == Some(self.body_block) {
                if let Some(pair) = borrow.visible_owner_and_holder() {
                    missing.remove(&pair);
                }
            }
        }
        missing
    }

    /// Returns the borrows that can hold after the loop finishes.
    ///
    /// Every borrow recorded at a `break` leaves the loop, and a `for` loop (`can_exhaust_iterable`)
    /// also keeps every end-of-pass borrow. For a `loop`, an end-of-pass borrow leaves only if
    /// `carried_borrow_seeds` did not predict that `(owner, holder)` pair, or if its seed reached
    /// some `break`. A pair that `carried_borrow_seeds` did not predict always stays.
    pub(crate) fn borrows_after(&self, can_exhaust_iterable: bool) -> Vec<ScopedBorrow> {
        let missing_at_break = self.seeds_missing_at_every_break();
        self.borrows
            .iter()
            .filter(|(edge, borrow)| {
                let record = &borrow.record;
                let from_real_pass = record.carried_from != Some(self.body_block);
                let reaches_exit = *edge == LoopEdge::Break
                    || can_exhaust_iterable
                    || borrow
                        .visible_owner_and_holder()
                        .is_none_or(|pair| !missing_at_break.contains(&pair));
                from_real_pass && reaches_exit
            })
            .map(|(_, borrow)| borrow.clone())
            .collect()
    }
}

impl Default for BorrowCx {
    fn default() -> Self {
        Self {
            active_borrows: HashMap::new(),
            before_statements: Vec::new(),
            block_liveness: Vec::new(),
            current_stmt_idx: Vec::new(),
            skip_borrow_check: false,
            // One scope so `consume`'s `moved_vars.last_mut()` is always `Some` at top level.
            moved_vars: vec![HashSet::new()],
            mutable_vars: vec![HashSet::new()],
            bound_behind_ref: vec![HashSet::new()],
            ref_provenance: HashMap::new(),
            store_targets: HashMap::new(),
            store_target_vars: HashMap::new(),
            current_params: HashMap::new(),
            loop_exits: Vec::new(),
            loops_outside_the_closure: 0,
            views: HashMap::new(),
            foreign_views: HashMap::new(),
            const_views: HashSet::new(),
            view_owners_by_let: HashMap::new(),
            held_by_calls: Vec::new(),
            used_later_by_calls: Vec::new(),
            shadowed: Vec::new(),
            borrowers_ever: HashMap::new(),
            drops: Default::default(),
            running_tasks: HashSet::new(),
            held_until_return: HashSet::new(),
            ended_by_assignment: Vec::new(),
            stored: Vec::new(),
        }
    }
}

impl BorrowCx {
    // --- NLL block liveness ---

    /// Enter a block: install what it names and declares, and start at statement 0.
    pub(crate) fn enter_block(&mut self, uses: BlockUses) {
        self.block_liveness.push(uses);
        self.current_stmt_idx.push(0);
    }

    /// Advance the current block's cursor to statement `i`.
    pub(crate) fn set_stmt(&mut self, i: usize) {
        if let Some(slot) = self.current_stmt_idx.last_mut() {
            *slot = i;
        }
    }

    /// Leave the current block, discarding its liveness and cursor.
    pub(crate) fn exit_block(&mut self) {
        self.block_liveness.pop();
        self.current_stmt_idx.pop();
    }

    /// Whether `name` is read at all in the innermost block.
    ///
    /// A binding nobody reads has no last use, so it is absent from the block's liveness map. The
    /// lowering releases such a tile where it is made -- nothing can observe it -- and the capacity
    /// check needs the same answer to agree with what runs. Unknown means read, which keeps the
    /// tile resident and is the conservative direction.
    pub(crate) fn is_variable_ever_read(&self, name: &str) -> bool {
        match self.block_liveness.last() {
            Some(block) => block.last_use.contains_key(&Symbol::from(name)),
            None => true,
        }
    }

    /// Whether `name` is still used after the statement being checked. The NLL predicate the
    /// dead-borrow sweep turns on.
    ///
    /// The blocks are searched from the innermost out. A block that names `name` in a later
    /// statement answers yes. A block that declares `name` ends the search, since no block
    /// around it can see that variable. A loop body that names a variable from outside it
    /// answers yes too, because its next pass names it again.
    pub(crate) fn is_variable_used_after(&self, name: &str) -> bool {
        if self.is_running_task(name)
            || self.held_until_return.contains(name)
            || self.drops.drop_reads_borrows(name)
        {
            return true;
        }
        self.used_after_in(name, self.block_liveness.len())
    }

    /// [`Self::is_variable_used_after`], asking only the outermost `blocks` blocks.
    fn used_after_in(&self, name: &str, blocks: usize) -> bool {
        let blocks = self.block_liveness[..blocks]
            .iter()
            .zip(&self.current_stmt_idx);
        for (block, &current_idx) in blocks.rev() {
            let last_use = block.last_use.get(name);
            if last_use.is_some_and(|&u| u > current_idx) {
                return true;
            }
            if block.declared.contains(name) {
                return false;
            }
            if block.is_loop && last_use.is_some() {
                return true;
            }
        }
        false
    }

    /// Whether the borrow that the previous pass of the loop with body block `root` left in
    /// `name` may still be read. It is, unless `name` gets a new value before any read: later
    /// in this pass, or in the next pass before the statement being checked. A statement that
    /// reads `name` anywhere counts as a read, so a branch is never missed.
    fn carried_borrow_live(&self, name: &str, root: usize) -> bool {
        if self.is_running_task(name) {
            return true;
        }
        let decide = |block: &BlockUses, from: usize, to: usize| -> Option<bool> {
            for i in from..to {
                if block.reads.get(i).is_some_and(|r| r.contains(name)) {
                    return Some(true);
                }
                if block
                    .assigns
                    .get(i)
                    .is_some_and(|a| a.as_deref() == Some(name))
                {
                    return Some(false);
                }
            }
            None
        };
        // This pass, from the statement being checked out to the end of the loop body.
        for b in (root..self.block_liveness.len()).rev() {
            let block = &self.block_liveness[b];
            let at = self.current_stmt_idx[b];
            if block.reads.is_empty() {
                // No statements of its own, such as the head of an `if`: only what it names.
                if block.last_use.get(name).is_some_and(|&u| u >= at) {
                    return true;
                }
            } else if block.reads.get(at).is_some_and(|r| r.contains(name)) {
                return true;
            } else if let Some(live) = decide(block, at + 1, block.reads.len()) {
                return live;
            }
            if b != root && block.declared.contains(name) {
                return false;
            }
        }
        // The loop may end here, and code after it read the borrow.
        if self.used_after_in(name, root) {
            return true;
        }
        // The next pass, up to the statement being checked.
        let at = self.current_stmt_idx[root];
        decide(&self.block_liveness[root], 0, at + 1).unwrap_or(false)
    }

    /// The number of blocks open now. The innermost is `self.block_count() - 1`.
    pub(crate) fn block_count(&self) -> usize {
        self.block_liveness.len()
    }

    /// Record `seeds`, the borrows that the previous pass of a loop may have left.
    /// Records the loop body block id and adds the borrows predicted for the next pass.
    pub(crate) fn seed_carried(&mut self, root: usize, seeds: Vec<(Symbol, BorrowRecord)>) {
        let exits = self.loop_exits.last_mut().expect("checking a loop body");
        exits.body_block = root;
        for (base, record) in seeds {
            let holder = record
                .borrower_name
                .as_ref()
                .expect("a loop seed has a holder");
            exits.seeded_borrows.push((base.clone(), holder.clone()));
            self.active_borrows.entry(base).or_default().push(record);
        }
    }

    /// Forget the borrows seeded for the loop with body block `root`, at the end of its body.
    pub(crate) fn forget_carried(&mut self, root: usize) {
        let hidden = self.shadowed.iter_mut().map(|(_, _, records)| records);
        for list in self.active_borrows.values_mut().chain(hidden) {
            list.retain(|r| r.carried_from != Some(root));
        }
        self.active_borrows.retain(|_, list| !list.is_empty());
    }

    /// A task started, and holds its borrows until [`Self::end_task`].
    pub(crate) fn start_task(&mut self, task: &str) {
        self.running_tasks.insert(task.to_string());
    }

    /// The task is joined, so its borrows end.
    pub(crate) fn end_task(&mut self, task: &str) {
        self.running_tasks.remove(task);
    }

    /// Whether `name` is a running task, or the hold of a running task on what it copied.
    pub(crate) fn is_running_task(&self, name: &str) -> bool {
        let task = name.split_once('/').map_or(name, |(task, _)| task);
        self.running_tasks.contains(task)
    }

    // --- borrow records ---

    /// Whether a call that the checker is checking now uses `borrower` after the operand being
    /// checked. The statement uses it then, even when no later statement does.
    fn used_later_in_a_call(&self, borrower: &str) -> bool {
        let name = borrower.split_once('/').map_or(borrower, |(name, _)| name);
        self.used_later_by_calls
            .iter()
            .any(|names| names.contains(name))
    }

    /// The **only** way to read `base`'s borrow records for a conflict check. Sweeps dead borrows
    /// first so no caller sees a stale borrow: removing a dead record can only remove an error,
    /// never accept an unsound program.
    ///
    /// Dead records carried from a previous loop pass stay in `active_borrows` past the returned
    /// slice so a later `break` still sees what each holder carried. Direct readers of
    /// `active_borrows` (`scoped_borrows`, `copy_borrows`, and `added_since`) still see them,
    /// which stays sound because an extra record can only add an error.
    pub(crate) fn live_borrows(&mut self, base: &str) -> &[BorrowRecord] {
        let Some(borrows) = self.active_borrows.get(base) else {
            return &[];
        };
        let dead: Vec<bool> = borrows
            .iter()
            .map(|b| match (&b.borrower_name, b.carried_from) {
                (Some(borrower), _) if self.used_later_in_a_call(borrower) => false,
                (Some(borrower), Some(root)) => !self.carried_borrow_live(borrower, root),
                (Some(borrower), None) => !self.is_variable_used_after(borrower),
                (None, _) => false,
            })
            .collect();
        let borrows = self.active_borrows.get_mut(base).expect("checked above");
        if !dead.contains(&true) {
            return borrows;
        }
        let mut dead = dead.into_iter();
        let inactive_carried_seeds: Vec<_> = borrows
            .extract_if(.., |_| dead.next().expect("one flag per record"))
            .filter(|r| r.carried_from.is_some())
            .collect();
        let live_prefix_len = borrows.len();
        borrows.extend(inactive_carried_seeds);
        &borrows[..live_prefix_len]
    }

    /// Each variable `borrower` holds a borrow of, with the path inside it: what `rq` points
    /// at after `let rq = &q.f`.
    pub(crate) fn borrowed_by(&self, borrower: &str) -> Vec<(String, Vec<String>)> {
        self.borrowed_by_with_mutability(borrower)
            .into_iter()
            .map(|(base, path, _)| (base, path))
            .collect()
    }

    /// [`Self::borrowed_by`], with whether each borrow is a `&mut` one.
    pub(crate) fn borrowed_by_with_mutability(
        &self,
        borrower: &str,
    ) -> Vec<(String, Vec<String>, bool)> {
        let mut found = Vec::new();
        for (base, records) in &self.active_borrows {
            for r in records {
                if r.borrower_name.as_deref() == Some(borrower) {
                    found.push((base.to_string(), r.path.clone(), r.is_mut));
                }
            }
        }
        found.sort();
        found
    }

    /// Each variable that `borrower` holds a `&mut` borrow of: `h` after `let r = &mut h`. After
    /// `r = &mut a` in one branch of an `if` and `r = &mut b` in the other, both `a` and `b`.
    pub(crate) fn mut_borrowed_by(&self, borrower: &str) -> Vec<String> {
        let mut found: Vec<String> = self
            .active_borrows
            .iter()
            .filter(|(_, records)| {
                records
                    .iter()
                    .any(|r| r.is_mut && r.borrower_name.as_deref() == Some(borrower))
            })
            .map(|(base, _)| base.to_string())
            .collect();
        found.sort();
        found
    }

    /// Ends every borrow that `holder` holds, also in the tables that the statements around
    /// this point put back when they end: the wait of a copy token, which ends the copy.
    pub(crate) fn forget_borrows_of(&mut self, holder: &str) {
        let held = |r: &BorrowRecord| r.borrower_name.as_deref() == Some(holder);
        for table in std::iter::once(&mut self.active_borrows).chain(&mut self.before_statements) {
            for list in table.values_mut() {
                list.retain(|r| !held(r));
            }
            table.retain(|_, list| !list.is_empty());
        }
    }

    /// Ends one borrow of `base` that no variable holds: the borrow of a closure literal whose
    /// call ended.
    pub(crate) fn forget_unheld_borrow(&mut self, base: &str, is_mut: bool) {
        let list = self.active_borrows.get_mut(base);
        let at = list.as_ref().and_then(|l| {
            l.iter().position(|r| {
                r.borrower_name.is_none() && r.carried_from.is_none() && r.is_mut == is_mut
            })
        });
        if let (Some(list), Some(at)) = (list, at) {
            list.remove(at);
        }
    }

    /// `to = from`: `to` now holds every borrow `from` holds, so each stays alive while either
    /// is used. A reference or a closure copied to another variable keeps what it points at
    /// borrowed.
    pub(crate) fn copy_borrows(&mut self, from: &str, to: &str, scope_depth: usize) {
        for (base, records) in &mut self.active_borrows {
            let copies: Vec<BorrowRecord> = records
                .iter()
                .filter(|r| r.borrower_name.as_deref() == Some(from))
                .map(|r| BorrowRecord {
                    borrower_name: Some(to.to_string()),
                    scope_depth,
                    ..r.clone()
                })
                .collect();
            if !copies.is_empty() {
                self.drops.note_given(base, to);
            }
            records.extend(copies);
        }
        for borrowers in self.borrowers_ever.values_mut() {
            if borrowers.contains(from) {
                borrowers.insert(to.to_string());
            }
        }
    }

    /// `to` may point where anything that `from` reaches points: `to` holds every borrow that
    /// `from` holds, and every borrow that a variable `from` borrows holds, and so on. After
    /// `let x = it.next()`, `x` holds the borrow of the vector that `it` holds.
    pub(crate) fn copy_borrows_through(&mut self, from: &str, to: &str, scope_depth: usize) {
        let mut reached: Vec<String> = Vec::new();
        let mut pending = vec![from.to_string()];
        while let Some(var) = pending.pop() {
            if var == to || reached.contains(&var) {
                continue;
            }
            pending.extend(self.borrowed_by(&var).into_iter().map(|(base, _)| base));
            reached.push(var);
        }
        let held_by_reached = |r: &BorrowRecord| {
            r.borrower_name
                .as_deref()
                .is_some_and(|b| reached.iter().any(|v| v == b))
        };
        for (base, records) in &mut self.active_borrows {
            // Two variables `from` reaches can hold one borrow. `to` gets one copy of it.
            let mut copies: Vec<BorrowRecord> = Vec::new();
            for r in records.iter().filter(|r| held_by_reached(r)) {
                let same = |c: &BorrowRecord| {
                    c.borrower_name.as_deref() == Some(to)
                        && c.is_mut == r.is_mut
                        && c.path == r.path
                };
                if !records.iter().any(same) && !copies.iter().any(same) {
                    copies.push(BorrowRecord {
                        borrower_name: Some(to.to_string()),
                        scope_depth,
                        ..r.clone()
                    });
                }
            }
            if !copies.is_empty() {
                self.drops.note_given(base, to);
            }
            records.extend(copies);
        }
        for borrowers in self.borrowers_ever.values_mut() {
            if reached.iter().any(|v| borrowers.contains(v)) {
                borrowers.insert(to.to_string());
            }
        }
    }

    /// Every variable that has borrowed `base` in this function.
    pub(crate) fn borrowers_of(&self, base: &str) -> Vec<String> {
        self.borrowers_ever
            .get(base)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub(crate) fn has_borrowed(&self, base: &str, name: &str) -> bool {
        self.borrowers_ever
            .get(base)
            .is_some_and(|s| s.contains(name))
    }

    /// `name` was never a borrower of `base` after all, such as `s` in `let s = f(&a)` when `f`
    /// returns a number.
    pub(crate) fn forget_borrower(&mut self, base: &str, name: &str) {
        if let Some(s) = self.borrowers_ever.get_mut(base) {
            s.remove(name);
        }
    }

    /// Start a function's list of borrowers, returning the enclosing function's.
    pub(crate) fn take_borrowers(&mut self) -> HashMap<String, HashSet<String>> {
        std::mem::take(&mut self.borrowers_ever)
    }

    pub(crate) fn restore_borrowers(&mut self, saved: HashMap<String, HashSet<String>>) {
        self.borrowers_ever = saved;
    }

    /// Whether `borrower` holds a borrow of `base` now.
    pub(crate) fn holds_borrow(&self, base: &str, borrower: &str) -> bool {
        self.active_borrows.get(base).is_some_and(|records| {
            records
                .iter()
                .any(|r| r.borrower_name.as_deref() == Some(borrower))
        })
    }

    /// Record a new borrow of `base`.
    pub(crate) fn record(&mut self, base: &str, record: BorrowRecord) {
        if let Some(b) = &record.borrower_name {
            self.drops.note_given(base, b);
        }
        self.record_again(base, record);
    }

    /// Put back a borrow of `base` that an earlier statement or a branch made. It is not a new
    /// borrow: the code that made it is checked, and the names in it can mean other variables
    /// by now.
    pub(crate) fn record_again(&mut self, base: &str, record: BorrowRecord) {
        if let Some(b) = &record.borrower_name {
            self.borrowers_ever
                .entry(base.to_string())
                .or_default()
                .insert(b.clone());
        }
        self.active_borrows
            .entry(base.to_string().into())
            .or_default()
            .push(record);
    }

    // --- scope + save/restore bookkeeping ---

    /// Lexical-lifetime cleanup at scope exit: drop every record borrowed in a scope at or below
    /// `depth` (the depth being popped), unless a variable still in scope holds it, such as
    /// `outer` after `if c { outer = W { r : &x }; }`. `holder_depth` gives the depth of such a
    /// variable's block, where the record then moves, to last as long as the variable does.
    pub(crate) fn retain_scope(
        &mut self,
        depth: usize,
        holder_depth: impl Fn(&str) -> Option<usize>,
    ) {
        for borrows in self.active_borrows.values_mut() {
            borrows.retain_mut(|b| {
                if b.scope_depth < depth {
                    return true;
                }
                match b.borrower_name.as_deref().and_then(&holder_depth) {
                    Some(held_at) => {
                        b.scope_depth = held_at;
                        true
                    }
                    None => false,
                }
            });
        }
    }

    /// Captures all active and shadowed borrows as seen at the current scope or when leaving to
    /// an outer scope depth.
    pub(crate) fn scoped_borrows(&self, view: BorrowScopeView) -> Vec<ScopedBorrow> {
        let visible = self
            .active_borrows
            .iter()
            .map(|(base, records)| (BorrowOwner::Visible(base.clone()), records));
        let hidden =
            self.shadowed
                .iter()
                .enumerate()
                .map(|(shadow_slot, (depth, base, records))| {
                    let owner = match view {
                        BorrowScopeView::LeavingToScopeDepth(outside) if *depth > outside => {
                            BorrowOwner::Visible(base.clone())
                        }
                        _ => BorrowOwner::Shadowed {
                            shadow_slot,
                            name: base.clone(),
                        },
                    };
                    (owner, records)
                });
        visible
            .chain(hidden)
            .flat_map(|(owner, records)| {
                records.iter().cloned().map(move |record| ScopedBorrow {
                    owner: owner.clone(),
                    record,
                })
            })
            .collect()
    }

    /// Records the borrows whose holders survive outside the innermost loop at a `break`,
    /// `continue`, or end of the loop body.
    pub(crate) fn note_loop_edge(
        &mut self,
        edge: LoopEdge,
        holder_depth: impl Fn(&str) -> Option<usize>,
    ) {
        let outside = self
            .loop_exits
            .last()
            .expect("inside a loop")
            .scopes_outside;
        let borrows = self.scoped_borrows(BorrowScopeView::LeavingToScopeDepth(outside));
        let exits = &mut self.loop_exits.last_mut().expect("inside a loop").borrows;
        for mut borrow in borrows {
            let r = &mut borrow.record;
            if r.scope_depth > outside {
                let Some(depth) = r
                    .borrower_name
                    .as_deref()
                    .and_then(&holder_depth)
                    .filter(|&d| d <= outside)
                else {
                    continue;
                };
                r.scope_depth = depth;
            }
            let at_exit = (edge, borrow);
            if !exits.contains(&at_exit) {
                exits.push(at_exit);
            }
        }
    }

    /// Returns how many exit borrows are recorded for the innermost open loop, if any.
    pub(crate) fn loop_exit_count(&self) -> Option<usize> {
        self.loop_exits.last().map(|exits| exits.borrows.len())
    }

    /// Discards exit borrows recorded past `count` (used to drop exits found in unreachable code).
    pub(crate) fn truncate_loop_exits(&mut self, count: Option<usize>) {
        if let (Some(count), Some(exits)) = (count, self.loop_exits.last_mut()) {
            exits.borrows.truncate(count);
        }
    }

    /// Each borrow that `holder` holds lasts at least to `depth`, the depth of its scope.
    pub(crate) fn hold_at_least_to(&mut self, holder: &str, depth: usize) {
        for records in self.active_borrows.values_mut() {
            for r in records
                .iter_mut()
                .filter(|r| r.borrower_name.as_deref() == Some(holder))
            {
                r.scope_depth = r.scope_depth.min(depth);
            }
        }
    }

    /// Set the records of `name` aside while a new variable of that name, declared at `depth`,
    /// is in scope.
    pub(crate) fn shadow(&mut self, name: &str, depth: usize) {
        if let Some(records) = self.active_borrows.remove(name) {
            self.shadowed.push((depth, name.into(), records));
        }
    }

    /// The scope at `depth` ends: put back the records that its variables hid.
    pub(crate) fn unshadow(&mut self, depth: usize) {
        while self.shadowed.last().is_some_and(|(d, _, _)| *d >= depth) {
            let (_, name, records) = self.shadowed.pop().expect("checked above");
            self.active_borrows.entry(name).or_default().extend(records);
        }
    }

    pub(crate) fn take_shadowed(&mut self) -> Vec<(usize, Symbol, Vec<BorrowRecord>)> {
        std::mem::take(&mut self.shadowed)
    }

    pub(crate) fn restore_shadowed(&mut self, shadowed: Vec<(usize, Symbol, Vec<BorrowRecord>)>) {
        self.shadowed = shadowed;
    }

    /// Clone the whole borrow table (a speculative/expression check restores it afterwards).
    pub(crate) fn snapshot(&self) -> HashMap<Symbol, Vec<BorrowRecord>> {
        self.active_borrows.clone()
    }

    /// Take (and clear) the whole table — isolates a callee's borrows from the caller's (#268), the
    /// caller restoring afterwards.
    pub(crate) fn take(&mut self) -> HashMap<Symbol, Vec<BorrowRecord>> {
        std::mem::take(&mut self.active_borrows)
    }

    /// The borrows with no variable to hold them that are in the table now and not in
    /// `before`: each variable, with the path in it.
    pub(crate) fn temporaries_since(
        &self,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) -> Vec<(Symbol, Vec<String>)> {
        let mut found = Vec::new();
        for (base, records) in &self.active_borrows {
            let old = before.get(base);
            for r in records {
                if r.borrower_name.is_none() && !old.is_some_and(|old| old.contains(r)) {
                    found.push((base.clone(), r.path.clone()));
                }
            }
        }
        found
    }

    /// Reinstate a table previously produced by [`Self::snapshot`] or [`Self::take`].
    pub(crate) fn restore(&mut self, table: HashMap<Symbol, Vec<BorrowRecord>>) {
        self.active_borrows = table;
    }

    /// Clone just `base`'s pre-call records — the function-call reborrow bookkeeping snapshots each
    /// distinct argument base so it can be selectively reverted after the call.
    pub(crate) fn snapshot_base(&self, base: &str) -> Option<Vec<BorrowRecord>> {
        self.active_borrows.get(base).cloned()
    }

    /// Selective revert for a non-deriving call argument: keep only the records present *before* the
    /// call (`prev`), dropping the ones this call added, and remove the entry entirely if now empty.
    /// Restoring the raw snapshot instead would resurrect borrows the argument loop legitimately
    /// NLL-released. A record held by a variable other than `call_target`, the variable the call's
    /// result goes to, stays: an argument such as `if c { s = &x; 0 } else { 0 }` made it for `s`.
    pub(crate) fn retain_present(
        &mut self,
        base: &str,
        prev: &[BorrowRecord],
        call_target: Option<&str>,
    ) {
        // Each record an assignment stored stays once. The holder's block may have moved it
        // since, so its depth is not compared.
        let mut stored: Vec<&BorrowRecord> = self
            .stored
            .iter()
            .filter(|(b, _)| b.as_ref() == base)
            .map(|(_, s)| s)
            .collect();
        if let Some(list) = self.active_borrows.get_mut(base) {
            list.retain(|r| {
                if prev.contains(r)
                    || r.borrower_name.is_some() && r.borrower_name.as_deref() != call_target
                {
                    return true;
                }
                let same = |s: &&BorrowRecord| {
                    s.borrower_name == r.borrower_name && s.path == r.path && s.is_mut == r.is_mut
                };
                match stored.iter().position(same) {
                    Some(i) => {
                        stored.swap_remove(i);
                        true
                    }
                    None => false,
                }
            });
            if list.is_empty() {
                self.active_borrows.remove(base);
            }
        }
    }

    /// [`Self::added_since`], counting copies: a record that is now in the table twice, and was
    /// once before, was added once.
    pub(crate) fn added_copies_since(
        &self,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) -> Vec<(Symbol, BorrowRecord)> {
        let mut added = Vec::new();
        for (base, list) in &self.active_borrows {
            let mut old: Vec<&BorrowRecord> = before.get(base).into_iter().flatten().collect();
            for r in list {
                match old.iter().position(|o| *o == r) {
                    Some(i) => {
                        old.swap_remove(i);
                    }
                    None => added.push((base.clone(), r.clone())),
                }
            }
        }
        added
    }

    /// Ends borrows held by `holder` at or deeper than `depth` when `holder` gets a new value.
    /// Checking `>= depth` keeps borrows held by a shadowed outer variable of the same name,
    /// because those records have a shallower scope depth.
    pub(crate) fn end_borrows_on_assignment(
        &mut self,
        holder: &str,
        depth: usize,
    ) -> Vec<(Symbol, BorrowRecord)> {
        let mut ended = Vec::new();
        let hidden = self
            .shadowed
            .iter_mut()
            .map(|(_, base, records)| (&*base, records));
        for (base, records) in self.active_borrows.iter_mut().chain(hidden) {
            records.retain(|r| {
                if r.borrower_name.as_deref() == Some(holder) && r.scope_depth >= depth {
                    ended.push((base.clone(), r.clone()));
                    false
                } else {
                    true
                }
            });
        }
        ended
    }

    /// Notes borrows stored in `holder` during the current statement and clamps their depth to
    /// `holder_scope_depth` before an inner binding can hide `holder`.
    pub(crate) fn note_stored(
        &mut self,
        holder: &str,
        holder_scope_depth: usize,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) {
        let added = self.added_copies_since(before);
        self.stored.extend(
            added
                .into_iter()
                .filter(|(_, r)| r.borrower_name.as_deref() == Some(holder)),
        );
        for record in self.active_borrows.values_mut().flatten() {
            if record.borrower_name.as_deref() == Some(holder) {
                record.scope_depth = record.scope_depth.min(holder_scope_depth);
            }
        }
    }

    /// The statement ends, and with it what [`Self::note_stored`] noted.
    pub(crate) fn clear_stored(&mut self) {
        self.stored.clear();
    }

    /// The records added since `before`, a [`Self::snapshot`].
    pub(crate) fn added_since(
        &self,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) -> Vec<(Symbol, BorrowRecord)> {
        let mut added = Vec::new();
        for (base, list) in &self.active_borrows {
            let old = before.get(base).map(Vec::as_slice).unwrap_or(&[]);
            for r in list.iter().filter(|r| !old.contains(r)) {
                added.push((base.clone(), r.clone()));
            }
        }
        added
    }

    fn records_of(&mut self, owner: BorrowOwner) -> &mut Vec<BorrowRecord> {
        match owner {
            BorrowOwner::Visible(base) => self.active_borrows.entry(base).or_default(),
            BorrowOwner::Shadowed { shadow_slot, name } => {
                assert_eq!(
                    self.shadowed[shadow_slot].1, name,
                    "shadow stack changed before restoring borrow snapshot"
                );
                &mut self.shadowed[shadow_slot].2
            }
        }
    }

    /// Replaces both active and shadowed borrow lists with a snapshot from [`Self::scoped_borrows`].
    pub(crate) fn restore_scoped(&mut self, borrows: &[ScopedBorrow]) {
        self.active_borrows.clear();
        for (_, _, records) in &mut self.shadowed {
            records.clear();
        }
        for borrow in borrows {
            self.records_of(borrow.owner.clone())
                .push(borrow.record.clone());
        }
    }

    /// Merges `borrows` into the active and shadowed borrow lists without duplicating entries.
    pub(crate) fn join_scoped(&mut self, borrows: Vec<ScopedBorrow>) {
        for ScopedBorrow { owner, record } in borrows {
            let records = self.records_of(owner);
            if !records.contains(&record) {
                records.push(record);
            }
        }
    }

    /// Starts the next branch of an `if` or `match` from `before` and returns what the finished
    /// branch left, for [`Self::join_scoped`] after the last branch.
    pub(crate) fn next_branch(&mut self, before: &[ScopedBorrow]) -> Vec<ScopedBorrow> {
        let branch = self.scoped_borrows(BorrowScopeView::CurrentScope);
        self.restore_scoped(before);
        branch
    }

    /// Turn each of `records` into a shared borrow, and answer the shared ones: a mutable borrow
    /// that is only reserved for now, so the place can still be read but not borrowed mutably
    /// again (Rust's two-phase borrow).
    pub(crate) fn reserve(
        &mut self,
        records: &[(Symbol, BorrowRecord)],
    ) -> Vec<(Symbol, BorrowRecord)> {
        let mut shared = Vec::new();
        for (base, record) in records {
            if let Some(list) = self.active_borrows.get_mut(base) {
                for r in list.iter_mut().filter(|r| *r == record) {
                    r.is_mut = false;
                    shared.push((base.clone(), r.clone()));
                }
            }
        }
        shared
    }

    /// Add back each of `records`, as [`Self::added_since`] returned them, that is not there
    /// now: the borrows one branch made, joined with the other branches'.
    pub(crate) fn add_back(&mut self, records: Vec<(Symbol, BorrowRecord)>) {
        for (base, record) in records {
            let present = self
                .active_borrows
                .get(&base)
                .is_some_and(|list| list.contains(&record));
            if !present {
                self.record_again(&base, record);
            }
        }
    }

    /// `table` without each borrow that an assignment ended and that is not in the table now:
    /// `r = &mut b` in both branches of an `if` ends the borrow `r` held before the `if`.
    pub(crate) fn without_ended_by_assignment(
        &self,
        mut table: HashMap<Symbol, Vec<BorrowRecord>>,
    ) -> HashMap<Symbol, Vec<BorrowRecord>> {
        for (base, record) in &self.ended_by_assignment {
            let now = self
                .active_borrows
                .get(base)
                .is_some_and(|list| list.contains(record));
            if let (false, Some(list)) = (now, table.get_mut(base)) {
                list.retain(|r| r != record);
            }
        }
        table.retain(|_, list| !list.is_empty());
        table
    }

    /// Drop each of `records`, as [`Self::added_since`] returned them.
    /// Ends the borrows that `holder` took since `before`. A variable of a number type holds no
    /// borrow, so in `let x = q[0].a` the borrow of `q` ends with the read.
    pub(crate) fn forget_new_borrows_of(
        &mut self,
        holder: &str,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) {
        // One copy each: an equal record from before can belong to an outer variable of this
        // name, as after `x = &q` in the same block.
        let held: Vec<_> = self
            .added_copies_since(before)
            .into_iter()
            .filter(|(_, r)| r.borrower_name.as_deref() == Some(holder))
            .collect();
        self.forget_one_copy_each(held);
    }

    /// Drop one copy of each of `records`, as [`Self::added_copies_since`] returned them.
    pub(crate) fn forget_one_copy_each(&mut self, records: Vec<(Symbol, BorrowRecord)>) {
        for (base, record) in records {
            let list = self.active_borrows.get_mut(&base).expect("an added record");
            let at = list
                .iter()
                .rposition(|r| *r == record)
                .expect("an added record");
            list.remove(at);
            if list.is_empty() {
                self.active_borrows.remove(&base);
            }
        }
    }

    pub(crate) fn forget(&mut self, records: &[(Symbol, BorrowRecord)]) {
        for (base, record) in records {
            if let Some(list) = self.active_borrows.get_mut(base) {
                list.retain(|r| r != record);
                if list.is_empty() {
                    self.active_borrows.remove(base);
                }
            }
        }
    }
}
