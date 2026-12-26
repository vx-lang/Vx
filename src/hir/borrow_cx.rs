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
use crate::syntax::{LocalId, Type};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// The value of a block, found while the block's variables are in scope: where its named parts
/// point, and whether a part has no name, such as `&5`. A part with no name lives in the code
/// that uses the value of the block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockValue {
    pub(crate) provenance: Option<RefProvenance>,
    pub(crate) unnamed: bool,
}

/// The active borrow table plus the NLL liveness that keeps it honest, and the rest of the frontend's
/// borrow/move-checking state (moves, reference provenance, current parameters). See the module docs.
#[derive(Clone)]
pub(crate) struct BorrowCx {
    /// `variable -> its borrow records`. **Private**: readable for a conflict check only via
    /// [`Self::live_borrows`], which sweeps dead borrows before returning.
    active_borrows: HashMap<Symbol, Vec<BorrowRecord>>,
    /// The borrow table from before each expression statement around this point, innermost
    /// last. The end of each statement puts its table back.
    pub(crate) before_statements: Vec<HashMap<Symbol, Vec<BorrowRecord>>>,
    /// What each open block names and declares (NLL). The innermost block is `.last()`.
    block_liveness: Vec<Rc<BlockUses>>,
    pub(crate) field_values: Vec<(Symbol, usize)>,
    /// The statement index currently being checked, one entry per open block. Innermost is `.last()`.
    current_stmt_idx: Vec<usize>,
    /// Whether borrow-conflict checks are suppressed (e.g. while typing a member-access receiver,
    /// which must not itself trip the borrow rules it is only being read to resolve).
    pub(crate) skip_borrow_check: bool,
    /// Moved/consumed linear locals, one `HashSet` per lexical scope, kept in lock-step with
    /// `TypeChecker::scopes` (pushed/popped together). Innermost is `.last()`; starts with one scope
    /// so a top-level `consume` always has a slot to mark.
    /// Each set is shared with the copies that a loop check or an exit keeps, and a change
    /// makes it its own first.
    pub(crate) moved_vars: Vec<Rc<HashSet<String>>>,
    /// The fields in `moved_vars`, with the local of their variable, that moved with no note
    /// to the drop bookkeeping: a field with nothing to drop. A new value for one needs no note.
    pub(crate) moved_without_a_drop_note: HashSet<(LocalId, String)>,
    /// True while the checker reads the field that a `match` tests and no arm binds a name.
    /// The `match` then only reads the field, so a field with nothing to drop stays.
    pub(crate) scrutinee_binds_nothing: bool,
    /// The bindings declared `mut`, one set per lexical scope, kept in step with `moved_vars`.
    /// Every other binding is read-only.
    pub(crate) mutable_vars: Vec<Rc<HashSet<String>>>,
    /// The names that a `match` on a reference bound to a part of the value behind it, one set
    /// per lexical scope, kept in step with `moved_vars`. They do not own their values.
    pub(crate) bound_behind_ref: Vec<Rc<HashSet<String>>>,
    /// Provenance of each binding that can hold a reference, and of each reference
    /// parameter that an assignment gave a new value: does it root in caller memory
    /// (`External`) or a function-local slot (`Local`)? One map per lexical scope, kept in step
    /// with `moved_vars`, so a variable that hides another one does not change its entry.
    pub(crate) ref_provenance: Vec<HashMap<Symbol, RefProvenance>>,
    /// For each local that holds a `&mut` to something that can hold a reference: where a
    /// write through it lands. `Local(depth)` is the block of the variable it points at, and
    /// `External` is memory the caller owns. One map per lexical scope, kept in step with
    /// `moved_vars`.
    pub(crate) store_targets: Vec<HashMap<Symbol, RefProvenance>>,
    /// For each local bound to `&mut v`: the variable `v`, and the block depth of the local.
    /// A store through the local is then a store into `v`. Reset per function.
    pub(crate) store_target_vars: HashMap<Symbol, LocalStoreTarget>,
    /// Parameters (name -> declared type) of the function currently being checked, in the
    /// scope that declares them, kept in step with `moved_vars`. Lets the return-escape analysis
    /// tell a caller-owned reference parameter apart from a local binding of the same reference
    /// type. A `let` of the same name in the same scope removes the parameter's entry.
    pub(crate) current_params: Vec<HashMap<Symbol, Type>>,
    /// The moves at each `break` and `continue` of the loops being checked, innermost last.
    pub(crate) loop_exits: Vec<LoopExits>,
    /// The log of each loop body being checked, innermost last. See `check/loop_borrows.rs`.
    pub(crate) loop_logs: Vec<crate::hir::check::loop_borrows::LoopBorrowLog>,
    /// How many of `loop_exits` are around the closure being checked. A `break` or `continue`
    /// in the closure needs a loop inside the closure.
    pub(crate) loops_outside_the_closure: usize,
    /// For each closure body being checked, innermost last: its first block in `block_liveness`.
    pub(crate) closure_bodies: Vec<usize>,
    /// Every borrower each variable has had in the function, kept after the borrow ends: a
    /// drop point is after the last use of all of them.
    borrowers_ever: HashMap<String, HashSet<String>>,
    /// The borrows of variables that a newer `let` of the same name hides: the depth of the
    /// new variable's scope, the name, and the records.
    shadowed: Vec<ShadowedBorrows>,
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
    pub(crate) overwritten_on_branch: Option<Symbol>,
    /// What each view variable (`let r = q[i]`) borrows, one map per lexical scope, kept in step
    /// with `moved_vars`.
    pub(crate) views: Vec<HashMap<Symbol, crate::hir::check::views::View>>,
    /// Tail summaries of `if` and `match` expressions, captured before each branch scope closes.
    /// Every checked expression gets an entry, even when empty, so readers do not re-walk closed
    /// scopes. Reset per function.
    pub(crate) expr_tails: HashMap<crate::syntax::Span, crate::hir::check::views::ExprTailSummary>,
    /// The variables bound to a view of memory from a raw pointer (`tensor_view_1d`,
    /// `tensor_view_2d`), with where that pointer points. One map per lexical scope, kept in
    /// step with `moved_vars`.
    pub(crate) foreign_views: Vec<HashMap<Symbol, Option<crate::hir::env::RefProvenance>>>,
    /// The variables bound to a view of memory from a `*const` pointer. Nothing can write
    /// through them. Reset per function.
    pub(crate) const_views: HashSet<Symbol>,
    /// The `if`, `match` and `unsafe` blocks, by position, whose value points into one of their
    /// own blocks. That block ends before any code uses the value.
    pub(crate) values_into_their_own_blocks: HashSet<crate::syntax::Span>,
    /// The value of each `if`, `match`, `unsafe`, `tasks` and `spawn` block, by position. It is
    /// found before the block's variables go out of scope. Copied tuple-`match` arms share a
    /// position, which relies on reading each block's value right after checking it. Reset per
    /// function.
    pub(crate) block_value_provenances: HashMap<crate::syntax::Span, BlockValue>,
    /// `Some` while the value of a block is found before the block's scope ends. It is true once
    /// a value with no name, such as `&5` or a closure literal, was found in it.
    pub(crate) finding_block_value: Option<bool>,
    /// Each `&` variable that may point to a broadcast, or to a view made from one: `r` after
    /// `let r = &b`. Reset per function.
    pub(crate) refs_to_broadcasts: HashSet<LocalId>,
    /// The tensors each view-making `let` may be part of, keyed by the `let`'s position. The
    /// traffic count reads it after the `let`'s scope has closed.
    pub(crate) view_owners_by_let: HashMap<crate::syntax::Span, Vec<String>>,
    /// Each variable that a `let` made a view, with the tensor that the view is of. The
    /// variable may still hold the view after it gets a new tensor on one path. Reset per
    /// function.
    pub(crate) declared_views: HashMap<LocalId, String>,
    /// The calls whose arguments the checker is checking now, innermost last.
    pub(crate) held_by_calls: Vec<HeldByCall>,
    /// For each call whose operands the checker is checking now, innermost last: the
    /// variables that the call uses after the current operand. Those are the later arguments,
    /// the receiver and the function that the call calls.
    pub(crate) used_later_by_calls: Vec<HashSet<String>>,
    /// Each `let` whose value is being checked, with the depth its variable will be held at. A
    /// borrow made in a block inside the value, `if c { &mut x } else { .. }`, outlives that block.
    /// The value holds what it borrows while the rest of it is checked.
    pub(crate) pending_lets: Vec<(String, usize)>,
    /// For each method call whose arguments the checker is checking now, innermost last: the
    /// borrow of its receiver that lasts until the call runs, the name of the method, and
    /// whether the method takes `&mut self`.
    pub(crate) receiver_holds: Vec<(Symbol, BorrowRecord, String, bool)>,
    /// The borrows that a written `&x` or `&mut x` made for a raw-pointer parameter of a call
    /// whose arguments the checker is checking now. Two raw pointers may alias, so the later
    /// arguments of the call may borrow `x` again.
    pub(crate) pointer_arguments: Vec<(Symbol, BorrowRecord)>,
    /// For each call or literal whose operands the checker is checking now, innermost last: its
    /// receiver's borrow, and the borrows for the value of a `let` that its operands that name a
    /// place (`&x`, `&mut x` or `x`) made so far. The check of the call or the literal compares
    /// them, with a message that names it.
    pub(crate) operand_borrows: Vec<Vec<(Symbol, BorrowRecord)>>,
    /// Set while the checker checks an operand `&x` or `&mut x` of the call or literal at this
    /// index of `operand_borrows`.
    pub(crate) direct_operand_of: Option<usize>,
}

/// What a call uses after its arguments run, so an argument must not assign it. Each place is
/// the name of a variable, its local, and a path in it.
#[derive(Default, Clone)]
pub(crate) struct HeldByCall {
    /// The place that the call runs on: `g[0]` in `g[0].push(..)`. For the index of a tensor,
    /// the tensor.
    pub(crate) receiver: Option<(String, LocalId, Vec<String>)>,
    /// True for the index of a tensor, which is not a call.
    pub(crate) is_index: bool,
    /// What the receiver and the earlier arguments borrow for the call, with no variable to
    /// hold the borrow: `v` in `show(v.get_ref(0), ..)`.
    pub(crate) borrows: Vec<(String, LocalId, Vec<String>)>,
}

#[derive(Clone)]
pub(crate) struct LocalStoreTarget {
    pub(crate) variable: Symbol,
    pub(crate) depth: usize,
    pub(crate) field_holders: Option<Vec<Symbol>>,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct StoreHolder {
    pub(crate) name: Symbol,
    pub(crate) depth: usize,
    pub(crate) for_caller: bool,
    pub(crate) holds_references: bool,
}

#[derive(Clone)]
pub(crate) struct ShadowedBorrows {
    name: Symbol,
    hidden_at: usize,
    outer_blocks: usize,
    holder: Option<StoreHolder>,
    records: Vec<BorrowRecord>,
}

/// What the borrow checker needs to know about a block to decide when a borrow made in or
/// before it ends.
#[derive(Default)]
pub(crate) struct BlockUses {
    /// The index of the last statement in the block that names each variable.
    pub(crate) last_use: HashMap<Symbol, usize>,
    /// The locals of the uses of each name in the block. `None` is a use with no local.
    pub(crate) use_locals: HashMap<Symbol, HashSet<Option<crate::syntax::LocalId>>>,
    /// The variables the block declares, mapped to the first statement index where each name
    /// refers to the new variable rather than an outer one. Nothing outside the block can name
    /// them.
    pub(crate) declared_from: HashMap<Symbol, usize>,
    /// Variables read in a loop header (such as a `while` condition) before each pass.
    pub(crate) header_reads: HashSet<Symbol>,
    /// A loop body runs again after its last statement.
    pub(crate) is_loop: bool,
    /// For each statement, and the block's value after them: the variables it reads, and the
    /// variable it gives a new value without reading it (`r = &y`, `let r = ..`).
    pub(crate) reads: Vec<HashSet<Symbol>>,
    pub(crate) assigns: Vec<Option<Symbol>>,
    /// For each of the same: whether a `break` in it can leave the loop around the block, whether
    /// a `continue` in it can start the next pass of that loop, and whether the statement is a
    /// bare block or branch (`if`, `match`, `unsafe`, `tasks`, or a loop) with no expression that
    /// runs after one of its child blocks ends.
    pub(crate) breaks: Vec<bool>,
    pub(crate) continues: Vec<bool>,
    pub(crate) bare_block: Vec<bool>,
    /// For each of the same: whether a `return` or a `?` in it can leave the function or closure.
    pub(crate) returns: Vec<bool>,
    /// Indexes of the same, so that a query does not scan the block. For each variable, the
    /// statements in `reads` that read it and the statements in `assigns` that give it a new
    /// value, in order. For each statement, the first statement at or after it that can
    /// `break` or `continue`, or `usize::MAX`, and the same for `return`.
    pub(crate) read_at: HashMap<Symbol, Vec<usize>>,
    pub(crate) assign_at: HashMap<Symbol, Vec<usize>>,
    pub(crate) next_jump: Vec<usize>,
    pub(crate) next_return: Vec<usize>,
}

/// The first statement in a range of a block that names a variable.
#[derive(PartialEq, Eq)]
enum NextUse {
    Read,
    /// The statement at this index gives the variable a new value without reading it.
    NewValue(usize),
    Neither,
}

impl BlockUses {
    /// Fill `read_at`, `assign_at`, `next_jump` and `next_return` from `reads`, `assigns`,
    /// `breaks`, `continues` and `returns`.
    pub(crate) fn index(&mut self) {
        for (i, names) in self.reads.iter().enumerate() {
            for name in names {
                self.read_at.entry(name.clone()).or_default().push(i);
            }
        }
        for (i, name) in self.assigns.iter().enumerate() {
            if let Some(name) = name {
                self.assign_at.entry(name.clone()).or_default().push(i);
            }
        }
        self.next_jump = vec![usize::MAX; self.reads.len()];
        for i in (0..self.reads.len()).rev() {
            self.next_jump[i] = if self.breaks[i] || self.continues[i] {
                i
            } else {
                self.next_jump.get(i + 1).copied().unwrap_or(usize::MAX)
            };
        }
        assert_eq!(self.returns.len(), self.reads.len());
        self.next_return = vec![usize::MAX; self.reads.len()];
        for i in (0..self.reads.len()).rev() {
            self.next_return[i] = if self.returns[i] {
                i
            } else {
                self.next_return.get(i + 1).copied().unwrap_or(usize::MAX)
            };
        }
    }

    fn next_use(&self, name: &str, range: std::ops::Range<usize>) -> NextUse {
        let first_in = |at: Option<&Vec<usize>>| {
            let at = at?;
            at.get(at.partition_point(|&i| i < range.start))
                .copied()
                .filter(|&i| i < range.end)
        };
        match (
            first_in(self.read_at.get(name)),
            first_in(self.assign_at.get(name)),
        ) {
            (Some(read), assign) if assign.is_none_or(|a| read <= a) => NextUse::Read,
            (_, Some(assign)) => NextUse::NewValue(assign),
            _ => NextUse::Neither,
        }
    }

    /// Whether a statement in `range` can `break` or `continue`, and so skip the statements
    /// after it.
    fn jumps_in(&self, range: std::ops::RangeInclusive<usize>) -> bool {
        let (start, end) = range.into_inner();
        start <= end && self.next_jump.get(start).is_some_and(|&k| k <= end)
    }

    /// Whether a statement in `range` can `return`, and so skip the statements after it.
    fn returns_in(&self, range: std::ops::RangeInclusive<usize>) -> bool {
        let (start, end) = range.into_inner();
        start <= end && self.next_return.get(start).is_some_and(|&k| k <= end)
    }
}

/// Adds `name` to a set that copies of the checker state can share. The set is made unshared
/// only when it changes.
pub(crate) fn insert_shared(set: &mut Rc<HashSet<String>>, name: &str) {
    if !set.contains(name) {
        Rc::make_mut(set).insert(name.to_string());
    }
}

/// Removes `name` from a set that copies of the checker state can share. The set is made
/// unshared only when it changes.
pub(crate) fn remove_shared(set: &mut Rc<HashSet<String>>, name: &str) {
    if set.contains(name) {
        Rc::make_mut(set).remove(name);
    }
}

/// Maps `name` to `value` in a map that copies of the checker state can share. The map is made
/// unshared only when it changes.
pub(crate) fn insert_map_shared<V: PartialEq + Clone>(
    map: &mut Rc<HashMap<String, V>>,
    name: &str,
    value: V,
) {
    if map.get(name) != Some(&value) {
        Rc::make_mut(map).insert(name.to_string(), value);
    }
}

/// Removes `name` from a map that copies of the checker state can share. The map is made
/// unshared only when it changes.
pub(crate) fn remove_map_shared<V: Clone>(map: &mut Rc<HashMap<String, V>>, name: &str) {
    if map.contains_key(name) {
        Rc::make_mut(map).remove(name);
    }
}

/// Keeps only the names of a shared set that `keep` accepts. The set is made unshared only when
/// it changes.
pub(crate) fn retain_shared(set: &mut Rc<HashSet<String>>, keep: impl Fn(&String) -> bool) {
    if !set.iter().all(&keep) {
        Rc::make_mut(set).retain(|name| keep(name));
    }
}

/// What a loop's `break`s carry out of it and its `continue`s carry into its next pass: the
/// moved marks, joined over every such statement.
#[derive(Default, Clone)]
pub(crate) struct LoopExits {
    pub(crate) at_break: Option<Vec<Rc<HashSet<String>>>>,
    /// The borrows at each `break` that a variable from before the loop holds. They reach the
    /// code after the loop, even when the rest of the body ends them.
    pub(crate) borrows_at_break: Vec<(Symbol, BorrowRecord)>,
    /// The same at each `continue`. The next pass of the loop starts with them.
    pub(crate) borrows_at_continue: Vec<(Symbol, BorrowRecord)>,
    /// The count of scopes outside the loop.
    pub(crate) outer_depth: usize,
    pub(crate) at_continue: Option<Vec<Rc<HashSet<String>>>>,
    /// What the function changed before the loop. While the loop is checked, `changed_vars`
    /// holds only what the loop changes.
    pub(crate) changed_before: Rc<HashSet<crate::syntax::LocalId>>,
    /// The count of passes when it is known at compile time: a `for` over a constant range.
    pub(crate) passes: Option<u64>,
    /// `placement_order` when the loop starts. A task that a pass starts runs during the later
    /// passes too.
    pub(crate) order: usize,
    /// The `transfer`s in the loop that copy a variable from before the loop (W1041).
    pub(crate) transfers: Vec<crate::hir::check::repeated_transfers::TransferInLoop>,
}

/// How many borrows the `break` and `continue` statements gave the innermost loop so far.
#[derive(Clone, Copy)]
pub(crate) struct LoopExitBorrowCount {
    /// The count of loops that are open.
    loops: usize,
    at_break: usize,
    at_continue: usize,
}

impl Default for BorrowCx {
    fn default() -> Self {
        Self {
            active_borrows: HashMap::new(),
            before_statements: Vec::new(),
            block_liveness: Vec::new(),
            field_values: Vec::new(),
            current_stmt_idx: Vec::new(),
            skip_borrow_check: false,
            // One scope so `consume`'s `moved_vars.last_mut()` is always `Some` at top level.
            moved_vars: vec![Rc::default()],
            moved_without_a_drop_note: HashSet::new(),
            scrutinee_binds_nothing: false,
            mutable_vars: vec![Rc::default()],
            bound_behind_ref: vec![Rc::default()],
            ref_provenance: vec![HashMap::new()],
            store_targets: vec![HashMap::new()],
            store_target_vars: HashMap::new(),
            current_params: vec![HashMap::new()],
            loop_exits: Vec::new(),
            loop_logs: Vec::new(),
            loops_outside_the_closure: 0,
            closure_bodies: Vec::new(),
            views: vec![HashMap::new()],
            expr_tails: HashMap::new(),
            foreign_views: vec![HashMap::new()],
            const_views: HashSet::new(),
            values_into_their_own_blocks: HashSet::new(),
            block_value_provenances: HashMap::new(),
            finding_block_value: None,
            refs_to_broadcasts: HashSet::new(),
            view_owners_by_let: HashMap::new(),
            declared_views: HashMap::new(),
            held_by_calls: Vec::new(),
            used_later_by_calls: Vec::new(),
            pending_lets: Vec::new(),
            receiver_holds: Vec::new(),
            pointer_arguments: Vec::new(),
            operand_borrows: Vec::new(),
            direct_operand_of: None,
            shadowed: Vec::new(),
            borrowers_ever: HashMap::new(),
            drops: Default::default(),
            running_tasks: HashSet::new(),
            held_until_return: HashSet::new(),
            ended_by_assignment: Vec::new(),
            overwritten_on_branch: None,
            stored: Vec::new(),
        }
    }
}

impl BorrowCx {
    // --- NLL block liveness ---

    /// Enter a block: install what it names and declares, and start at statement 0.
    pub(crate) fn enter_block(&mut self, uses: BlockUses) {
        self.block_liveness.push(Rc::new(uses));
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

    pub(crate) fn begin_field_value(&mut self, name: &str) {
        self.field_values.push((name.into(), self.block_count()));
    }

    pub(crate) fn end_field_value(&mut self) {
        self.field_values.pop().expect("a field value was started");
    }

    fn is_field_value(&self, name: &str) -> bool {
        self.field_values.iter().rev().any(|(holder, depth)| {
            holder.as_ref() == name
                && !self.block_liveness[*depth..]
                    .iter()
                    .zip(&self.current_stmt_idx[*depth..])
                    .any(|(b, &at)| b.declared_from.get(holder).is_some_and(|&from| at >= from))
        })
    }

    /// Whether the innermost block reads `name` at all. With `local`, only a use of that
    /// local or a use with no local counts, and a use of another variable of the name does not.
    ///
    /// A binding nobody reads has no last use, so it is absent from the block's liveness map. The
    /// lowering releases such a tile where it is made -- nothing can observe it -- and the capacity
    /// check needs the same answer to agree with what runs. Unknown means read, which keeps the
    /// tile resident and is the conservative direction.
    pub(crate) fn is_variable_ever_read(
        &self,
        name: &str,
        local: Option<crate::syntax::LocalId>,
    ) -> bool {
        let Some(block) = self.block_liveness.last() else {
            return true;
        };
        let name = Symbol::from(name);
        if !block.last_use.contains_key(&name) {
            return false;
        }
        match (local, block.use_locals.get(&name)) {
            (Some(l), Some(uses)) => uses.contains(&Some(l)) || uses.contains(&None),
            _ => true,
        }
    }

    /// Whether `name` is still used after the statement being checked. The NLL predicate the
    /// dead-borrow sweep turns on.
    ///
    /// The blocks are searched from the innermost out. A block that reads `name` in a later
    /// statement answers yes. A later statement that gives `name` a new value first answers no,
    /// unless a `break` or a `continue` can skip it, or a `return` of a closure that captures
    /// `name`. A block that declares `name` ends the search, since no block around it can see
    /// that variable. A loop body that reads a variable from outside it before giving it a new
    /// value answers yes too, because its next pass reads it again.
    pub(crate) fn is_variable_used_after(&self, name: &str) -> bool {
        self.variable_used_after_in(name, self.block_count())
    }

    fn variable_used_after_in(&self, name: &str, blocks: usize) -> bool {
        self.is_running_task(name)
            || self.held_until_return.contains(name)
            || self.is_field_value(name)
            || self.drops.drop_reads_borrows(name)
            || self.used_after_in(name, blocks)
    }

    fn hidden_variable_used_after(&self, name: &str, shadow_block: usize) -> bool {
        if self.variable_used_after_in(name, shadow_block) {
            return true;
        }
        self.block_liveness.get(shadow_block).is_some_and(|block| {
            if !block.is_loop {
                return false;
            }
            if block.header_reads.contains(name) {
                return true;
            }
            let limit = block
                .declared_from
                .get(name)
                .copied()
                .unwrap_or(block.reads.len())
                .min(block.reads.len());
            block.reads[..limit].iter().any(|r| r.contains(name))
        })
    }

    /// Whether a `return` in block `b` leaves a closure that captures `name`. The code after the
    /// call of the closure can then read the value that `name` had at the `return`. A `return`
    /// of a function ends `name`, and so does one of a closure that declares `name`. A closure
    /// cannot give a parameter a new value.
    fn return_keeps(&self, name: &str, b: usize) -> bool {
        let Some(&first) = self.closure_bodies.iter().rev().find(|&&f| f <= b) else {
            return false;
        };
        !(first..b).any(|k| {
            self.block_liveness[k]
                .declared_from
                .get(name)
                .is_some_and(|&from| self.current_stmt_idx[k] >= from)
        })
    }

    /// [`Self::is_variable_used_after`], asking only the outermost `blocks` blocks.
    fn used_after_in(&self, name: &str, blocks: usize) -> bool {
        let blocks = self.block_liveness[..blocks]
            .iter()
            .zip(&self.current_stmt_idx)
            .enumerate();
        for (b, (block, &current_idx)) in blocks.rev() {
            let declared_from = block.declared_from.get(name).copied();
            if let Some(limit) = declared_from.filter(|&from| current_idx < from) {
                let limit = limit.min(block.reads.len());
                let from = (current_idx + 1).min(limit);
                if block.reads[from..limit].iter().any(|r| r.contains(name)) {
                    return true;
                }
                if block.is_loop
                    && (block.header_reads.contains(name)
                        || block.reads[..limit].iter().any(|r| r.contains(name)))
                {
                    return true;
                }
                continue;
            }
            let declares = declared_from.is_some();
            if block.reads.is_empty() {
                // A block with no statements, such as the head of an `if` or a `match`.
                let last_use = block.last_use.get(name);
                if last_use.is_some_and(|&u| u > current_idx) {
                    return true;
                }
                if declares {
                    return false;
                }
                if block.is_loop && last_use.is_some() {
                    return true;
                }
                continue;
            }
            let end = block.reads.len();
            match block.next_use(name, (current_idx + 1).min(end)..end) {
                NextUse::Read => return true,
                // The old value is dead, unless this statement still reads it or a jump can skip
                // the new one.
                NextUse::NewValue(j) => {
                    return block
                        .reads
                        .get(current_idx)
                        .is_some_and(|r| r.contains(name))
                        || (!declares
                            && (block.jumps_in(current_idx..=j)
                                || (block.returns_in(current_idx..=j)
                                    && self.return_keeps(name, b))));
                }
                NextUse::Neither => {}
            }
            if declares {
                return false;
            }
            // The next pass of the loop reads it before it gets a new value.
            if block.is_loop
                && block.last_use.contains_key(name)
                && (block.header_reads.contains(name)
                    || block.next_use(name, 0..(current_idx + 1).min(end)) == NextUse::Read)
            {
                return true;
            }
        }
        false
    }

    /// Whether the borrow that the previous pass of the loop with body block `root` left in
    /// `name` may still be read. It is, unless `name` gets a new value before any read: later
    /// in this pass, or in the next pass before the statement being checked. A statement that
    /// reads `name` anywhere counts as a read, so a branch is never missed. A `break` or a
    /// `continue` before the new value skips it, so the code that the jump goes to counts too.
    fn carried_borrow_live(&self, name: &str, root: usize) -> bool {
        if self.is_running_task(name)
            || self.held_until_return.contains(name)
            || self.drops.drop_reads_borrows(name)
        {
            return true;
        }
        self.carried_borrow_read_after(name, root, self.block_liveness.len() - 1, false)
    }

    /// [`Self::carried_borrow_live`] for the code that runs after the statement being checked
    /// of block `from`. With `left_by_break`, that statement is a loop that a `break` left, so
    /// the reads in that loop do not count.
    fn carried_borrow_read_after(
        &self,
        name: &str,
        root: usize,
        from: usize,
        left_by_break: bool,
    ) -> bool {
        // The walk came out of the condition of an `if` or the value of a `match`. Its branches
        // run after it, so a jump in the statement being checked of the next block counts.
        let mut in_head = false;
        // This pass, from the statement being checked out to the end of the loop body.
        for b in (root..=from).rev() {
            let block = &self.block_liveness[b];
            let at = self.current_stmt_idx[b];
            if block.reads.is_empty() {
                // No statements of its own, such as the head of an `if`: only what it names.
                if block.last_use.get(name).is_some_and(|&u| u >= at) {
                    return true;
                }
                in_head = true;
            } else {
                let in_the_loop_that_ended = left_by_break && b == from;
                if !in_the_loop_that_ended && block.reads.get(at).is_some_and(|r| r.contains(name))
                {
                    return true;
                }
                // The statement being checked can hold a jump after the place of the check, such
                // as a `break` in a later argument of a call. Skip it when `left_by_break` left
                // that loop, or when the walk came out of one branch of a bare `if` or `match`.
                let innermost = b + 1 == self.block_liveness.len();
                let check_current_jumps = !in_the_loop_that_ended
                    && (std::mem::take(&mut in_head)
                        || innermost
                        || !block.bare_block.get(at).copied().unwrap_or(false));
                let first = if check_current_jumps { at } else { at + 1 };
                // Each `break` of this block goes to the same code, and so does each `continue`.
                // So the walk follows the first of each.
                let (mut saw_break, mut saw_continue) = (false, false);
                for i in first..block.reads.len() {
                    if i > at && block.reads[i].contains(name) {
                        return true;
                    }
                    let breaks = block.breaks[i] && !std::mem::replace(&mut saw_break, true);
                    let continues =
                        block.continues[i] && !std::mem::replace(&mut saw_continue, true);
                    if self.carried_borrow_read_after_jump(name, root, b, breaks, continues) {
                        return true;
                    }
                    if block.returns[i] && self.return_keeps(name, b) {
                        return true;
                    }
                    if i > at && block.assigns[i].as_deref() == Some(name) {
                        return false;
                    }
                }
            }
            if b != root
                && block
                    .declared_from
                    .get(name)
                    .is_some_and(|&from| at >= from)
            {
                return false;
            }
        }
        self.carried_borrow_read_after_pass(name, root)
    }

    /// Whether a `break` (with `breaks`) or a `continue` (with `continues`) in a statement of
    /// block `b` goes to code that may read the borrow that `name` holds.
    fn carried_borrow_read_after_jump(
        &self,
        name: &str,
        root: usize,
        b: usize,
        breaks: bool,
        continues: bool,
    ) -> bool {
        if !breaks && !continues {
            return false;
        }
        // The jump is of the innermost loop around the statement.
        let body = (root..=b)
            .rev()
            .find(|&k| self.block_liveness[k].is_loop)
            .expect("the block `root` is a loop body");
        if body == root {
            (breaks && self.used_after_in(name, root))
                || (continues && self.carried_borrow_read_after_pass(name, root))
        } else {
            // The inner loop is the statement being checked of the block around its body. A
            // `break` goes to the code after that statement, and a `continue` runs it again.
            (breaks && self.carried_borrow_read_after(name, root, body - 1, true))
                || (continues && self.carried_borrow_read_after(name, root, body - 1, false))
        }
    }

    /// Whether code that runs after the end of a pass of the loop `root` may read the borrow
    /// that `name` holds.
    fn carried_borrow_read_after_pass(&self, name: &str, root: usize) -> bool {
        // The loop may end here, and code after it read the borrow.
        if self.used_after_in(name, root) {
            return true;
        }
        // The next pass, up to the statement being checked.
        let block = &self.block_liveness[root];
        for i in 0..=self.current_stmt_idx[root] {
            if block.reads.get(i).is_some_and(|r| r.contains(name)) {
                return true;
            }
            if block
                .assigns
                .get(i)
                .is_some_and(|a| a.as_deref() == Some(name))
            {
                return false;
            }
        }
        false
    }

    pub(crate) fn loop_exit_borrow_count(&self) -> LoopExitBorrowCount {
        let (at_break, at_continue) = self.loop_exits.last().map_or((0, 0), |l| {
            (l.borrows_at_break.len(), l.borrows_at_continue.len())
        });
        LoopExitBorrowCount {
            loops: self.loop_exits.len(),
            at_break,
            at_continue,
        }
    }

    /// Forgets the borrows that the `break` and `continue` statements gave the innermost loop
    /// since `count`. The code that was checked since then never runs.
    pub(crate) fn forget_loop_exit_borrows_since(&mut self, count: LoopExitBorrowCount) {
        assert_eq!(
            self.loop_exits.len(),
            count.loops,
            "the code closed each loop that it opened"
        );
        if let Some(exits) = self.loop_exits.last_mut() {
            exits.borrows_at_break.truncate(count.at_break);
            exits.borrows_at_continue.truncate(count.at_continue);
        }
    }

    /// The number of blocks open now. The innermost is `self.block_count() - 1`.
    pub(crate) fn block_count(&self) -> usize {
        self.block_liveness.len()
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

    /// The **only** way to read `base`'s borrow records for a conflict check. Sweeps dead borrows (NLL)
    /// first — dropping every record whose borrower local is no longer used past the current statement —
    /// so no caller can observe a stale record. Removing records can only *remove* diagnostics, never add
    /// an unsound accept (the #269/#276 safety argument).
    pub(crate) fn live_borrows(&mut self, base: &str) -> &[BorrowRecord] {
        self.sweep(base);
        self.active_borrows
            .get(base)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Whether a call that the checker is checking now uses `borrower` after the operand being
    /// checked. The statement uses it then, even when no later statement does.
    fn used_later_in_a_call(&self, borrower: &str) -> bool {
        let name = borrower.split_once('/').map_or(borrower, |(name, _)| name);
        self.used_later_by_calls
            .iter()
            .any(|names| names.contains(name))
    }

    /// A `let` starts: its value holds the borrows that it makes while the checker checks it.
    /// Its variable will be held at `depth`.
    pub(crate) fn start_let(&mut self, name: &str, depth: usize) {
        self.pending_lets.push((name.to_string(), depth));
    }

    /// The checker checked the value of the innermost `let` that [`Self::start_let`] started.
    pub(crate) fn end_let(&mut self) {
        self.pending_lets.pop();
    }

    /// Whether the value of a `let` that the checker checks now holds `record`. The variable of
    /// the `let` is not declared yet, but its value is in use until the `let` ends.
    pub(crate) fn held_by_pending_let(&self, record: &BorrowRecord) -> bool {
        record
            .borrower_name
            .as_deref()
            .is_some_and(|holder| self.pending_lets.iter().any(|(p, _)| p == holder))
    }

    /// NLL dead-borrow cleanup for `base`. Private — folded into `live_borrows` so it is never skipped.
    fn sweep(&mut self, base: &str) {
        let Some(borrows) = self.active_borrows.get(base) else {
            return;
        };
        let dead: Vec<bool> = borrows
            .iter()
            .map(|b| match (&b.borrower_name, b.carried_from) {
                _ if self.held_by_pending_let(b) => false,
                (Some(borrower), _) if self.used_later_in_a_call(borrower) => false,
                (Some(borrower), Some(root)) => !self.carried_borrow_live(borrower, root),
                (Some(borrower), None) => match self.hidden_borrower(borrower, b.scope_depth) {
                    Some(shadow) => !self.hidden_variable_used_after(borrower, shadow.outer_blocks),
                    None => !self.variable_used_after_in(borrower, self.block_count()),
                },
                (None, _) => false,
            })
            .collect();
        if !dead.contains(&true) {
            return;
        }
        let mut dead = dead.into_iter();
        if let Some(borrows) = self.active_borrows.get_mut(base) {
            borrows.retain(|_| !dead.next().unwrap_or(false));
        }
    }

    /// Each borrow that `holder` holds, with the variable it borrows.
    pub(crate) fn records_held_by(&self, holder: &str) -> Vec<(Symbol, BorrowRecord)> {
        self.active_borrows
            .iter()
            .flat_map(|(base, records)| records.iter().map(move |r| (base, r)))
            .filter(|(_, r)| r.borrower_name.as_deref() == Some(holder))
            .map(|(base, r)| (base.clone(), r.clone()))
            .collect()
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
    pub(crate) fn mut_borrowed_by(
        &self,
        borrower: &StoreHolder,
        visible: impl Fn(&Symbol) -> StoreHolder,
    ) -> Vec<StoreHolder> {
        let current = visible(&borrower.name);
        let borrows_base = |records: &[BorrowRecord]| {
            records.iter().any(|r| {
                r.is_mut
                    && r.borrower_name.as_deref() == Some(borrower.name.as_ref())
                    && match self.hidden_borrower(&borrower.name, r.scope_depth) {
                        Some(shadow) => shadow.holder.as_ref() == Some(borrower),
                        None => &current == borrower,
                    }
            })
        };
        let mut found: Vec<_> = self
            .active_borrows
            .iter()
            .filter(|(_, records)| borrows_base(records))
            .map(|(base, _)| visible(base))
            .chain(
                self.shadowed
                    .iter()
                    .filter(|s| borrows_base(&s.records))
                    .filter_map(|s| s.holder.clone()),
            )
            .collect();
        found.sort_by(|a, b| (&a.name, a.depth).cmp(&(&b.name, b.depth)));
        found
    }

    fn hidden_borrower(&self, name: &str, depth: usize) -> Option<&ShadowedBorrows> {
        self.shadowed
            .iter()
            .find(|s| s.name.as_ref() == name && depth < s.hidden_at)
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
            // A variable does not hold a borrow of itself.
            if base.as_ref() == to {
                continue;
            }
            let mut copies: Vec<BorrowRecord> = Vec::new();
            for r in records
                .iter()
                .filter(|r| r.borrower_name.as_deref() == Some(from))
            {
                if from == to && r.scope_depth >= scope_depth {
                    continue;
                }
                let copy = BorrowRecord {
                    borrower_name: Some(to.to_string()),
                    scope_depth,
                    carried_from: None,
                    ..r.clone()
                };
                if from == to && (records.contains(&copy) || copies.contains(&copy)) {
                    continue;
                }
                copies.push(copy);
            }
            if !copies.is_empty() {
                self.drops.note_given(base, to);
            }
            records.extend(copies);
        }
        for (base, borrowers) in &mut self.borrowers_ever {
            if base != to && borrowers.contains(from) {
                borrowers.insert(to.to_string());
            }
        }
    }

    /// Makes every borrow that `holder` holds a `&mut` one: the hold of a task that changes what
    /// it borrows with atomic operations.
    pub(crate) fn make_borrows_mut(&mut self, holder: &str) {
        for r in self.active_borrows.values_mut().flatten() {
            if r.borrower_name.as_deref() == Some(holder) {
                r.is_mut = true;
            }
        }
    }

    /// `to` may point where anything that `from` reaches points: `to` holds every borrow that
    /// `from` holds, and every borrow that a variable `from` borrows holds, and so on. After
    /// `let x = it.next()`, `x` holds the borrow of the vector that `it` holds.
    pub(crate) fn copy_borrows_through(
        &mut self,
        from: &str,
        to: &str,
        scope_depth: usize,
    ) -> Vec<String> {
        self.copy_borrows_through_to(from, Some(to), scope_depth)
    }

    pub(crate) fn copy_borrows_through_to(
        &mut self,
        from: &str,
        to: Option<&str>,
        scope_depth: usize,
    ) -> Vec<String> {
        self.copy_borrows_through_impl(from, to, scope_depth, false)
    }

    pub(crate) fn copy_borrows_through_to_coarsened(
        &mut self,
        from: &str,
        to: Option<&str>,
        scope_depth: usize,
    ) -> Vec<String> {
        self.copy_borrows_through_impl(from, to, scope_depth, true)
    }

    fn copy_borrows_through_impl(
        &mut self,
        from: &str,
        to: Option<&str>,
        scope_depth: usize,
        coarsen: bool,
    ) -> Vec<String> {
        let field_value = to.is_some_and(|name| self.is_field_value(name));
        let mut reached: Vec<String> = Vec::new();
        let mut pending = vec![from.to_string()];
        while let Some(var) = pending.pop() {
            if reached.contains(&var) {
                continue;
            }
            pending.extend(self.borrowed_by(&var).into_iter().map(|(base, _)| base));
            for shadow in &self.shadowed {
                if shadow
                    .records
                    .iter()
                    .any(|r| r.borrower_name.as_deref() == Some(var.as_str()))
                {
                    pending.push(shadow.name.to_string());
                }
            }
            reached.push(var);
        }
        let held_by_reached = |r: &BorrowRecord| {
            r.borrower_name
                .as_deref()
                .is_some_and(|b| reached.iter().any(|v| v == b))
                && !(r.borrower_name.as_deref() == to && r.scope_depth >= scope_depth)
        };
        for (base, records) in &mut self.active_borrows {
            if to.is_some_and(|name| base.as_ref() == name) {
                continue;
            }
            // Two variables `from` reaches can hold one borrow. `to` gets one copy of it.
            let mut copies: Vec<BorrowRecord> = Vec::new();
            for r in records.iter().filter(|r| held_by_reached(r)) {
                let mut path = r.path.clone();
                if coarsen {
                    crate::hir::places::push_whole(&mut path);
                }
                let same = |c: &BorrowRecord| {
                    c.borrower_name.as_deref() == to
                        && c.scope_depth == scope_depth
                        && c.is_mut == r.is_mut
                        && c.path == path
                        && c.through_reference == r.through_reference
                };
                if (field_value || !records.iter().any(same)) && !copies.iter().any(same) {
                    copies.push(BorrowRecord {
                        borrower_name: to.map(str::to_string),
                        scope_depth,
                        path,
                        carried_from: None,
                        ..r.clone()
                    });
                }
            }
            if !copies.is_empty() {
                if let Some(name) = to {
                    self.drops.note_given(base, name);
                }
            }
            records.extend(copies);
        }
        if let Some(name) = to {
            for borrowers in self.borrowers_ever.values_mut() {
                if reached.iter().any(|v| borrowers.contains(v)) {
                    borrowers.insert(name.to_string());
                }
            }
        }
        reached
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
    pub(crate) fn shadow(&mut self, name: &Symbol, depth: usize, holder: Option<StoreHolder>) {
        let records = self.active_borrows.remove(name);
        if records.is_some() || holder.is_some() {
            self.shadowed.push(ShadowedBorrows {
                name: name.clone(),
                hidden_at: depth,
                outer_blocks: self.block_count().saturating_sub(1),
                holder,
                records: records.unwrap_or_default(),
            });
        }
    }

    /// The scope at `depth` ends: put back the records that its variables hid.
    pub(crate) fn unshadow(&mut self, depth: usize) {
        while self.shadowed.last().is_some_and(|s| s.hidden_at >= depth) {
            let shadow = self.shadowed.pop().expect("checked above");
            if shadow.records.is_empty() {
                self.active_borrows.remove(&shadow.name);
            } else {
                self.active_borrows.insert(shadow.name, shadow.records);
            }
        }
    }

    pub(crate) fn take_shadowed(&mut self) -> Vec<ShadowedBorrows> {
        std::mem::take(&mut self.shadowed)
    }

    pub(crate) fn restore_shadowed(&mut self, shadowed: Vec<ShadowedBorrows>) {
        self.shadowed = shadowed;
    }

    /// Each borrow of a variable that the innermost loop body does not declare. For a name
    /// that the body declares too, `inner_shadow_depth` gives the depth of that declaration, and
    /// the borrows of the variable that it hides count.
    pub(crate) fn outer_borrows_for_depth(
        &self,
        inner_shadow_depth: impl Fn(&str) -> Option<usize>,
    ) -> Vec<(Symbol, BorrowRecord)> {
        let mut out = Vec::new();
        for (base, records) in &self.active_borrows {
            if inner_shadow_depth(base.as_ref()).is_none() {
                for r in records {
                    out.push((base.clone(), r.clone()));
                }
            }
        }
        let mut seen_shadowed: HashSet<Symbol> = HashSet::new();
        for s in &self.shadowed {
            if inner_shadow_depth(s.name.as_ref()) == Some(s.hidden_at)
                && seen_shadowed.insert(s.name.clone())
            {
                for r in &s.records {
                    out.push((s.name.clone(), r.clone()));
                }
            }
        }
        out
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
                let same = |s: &&BorrowRecord| s.same_borrow(r);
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

    /// Mark borrows on `base` added by the current call for `call_target` as inexact (`[*]`).
    /// A call that returns a reference can offset or index inside its argument without recording
    /// that inner offset in the borrow path.
    pub(crate) fn coarsen_new_borrows(
        &mut self,
        base: &str,
        prev: &[BorrowRecord],
        call_target: Option<&str>,
    ) {
        if let Some(list) = self.active_borrows.get_mut(base) {
            for r in list.iter_mut() {
                if !prev.contains(r) && r.borrower_name.as_deref() == call_target {
                    crate::hir::places::push_whole(&mut r.path);
                }
            }
        }
    }

    /// [`Self::added_since`], counting copies: a record that is now in the table twice, and was
    /// once before, was added once.
    pub(crate) fn added_copies_since(
        &self,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) -> Vec<(Symbol, BorrowRecord)> {
        Self::added_copies(before, &self.active_borrows)
    }

    fn added_copies(
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
        after: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) -> Vec<(Symbol, BorrowRecord)> {
        let mut added = Vec::new();
        for (base, list) in after {
            // How many copies of each record `before` has that this loop did not match yet.
            let mut old: HashMap<&BorrowRecord, usize> = HashMap::new();
            for r in before.get(base).into_iter().flatten() {
                *old.entry(r).or_default() += 1;
            }
            for r in list {
                match old.get_mut(r) {
                    Some(copies) if *copies > 0 => *copies -= 1,
                    _ => added.push((base.clone(), r.clone())),
                }
            }
        }
        added
    }

    /// Note `records` as stored by an assignment in the statement being checked.
    pub(crate) fn note_stored(&mut self, records: Vec<(Symbol, BorrowRecord)>) {
        self.stored.extend(records);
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
            let old: HashSet<&BorrowRecord> = before.get(base).into_iter().flatten().collect();
            for r in list.iter().filter(|r| !old.contains(r)) {
                added.push((base.clone(), r.clone()));
            }
        }
        added
    }

    /// Start the next branch of an `if` or a `match` from `before`, the borrows before its first
    /// branch. Answers what the branch just checked left, for [`Self::add_back_branch`] after the
    /// last branch: a borrow that one branch ended still holds on the path through another.
    pub(crate) fn next_branch(
        &mut self,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) -> HashMap<Symbol, Vec<BorrowRecord>> {
        std::mem::replace(&mut self.active_borrows, before.clone())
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

    /// Add back every borrow in `branch` beyond what is in the table now: the borrows one
    /// branch made, joined with the other branches'.
    pub(crate) fn add_back_branch(&mut self, branch: HashMap<Symbol, Vec<BorrowRecord>>) {
        for (base, record) in Self::added_copies(&self.active_borrows, &branch) {
            self.record_again(&base, record);
        }
    }

    /// Add back each of `records` that is not in the table now.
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

    pub(crate) fn end_reassigned_borrows(&mut self, holder: &str, remember: bool) {
        let depth = self
            .shadowed
            .iter()
            .rev()
            .find(|s| s.name.as_ref() == holder)
            .map_or(0, |s| s.hidden_at);
        self.active_borrows.retain(|base, records| {
            records.retain(|r| {
                if r.borrower_name.as_deref() != Some(holder) || r.scope_depth < depth {
                    return true;
                }
                if remember {
                    self.ended_by_assignment.push((base.clone(), r.clone()));
                }
                false
            });
            !records.is_empty()
        });
    }

    /// `holder = v` gives the reference `holder` a new value. Each borrow of what it pointed at
    /// through it, as in `&*holder`, is no longer a borrow of `holder`. The borrower still holds
    /// its own borrow of that place.
    pub(crate) fn end_borrows_through(&mut self, holder: &str, remember: bool) {
        let Some(records) = self.active_borrows.get_mut(holder) else {
            return;
        };
        let (ended, kept): (Vec<_>, Vec<_>) = std::mem::take(records)
            .into_iter()
            .partition(|r| r.through_reference);
        *records = kept;
        if records.is_empty() {
            self.active_borrows.remove(holder);
        }
        if remember {
            self.ended_by_assignment
                .extend(ended.into_iter().map(|r| (holder.into(), r)));
        }
    }

    /// Ends the borrows that `holder` took at or below `depth` since `before`, except any borrow
    /// stored into it. A variable of a number type holds no borrow, so in `let x = q[0].a` the
    /// borrow of `q` ends with the read.
    pub(crate) fn forget_new_borrows_of(
        &mut self,
        holder: &str,
        depth: usize,
        before: &HashMap<Symbol, Vec<BorrowRecord>>,
    ) {
        let mut stored: Vec<(Symbol, BorrowRecord)> = self
            .stored
            .iter()
            .filter(|(_, r)| r.borrower_name.as_deref() == Some(holder))
            .cloned()
            .collect();
        let held: Vec<_> = self
            .added_copies_since(before)
            .into_iter()
            .filter(|(base, r)| {
                if r.borrower_name.as_deref() != Some(holder) || r.scope_depth < depth {
                    return false;
                }
                let same = |(sb, sr): &(Symbol, BorrowRecord)| sb == base && sr.same_borrow(r);
                match stored.iter().position(same) {
                    Some(i) => {
                        stored.swap_remove(i);
                        false
                    }
                    None => true,
                }
            })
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

    /// The method call that holds `record`, a borrow of `base`, for its arguments, with
    /// whether the method takes `&mut self`.
    pub(crate) fn receiver_hold(&self, base: &str, record: &BorrowRecord) -> Option<(&str, bool)> {
        self.receiver_holds
            .iter()
            .rev()
            .find(|(b, r, ..)| b.as_ref() == base && r == record)
            .map(|(_, _, method, is_mut)| (method.as_str(), *is_mut))
    }

    /// Whether an earlier operand of the call or literal at `call` in [`Self::operand_borrows`]
    /// made `record`, a borrow of `base`.
    pub(crate) fn made_by_an_operand_of(
        &self,
        call: Option<usize>,
        base: &str,
        record: &BorrowRecord,
    ) -> bool {
        call.and_then(|k| self.operand_borrows.get(k))
            .is_some_and(|made| made.iter().any(|(b, r)| b.as_ref() == base && r == record))
    }

    /// Whether an operand of a call or a literal that the checker checks now made `record`, a
    /// borrow of `base`. Such a `&mut` waits for its call (A2).
    pub(crate) fn made_by_an_open_operand(&self, base: &str, record: &BorrowRecord) -> bool {
        self.operand_borrows
            .iter()
            .flatten()
            .any(|(b, r)| b.as_ref() == base && r == record)
    }

    /// Each borrow that the value of a `let` holds while the checker checks it.
    pub(crate) fn held_by_pending_lets(&self) -> Vec<(Symbol, BorrowRecord)> {
        if self.pending_lets.is_empty() {
            return Vec::new();
        }
        self.active_borrows
            .iter()
            .flat_map(|(base, records)| records.iter().map(move |r| (base, r)))
            .filter(|(_, r)| self.held_by_pending_let(r))
            .map(|(base, r)| (base.clone(), r.clone()))
            .collect()
    }

    /// Whether `record`, a borrow of `base`, is in [`Self::pointer_arguments`].
    pub(crate) fn is_pointer_argument(&self, base: &str, record: &BorrowRecord) -> bool {
        self.pointer_arguments
            .iter()
            .any(|(b, r)| b.as_ref() == base && r == record)
    }

    /// Drop one copy of `record` from `base`, if `base` still has one.
    pub(crate) fn forget_one_copy_if_present(&mut self, base: &Symbol, record: &BorrowRecord) {
        if let Some(list) = self.active_borrows.get_mut(base) {
            if let Some(at) = list.iter().rposition(|r| r == record) {
                list.remove(at);
            }
            if list.is_empty() {
                self.active_borrows.remove(base);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A block where statement `i` reads the names in `reads[i]`, gives a new value to
    /// `assigns[i]`, and can `break` when `jumps[i]` is true. Statement `i` can `return` when
    /// statement `i + 1` can `break`.
    fn block(reads: &[&[&str]], assigns: &[Option<&str>], jumps: &[bool]) -> BlockUses {
        let mut uses = BlockUses {
            reads: reads
                .iter()
                .map(|names| names.iter().map(|&n| n.into()).collect())
                .collect(),
            assigns: assigns.iter().map(|a| a.map(Into::into)).collect(),
            breaks: jumps.to_vec(),
            continues: vec![false; jumps.len()],
            returns: (0..jumps.len())
                .map(|i| jumps.get(i + 1) == Some(&true))
                .collect(),
            ..Default::default()
        };
        uses.index();
        uses
    }

    /// The answer of `next_use` from a scan of every statement in `range`.
    fn next_use_by_scan(uses: &BlockUses, name: &str, range: std::ops::Range<usize>) -> NextUse {
        for i in range {
            if uses.reads[i].contains(name) {
                return NextUse::Read;
            }
            if uses.assigns[i].as_deref() == Some(name) {
                return NextUse::NewValue(i);
            }
        }
        NextUse::Neither
    }

    /// Checks `next_use` and `jumps_in` against a scan for every range in `uses`.
    fn agrees_with_a_scan(uses: &BlockUses) {
        let len = uses.reads.len();
        for start in 0..=len {
            for end in 0..=len {
                for name in ["r", "x", "unused"] {
                    if start <= end {
                        assert!(
                            uses.next_use(name, start..end)
                                == next_use_by_scan(uses, name, start..end),
                            "next_use({name}, {start}..{end})"
                        );
                    }
                }
                if end < len {
                    let scan = (start..=end).any(|i| uses.breaks[i] || uses.continues[i]);
                    assert_eq!(
                        uses.jumps_in(start..=end),
                        scan,
                        "jumps_in({start}..={end})"
                    );
                    let scan = (start..=end).any(|i| uses.returns[i]);
                    assert_eq!(
                        uses.returns_in(start..=end),
                        scan,
                        "returns_in({start}..={end})"
                    );
                }
            }
        }
    }

    #[test]
    fn next_use_and_jumps_in_agree_with_a_scan_of_the_block() {
        // Statement 1 reads `r` and gives it a new value, so the read comes first.
        agrees_with_a_scan(&block(
            &[&["x"], &["r"], &[], &["x", "r"], &[], &["r"]],
            &[Some("r"), Some("r"), Some("x"), None, Some("r"), None],
            &[true, false, false, true, false, true],
        ));
        // No statement can jump, and none reads or assigns `r`.
        agrees_with_a_scan(&block(&[&["x"], &[]], &[None, Some("x")], &[false, false]));
        // An empty block.
        agrees_with_a_scan(&block(&[], &[], &[]));
        // Blocks made from a fixed sequence of numbers, so each run checks the same blocks.
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            (seed >> 16) % 4
        };
        for _ in 0..50 {
            let len = 9;
            let names: Vec<&[&str]> = (0..len)
                .map(|_| match next() {
                    0 => &[][..],
                    1 => &["r"][..],
                    2 => &["x"][..],
                    _ => &["r", "x"][..],
                })
                .collect();
            let assigns: Vec<Option<&str>> = (0..len)
                .map(|_| match next() {
                    0 => Some("r"),
                    1 => Some("x"),
                    _ => None,
                })
                .collect();
            let jumps: Vec<bool> = (0..len).map(|_| next() == 0).collect();
            agrees_with_a_scan(&block(&names, &assigns, &jumps));
        }
    }

    #[test]
    fn queries_on_a_long_block_with_one_late_read() {
        // `r = &x` at statement 0, then reads of `x`, then one read of `r` at the end. The
        // checker asks whether `r` is used later at each read of `x`. A scan of the block for
        // each query makes this quadratic in the length of the block.
        let len = 20_000;
        let mut reads: Vec<&[&str]> = vec![&["x"]; len];
        reads[len - 1] = &["r"];
        let mut assigns = vec![None; len];
        assigns[0] = Some("r");
        let mut jumps = vec![false; len];
        jumps[len / 2] = true;
        let uses = block(&reads, &assigns, &jumps);
        for i in 1..len - 1 {
            assert!(uses.next_use("r", i..len) == NextUse::Read, "{i}");
            assert!(uses.next_use("r", 0..i) == NextUse::NewValue(0), "{i}");
            assert_eq!(uses.jumps_in(i..=len - 1), i <= len / 2, "{i}");
        }
    }
}
