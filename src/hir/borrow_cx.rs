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
use std::rc::Rc;

/// A variable identified by its name and 1-based lexical scope depth.
pub(crate) type BorrowKey = (Symbol, usize);

/// The variable that holds borrows created by the current initializer or right-hand side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BorrowTarget {
    /// Name of the target variable.
    pub(crate) name: String,
    /// 1-based lexical scope depth of the target variable.
    pub(crate) depth: usize,
    /// Whether this target is a `let` binding whose initializer is still being checked.
    pub(crate) is_let: bool,
}

/// Where a block binds a variable of a given name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeclSite {
    /// Bound before statement 0, such as a `for` loop variable or `match` pattern binding.
    BeforeBlock,
    /// Declared by the `let` statement at this index.
    AtStmt(usize),
}

/// Whether a liveness frame belongs to a lexical scope or a branch header.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum BlockScope {
    /// Uses kept live while checking an `if` condition or `match` scrutinee.
    #[default]
    BranchHead,
    /// A lexical block at this 1-based scope depth.
    Lexical(usize),
}

/// The active borrow table plus the NLL liveness that keeps it honest, and the rest of the frontend's
/// borrow/move-checking state (moves, reference provenance, current parameters). See the module docs.
#[derive(Clone)]
pub(crate) struct BorrowCx {
    /// `(variable, scope_depth) -> its borrow records`. **Private**: readable for a conflict check
    /// only via [`Self::live_borrows`], which sweeps dead borrows before returning.
    active_borrows: HashMap<BorrowKey, Vec<BorrowRecord>>,
    /// The borrow table from before each expression statement around this point, innermost
    /// last. The end of each statement puts its table back.
    pub(crate) before_statements: Vec<HashMap<BorrowKey, Vec<BorrowRecord>>>,
    /// What each open block names and declares (NLL). The innermost block is `.last()`.
    block_liveness: Vec<Rc<BlockUses>>,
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
    /// The moves at each `break` and `continue` of the loops being checked, innermost last.
    pub(crate) loop_exits: Vec<LoopExits>,
    /// The log of each loop body being checked, innermost last. See `check/loop_borrows.rs`.
    pub(crate) loop_logs: Vec<crate::hir::check::loop_borrows::LoopBorrowLog>,
    /// How many of `loop_exits` are around the closure being checked. A `break` or `continue`
    /// in the closure needs a loop inside the closure.
    pub(crate) loops_outside_the_closure: usize,
    /// Every borrower each variable has had in the function, kept after the borrow ends: a
    /// drop point is after the last use of all of them.
    borrowers_ever: HashMap<String, HashSet<String>>,
    /// Where each owned tensor is dropped. See `check/drops.rs`.
    pub(crate) drops: crate::hir::check::drops::DropFrames,
    /// The borrows that an assignment stored in its holder during the statement being checked,
    /// `w.r = a.get_ref(0)` inside a call's argument. A call whose result goes to another part of
    /// that holder, `w.n = f(..)`, keeps them.
    stored: Vec<(BorrowKey, BorrowRecord)>,
    /// The tasks that have started and that nothing has joined yet. A task holds its borrows
    /// until then, also where no statement names it. See `check/tasks.rs`.
    running_tasks: HashSet<String>,
    /// The reference parameters (name and 1-based scope depth) through which a call stored a
    /// borrow. The caller can read the stored reference after the function returns, so their
    /// borrows never end. Reset per function.
    pub(crate) held_until_return: HashSet<BorrowKey>,
    /// The borrows that `r = v` ended, because `r` took a new value. Reset per function.
    pub(crate) ended_by_assignment: Vec<(BorrowKey, BorrowRecord)>,
    /// What each view variable (`let r = q[i]`, keyed by name and 1-based scope depth) borrows.
    /// Reset per function.
    pub(crate) views: HashMap<BorrowKey, crate::hir::check::views::View>,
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
#[derive(Default, Clone)]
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
    /// Each variable the block declares and where its binding starts.
    pub(crate) decl_at: HashMap<Symbol, DeclSite>,
    /// For a variable declared in this block, the last statement before its declaration that names
    /// the outer variable of the same name.
    pub(crate) last_use_before_decl: HashMap<Symbol, usize>,
    /// Lexical scope depth of this block, or `BranchHead` for an `if` condition or `match` value.
    pub(crate) scope: BlockScope,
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
}

/// What a loop's `break`s carry out of it and its `continue`s carry into its next pass: the
/// moved marks, joined over every such statement.
#[derive(Default, Clone)]
pub(crate) struct LoopExits {
    pub(crate) at_break: Option<Vec<HashSet<String>>>,
    /// The borrows at each `break` that a variable from before the loop holds. They reach the
    /// code after the loop, even when the rest of the body ends them.
    pub(crate) borrows_at_break: Vec<(BorrowKey, BorrowRecord)>,
    /// The same at each `continue`. The next pass of the loop starts with them.
    pub(crate) borrows_at_continue: Vec<(BorrowKey, BorrowRecord)>,
    /// The count of scopes outside the loop.
    pub(crate) outer_depth: usize,
    pub(crate) at_continue: Option<Vec<HashSet<String>>>,
    /// What the function changed before the loop. While the loop is checked, `changed_vars`
    /// holds only what the loop changes.
    pub(crate) changed_before: HashSet<String>,
    /// The count of passes when it is known at compile time: a `for` over a constant range.
    pub(crate) passes: Option<u64>,
    /// `placement_order` when the loop starts. A task that a pass starts runs during the later
    /// passes too.
    pub(crate) order: usize,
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
            loop_logs: Vec::new(),
            loops_outside_the_closure: 0,
            views: HashMap::new(),
            foreign_views: HashMap::new(),
            const_views: HashSet::new(),
            view_owners_by_let: HashMap::new(),
            held_by_calls: Vec::new(),
            used_later_by_calls: Vec::new(),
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

    /// Whether `name` at `holder_depth` stays borrowed until the enclosing function returns.
    pub(crate) fn is_held_until_return(&self, name: &str, holder_depth: usize) -> bool {
        self.held_until_return
            .contains(&(name.into(), holder_depth))
    }

    /// Whether `name` (declared at 1-based scope depth `holder_depth`) is still used after the
    /// statement being checked. The NLL predicate the dead-borrow sweep turns on.
    ///
    /// The search starts at the block for `holder_depth` and walks inward. Once an inner block
    /// declares its own variable of the same name before the current statement, deeper blocks name
    /// that inner variable, so the search stops there. A loop body that names the outer variable
    /// before declaring its own answers yes because the next pass reads it.
    pub(crate) fn is_variable_used_after(&self, name: &str, holder_depth: usize) -> bool {
        if self.is_running_task(name)
            || self.is_held_until_return(name, holder_depth)
            || self.drops.drop_reads_borrows(name)
        {
            return true;
        }
        self.used_after_in(name, holder_depth, self.block_liveness.len())
    }

    /// [`Self::is_variable_used_after`], asking only the outermost `blocks` blocks.
    fn used_after_in(&self, name: &str, holder_depth: usize, blocks: usize) -> bool {
        // Find the innermost block whose scope depth is `holder_depth`, or the first block inside it.
        let mut start = blocks;
        while start > 0 {
            match self.block_liveness[start - 1].scope {
                BlockScope::Lexical(d) if d == holder_depth => {
                    start -= 1;
                    break;
                }
                BlockScope::Lexical(d) if d < holder_depth => break,
                _ => start -= 1,
            }
        }
        for (block, &current_idx) in self.block_liveness[start..blocks]
            .iter()
            .zip(&self.current_stmt_idx[start..blocks])
        {
            match block.scope {
                BlockScope::Lexical(d) if d == holder_depth => {
                    if block.last_use.get(name).is_some_and(|&u| u > current_idx) {
                        return true;
                    }
                }
                BlockScope::Lexical(_) => {
                    if let Some(&decl) = block.decl_at.get(name) {
                        let before_decl = block.last_use_before_decl.get(name);
                        if before_decl.is_some_and(|&u| u > current_idx)
                            || (block.is_loop && before_decl.is_some())
                        {
                            return true;
                        }
                        if matches!(decl, DeclSite::BeforeBlock)
                            || matches!(decl, DeclSite::AtStmt(i) if current_idx > i)
                        {
                            break;
                        }
                    } else {
                        let last_use = block.last_use.get(name);
                        if last_use.is_some_and(|&u| u > current_idx)
                            || (block.is_loop && last_use.is_some())
                        {
                            return true;
                        }
                    }
                }
                BlockScope::BranchHead => {
                    if block.last_use.get(name).is_some_and(|&u| u > current_idx) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Whether the borrow that the previous pass of the loop with body block `root` left in
    /// `name` (declared at 1-based scope depth `holder_depth`) may still be read. It is, unless
    /// `name` gets a new value before any read: later in this pass, or in the next pass before
    /// the statement being checked. A statement that reads `name` anywhere counts as a read, so a
    /// branch is never missed. A `break` or a `continue` before the new value skips it, so the
    /// code that the jump goes to counts too.
    fn carried_borrow_live(&self, name: &str, holder_depth: usize, root: usize) -> bool {
        if self.is_running_task(name)
            || self.is_held_until_return(name, holder_depth)
            || self.drops.drop_reads_borrows(name)
        {
            return true;
        }
        self.carried_borrow_read_after(
            name,
            holder_depth,
            root,
            self.block_liveness.len() - 1,
            false,
        )
    }

    /// [`Self::carried_borrow_live`] for the code that runs after the statement being checked
    /// of block `from`. With `left_by_break`, that statement is a loop that a `break` left, so
    /// the reads in that loop do not count.
    fn carried_borrow_read_after(
        &self,
        name: &str,
        holder_depth: usize,
        root: usize,
        from: usize,
        left_by_break: bool,
    ) -> bool {
        // First enclosing block in `root..=from` that has already shadowed `name` before its
        // current statement. Deeper blocks cannot read or reassign the outer `name`, though their
        // `break` and `continue` statements still jump to outer loops where it is visible.
        let mut first_shadow = None;
        for b in root..=from {
            let block = &self.block_liveness[b];
            let at = self.current_stmt_idx[b];
            if matches!(block.scope, BlockScope::Lexical(d) if d > holder_depth) {
                if let Some(&decl) = block.decl_at.get(name) {
                    if matches!(decl, DeclSite::BeforeBlock)
                        || matches!(decl, DeclSite::AtStmt(i) if at > i)
                    {
                        first_shadow = Some(b);
                        break;
                    }
                }
            }
        }
        // The walk came out of the condition of an `if` or the value of a `match`. Its branches
        // run after it, so a jump in the statement being checked of the next block counts.
        let mut in_head = false;
        // This pass, from the statement being checked out to the end of the loop body.
        for b in (root..=from).rev() {
            let block = &self.block_liveness[b];
            let at = self.current_stmt_idx[b];
            let shadowed_outside = first_shadow.is_some_and(|s| b > s);
            let local_decl = if !shadowed_outside
                && matches!(block.scope, BlockScope::Lexical(d) if d > holder_depth)
            {
                block.decl_at.get(name).copied()
            } else {
                None
            };
            if matches!(local_decl, Some(DeclSite::BeforeBlock))
                && block.is_loop
                && block.last_use_before_decl.contains_key(name)
            {
                return true;
            }
            if block.reads.is_empty() {
                // No statements of its own, such as the head of an `if`: only what it names.
                if !shadowed_outside
                    && local_decl.is_none()
                    && block.last_use.get(name).is_some_and(|&u| u >= at)
                {
                    return true;
                }
                in_head = true;
            } else {
                let in_the_loop_that_ended = left_by_break && b == from;
                let outer_reads_until = if shadowed_outside {
                    None
                } else {
                    match local_decl {
                        Some(DeclSite::BeforeBlock) => None,
                        Some(DeclSite::AtStmt(decl_idx)) if at > decl_idx => None,
                        Some(DeclSite::AtStmt(decl_idx)) => Some(decl_idx),
                        None => Some(block.reads.len()),
                    }
                };
                if !in_the_loop_that_ended
                    && outer_reads_until.is_some_and(|lim| at <= lim)
                    && block.reads.get(at).is_some_and(|r| r.contains(name))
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
                    if i > at
                        && outer_reads_until.is_some_and(|lim| i <= lim)
                        && block.reads[i].contains(name)
                    {
                        return true;
                    }
                    let breaks = block.breaks[i] && !std::mem::replace(&mut saw_break, true);
                    let continues =
                        block.continues[i] && !std::mem::replace(&mut saw_continue, true);
                    if self.carried_borrow_read_after_jump(
                        name,
                        holder_depth,
                        root,
                        b,
                        breaks,
                        continues,
                    ) {
                        return true;
                    }
                    if i > at
                        && outer_reads_until.is_some_and(|lim| i < lim)
                        && block.assigns[i].as_deref() == Some(name)
                    {
                        return false;
                    }
                }
            }
        }
        self.carried_borrow_read_after_pass(name, holder_depth, root)
    }

    /// Whether a `break` (with `breaks`) or a `continue` (with `continues`) in a statement of
    /// block `b` goes to code that may read the borrow that `name` at `holder_depth` holds.
    fn carried_borrow_read_after_jump(
        &self,
        name: &str,
        holder_depth: usize,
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
            (breaks && self.used_after_in(name, holder_depth, root))
                || (continues && self.carried_borrow_read_after_pass(name, holder_depth, root))
        } else {
            // The inner loop is the statement being checked of the block around its body. A
            // `break` goes to the code after that statement, and a `continue` runs it again.
            (breaks && self.carried_borrow_read_after(name, holder_depth, root, body - 1, true))
                || (continues
                    && self.carried_borrow_read_after(name, holder_depth, root, body - 1, false))
        }
    }

    /// Whether code that runs after the end of a pass of the loop `root` may read the borrow
    /// that `name` at `holder_depth` holds.
    fn carried_borrow_read_after_pass(&self, name: &str, holder_depth: usize, root: usize) -> bool {
        // The loop may end here, and code after it read the borrow.
        if self.used_after_in(name, holder_depth, root) {
            return true;
        }
        // The next pass up to the current statement, stopping at any shadowing declaration in `root`.
        let root_block = &self.block_liveness[root];
        let at = self.current_stmt_idx[root];
        if matches!(root_block.scope, BlockScope::Lexical(d) if d > holder_depth) {
            if let Some(&decl) = root_block.decl_at.get(name) {
                return match decl {
                    DeclSite::BeforeBlock => root_block.last_use_before_decl.contains_key(name),
                    DeclSite::AtStmt(decl_idx) => {
                        let end = at.min(decl_idx);
                        for i in 0..=end {
                            if root_block.reads.get(i).is_some_and(|r| r.contains(name)) {
                                return true;
                            }
                            if i < decl_idx
                                && root_block
                                    .assigns
                                    .get(i)
                                    .is_some_and(|a| a.as_deref() == Some(name))
                            {
                                return false;
                            }
                        }
                        false
                    }
                };
            }
        }
        for i in 0..=at {
            if root_block.reads.get(i).is_some_and(|r| r.contains(name)) {
                return true;
            }
            if root_block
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
    pub(crate) fn live_borrows(&mut self, base: &str, base_depth: usize) -> &[BorrowRecord] {
        let key: BorrowKey = (base.into(), base_depth);
        self.sweep(&key);
        self.active_borrows
            .get(&key)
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

    /// NLL dead-borrow cleanup for `key`. Private -- folded into `live_borrows` so it is never skipped.
    fn sweep(&mut self, key: &BorrowKey) {
        let Some(borrows) = self.active_borrows.get(key) else {
            return;
        };
        let dead: Vec<bool> = borrows
            .iter()
            .map(|b| match (&b.borrower_name, b.carried_from) {
                (Some(borrower), _) if self.used_later_in_a_call(borrower) => false,
                (Some(borrower), Some(root)) => {
                    !self.carried_borrow_live(borrower, b.scope_depth, root)
                }
                (Some(borrower), None) => !self.is_variable_used_after(borrower, b.scope_depth),
                (None, _) => false,
            })
            .collect();
        if !dead.contains(&true) {
            return;
        }
        let mut dead = dead.into_iter();
        if let Some(borrows) = self.active_borrows.get_mut(key) {
            borrows.retain(|_| !dead.next().unwrap_or(false));
        }
    }

    /// Each variable `(name, scope_depth)` that `borrower` at `depth` holds a borrow of, with the
    /// path inside it: what `rq` points at after `let rq = &q.f`.
    pub(crate) fn borrowed_by(
        &self,
        borrower: &str,
        depth: usize,
    ) -> Vec<(String, usize, Vec<String>)> {
        self.borrowed_by_with_mutability(borrower, depth)
            .into_iter()
            .map(|(base, base_depth, path, _)| (base, base_depth, path))
            .collect()
    }

    /// [`Self::borrowed_by`], with whether each borrow is a `&mut` one.
    pub(crate) fn borrowed_by_with_mutability(
        &self,
        borrower: &str,
        depth: usize,
    ) -> Vec<(String, usize, Vec<String>, bool)> {
        let mut found = Vec::new();
        for ((base, base_depth), records) in &self.active_borrows {
            for r in records {
                if r.borrower_name.as_deref() == Some(borrower) && r.scope_depth == depth {
                    found.push((base.to_string(), *base_depth, r.path.clone(), r.is_mut));
                }
            }
        }
        found.sort();
        found
    }

    /// Each variable `(name, scope_depth)` that `borrower` at `depth` holds a `&mut` borrow of:
    /// `h` after `let r = &mut h`. After `r = &mut a` in one branch of an `if` and `r = &mut b`
    /// in the other, both `a` and `b`.
    pub(crate) fn mut_borrowed_by(&self, borrower: &str, depth: usize) -> Vec<(String, usize)> {
        let mut found: Vec<(String, usize)> = self
            .active_borrows
            .iter()
            .filter(|(_, records)| {
                records.iter().any(|r| {
                    r.is_mut
                        && r.borrower_name.as_deref() == Some(borrower)
                        && r.scope_depth == depth
                })
            })
            .map(|((base, base_depth), _)| (base.to_string(), *base_depth))
            .collect();
        found.sort();
        found
    }

    /// Ends every borrow that `holder` at `depth` holds, also in the tables that the statements
    /// around this point put back when they end: the wait of a copy token, which ends the copy.
    pub(crate) fn forget_borrows_of(&mut self, holder: &str, depth: usize) {
        let held =
            |r: &BorrowRecord| r.borrower_name.as_deref() == Some(holder) && r.scope_depth == depth;
        for table in std::iter::once(&mut self.active_borrows).chain(&mut self.before_statements) {
            for list in table.values_mut() {
                list.retain(|r| !held(r));
            }
            table.retain(|_, list| !list.is_empty());
        }
    }

    /// Ends one borrow of `base` at `base_depth` that no variable holds: the borrow of a closure
    /// literal whose call ended.
    pub(crate) fn forget_unheld_borrow(&mut self, base: &str, base_depth: usize, is_mut: bool) {
        let key: BorrowKey = (base.into(), base_depth);
        let list = self.active_borrows.get_mut(&key);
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
    pub(crate) fn copy_borrows(
        &mut self,
        from: &str,
        from_depth: usize,
        to: &str,
        to_depth: usize,
    ) {
        if from == to && from_depth == to_depth {
            return;
        }
        for ((base, base_depth), records) in &mut self.active_borrows {
            // A variable does not hold a borrow of itself.
            if base.as_ref() == to && *base_depth == to_depth {
                continue;
            }
            let mut copies: Vec<BorrowRecord> = Vec::new();
            for r in records
                .iter()
                .filter(|r| r.borrower_name.as_deref() == Some(from) && r.scope_depth == from_depth)
            {
                let copy = BorrowRecord {
                    borrower_name: Some(to.to_string()),
                    scope_depth: to_depth,
                    ..r.clone()
                };
                if !records.contains(&copy) && !copies.contains(&copy) {
                    copies.push(copy);
                }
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

    /// `to` may point where anything that `from` reaches points: `to` holds every borrow that
    /// `from` holds, and every borrow that a variable `from` borrows holds, and so on. After
    /// `let x = it.next()`, `x` holds the borrow of the vector that `it` holds.
    pub(crate) fn copy_borrows_through(
        &mut self,
        from: &str,
        from_depth: usize,
        to: &str,
        to_depth: usize,
    ) -> Vec<(String, usize)> {
        let mut reached: Vec<(String, usize)> = Vec::new();
        let mut pending = vec![(from.to_string(), from_depth)];
        while let Some((var, depth)) = pending.pop() {
            if (var == to && depth == to_depth)
                || reached.iter().any(|(v, d)| *v == var && *d == depth)
            {
                continue;
            }
            for ((base, base_depth), records) in &self.active_borrows {
                if records.iter().any(|r| {
                    r.borrower_name.as_deref() == Some(var.as_str()) && r.scope_depth == depth
                }) {
                    pending.push((base.to_string(), *base_depth));
                }
            }
            reached.push((var, depth));
        }
        let held_by_reached = |r: &BorrowRecord| {
            r.borrower_name
                .as_deref()
                .is_some_and(|b| reached.iter().any(|(v, d)| v == b && r.scope_depth == *d))
        };
        for ((base, base_depth), records) in &mut self.active_borrows {
            if base.as_ref() == to && *base_depth == to_depth {
                continue;
            }
            // Two variables `from` reaches can hold one borrow. `to` gets one copy of it.
            let mut copies: Vec<BorrowRecord> = Vec::new();
            for r in records.iter().filter(|r| held_by_reached(r)) {
                let same = |c: &BorrowRecord| {
                    c.borrower_name.as_deref() == Some(to)
                        && c.scope_depth == to_depth
                        && c.is_mut == r.is_mut
                        && c.path == r.path
                };
                if !records.iter().any(same) && !copies.iter().any(same) {
                    copies.push(BorrowRecord {
                        borrower_name: Some(to.to_string()),
                        scope_depth: to_depth,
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
            if reached.iter().any(|(v, _)| borrowers.contains(v)) {
                borrowers.insert(to.to_string());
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

    /// Whether `borrower` at `depth` holds a borrow of `base` at `base_depth` now.
    pub(crate) fn holds_borrow(
        &self,
        base: &str,
        base_depth: usize,
        borrower: &str,
        depth: usize,
    ) -> bool {
        self.active_borrows
            .get(&(base.into(), base_depth))
            .is_some_and(|records| {
                records
                    .iter()
                    .any(|r| r.borrower_name.as_deref() == Some(borrower) && r.scope_depth == depth)
            })
    }

    /// Record a new borrow of `base` at `base_depth`.
    pub(crate) fn record(&mut self, base: &str, base_depth: usize, record: BorrowRecord) {
        if let Some(b) = &record.borrower_name {
            self.drops.note_given(base, b);
        }
        self.record_again(base, base_depth, record);
    }

    /// Put back a borrow of `base` at `base_depth` that an earlier statement or a branch made. It
    /// is not a new borrow: the code that made it is checked, and the names in it can mean other
    /// variables by now.
    pub(crate) fn record_again(&mut self, base: &str, base_depth: usize, record: BorrowRecord) {
        if let Some(b) = &record.borrower_name {
            self.borrowers_ever
                .entry(base.to_string())
                .or_default()
                .insert(b.clone());
        }
        self.active_borrows
            .entry((base.into(), base_depth))
            .or_default()
            .push(record);
    }

    /// Lexical-lifetime cleanup at scope exit: drop every borrowed variable declared at `depth`
    /// or deeper, and every borrow record whose holder (or unheld borrow) belongs to a scope at
    /// `depth` or deeper, except running tasks.
    pub(crate) fn retain_scope(&mut self, depth: usize) {
        let running = &self.running_tasks;
        self.active_borrows.retain(|(_, base_depth), borrows| {
            if *base_depth >= depth {
                return false;
            }
            borrows.retain(|b| {
                b.scope_depth < depth
                    || b.borrower_name.as_deref().is_some_and(|n| {
                        let task = n.split_once('/').map_or(n, |(task, _)| task);
                        running.contains(task)
                    })
            });
            !borrows.is_empty()
        });
        self.views.retain(|(_, view_depth), _| *view_depth < depth);
    }

    /// Drop every borrow of `(name, depth)` when a new declaration in the same scope replaces it.
    pub(crate) fn drop_redeclared_in_same_scope(&mut self, name: &str, depth: usize) {
        self.active_borrows.remove(&(name.into(), depth));
    }

    /// Take and clear the block-liveness stack while checking an instantiated callee.
    pub(crate) fn take_liveness(&mut self) -> (Vec<Rc<BlockUses>>, Vec<usize>) {
        (
            std::mem::take(&mut self.block_liveness),
            std::mem::take(&mut self.current_stmt_idx),
        )
    }

    /// Reinstate the caller's block-liveness stack after checking an instantiated callee.
    pub(crate) fn restore_liveness(&mut self, saved: (Vec<Rc<BlockUses>>, Vec<usize>)) {
        self.block_liveness = saved.0;
        self.current_stmt_idx = saved.1;
    }

    /// Each borrow of a variable declared at or outside `outer_depth` whose holder is also
    /// declared at or outside `outer_depth`.
    pub(crate) fn outer_borrows_at_depth(
        &self,
        outer_depth: usize,
    ) -> Vec<(BorrowKey, BorrowRecord)> {
        let mut out = Vec::new();
        for ((base, base_depth), records) in &self.active_borrows {
            if *base_depth <= outer_depth {
                for r in records {
                    if r.borrower_name.is_some() && r.scope_depth <= outer_depth {
                        out.push(((base.clone(), *base_depth), r.clone()));
                    }
                }
            }
        }
        out
    }

    /// Clone the whole borrow table (a speculative/expression check restores it afterwards).
    pub(crate) fn snapshot(&self) -> HashMap<BorrowKey, Vec<BorrowRecord>> {
        self.active_borrows.clone()
    }

    /// Take (and clear) the whole table — isolates a callee's borrows from the caller's (#268), the
    /// caller restoring afterwards.
    pub(crate) fn take(&mut self) -> HashMap<BorrowKey, Vec<BorrowRecord>> {
        std::mem::take(&mut self.active_borrows)
    }

    /// The borrows with no variable to hold them that are in the table now and not in
    /// `before`: each variable, with its scope depth and path in it.
    pub(crate) fn temporaries_since(
        &self,
        before: &HashMap<BorrowKey, Vec<BorrowRecord>>,
    ) -> Vec<(Symbol, usize, Vec<String>)> {
        let mut found = Vec::new();
        for ((base, base_depth), records) in &self.active_borrows {
            let old = before.get(&(base.clone(), *base_depth));
            for r in records {
                if r.borrower_name.is_none() && !old.is_some_and(|old| old.contains(r)) {
                    found.push((base.clone(), *base_depth, r.path.clone()));
                }
            }
        }
        found
    }

    /// Reinstate a table previously produced by [`Self::snapshot`] or [`Self::take`].
    pub(crate) fn restore(&mut self, table: HashMap<BorrowKey, Vec<BorrowRecord>>) {
        self.active_borrows = table;
    }

    /// Clone just `base`'s pre-call records at `base_depth` so call reborrow checking can revert
    /// non-deriving arguments selectively.
    pub(crate) fn snapshot_base(&self, base: &str, base_depth: usize) -> Option<Vec<BorrowRecord>> {
        self.active_borrows.get(&(base.into(), base_depth)).cloned()
    }

    /// Selective revert for a non-deriving call argument: keep only the records present *before* the
    /// call (`prev`), dropping the ones this call added, and remove the entry entirely if now empty.
    /// Restoring the raw snapshot instead would resurrect borrows the argument loop legitimately
    /// NLL-released. A record held by a variable other than `call_target`, the variable the call's
    /// result goes to, stays: an argument such as `if c { s = &x; 0 } else { 0 }` made it for `s`.
    pub(crate) fn retain_present(
        &mut self,
        base: &str,
        base_depth: usize,
        prev: &[BorrowRecord],
        call_target: Option<&BorrowTarget>,
    ) {
        let key: BorrowKey = (base.into(), base_depth);
        let mut stored: Vec<&BorrowRecord> = self
            .stored
            .iter()
            .filter(|(k, _)| *k == key)
            .map(|(_, s)| s)
            .collect();
        if let Some(list) = self.active_borrows.get_mut(&key) {
            list.retain(|r| {
                let is_call_target = call_target.is_some_and(|t| {
                    r.borrower_name.as_deref() == Some(t.name.as_str()) && r.scope_depth == t.depth
                });
                if prev.contains(r) || (r.borrower_name.is_some() && !is_call_target) {
                    return true;
                }
                let same = |s: &&BorrowRecord| {
                    s.borrower_name == r.borrower_name
                        && s.scope_depth == r.scope_depth
                        && s.path == r.path
                        && s.is_mut == r.is_mut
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
                self.active_borrows.remove(&key);
            }
        }
    }

    /// [`Self::added_since`], counting copies: a record that is now in the table twice, and was
    /// once before, was added once.
    pub(crate) fn added_copies_since(
        &self,
        before: &HashMap<BorrowKey, Vec<BorrowRecord>>,
    ) -> Vec<(BorrowKey, BorrowRecord)> {
        let mut added = Vec::new();
        for (base, list) in &self.active_borrows {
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
    pub(crate) fn note_stored(&mut self, records: Vec<(BorrowKey, BorrowRecord)>) {
        self.stored.extend(records);
    }

    /// The statement ends, and with it what [`Self::note_stored`] noted.
    pub(crate) fn clear_stored(&mut self) {
        self.stored.clear();
    }

    /// The records added since `before`, a [`Self::snapshot`].
    pub(crate) fn added_since(
        &self,
        before: &HashMap<BorrowKey, Vec<BorrowRecord>>,
    ) -> Vec<(BorrowKey, BorrowRecord)> {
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
    /// branch. Answers what the branch just checked left, for [`Self::add_back`] after the last
    /// branch: a borrow that one branch ended still holds on the path through another.
    pub(crate) fn next_branch(
        &mut self,
        before: &HashMap<BorrowKey, Vec<BorrowRecord>>,
    ) -> Vec<(BorrowKey, BorrowRecord)> {
        std::mem::replace(&mut self.active_borrows, before.clone())
            .into_iter()
            .flat_map(|(base, list)| list.into_iter().map(move |r| (base.clone(), r)))
            .collect()
    }

    /// Turn each of `records` into a shared borrow, and answer the shared ones: a mutable borrow
    /// that is only reserved for now, so the place can still be read but not borrowed mutably
    /// again (Rust's two-phase borrow).
    pub(crate) fn reserve(
        &mut self,
        records: &[(BorrowKey, BorrowRecord)],
    ) -> Vec<(BorrowKey, BorrowRecord)> {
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
    pub(crate) fn add_back(&mut self, records: Vec<(BorrowKey, BorrowRecord)>) {
        for ((base, base_depth), record) in records {
            let present = self
                .active_borrows
                .get(&(base.clone(), base_depth))
                .is_some_and(|list| list.contains(&record));
            if !present {
                self.record_again(&base, base_depth, record);
            }
        }
    }

    /// `table` without each borrow that an assignment ended and that is not in the table now:
    /// `r = &mut b` in both branches of an `if` ends the borrow `r` held before the `if`.
    pub(crate) fn without_ended_by_assignment(
        &self,
        mut table: HashMap<BorrowKey, Vec<BorrowRecord>>,
    ) -> HashMap<BorrowKey, Vec<BorrowRecord>> {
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
        holder_depth: usize,
        before: &HashMap<BorrowKey, Vec<BorrowRecord>>,
    ) {
        let held: Vec<_> = self
            .added_copies_since(before)
            .into_iter()
            .filter(|(_, r)| {
                r.borrower_name.as_deref() == Some(holder) && r.scope_depth == holder_depth
            })
            .collect();
        self.forget_one_copy_each(held);
    }

    /// Drop one copy of each of `records`, as [`Self::added_copies_since`] returned them.
    pub(crate) fn forget_one_copy_each(&mut self, records: Vec<(BorrowKey, BorrowRecord)>) {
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

    pub(crate) fn forget(&mut self, records: &[(BorrowKey, BorrowRecord)]) {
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
