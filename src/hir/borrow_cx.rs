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

/// One variable: its name and the depth of the scope that declares it, `scopes.len()` when it
/// was declared. Two variables of one name in nested blocks have different keys. Depth 0 is a
/// name that no scope declares.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct BorrowKey {
    pub(crate) name: Symbol,
    pub(crate) scope_depth: usize,
}

impl BorrowKey {
    pub(crate) fn new(name: impl Into<Symbol>, scope_depth: usize) -> Self {
        Self {
            name: name.into(),
            scope_depth,
        }
    }
}

/// Each borrowed variable, with the records of its borrows.
pub(crate) type BorrowTable = HashMap<BorrowKey, Vec<BorrowRecord>>;

/// The name of the holder that takes the value of a branch of an `if` or a `match`, or of an
/// `unsafe` block, while the block is checked. No program can write this name.
pub(crate) const BLOCK_VALUE: &str = "$block_value";

/// One borrow that the value of an `if`, a `match` or an `unsafe` block takes out of it.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct ExprBorrow {
    pub(crate) base: BorrowKey,
    pub(crate) path: Vec<String>,
    pub(crate) is_mut: bool,
    pub(crate) carried_from: Option<usize>,
    pub(crate) through_reference: bool,
}

/// The borrows that the value of an `if`, a `match` or an `unsafe` block takes out of it. The
/// code that takes the value gives them to its holder.
#[derive(Clone, Default)]
pub(crate) struct ExprBorrows {
    pub(crate) borrows: Vec<ExprBorrow>,
    /// The variables that the value copied its borrows from, for the logs of the loops.
    pub(crate) loop_sources: Vec<BorrowKey>,
}

/// The active borrow table plus the NLL liveness that keeps it honest, and the rest of the frontend's
/// borrow/move-checking state (moves, reference provenance, current parameters). See the module docs.
#[derive(Clone)]
pub(crate) struct BorrowCx {
    /// `variable -> its borrow records`. **Private**: readable for a conflict check only via
    /// [`Self::live_borrows`], which sweeps dead borrows before returning.
    active_borrows: BorrowTable,
    /// The borrow table from before each expression statement around this point, innermost
    /// last. The end of each statement puts its table back.
    pub(crate) before_statements: Vec<BorrowTable>,
    /// What each open block names and declares (NLL). The innermost block is `.last()`.
    block_liveness: Vec<Rc<BlockUses>>,
    pub(crate) field_values: Vec<BorrowKey>,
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
    /// Provenance of each reference-typed *local* binding (#243): does it root in caller memory
    /// (`External`) or a function-local slot (`Local`)? Reset per function.
    pub(crate) ref_provenance: HashMap<Symbol, RefProvenance>,
    /// For each local that holds a `&mut` to something that can hold a reference: where a
    /// write through it lands. `Local(depth)` is the block of the variable it points at, and
    /// `External` is memory the caller owns. Reset per function.
    pub(crate) store_targets: HashMap<Symbol, RefProvenance>,
    /// For each local bound to `&mut v`: the variable `v`, and the block depth of the local.
    /// A store through the local is then a store into `v`. Reset per function.
    pub(crate) store_target_vars: HashMap<Symbol, LocalStoreTarget>,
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
    /// For each closure body being checked, innermost last: its first block in `block_liveness`.
    pub(crate) closure_bodies: Vec<usize>,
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
    /// The reference parameters through which a call stored a borrow. The caller can read the
    /// stored reference after the function returns, so their borrows never end. Reset per
    /// function.
    pub(crate) held_until_return: HashSet<BorrowKey>,
    /// The borrows that `r = v` ended, because `r` took a new value. Reset per function.
    pub(crate) ended_by_assignment: Vec<(BorrowKey, BorrowRecord)>,
    pub(crate) overwritten_on_branch: Option<BorrowKey>,
    /// What each view variable (`let r = q[i]`) borrows. Reset per function.
    pub(crate) views: HashMap<BorrowKey, crate::hir::check::views::View>,
    /// The borrows that the value of an `if`, a `match` or an `unsafe` block takes out of it,
    /// as in `keep(&mut h, if c { let q = v.get_ref(0); q } else { &zero })`. Keyed by the
    /// position of the expression. Reset per function and per statement.
    pub(crate) expr_borrows: HashMap<crate::syntax::Span, ExprBorrows>,
    /// The views that the value of an `if`, a `match` or an `unsafe` block can be, kept before
    /// the variables of its blocks end. Keyed and reset as `expr_borrows`.
    pub(crate) expr_views: HashMap<crate::syntax::Span, Vec<crate::hir::check::views::View>>,
    /// Tail summaries of `if` and `match` expressions, captured before each branch scope closes.
    /// Every checked expression gets an entry, even when empty, so readers do not re-walk closed
    /// scopes. Reset per function.
    pub(crate) expr_tails: HashMap<crate::syntax::Span, crate::hir::check::views::ExprTailSummary>,
    /// The variables bound to a view of memory from a raw pointer (`tensor_view_1d`,
    /// `tensor_view_2d`), with where
    /// that pointer points. Reset per function.
    pub(crate) foreign_views: HashMap<BorrowKey, Option<crate::hir::env::RefProvenance>>,
    /// The variables bound to a view of memory from a `*const` pointer. Nothing can write
    /// through them. Reset per function.
    pub(crate) const_views: HashSet<BorrowKey>,
    /// The `if`, `match` and `unsafe` blocks, by position, whose value points into one of their
    /// own blocks. That block ends before any code uses the value.
    pub(crate) values_into_their_own_blocks: HashSet<crate::syntax::Span>,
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
    pub(crate) pending_lets: Vec<BorrowKey>,
    /// For each method call whose arguments the checker is checking now, innermost last: the
    /// borrow of its receiver that lasts until the call runs, the name of the method, and
    /// whether the method takes `&mut self`.
    pub(crate) receiver_holds: Vec<(BorrowKey, BorrowRecord, String, bool)>,
    /// The borrows that a written `&x` or `&mut x` made for a raw-pointer parameter of a call
    /// whose arguments the checker is checking now. Two raw pointers may alias, so the later
    /// arguments of the call may borrow `x` again.
    pub(crate) pointer_arguments: Vec<(BorrowKey, BorrowRecord)>,
    /// For each call or literal whose operands the checker is checking now, innermost last: its
    /// receiver's borrow, and the borrows for the value of a `let` that its operands that name a
    /// place (`&x`, `&mut x` or `x`) made so far. The check of the call or the literal compares
    /// them, with a message that names it.
    pub(crate) operand_borrows: Vec<Vec<(BorrowKey, BorrowRecord)>>,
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

/// What a block of [`BlockUses`] is.
#[derive(Clone, Debug)]
pub(crate) enum BlockScope {
    /// A block of statements. Its variables have this scope depth.
    Lexical(usize),
    /// The condition of an `if` or the value a `match` tests. The branches run after it, so
    /// each variable that a branch uses is used after it. These are those variables.
    BranchHead(HashSet<BorrowKey>),
}

impl Default for BlockScope {
    fn default() -> Self {
        Self::Lexical(0)
    }
}

/// Where a block declares a variable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DeclSite {
    /// Before the first statement: the variable of a `for` loop, or a name of a `match` arm.
    Header,
    /// The first `let` of the name, at this statement. Up to this statement, including the
    /// value of the `let`, the name means a variable from outside the block.
    Stmt(usize),
}

#[derive(Clone)]
pub(crate) struct LocalStoreTarget {
    pub(crate) variable: Symbol,
    pub(crate) depth: usize,
    pub(crate) field_holders: Option<Vec<BorrowKey>>,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct StoreHolder {
    pub(crate) key: BorrowKey,
    pub(crate) for_caller: bool,
    pub(crate) holds_references: bool,
}

/// What the borrow checker needs to know about a block to decide when a borrow made in or
/// before it ends.
#[derive(Default)]
pub(crate) struct BlockUses {
    pub(crate) scope: BlockScope,
    /// The index of the last statement in the block that names each variable.
    pub(crate) last_use: HashMap<Symbol, usize>,
    /// Where the block declares each of its variables.
    pub(crate) decl_at: HashMap<Symbol, DeclSite>,
    /// The index of the last statement that names each variable while the name still means a
    /// variable from outside the block: up to the block's own declaration of the name.
    pub(crate) last_use_before_decl: HashMap<Symbol, usize>,
    /// The variables that the header of a loop names, such as the iterator of a `for` loop.
    /// The header runs before each pass.
    pub(crate) header_uses: HashSet<Symbol>,
    /// A loop body runs again after its last statement.
    pub(crate) is_loop: bool,
    /// For each statement, and the block's value after them: the variables it reads, and the
    /// variable it gives a new value without reading it (`r = &y`).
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

impl BlockUses {
    /// The head of an `if` or a `match` whose branches use `keys`.
    pub(crate) fn branch_head(keys: HashSet<BorrowKey>) -> Self {
        Self {
            scope: BlockScope::BranchHead(keys),
            ..Default::default()
        }
    }

    /// Whether statement `i` reads a variable `name` from outside the block.
    fn reads_outer(&self, name: &Symbol, i: usize) -> bool {
        let reads = self.reads.get(i).is_some_and(|r| r.contains(name));
        match self.decl_at.get(name) {
            None => reads,
            Some(DeclSite::Header) => false,
            Some(DeclSite::Stmt(decl)) => i <= *decl && reads,
        }
    }

    /// Whether `holder` is a variable that this block declares.
    fn declares(&self, holder: &BorrowKey) -> bool {
        matches!(self.scope, BlockScope::Lexical(d) if d == holder.scope_depth)
            && self.decl_at.contains_key(&holder.name)
    }

    /// Whether statement `i` comes after this block declares `name`.
    fn after_decl(&self, name: &Symbol, i: usize) -> bool {
        match self.decl_at.get(name) {
            Some(DeclSite::Stmt(decl)) => i > *decl,
            _ => true,
        }
    }

    /// Whether statement `i` gives a variable `name` from outside the block a new value.
    fn assigns_outer(&self, name: &Symbol, i: usize) -> bool {
        let assigns = self
            .assigns
            .get(i)
            .is_some_and(|a| a.as_ref() == Some(name));
        match self.decl_at.get(name) {
            None => assigns,
            Some(DeclSite::Header) => false,
            Some(DeclSite::Stmt(decl)) => i < *decl && assigns,
        }
    }
}

/// What a loop's `break`s carry out of it and its `continue`s carry into its next pass: the
/// moved marks, joined over every such statement.
#[derive(Default, Clone)]
pub(crate) struct LoopExits {
    pub(crate) at_break: Option<Vec<Rc<HashSet<String>>>>,
    /// The borrows at each `break` that a variable from before the loop holds. They reach the
    /// code after the loop, even when the rest of the body ends them.
    pub(crate) borrows_at_break: Vec<(BorrowKey, BorrowRecord)>,
    /// The same at each `continue`. The next pass of the loop starts with them.
    pub(crate) borrows_at_continue: Vec<(BorrowKey, BorrowRecord)>,
    /// The count of scopes outside the loop.
    pub(crate) outer_depth: usize,
    pub(crate) at_continue: Option<Vec<Rc<HashSet<String>>>>,
    /// What the function changed before the loop. While the loop is checked, `changed_vars`
    /// holds only what the loop changes.
    pub(crate) changed_before: Rc<HashSet<String>>,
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
            ref_provenance: HashMap::new(),
            store_targets: HashMap::new(),
            store_target_vars: HashMap::new(),
            current_params: HashMap::new(),
            loop_exits: Vec::new(),
            loop_logs: Vec::new(),
            loops_outside_the_closure: 0,
            closure_bodies: Vec::new(),
            views: HashMap::new(),
            expr_tails: HashMap::new(),
            foreign_views: HashMap::new(),
            const_views: HashSet::new(),
            values_into_their_own_blocks: HashSet::new(),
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
            borrowers_ever: HashMap::new(),
            drops: Default::default(),
            running_tasks: HashSet::new(),
            held_until_return: HashSet::new(),
            ended_by_assignment: Vec::new(),
            overwritten_on_branch: None,
            expr_borrows: HashMap::new(),
            expr_views: HashMap::new(),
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

    pub(crate) fn begin_field_value(&mut self, holder: BorrowKey) {
        self.field_values.push(holder);
    }

    pub(crate) fn end_field_value(&mut self) {
        self.field_values.pop().expect("a field value was started");
    }

    fn is_field_value(&self, holder: &BorrowKey) -> bool {
        self.field_values.contains(holder)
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

    /// Whether the variable `holder` is still used after the statement being checked. The NLL
    /// predicate the dead-borrow sweep turns on.
    ///
    /// The blocks are searched from the innermost out, to the block that declares `holder`.
    /// Only a use of `holder` counts, not a use of another variable with the same name. A later
    /// statement that gives `holder` a new value first answers no, unless a `break` or a
    /// `continue` can skip it, or a `return` of a closure that captures `holder`. A loop body
    /// that reads `holder` from outside it before giving it a new value answers yes too, because
    /// its next pass reads it again.
    pub(crate) fn is_variable_used_after(&self, holder: &BorrowKey) -> bool {
        if self.is_running_task(holder.name.as_ref())
            || self.held_until_return.contains(holder)
            || self.is_field_value(holder)
            || self.drops.drop_reads_borrows(holder)
        {
            return true;
        }
        self.used_after_in(holder, self.block_liveness.len())
    }

    /// Whether a `return` in block `b` leaves a closure that captures `holder`. The code after
    /// the call of the closure can then read the value that `holder` had at the `return`. A
    /// `return` of a function ends `holder`, and so does one of a closure that declares `holder`.
    /// A closure cannot give a parameter a new value.
    fn return_keeps(&self, holder: &BorrowKey, b: usize) -> bool {
        let Some(&first) = self.closure_bodies.iter().rev().find(|&&f| f <= b) else {
            return false;
        };
        !(first..=b).any(|k| self.block_liveness[k].declares(holder))
    }

    /// [`Self::is_variable_used_after`], asking only the outermost `blocks` blocks.
    fn used_after_in(&self, holder: &BorrowKey, blocks: usize) -> bool {
        let name = &holder.name;
        // Find the slice of blocks in this function at or inside `holder.scope_depth`. A deeper
        // block around this one belongs to a caller that started a generic check.
        let mut start = blocks;
        let mut inner_depth = usize::MAX;
        for b in (0..blocks).rev() {
            match &self.block_liveness[b].scope {
                BlockScope::BranchHead(_) => start = b,
                BlockScope::Lexical(depth) => {
                    if *depth < holder.scope_depth || *depth > inner_depth {
                        break;
                    }
                    inner_depth = *depth;
                    start = b;
                }
            }
        }
        // If an enclosing block strictly inside `holder`'s scope already declared `name` before
        // its current statement, `holder` is hidden in the rest of that block and in every block
        // inside it.
        let mut hidden_at = None;
        for b in start..blocks {
            let block = &self.block_liveness[b];
            let BlockScope::Lexical(depth) = block.scope else {
                continue;
            };
            if depth == holder.scope_depth {
                continue;
            }
            if self.hides(b, name) {
                hidden_at = Some(b);
                break;
            }
        }
        let walk_end = if let Some(h) = hidden_at {
            let block = &self.block_liveness[h];
            if block.is_loop {
                if block.header_uses.contains(name) {
                    return true;
                }
                if let Some(DeclSite::Stmt(decl)) = block.decl_at.get(name) {
                    let limit = (*decl + 1).min(block.reads.len());
                    if block.reads[..limit].iter().any(|r| r.contains(name)) {
                        return true;
                    }
                }
            }
            h
        } else {
            blocks
        };
        for b in (start..walk_end).rev() {
            let block = &self.block_liveness[b];
            let at = self.current_stmt_idx[b];
            let depth = match &block.scope {
                BlockScope::BranchHead(keys) => {
                    if keys.contains(holder) {
                        return true;
                    }
                    continue;
                }
                BlockScope::Lexical(depth) => *depth,
            };
            let end = block.reads.len();
            if depth == holder.scope_depth {
                let declares = block.decl_at.contains_key(name);
                match block.next_use(name, (at + 1).min(end)..end) {
                    NextUse::Read => return true,
                    NextUse::NewValue(j) => {
                        return block.reads.get(at).is_some_and(|r| r.contains(name))
                            || (!declares
                                && (block.jumps_in(at..=j)
                                    || (block.returns_in(at..=j)
                                        && self.return_keeps(holder, b))));
                    }
                    NextUse::Neither => {}
                }
                if declares {
                    return false;
                }
                continue;
            }
            // `depth > holder.scope_depth` and `self.hides(b, name)` is false: `holder` is
            // visible up to `limit` (the end of the block, or the statement that declares `name`
            // inclusive).
            let limit = match block.decl_at.get(name) {
                Some(DeclSite::Stmt(decl)) => (*decl + 1).min(end),
                _ => end,
            };
            match block.next_use(name, (at + 1).min(limit)..limit) {
                NextUse::Read => return true,
                NextUse::NewValue(j) => {
                    return block.reads.get(at).is_some_and(|r| r.contains(name))
                        || block.jumps_in(at..=j)
                        || (block.returns_in(at..=j) && self.return_keeps(holder, b));
                }
                NextUse::Neither => {}
            }
            if block.is_loop
                && (block.header_uses.contains(name)
                    || block.next_use(name, 0..(at + 1).min(limit)) == NextUse::Read)
            {
                return true;
            }
        }
        false
    }

    /// Whether block `b` declares `name` before its statement being checked. The name then
    /// means that variable in the blocks inside `b`.
    fn hides(&self, b: usize, name: &Symbol) -> bool {
        let block = &self.block_liveness[b];
        matches!(block.scope, BlockScope::Lexical(_))
            && match block.decl_at.get(name) {
                Some(DeclSite::Header) => true,
                Some(DeclSite::Stmt(decl)) => *decl < self.current_stmt_idx[b],
                None => false,
            }
    }

    /// Whether the borrow that the previous pass of the loop with body block `root` left in
    /// `holder` may still be read. It is, unless `holder` gets a new value before any read:
    /// later in this pass, or in the next pass before the statement being checked. A statement
    /// that reads `holder` anywhere counts as a read, so a branch is never missed. A `break` or
    /// a `continue` before the new value skips it, so the code that the jump goes to counts too.
    fn carried_borrow_live(&self, holder: &BorrowKey, root: usize) -> bool {
        if self.is_running_task(holder.name.as_ref())
            || self.held_until_return.contains(holder)
            || self.drops.drop_reads_borrows(holder)
        {
            return true;
        }
        self.carried_borrow_read_after(holder, root, self.block_liveness.len() - 1, false)
    }

    /// [`Self::carried_borrow_live`] for the code that runs after the statement being checked
    /// of block `from`. With `left_by_break`, that statement is a loop that a `break` left, so
    /// the reads in that loop do not count.
    fn carried_borrow_read_after(
        &self,
        holder: &BorrowKey,
        root: usize,
        from: usize,
        left_by_break: bool,
    ) -> bool {
        let name = &holder.name;
        // The walk came out of the condition of an `if` or the value of a `match`. Its branches
        // run after it, so a jump in the statement being checked of the next block counts.
        let mut in_head = false;
        // This pass, from the statement being checked out to the end of the loop body.
        for b in (root..=from).rev() {
            let block = &self.block_liveness[b];
            let at = self.current_stmt_idx[b];
            if let BlockScope::BranchHead(keys) = &block.scope {
                if keys.contains(holder) {
                    return true;
                }
                in_head = true;
                continue;
            }
            // A block of the loop body around this one declares the name, so here the name
            // means that variable. Only the jumps of this block count.
            let hidden = (root..b).any(|k| self.hides(k, name));
            // `holder` is a variable of this block, so only reads after its `let` are of it.
            let own = block.declares(holder);
            let reads = |i: usize| match own {
                true => {
                    block.after_decl(name, i)
                        && block.reads.get(i).is_some_and(|r| r.contains(name))
                }
                false => !hidden && block.reads_outer(name, i),
            };
            let assigns = |i: usize| match own {
                true => {
                    block.after_decl(name, i)
                        && block
                            .assigns
                            .get(i)
                            .is_some_and(|a| a.as_ref() == Some(name))
                }
                false => !hidden && block.assigns_outer(name, i),
            };
            let in_the_loop_that_ended = left_by_break && b == from;
            if !in_the_loop_that_ended && reads(at) {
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
                if i > at && reads(i) {
                    return true;
                }
                let breaks = block.breaks[i] && !std::mem::replace(&mut saw_break, true);
                let continues = block.continues[i] && !std::mem::replace(&mut saw_continue, true);
                if self.carried_borrow_read_after_jump(holder, root, b, breaks, continues) {
                    return true;
                }
                if block.returns[i] && self.return_keeps(holder, b) {
                    return true;
                }
                if i > at && assigns(i) {
                    return false;
                }
            }
            // The variable ends with this block. A variable of the loop body ends with the
            // pass too, so the next pass has a new variable of that name.
            if own {
                return false;
            }
        }
        self.carried_borrow_read_after_pass(holder, root)
    }

    /// Whether a `break` (with `breaks`) or a `continue` (with `continues`) in a statement of
    /// block `b` goes to code that may read the borrow that `holder` holds.
    fn carried_borrow_read_after_jump(
        &self,
        holder: &BorrowKey,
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
            (breaks && self.used_after_in(holder, root))
                || (continues && self.carried_borrow_read_after_pass(holder, root))
        } else {
            // The inner loop is the statement being checked of the block around its body. A
            // `break` goes to the code after that statement, and a `continue` runs it again.
            (breaks && self.carried_borrow_read_after(holder, root, body - 1, true))
                || (continues && self.carried_borrow_read_after(holder, root, body - 1, false))
        }
    }

    /// Whether code that runs after the end of a pass of the loop `root` may read the borrow
    /// that `holder` holds.
    fn carried_borrow_read_after_pass(&self, holder: &BorrowKey, root: usize) -> bool {
        // The loop may end here, and code after it read the borrow.
        if self.used_after_in(holder, root) {
            return true;
        }
        // The header of the next pass, then that pass up to the statement being checked.
        let block = &self.block_liveness[root];
        if block.header_uses.contains(&holder.name) {
            return true;
        }
        for i in 0..=self.current_stmt_idx[root] {
            if block.reads_outer(&holder.name, i) {
                return true;
            }
            if block.assigns_outer(&holder.name, i) {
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
    pub(crate) fn live_borrows(&mut self, base: &BorrowKey) -> &[BorrowRecord] {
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
    pub(crate) fn start_let(&mut self, key: BorrowKey) {
        self.pending_lets.push(key);
    }

    /// The checker checked the value of the innermost `let` that [`Self::start_let`] started.
    pub(crate) fn end_let(&mut self) -> Option<BorrowKey> {
        self.pending_lets.pop()
    }

    /// Whether the value of a `let` that the checker checks now holds `record`. The variable of
    /// the `let` is not declared yet, but its value is in use until the `let` ends.
    pub(crate) fn held_by_pending_let(&self, record: &BorrowRecord) -> bool {
        record
            .holder_key()
            .is_some_and(|holder| self.pending_lets.contains(&holder))
    }

    /// NLL dead-borrow cleanup for `base`. Private — folded into `live_borrows` so it is never skipped.
    fn sweep(&mut self, base: &BorrowKey) {
        let Some(borrows) = self.active_borrows.get(base) else {
            return;
        };
        let dead: Vec<bool> = borrows
            .iter()
            .map(|b| match (b.holder_key(), b.carried_from) {
                // The value of a block holds its borrows until the block ends.
                (Some(holder), _) if holder.name.as_ref() == BLOCK_VALUE => false,
                _ if self.held_by_pending_let(b) => false,
                (Some(holder), _) if self.used_later_in_a_call(holder.name.as_ref()) => false,
                (Some(holder), Some(root)) => !self.carried_borrow_live(&holder, root),
                (Some(holder), None) => !self.is_variable_used_after(&holder),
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

    /// Each borrow that `holder` holds now.
    pub(crate) fn borrows_held_by(&self, holder: &BorrowKey) -> Vec<(BorrowKey, BorrowRecord)> {
        let mut held = Vec::new();
        for (base, list) in &self.active_borrows {
            for r in list.iter().filter(|r| r.matches_holder(holder)) {
                held.push((base.clone(), r.clone()));
            }
        }
        held
    }

    /// Each variable `holder` holds a borrow of, with the path inside it: what `rq` points
    /// at after `let rq = &q.f`.
    pub(crate) fn borrowed_by(&self, holder: &BorrowKey) -> Vec<(BorrowKey, Vec<String>)> {
        self.borrowed_by_with_mutability(holder)
            .into_iter()
            .map(|(base, path, _)| (base, path))
            .collect()
    }

    /// [`Self::borrowed_by`], with whether each borrow is a `&mut` one.
    pub(crate) fn borrowed_by_with_mutability(
        &self,
        holder: &BorrowKey,
    ) -> Vec<(BorrowKey, Vec<String>, bool)> {
        let mut found = Vec::new();
        for (base, records) in &self.active_borrows {
            for r in records.iter().filter(|r| r.matches_holder(holder)) {
                found.push((base.clone(), r.path.clone(), r.is_mut));
            }
        }
        found.sort();
        found
    }

    /// Each variable that `holder` holds a `&mut` borrow of: `h` after `let r = &mut h`. After
    /// `r = &mut a` in one branch of an `if` and `r = &mut b` in the other, both `a` and `b`.
    pub(crate) fn mut_borrowed_by(&self, holder: &BorrowKey) -> Vec<BorrowKey> {
        let mut found: Vec<BorrowKey> = self
            .active_borrows
            .iter()
            .filter(|(_, records)| records.iter().any(|r| r.is_mut && r.matches_holder(holder)))
            .map(|(base, _)| base.clone())
            .collect();
        found.sort();
        found
    }

    /// A new variable takes the name of `key` in the same block. The borrows of the old
    /// variable stay, under a key that no name gives, until the block ends.
    pub(crate) fn hide_borrows_of(&mut self, key: &BorrowKey) {
        if let Some(records) = self.active_borrows.remove(key) {
            let hidden = BorrowKey::new(format!("{}#hidden", key.name), key.scope_depth);
            self.active_borrows
                .entry(hidden)
                .or_default()
                .extend(records);
        }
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

    /// Ends every borrow that `holder` holds, as [`Self::forget_borrows_of`] does, and forgets
    /// that it was ever a borrower. Gives the borrows that it held in the table now.
    pub(crate) fn take_borrows_of(&mut self, holder: &BorrowKey) -> Vec<(BorrowKey, BorrowRecord)> {
        let mut taken = Vec::new();
        for (base, list) in &self.active_borrows {
            for r in list.iter().filter(|r| r.matches_holder(holder)) {
                taken.push((base.clone(), r.clone()));
            }
        }
        taken.sort_by(|a, b| a.0.cmp(&b.0));
        for table in std::iter::once(&mut self.active_borrows).chain(&mut self.before_statements) {
            for list in table.values_mut() {
                list.retain(|r| !r.matches_holder(holder));
            }
            table.retain(|_, list| !list.is_empty());
        }
        for borrowers in self.borrowers_ever.values_mut() {
            borrowers.remove(holder.name.as_ref());
        }
        taken
    }

    /// Ends one borrow of `base` that no variable holds: the borrow of a closure literal whose
    /// call ended.
    pub(crate) fn forget_unheld_borrow(&mut self, base: &BorrowKey, is_mut: bool) {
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
    pub(crate) fn copy_borrows(&mut self, from: &BorrowKey, to: &BorrowKey) {
        self.copy_borrows_of(std::slice::from_ref(from), to);
        for (base, borrowers) in &mut self.borrowers_ever {
            if base.as_str() != to.name.as_ref() && borrowers.contains(from.name.as_ref()) {
                borrowers.insert(to.name.to_string());
            }
        }
    }

    /// Gives `to` a copy of each borrow that one of `from` holds, unless `to` holds it already.
    fn copy_borrows_of(&mut self, from: &[BorrowKey], to: &BorrowKey) {
        let field_value = self.is_field_value(to);
        for (base, records) in &mut self.active_borrows {
            // A variable does not hold a borrow of itself.
            if base == to {
                continue;
            }
            let mut copies: Vec<BorrowRecord> = Vec::new();
            for r in records
                .iter()
                .filter(|r| from.iter().any(|f| r.matches_holder(f)))
            {
                let copy = BorrowRecord {
                    carried_from: r.carried_from,
                    through_reference: r.through_reference,
                    ..BorrowRecord::held_by(to, r.is_mut, r.path.clone())
                };
                if (field_value || !records.contains(&copy)) && !copies.contains(&copy) {
                    copies.push(copy);
                }
            }
            if !copies.is_empty() {
                self.drops.note_given(base, to);
            }
            records.extend(copies);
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
        from: &BorrowKey,
        to: &BorrowKey,
    ) -> Vec<BorrowKey> {
        self.copy_borrows_through_to(from, Some(to), to.scope_depth)
    }

    pub(crate) fn copy_borrows_through_to(
        &mut self,
        from: &BorrowKey,
        to: Option<&BorrowKey>,
        scope_depth: usize,
    ) -> Vec<BorrowKey> {
        self.copy_borrows_through_impl(from, to, scope_depth, false)
    }

    pub(crate) fn copy_borrows_through_to_coarsened(
        &mut self,
        from: &BorrowKey,
        to: Option<&BorrowKey>,
        scope_depth: usize,
    ) -> Vec<BorrowKey> {
        self.copy_borrows_through_impl(from, to, scope_depth, true)
    }

    fn copy_borrows_through_impl(
        &mut self,
        from: &BorrowKey,
        to: Option<&BorrowKey>,
        scope_depth: usize,
        coarsen: bool,
    ) -> Vec<BorrowKey> {
        let field_value = to.is_some_and(|key| self.is_field_value(key));
        let mut reached: Vec<BorrowKey> = Vec::new();
        let mut pending = vec![from.clone()];
        while let Some(var) = pending.pop() {
            if to == Some(&var) || reached.contains(&var) {
                continue;
            }
            pending.extend(self.borrowed_by(&var).into_iter().map(|(base, _)| base));
            reached.push(var);
        }
        // Two variables `from` reaches can hold one borrow. `to` gets one copy of it.
        for (base, records) in &mut self.active_borrows {
            if to == Some(base) {
                continue;
            }
            let mut copies: Vec<BorrowRecord> = Vec::new();
            for r in records
                .iter()
                .filter(|r| reached.iter().any(|f| r.matches_holder(f)))
            {
                let mut path = r.path.clone();
                if coarsen {
                    crate::hir::places::push_whole(&mut path);
                }
                let copy = match to {
                    Some(holder) => BorrowRecord {
                        carried_from: r.carried_from,
                        through_reference: r.through_reference,
                        ..BorrowRecord::held_by(holder, r.is_mut, path)
                    },
                    None => BorrowRecord {
                        is_mut: r.is_mut,
                        scope_depth,
                        borrower_name: None,
                        path,
                        carried_from: None,
                        through_reference: r.through_reference,
                    },
                };
                if (field_value || !records.contains(&copy)) && !copies.contains(&copy) {
                    copies.push(copy);
                }
            }
            if !copies.is_empty() {
                if let Some(holder) = to {
                    self.drops.note_given(base, holder);
                }
            }
            records.extend(copies);
        }
        if let Some(holder) = to {
            for borrowers in self.borrowers_ever.values_mut() {
                if reached.iter().any(|v| borrowers.contains(v.name.as_ref())) {
                    borrowers.insert(holder.name.to_string());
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

    /// Whether `holder` holds a borrow of `base` now.
    pub(crate) fn holds_borrow(&self, base: &BorrowKey, holder: &BorrowKey) -> bool {
        self.active_borrows
            .get(base)
            .is_some_and(|records| records.iter().any(|r| r.matches_holder(holder)))
    }

    /// Record a new borrow of `base`.
    pub(crate) fn record(&mut self, base: &BorrowKey, record: BorrowRecord) {
        if let Some(holder) = record.holder_key() {
            self.drops.note_given(base, &holder);
        }
        self.record_again(base, record);
    }

    /// Put back a borrow of `base` that an earlier statement or a branch made. It is not a new
    /// borrow: the code that made it is checked, and the names in it can mean other variables
    /// by now.
    pub(crate) fn record_again(&mut self, base: &BorrowKey, record: BorrowRecord) {
        if let Some(b) = &record.borrower_name {
            self.borrowers_ever
                .entry(base.name.to_string())
                .or_default()
                .insert(b.clone());
        }
        self.active_borrows
            .entry(base.clone())
            .or_default()
            .push(record);
    }

    // --- scope + save/restore bookkeeping ---

    /// The scope of depth `closing_depth` ends. Its variables are gone, so the borrows of them
    /// end, and so do the borrows that they hold or that its code made with no holder.
    pub(crate) fn pop_scope(&mut self, closing_depth: usize) {
        self.active_borrows.retain(|base, records| {
            records.retain(|r| r.scope_depth < closing_depth);
            base.scope_depth < closing_depth && !records.is_empty()
        });
        self.views.retain(|k, _| k.scope_depth < closing_depth);
        self.foreign_views
            .retain(|k, _| k.scope_depth < closing_depth);
        self.const_views.retain(|k| k.scope_depth < closing_depth);
        self.held_until_return
            .retain(|k| k.scope_depth < closing_depth);
    }

    /// Each borrow of a variable from before the loop around the scope `outer_depth` that a
    /// variable from before the loop holds.
    pub(crate) fn outer_borrows(&self, outer_depth: usize) -> Vec<(BorrowKey, BorrowRecord)> {
        let mut out = Vec::new();
        for (base, records) in &self.active_borrows {
            if base.scope_depth > outer_depth {
                continue;
            }
            for r in records {
                if r.borrower_name.is_some() && r.scope_depth <= outer_depth {
                    out.push((base.clone(), r.clone()));
                }
            }
        }
        out
    }

    /// Clone the whole borrow table (a speculative/expression check restores it afterwards).
    pub(crate) fn snapshot(&self) -> BorrowTable {
        self.active_borrows.clone()
    }

    /// Take (and clear) the whole table — isolates a callee's borrows from the caller's (#268), the
    /// caller restoring afterwards.
    pub(crate) fn take(&mut self) -> BorrowTable {
        std::mem::take(&mut self.active_borrows)
    }

    /// The borrows with no variable to hold them that are in the table now and not in
    /// `before`: each variable, with the path in it.
    pub(crate) fn temporaries_since(&self, before: &BorrowTable) -> Vec<(BorrowKey, Vec<String>)> {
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
    pub(crate) fn restore(&mut self, table: BorrowTable) {
        self.active_borrows = table;
    }

    /// Clone just `base`'s pre-call records — the function-call reborrow bookkeeping snapshots each
    /// distinct argument base so it can be selectively reverted after the call.
    pub(crate) fn snapshot_base(&self, base: &BorrowKey) -> Option<Vec<BorrowRecord>> {
        self.active_borrows.get(base).cloned()
    }

    /// Selective revert for a non-deriving call argument: keep only the records present *before* the
    /// call (`prev`), dropping the ones this call added, and remove the entry entirely if now empty.
    /// Restoring the raw snapshot instead would resurrect borrows the argument loop legitimately
    /// NLL-released. A record held by a variable other than `call_target`, the variable the call's
    /// result goes to, stays: an argument such as `if c { s = &x; 0 } else { 0 }` made it for `s`.
    pub(crate) fn retain_present(
        &mut self,
        base: &BorrowKey,
        prev: &[BorrowRecord],
        call_target: Option<&BorrowKey>,
    ) {
        // Each record an assignment stored stays once.
        let mut stored: Vec<&BorrowRecord> = self
            .stored
            .iter()
            .filter(|(b, _)| b == base)
            .map(|(_, s)| s)
            .collect();
        if let Some(list) = self.active_borrows.get_mut(base) {
            list.retain(|r| {
                let held_by_target = call_target.is_some_and(|t| r.matches_holder(t));
                if prev.contains(r) || r.borrower_name.is_some() && !held_by_target {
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
        base: &BorrowKey,
        prev: &[BorrowRecord],
        call_target: Option<&BorrowKey>,
    ) {
        if let Some(list) = self.active_borrows.get_mut(base) {
            for r in list.iter_mut() {
                if !prev.contains(r)
                    && match call_target {
                        Some(holder) => r.matches_holder(holder),
                        None => r.borrower_name.is_none(),
                    }
                {
                    crate::hir::places::push_whole(&mut r.path);
                }
            }
        }
    }

    /// [`Self::added_since`], counting copies: a record that is now in the table twice, and was
    /// once before, was added once.
    pub(crate) fn added_copies_since(
        &self,
        before: &BorrowTable,
    ) -> Vec<(BorrowKey, BorrowRecord)> {
        Self::added_copies(before, &self.active_borrows)
    }

    fn added_copies(before: &BorrowTable, after: &BorrowTable) -> Vec<(BorrowKey, BorrowRecord)> {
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
    pub(crate) fn note_stored(&mut self, records: Vec<(BorrowKey, BorrowRecord)>) {
        self.stored.extend(records);
    }

    /// The statement ends, and with it what [`Self::note_stored`] noted and the borrows that
    /// the values of its branches took out of them.
    pub(crate) fn clear_stored(&mut self) {
        self.stored.clear();
        self.expr_borrows.clear();
        self.expr_views.clear();
    }

    /// The records added since `before`, a [`Self::snapshot`].
    pub(crate) fn added_since(&self, before: &BorrowTable) -> Vec<(BorrowKey, BorrowRecord)> {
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
    pub(crate) fn next_branch(&mut self, before: &BorrowTable) -> BorrowTable {
        std::mem::replace(&mut self.active_borrows, before.clone())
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

    /// Add back every borrow in `branch` beyond what is in the table now: the borrows one
    /// branch made, joined with the other branches'.
    pub(crate) fn add_back_branch(&mut self, branch: BorrowTable) {
        for (base, record) in Self::added_copies(&self.active_borrows, &branch) {
            self.record_again(&base, record);
        }
    }

    /// Add back each of `records` that is not in the table now.
    pub(crate) fn add_back(&mut self, records: Vec<(BorrowKey, BorrowRecord)>) {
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
    pub(crate) fn without_ended_by_assignment(&self, mut table: BorrowTable) -> BorrowTable {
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

    pub(crate) fn end_reassigned_borrows(&mut self, holder: &BorrowKey, remember: bool) {
        self.active_borrows.retain(|base, records| {
            records.retain(|r| {
                if !r.matches_holder(holder) {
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
    pub(crate) fn end_borrows_through(&mut self, holder: &BorrowKey, remember: bool) {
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
                .extend(ended.into_iter().map(|r| (holder.clone(), r)));
        }
    }

    /// Ends the borrows that `holder` took since `before`, except any borrow stored into it. A
    /// variable of a number type holds no borrow, so in `let x = q[0].a` the borrow of `q` ends
    /// with the read.
    pub(crate) fn forget_new_borrows_of(&mut self, holder: &BorrowKey, before: &BorrowTable) {
        let mut stored: Vec<(BorrowKey, BorrowRecord)> = self
            .stored
            .iter()
            .filter(|(_, r)| r.matches_holder(holder))
            .cloned()
            .collect();
        let held: Vec<_> = self
            .added_copies_since(before)
            .into_iter()
            .filter(|(base, r)| {
                if !r.matches_holder(holder) {
                    return false;
                }
                let same = |(sb, sr): &(BorrowKey, BorrowRecord)| sb == base && sr.same_borrow(r);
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

    /// Drop one copy of each of `records` that the table still has.
    pub(crate) fn forget_one_copy_of_each_present(
        &mut self,
        records: &[(BorrowKey, BorrowRecord)],
    ) {
        for (base, record) in records {
            self.forget_one_copy_if_present(base, record);
        }
    }

    /// The method call that holds `record`, a borrow of `base`, for its arguments, with
    /// whether the method takes `&mut self`.
    pub(crate) fn receiver_hold(
        &self,
        base: &BorrowKey,
        record: &BorrowRecord,
    ) -> Option<(&str, bool)> {
        self.receiver_holds
            .iter()
            .rev()
            .find(|(b, r, ..)| b == base && r == record)
            .map(|(_, _, method, is_mut)| (method.as_str(), *is_mut))
    }

    /// Whether an earlier operand of the call or literal at `call` in [`Self::operand_borrows`]
    /// made `record`, a borrow of `base`.
    pub(crate) fn made_by_an_operand_of(
        &self,
        call: Option<usize>,
        base: &BorrowKey,
        record: &BorrowRecord,
    ) -> bool {
        call.and_then(|k| self.operand_borrows.get(k))
            .is_some_and(|made| made.iter().any(|(b, r)| b == base && r == record))
    }

    /// Whether an operand of a call or a literal that the checker checks now made `record`, a
    /// borrow of `base`. Such a `&mut` waits for its call (A2).
    pub(crate) fn made_by_an_open_operand(&self, base: &BorrowKey, record: &BorrowRecord) -> bool {
        self.operand_borrows
            .iter()
            .flatten()
            .any(|(b, r)| b == base && r == record)
    }

    /// Each borrow that the value of a `let` holds while the checker checks it.
    pub(crate) fn held_by_pending_lets(&self) -> Vec<(BorrowKey, BorrowRecord)> {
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
    pub(crate) fn is_pointer_argument(&self, base: &BorrowKey, record: &BorrowRecord) -> bool {
        self.pointer_arguments
            .iter()
            .any(|(b, r)| b == base && r == record)
    }

    /// Drop one copy of `record` from `base`, if `base` still has one.
    pub(crate) fn forget_one_copy_if_present(&mut self, base: &BorrowKey, record: &BorrowRecord) {
        if let Some(list) = self.active_borrows.get_mut(base) {
            if let Some(at) = list.iter().rposition(|r| r == record) {
                list.remove(at);
            }
            if list.is_empty() {
                self.active_borrows.remove(base);
            }
        }
    }

    /// Drop each of `records`, as [`Self::added_since`] returned them.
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
