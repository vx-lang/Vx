//===- drops.rs - Vx Compiler ----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Where each tensor a function owns is dropped: `docs/implementation_plans/drop_semantics.md`.
// The checker writes them into the program as `Statement::Drop`, which the code generators
// lower. With `VX_PRINT_DROPS=1` the points are also printed.
//
// An owner is a `let` bound to a tensor that is not a view, or a tensor parameter taken by
// value. It is dropped after the statement of its block that last uses it, or anything that
// borrows it: a view, a reference, a closure. A use inside a nested `if` or loop counts as a
// use by that whole statement. A `return`, `break` or `continue` first drops the owners it
// leaves that are still alive. An owner moved at its own level is not dropped; one moved
// inside a nested block may or may not have been, so its drop is under a flag. An owner a
// raw pointer was taken from (`t.as_ptr()`) waits for the end of its block: no borrow
// checker sees what a raw pointer is used for. Assigning a new tensor to an owner drops the
// old one first, unless it was moved, or `c = a @ b` writes the product into `c`'s buffer.
// A tensor operator moves its operands, as in Rust, so it drops them once it has its result.
//
// A holder is an owner whose `drop` runs a `Drop` impl that can read a reference the value
// holds. An owner of the same block that a holder borrows waits for the end of the block too,
// and is dropped after the holder. When that owner is declared after the holder, it would be
// dropped first: if it only frees memory, its drop moves to after the holder's, and if its
// own drop runs a `Drop` impl, the borrow is an error (E4005).
//
// Written into the program, a drop never frees what is still to be read. A drop placed before
// a `return`, a block's last expression or an assignment is marked `after_value`: it runs once
// that statement has computed its value, which may read the tensor, and before it is returned
// or stored. A flag is a `bool` local, set after the statement that moves the owner, in the
// block where it moves, and named by the drop, which then frees nothing once it is set. An exit
// inside that statement, such as the `return` of a `?`, comes before the flag is set. So it
// skips what the statement moved before it, also from a block inside the statement.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

/// Left in a block's uses by a `Statement::Drop`, so a body already rewritten is known: a
/// generic instantiation can be checked again from a copy of it.
pub(crate) const DROP_MARK: &str = "\u{1}drop";

/// The marker traits of `Sender` and `Receiver` in `stdlib/std/sync/channel.vx`.
const SENDER_OF_A_CHANNEL: &str = "SenderOfAChannel";
const RECEIVER_OF_A_CHANNEL: &str = "ReceiverOfAChannel";

/// The runtime call that says the task that runs holds an end of the channel with these words:
/// a `Sender` for 1, the `Receiver` for 0. `stdlib/std/sync/channel.vx` declares it.
const TASK_HOLDS_AN_END: &str = "vx_task_holds_an_end";

/// A channel end in a value: the fields to it, each with the type of its struct, the type of the
/// end, and whether it is a `Sender`.
type ChannelEndPath = (Vec<(crate::symbol::Symbol, Type)>, Type, bool);

/// The default of `Drop::wait_limit` in `stdlib/core/ops.vx`, in seconds.
pub(crate) const DEFAULT_WAIT_LIMIT_SECS: u64 = 10;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Moved {
    No,
    Maybe,
    Yes,
}

#[derive(Clone)]
struct Owner {
    name: String,
    /// What gave it to its block, `the function` or `the arm`; `None` for a `let`.
    given_by: Option<&'static str>,
    /// The statement that declares it in its block; `None` for a parameter.
    decl: Option<usize>,
    /// A raw pointer was taken from it: dropped at the end of its block, not its last use.
    to_block_end: bool,
    /// Its drop can read a reference it holds, so what it borrows stays borrowed until then.
    drop_reads_borrows: bool,
    /// The scope it was declared in: a move from the same scope is certain.
    scope: usize,
    moved: Moved,
    /// The statement of its block that last moved it for certain.
    moved_at: Option<usize>,
    /// The `bool` local that says it was moved, once a move inside a nested block needed one.
    flag: Option<String>,
    /// What dropping it does, in order.
    glue: Vec<GluePart>,
    /// Fields moved out of it, `let x = p.a`: their parts of `glue` are not dropped with it.
    fields: Vec<FieldMove>,
    /// A struct or enum in a stack slot: its last drop also ends the lifetime of the slot.
    ends_lifetime: bool,
    /// Hidden by a later `let` of the same name in its block.
    hidden: bool,
    /// It held a view first, and its flag stays set until it gets a tensor of its own. Its
    /// buffer can be either, so each drop of it names the flag.
    starts_as_view: bool,
    ty: Type,
}

impl Owner {
    /// An owner with nothing to drop. It is an owner only so that its slot's lifetime ends.
    fn only_ends_lifetime(&self) -> bool {
        self.glue.is_empty()
    }

    /// Whether dropping it runs a `Drop` impl. Its drop then keeps its place in the order of
    /// the drops of its block, because the program can see when it runs.
    fn runs_a_drop_impl(&self) -> bool {
        self.glue.iter().any(GluePart::calls)
    }
}

/// A holder is an owner whose `drop` can read a reference it holds (`drop_reads_borrows`).
/// Here one borrows an owner of its block that is declared after it. A block drops its owners
/// in the reverse of the order they are declared in, so that owner would be dropped first.
#[derive(Clone)]
struct LateBorrow {
    /// The positions of the two in the `owners` of the block, and the names the program gave
    /// them.
    holder: usize,
    borrowed: usize,
    holder_name: String,
    borrowed_name: String,
    /// The holder is a parameter or a name of a `match` arm, so no `let` declares it.
    holder_has_no_let: bool,
    /// The statement that made the borrow.
    at: Span,
    /// The error for it was reported at an earlier exit of the block.
    reported: bool,
}

/// A field's path, whether it was moved out, and the flag that says so when it may have been.
pub(crate) type MovedField = (Vec<String>, Moved, Option<String>);

/// An owner renamed to `to` because a later `let` hides it. `at` is that `let`, or `None`
/// when an inner block hides it.
#[derive(Clone)]
struct Hidden {
    from: String,
    to: String,
    /// The `let` that declares it, or `None` for a parameter or a name of a `match` arm.
    decl: Option<usize>,
    at: Option<usize>,
    ty: Type,
}

/// A field moved out of an owner, with the same states the owner itself has.
#[derive(Clone)]
struct FieldMove {
    path: Vec<String>,
    moved: Moved,
    moved_at: Option<usize>,
    flag: Option<String>,
}

impl Owner {
    /// The move state of the owner, or with `field`, of that field of it.
    fn state(
        &mut self,
        field: Option<&[String]>,
    ) -> (&mut Moved, &mut Option<usize>, &mut Option<String>) {
        let Some(path) = field else {
            return (&mut self.moved, &mut self.moved_at, &mut self.flag);
        };
        let k = match self.fields.iter().position(|f| f.path == path) {
            Some(k) => k,
            None => {
                self.fields.push(FieldMove {
                    path: path.to_vec(),
                    moved: Moved::No,
                    moved_at: None,
                    flag: None,
                });
                self.fields.len() - 1
            }
        };
        let f = &mut self.fields[k];
        (&mut f.moved, &mut f.moved_at, &mut f.flag)
    }
}

/// One step of dropping a value: a `Drop` impl's `drop` to call, or a tensor to free, at a
/// field path inside it.
#[derive(Clone)]
pub(crate) struct GluePart {
    /// Each field followed, with the type of the struct it is a field of.
    path: Vec<(crate::symbol::Symbol, Type)>,
    call: Option<crate::symbol::Symbol>,
    /// With `call`: the mangled name of the type's `Drop::wait_limit_nanos`.
    limit: Option<crate::symbol::Symbol>,
    /// For an enum: what dropping each variant's payload does, by element. Dropping it
    /// matches on the value.
    payload: Option<EnumGlue>,
    /// For a tensor: the memory its type names.
    placement: Option<crate::syntax::Placement>,
}

#[derive(Clone)]
pub(crate) struct EnumGlue {
    /// The type of the enum: `Opt<Noisy>`.
    ty: Type,
    /// The variants with something to drop: each payload element's glue, or `None`.
    arms: Vec<(crate::symbol::Symbol, Vec<Option<Vec<GluePart>>>)>,
}

impl GluePart {
    /// Whether dropping this runs a `Drop` impl anywhere.
    fn calls(&self) -> bool {
        self.call.is_some()
            || self.payload.as_ref().is_some_and(|p| {
                p.arms
                    .iter()
                    .flat_map(|(_, elems)| elems.iter().flatten().flatten())
                    .any(GluePart::calls)
            })
    }
}

/// One walk over a statement's calls, in the order they are evaluated.
struct TempScan {
    /// The calls seen so far.
    calls: usize,
    /// A branch, a loop or a call of unknown type was seen: nothing after it moves out.
    blocked: bool,
    /// Probing: the last call that is a temporary which could move out.
    last_temp: Option<usize>,
    /// Moving out: every call up to this one.
    upto: Option<usize>,
    /// Each call moved out.
    found: Vec<Temp>,
    /// A `&&` or `||` became an `if`, so that a side drops its temporaries when it ends.
    short_circuit_rewritten: bool,
    /// The mark that each exit inside the statement left for its block, if the statement has
    /// an exit: see [`exit_mark`].
    mark: Option<String>,
    /// The next expression is an operand that a later operand can leave before the call runs.
    held_next: bool,
    /// The temporaries that an exit at this point of the statement leaves, as positions in
    /// `found`.
    live: Vec<usize>,
}

/// A call that a statement makes and nothing names, moved out into a `let` before it.
struct Temp {
    name: String,
    ty: Type,
    value: Expr,
    /// Its drops. Empty when the statement moves it.
    glue: Vec<GluePart>,
    /// An operand that its call takes: the call drops it, and an exit before the call runs
    /// drops it there.
    held: bool,
}

impl TempScan {
    fn new(upto: Option<usize>, mark: Option<String>) -> Self {
        Self {
            calls: 0,
            blocked: false,
            last_temp: None,
            upto,
            found: Vec::new(),
            short_circuit_rewritten: false,
            mark,
            held_next: false,
            live: Vec::new(),
        }
    }

    /// Moving out, an exit inside `e` leaves the temporaries alive now: their drops go at its
    /// mark, newest first.
    fn drop_live_at_exits_in(&self, e: &mut Expr) {
        if let Some((mark, drops)) = self.live_drops() {
            blocks_in_expr(e, &mut |stmts| drops_before_marks(stmts, mark, &drops));
        }
    }

    /// [`Self::drop_live_at_exits_in`] for the statements of a loop body.
    fn drop_live_at_exits_in_list(&self, stmts: &mut Vec<Statement>) {
        if let Some((mark, drops)) = self.live_drops() {
            blocks_in_list(stmts, &mut |s| drops_before_marks(s, mark, &drops));
        }
    }

    /// Moving out, in a statement with an exit: its mark, and the drops of the temporaries
    /// alive now, newest first.
    fn live_drops(&self) -> Option<(&str, Vec<Statement>)> {
        let mark = self.mark.as_deref()?;
        self.upto?;
        let drops: Vec<Statement> = self
            .live
            .iter()
            .rev()
            .flat_map(|&i| glue_drops(&self.found[i].name, &self.found[i].glue, None))
            .collect();
        (!drops.is_empty()).then_some((mark, drops))
    }
}

/// What the checker writes into one block, by statement.
#[derive(Clone, Default)]
struct Edits {
    /// The `let`s of the statement's temporaries, which go first.
    lets: BTreeMap<usize, Vec<Statement>>,
    before: BTreeMap<usize, Vec<Statement>>,
    after: BTreeMap<usize, Vec<Statement>>,
    /// `t = e`: the drops of the old value, if it was not moved, and the flag to clear once
    /// everything else at the statement has run.
    assign: HashMap<usize, (Vec<Statement>, Option<String>)>,
    /// `*call() = e`: the reference the call returned and the new value, held in the
    /// temporaries the statement now reads in place of the call and `e`.
    reroot: HashMap<usize, (String, String)>,
}

/// Where a `return`, `break`, `continue`, or the leave of a failed join goes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExitTo {
    Function,
    Loop,
    TasksBlock,
}

/// Which enclosing frame ends the search for an owner in [`TypeChecker::drops_owner_pos_at`].
#[derive(Clone, Copy)]
enum OwnerBoundary {
    /// Stops at a function boundary or a `spawn` region.
    WithinRegion,
    /// Stops only at a function boundary.
    CrossSpawn,
    /// Stops at a function boundary, a `tasks` block, or a task body.
    Buffer,
}

#[derive(Clone)]
enum FrameKind {
    Function {
        /// Whether drops are written into this body.
        rewrite: bool,
        /// The body checked so far works with a raw pointer. A raw pointer into a struct
        /// keeps no borrow, so the struct's slot then lives to the end of its block.
        raw_pointers: bool,
    },
    Loop,
    /// A `spawn` region. A tensor it captures stays owned by the enclosing function, so a
    /// move inside the region does not reach owners outside it.
    Spawn,
    /// A `tasks` block. An exit that leaves it waits for its tasks before its drops.
    Tasks,
    /// The body of a task. A `return` in it leaves the task, so it drops only the owners of the
    /// task. A move in it still reaches the owners outside, which the task takes.
    Task {
        /// The owners from outside that the task takes, whose channel ends it tells the runtime
        /// about.
        holds: Vec<String>,
        /// The calls that tell it, for the start of the task body.
        calls: Vec<Statement>,
    },
    /// Shared with the copies of the drop state that a loop check or an exit keeps, so that
    /// a copy costs one count per open block. A change makes the frame its own first.
    Block(Rc<BlockFrame>),
}

impl FrameKind {
    /// The block frame to change, made unshared first.
    fn block_mut(&mut self) -> Option<&mut BlockFrame> {
        match self {
            FrameKind::Block(block) => Some(Rc::make_mut(block)),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct BlockFrame {
    owners: Vec<Owner>,
    /// What each statement of the block uses, and where each name has a `let`. It never
    /// changes after the block starts, so a frame made unshared keeps it shared.
    uses: Rc<BlockUseList>,
    /// The first line of each statement, and of the block's separate value.
    lines: Rc<[usize]>,
    /// The statement being checked.
    stmt: usize,
    edits: Box<Edits>,
    /// The position in `uses` of a separate value, `v` in `unsafe { ..; v }`: one
    /// after the last statement. What it uses is dropped after it.
    value_at: Option<usize>,
    /// The owners that a later `let` of the block hid, now under a name of their own.
    hidden: Vec<Hidden>,
    /// The borrows that a holder has of an owner declared after it.
    late_borrows: Vec<LateBorrow>,
    /// What the statement around the block moved before the block started. Each statement
    /// of the block starts with it, and the statement around gets it back at the block end.
    moved_before: Box<MovedNow>,
    /// Names the marks of [`exit_mark`] for this block.
    id: usize,
    /// The statements of the block with an exit inside them, which left a mark. The block's
    /// separate value is the position after the last statement.
    exits_in: BTreeSet<usize>,
}

/// What each statement of a block uses, nested uses included, and where each name has a
/// `let` in the block. A block's separate value is one more position after its statements.
#[derive(Clone, Default)]
pub(crate) struct BlockUseList {
    used: Vec<HashSet<String>>,
    lets: HashMap<String, Vec<usize>>,
    /// The variables that each statement gives a whole new value, `x = v` or `x += v`, nested
    /// statements included.
    assigned: Vec<HashSet<String>>,
}

impl BlockUseList {
    fn new(body: &[Statement], value: Option<&Expr>) -> Self {
        let mut list = BlockUseList::default();
        for (i, stmt) in body.iter().enumerate() {
            let mut used = HashSet::new();
            TypeChecker::extract_uses_stmt(stmt, &mut used);
            list.used.push(used);
            let mut assigned = HashSet::new();
            super::across_lanes::visit_stmts(std::slice::from_ref(stmt), &mut |s| {
                let lhs = match s {
                    Statement::Assign(a) => &a.lhs,
                    Statement::CompoundAssign(a) => &a.lhs,
                    _ => return,
                };
                if let Expr::Identifier(id) = lhs {
                    assigned.insert(id.name.to_string());
                }
            });
            list.assigned.push(assigned);
            if let Statement::LetDecl(l) = stmt {
                list.lets.entry(l.name.to_string()).or_default().push(i);
            }
        }
        if let Some(value) = value {
            let mut used = HashSet::new();
            TypeChecker::extract_uses_expr(value, &mut used);
            list.used.push(used);
        }
        // An empty block still has one position, so a drop has somewhere to go.
        if list.used.is_empty() {
            list.used.push(HashSet::new());
        }
        list
    }

    /// Whether a statement after `at` gives `name` a whole new value.
    fn assigned_after(&self, name: &str, at: usize) -> bool {
        self.assigned.iter().skip(at + 1).any(|a| a.contains(name))
    }

    /// The `let` that next hides `name` after `decl`, its own `let` (`None` for a parameter).
    fn hidden_at(&self, name: &str, decl: Option<usize>) -> Option<usize> {
        self.lets
            .get(name)?
            .iter()
            .copied()
            .find(|&i| decl.is_none_or(|d| i > d))
    }
}

/// What the statement being checked moved: whole owners as `(name, scope)`, and fields as
/// `(name, scope, path)`.
#[derive(Clone, Default)]
pub(crate) struct MovedNow {
    owners: HashSet<(String, usize)>,
    fields: HashSet<(String, usize, Vec<String>)>,
}

impl MovedNow {
    /// `owner` with the fields that the statement moved marked as moved, so that its drop leaves
    /// them out.
    fn without_moved_fields<'o>(&self, owner: &'o Owner) -> std::borrow::Cow<'o, Owner> {
        if !self
            .fields
            .iter()
            .any(|(name, scope, _)| *scope == owner.scope && *name == owner.name)
        {
            return std::borrow::Cow::Borrowed(owner);
        }
        let mut owner = owner.clone();
        for (name, scope, path) in &self.fields {
            if *scope == owner.scope && *name == owner.name {
                *owner.state(Some(path)).0 = Moved::Yes;
            }
        }
        std::borrow::Cow::Owned(owner)
    }
}

fn moved_now_has(moved_now: &HashSet<(String, usize)>, name: &str, scope: usize) -> bool {
    moved_now.iter().any(|(n, s)| *s == scope && n == name)
}

/// The drop-point state of the function being checked: one frame per open block, loop and
/// function or closure body.
#[derive(Clone, Default)]
pub(crate) struct DropFrames {
    frames: Vec<FrameKind>,
    /// Owners to add to the next block: a function's parameters, or the names a `match` arm
    /// binds by value, that need dropping. `pending_by` is what gave them.
    pending: Vec<(String, usize, Vec<GluePart>, bool, Type)>,
    pending_by: &'static str,
    /// A `match` arm takes the value that is moving, and another arm may not. The move is not
    /// certain, so the owner gets a flag. `pending_sets` set the flags at the start of the arm.
    arm_takes: bool,
    pending_sets: Vec<Statement>,
    /// What the statement being checked moved. A `return t` moves `t` on its way out.
    moved_now: MovedNow,
    /// Makes the names of the locals the rewrite adds unique.
    counter: usize,
    /// For each open `tasks` block, the statement of its body that joins its tasks before the
    /// drops of what they use, if it has one.
    tasks_joins: Vec<Option<usize>>,
    /// The borrows that the code being checked gave to a variable: the variable borrowed, and
    /// the variable that holds the borrow. The end of the statement reads them, while the two
    /// names still mean the same variables.
    given: Vec<(String, String)>,
    /// For each call being checked, the moves of its arguments. They happen when the call runs,
    /// so a `?` in a later argument returns while the value is still there to drop.
    calls: Vec<CallMoves>,
    /// The type of each `if`, `match` or `unsafe` block whose value `&` borrows and that has
    /// something to drop, by its position. Its statement drops it at the end.
    borrowed_block_values: HashMap<Span, Type>,
}

/// The moves of the arguments of one call, a struct literal or an enum variant.
#[derive(Clone, Default)]
struct CallMoves {
    /// With one operand, the moves happen at once: no later operand can leave first.
    defers: bool,
    /// The depth of the drop frames and of the scopes at the call. Only an argument at this
    /// depth waits for the call: a move in a block inside an argument happens in that block.
    frames: usize,
    scopes: usize,
    /// Each moved owner, its scope depth, and the path of the moved field.
    moves: Vec<(String, usize, Option<Vec<String>>)>,
}

impl DropFrames {
    /// Whether `name` is a live value whose drop at the end of its block can read a reference
    /// it holds: that drop is a use of what it borrows.
    /// Searches all open frames without scope depth for conservative borrow liveness.
    /// [`TypeChecker::drops_owner_reads_borrows`] checks the current scope instead.
    pub(crate) fn drop_reads_borrows(&self, name: &str) -> bool {
        for f in self.frames.iter().rev() {
            match f {
                FrameKind::Function { .. } | FrameKind::Spawn => return false,
                FrameKind::Loop | FrameKind::Tasks | FrameKind::Task { .. } => {}
                FrameKind::Block(block) => {
                    if let Some(o) = block
                        .owners
                        .iter()
                        .rev()
                        .find(|o| !o.hidden && o.name == name)
                    {
                        return o.drop_reads_borrows && o.moved != Moved::Yes;
                    }
                }
            }
        }
        false
    }

    /// `borrower` now holds a borrow of `base`.
    pub(crate) fn note_given(&mut self, base: &str, borrower: &str) {
        self.given.push((base.to_string(), borrower.to_string()));
    }

    /// The body being checked works with a raw pointer. A closure's pointer can point into
    /// the function around it, so every function open now is marked.
    pub(crate) fn note_raw_pointer(&mut self) {
        for f in &mut self.frames {
            if let FrameKind::Function { raw_pointers, .. } = f {
                *raw_pointers = true;
            }
        }
    }

    fn uses_raw_pointers(&self) -> bool {
        self.frames
            .iter()
            .rev()
            .find_map(|f| match f {
                FrameKind::Function { raw_pointers, .. } => Some(*raw_pointers),
                _ => None,
            })
            .unwrap_or(false)
    }
}

fn printing_requested() -> bool {
    std::env::var_os("VX_PRINT_DROPS").is_some()
}

fn ident(name: &str) -> Expr {
    Expr::Identifier(IdentifierExpr::new(name.into(), Span::default()))
}

fn drop_stmt(name: &str, flag: Option<&str>) -> Statement {
    Statement::Drop(DropStmt {
        name: name.into(),
        path: Vec::new(),
        call: None,
        limit: None,
        expr: None,
        flag: flag.map(Into::into),
        after_value: false,
        ends_lifetime: false,
        span: Span::default(),
        placement: None,
    })
}

/// The end of the lifetime of `name`'s stack slot. It needs no flag: after its last use, the
/// slot is not read again, whether or not the value was moved out of it.
fn lifetime_end(name: &str) -> Statement {
    Statement::Drop(DropStmt {
        name: name.into(),
        path: Vec::new(),
        call: None,
        limit: None,
        expr: None,
        flag: None,
        after_value: false,
        ends_lifetime: true,
        span: Span::default(),
        placement: None,
    })
}

/// The name of the marks that exits leave for the block frame `frame`.
fn exit_mark_name(frame: usize) -> String {
    format!("$exit{frame}")
}

/// An exit drops the owners of the blocks inside the statement that it leaves, and then the
/// owners of the block of that statement. The temporaries of the statement are dropped
/// between the two. They get their names only when the block ends, so the exit leaves this
/// mark there for them. It frees nothing, and the block removes it when it ends.
fn exit_mark(frame: usize) -> Statement {
    lifetime_end(&exit_mark_name(frame))
}

fn is_exit_mark(s: &Statement, mark: &str) -> bool {
    matches!(s, Statement::Drop(d) if d.ends_lifetime && d.name.as_ref() == mark)
}

/// Puts `drops` before each mark `mark` in `stmts`. Before a `return` with a value, they
/// wait for the value, as the other drops of the `return` do.
fn drops_before_marks(stmts: &mut Vec<Statement>, mark: &str, drops: &[Statement]) {
    let mut i = 0;
    while i < stmts.len() {
        if is_exit_mark(&stmts[i], mark) {
            let exit = stmts[i..].iter().find(|s| {
                matches!(
                    s,
                    Statement::Return(_) | Statement::Break(_) | Statement::Continue(_)
                )
            });
            let value = matches!(
                exit,
                Some(Statement::Return(ReturnStmt { expr: Some(_), .. }))
            );
            let at = drops
                .iter()
                .cloned()
                .map(|d| if value { after_value(d) } else { d });
            stmts.splice(i..i, at);
            // To the mark again: an outer statement puts its drops after these.
            i += drops.len();
        }
        i += 1;
    }
}

/// Whether an exit inside `e` left the mark `mark`.
fn has_exit_mark(e: &mut Expr, mark: &str) -> bool {
    let mut found = false;
    blocks_in_expr(e, &mut |stmts| {
        found |= stmts.iter().any(|s| is_exit_mark(s, mark))
    });
    found
}

/// The statement lists that `e` holds itself: the branches of an `if`, the arms of a `match`,
/// and the statements of a block.
fn block_lists(e: &mut Expr) -> Vec<&mut Vec<Statement>> {
    match e {
        Expr::UnsafeBlock(b) => vec![&mut b.stmts],
        Expr::ComptimeBlock(b) => vec![&mut b.stmts],
        Expr::SpawnOn(b) => vec![&mut b.stmts],
        Expr::TaskBlock(b) => vec![&mut b.stmts],
        Expr::If(i) => std::iter::once(&mut i.then_block)
            .chain(i.else_block.as_mut())
            .collect(),
        Expr::Match(m) => m.arms.iter_mut().map(|a| &mut a.body).collect(),
        _ => Vec::new(),
    }
}

/// Calls `f` on `stmts` and on the bodies of the loops in it, but not on the blocks of its
/// expressions.
fn loop_bodies(stmts: &mut Vec<Statement>, f: &mut dyn FnMut(&mut Vec<Statement>)) {
    f(stmts);
    for s in stmts.iter_mut() {
        match s {
            Statement::ForLoop(l) => loop_bodies(&mut l.body, f),
            Statement::Loop(l) => loop_bodies(&mut l.body, f),
            _ => {}
        }
    }
}

/// Calls `f` on each statement list inside `e`, once.
fn blocks_in_expr(e: &mut Expr, f: &mut dyn FnMut(&mut Vec<Statement>)) {
    crate::syntax::visit_expr_mut(e, &mut |x| {
        for stmts in block_lists(x) {
            loop_bodies(stmts, f);
        }
    });
}

/// Calls `f` on `stmts` and on each statement list inside it, once.
fn blocks_in_list(stmts: &mut Vec<Statement>, f: &mut dyn FnMut(&mut Vec<Statement>)) {
    loop_bodies(stmts, f);
    crate::syntax::visit_exprs_mut(stmts, &mut |x| {
        for stmts in block_lists(x) {
            loop_bodies(stmts, f);
        }
    });
}

/// Calls `f` on each statement list inside `stmt`, once.
fn blocks_in_stmt(stmt: &mut Statement, f: &mut dyn FnMut(&mut Vec<Statement>)) {
    match stmt {
        Statement::ForLoop(l) => loop_bodies(&mut l.body, f),
        Statement::Loop(l) => loop_bodies(&mut l.body, f),
        _ => {}
    }
    crate::syntax::visit_exprs_mut(std::slice::from_mut(stmt), &mut |x| {
        for stmts in block_lists(x) {
            loop_bodies(stmts, f);
        }
    });
}

/// `*call() = ..` becomes `*reference = ..`, and `(*call()).f = ..` becomes `reference.f = ..`.
fn reroot_place(place: &mut Expr, reference: &str) {
    match place {
        Expr::MemberAccess(m) if matches!(*m.base, Expr::Dereference(_)) => {
            *m.base = ident(reference)
        }
        Expr::MemberAccess(m) => reroot_place(&mut m.base, reference),
        Expr::Dereference(d) => {
            assert!(
                matches!(*d.expr, Expr::FunctionCall(_)),
                "not a write through a call"
            );
            *d.expr = ident(reference);
        }
        _ => unreachable!("not a write through a call"),
    }
}

/// An owner that may have moved as a whole took its fields with it, so each place that sets
/// its flag also sets the flags of its fields that may have moved on their own. The drop of
/// such a field then needs only the field's flag, whichever path moved what.
fn set_field_flags_with_owner(owner: &Owner, body: &mut Vec<Statement>, value: Option<&mut Expr>) {
    let (Moved::Maybe, Some(owner_flag)) = (owner.moved, owner.flag.as_deref()) else {
        return;
    };
    let field_flags: Vec<&str> = owner
        .fields
        .iter()
        .filter(|f| f.moved == Moved::Maybe)
        .filter_map(|f| f.flag.as_deref())
        .collect();
    if field_flags.is_empty() {
        return;
    }
    let mut set_too = |stmts: &mut Vec<Statement>| {
        let mut i = 0;
        while i < stmts.len() {
            if sets_flag(&stmts[i], owner_flag) {
                let sets = field_flags.iter().map(|f| assign_stmt(f, ident("true")));
                stmts.splice(i + 1..i + 1, sets);
                i += field_flags.len();
            }
            i += 1;
        }
    };
    blocks_in_list(body, &mut set_too);
    if let Some(value) = value {
        blocks_in_expr(value, &mut set_too);
    }
}

/// Whether `s` is `flag = true`, which says that the owner of `flag` moved.
fn sets_flag(s: &Statement, flag: &str) -> bool {
    let Statement::Assign(a) = s else {
        return false;
    };
    matches!(&a.lhs, Expr::Identifier(id) if id.name.as_ref() == flag)
        && matches!(&a.rhs, Expr::Identifier(id) if id.name.as_ref() == "true")
}

/// A drop that runs once the statement it precedes has computed its value.
fn after_value(mut s: Statement) -> Statement {
    if let Statement::Drop(d) = &mut s {
        d.after_value = true;
    }
    s
}

fn assign_stmt(name: &str, value: Expr) -> Statement {
    Statement::Assign(AssignStmt::new(ident(name), value, Span::default()))
}

/// Whether `stmt` is `__vx_moved_N = true;`, which says that a branch moved an owner.
pub(crate) fn sets_a_moved_flag(stmt: &Statement) -> bool {
    matches!(stmt, Statement::Assign(a)
        if matches!(&a.lhs, Expr::Identifier(id) if id.name.starts_with("__vx_moved_"))
        && matches!(&a.rhs, Expr::Identifier(id) if id.name.as_ref() == "true"))
}

fn let_stmt(name: &str, is_mut: bool, ty: Type, value: Expr) -> Statement {
    Statement::LetDecl(LetDeclStmt {
        local: None,
        name: name.into(),
        is_mut,
        ty_ann: Some(ty),
        expr: value,
        span: Span::default(),
    })
}

/// Renames free occurrences of `from` to `to` in `stmts`, stopping at a `let` that shadows
/// `from`. Returns true if a top-level `let` in `stmts` shadowed `from`. With `forget`, `to` is
/// a new variable, and a renamed use loses its ID.
fn rename_free_in_stmts(stmts: &mut [Statement], from: &str, to: &str, forget: bool) -> bool {
    for s in stmts {
        match s {
            Statement::LetDecl(l) => {
                rename_free_in_expr(&mut l.expr, from, to, forget);
                if l.name.as_ref() == from {
                    return true;
                }
            }
            Statement::Return(r) => {
                if let Some(e) = &mut r.expr {
                    rename_free_in_expr(e, from, to, forget);
                }
            }
            Statement::ExprStmt(e) => rename_free_in_expr(&mut e.expr, from, to, forget),
            Statement::ForLoop(l) => {
                rename_free_in_expr(&mut l.iterable, from, to, forget);
                if l.iter != from {
                    for e in &mut l.invariants {
                        rename_free_in_expr(e, from, to, forget);
                    }
                    rename_free_in_stmts(&mut l.body, from, to, forget);
                }
            }
            Statement::Loop(l) => {
                for e in &mut l.invariants {
                    rename_free_in_expr(e, from, to, forget);
                }
                rename_free_in_stmts(&mut l.body, from, to, forget);
            }
            Statement::Assign(a) => {
                rename_free_in_expr(&mut a.lhs, from, to, forget);
                rename_free_in_expr(&mut a.rhs, from, to, forget);
            }
            Statement::CompoundAssign(a) => {
                rename_free_in_expr(&mut a.lhs, from, to, forget);
                rename_free_in_expr(&mut a.rhs, from, to, forget);
            }
            Statement::Assert(a) => rename_free_in_expr(&mut a.expr, from, to, forget),
            Statement::Drop(d) => {
                if d.name.as_ref() == from {
                    d.name = to.into();
                }
                if let Some(e) = &mut d.expr {
                    rename_free_in_expr(e, from, to, forget);
                }
                if let Some(e) = &mut d.limit {
                    rename_free_in_expr(e, from, to, forget);
                }
            }
            Statement::Break(b) => {
                if let Some(e) = &mut b.tasks_value {
                    rename_free_in_expr(e, from, to, forget);
                }
            }
            Statement::Continue(_) | Statement::MacroCall(_) | Statement::Error(_) => {}
        }
    }
    false
}

/// Renames free occurrences of `from` to `to` in `e`, leaving inner bindings of `from` intact.
fn rename_free_in_expr(e: &mut Expr, from: &str, to: &str, forget: bool) {
    crate::syntax::visit_expr_mut_pruned(e, &mut |x| match x {
        Expr::Identifier(id) if id.name.as_ref() == from => {
            id.name = to.into();
            if forget {
                id.local = None;
            }
            false
        }
        Expr::If(i) => {
            rename_free_in_expr(&mut i.cond, from, to, forget);
            rename_free_in_stmts(&mut i.then_block, from, to, forget);
            if let Some(b) = &mut i.else_block {
                rename_free_in_stmts(b, from, to, forget);
            }
            false
        }
        Expr::Match(m) => {
            rename_free_in_expr(&mut m.expr, from, to, forget);
            for arm in &mut m.arms {
                if !pattern_binds(&arm.pattern, from) {
                    rename_free_in_stmts(&mut arm.body, from, to, forget);
                }
            }
            false
        }
        Expr::Closure(c) => {
            if !c.params.iter().any(|(n, _)| n.as_ref() == from) {
                for (n, _) in &mut c.captures {
                    if n.as_ref() == from {
                        *n = to.into();
                    }
                }
                rename_free_in_expr(&mut c.body, from, to, forget);
            }
            false
        }
        Expr::UnsafeBlock(b) => {
            for n in b.takes.iter_mut().filter(|n| n.as_ref() == from) {
                *n = to.into();
            }
            if !rename_free_in_stmts(&mut b.stmts, from, to, forget) {
                if let Some(r) = &mut b.ret {
                    rename_free_in_expr(r, from, to, forget);
                }
            }
            false
        }
        Expr::ComptimeBlock(b) => {
            if !rename_free_in_stmts(&mut b.stmts, from, to, forget) {
                if let Some(r) = &mut b.ret {
                    rename_free_in_expr(r, from, to, forget);
                }
            }
            false
        }
        Expr::SpawnOn(b) => {
            if !rename_free_in_stmts(&mut b.stmts, from, to, forget) {
                if let Some(r) = &mut b.ret {
                    rename_free_in_expr(r, from, to, forget);
                }
            }
            false
        }
        Expr::TaskBlock(b) => {
            if !rename_free_in_stmts(&mut b.stmts, from, to, forget) {
                if let Some(r) = &mut b.ret {
                    rename_free_in_expr(r, from, to, forget);
                }
            }
            false
        }
        _ => true,
    });
}

fn pattern_binds(p: &Pattern, name: &str) -> bool {
    match p {
        Pattern::Identifier(n, _) => n.as_ref() == name,
        Pattern::EnumVariant {
            payload: Some(parts),
            ..
        } => parts.iter().any(|p| pattern_binds(p, name)),
        _ => false,
    }
}

/// Gives the owner `h` its new name from where it is declared to `h.at`, or to the end of the
/// block when `h.at` is `None`. A parameter or a name of an arm is declared outside the block,
/// so the `let` that moves it to its new name is returned.
fn rename_hidden_owner(
    body: &mut [Statement],
    edits: &mut Edits,
    value: Option<&mut Expr>,
    h: &Hidden,
) -> Option<Statement> {
    let start = match h.decl {
        Some(d) => {
            let Statement::LetDecl(l) = &mut body[d] else {
                panic!("an owner with a statement is declared by a `let`");
            };
            assert_eq!(l.name.as_ref(), h.from, "the `let` declares the owner");
            l.name = h.to.as_str().into();
            d + 1
        }
        None => 0,
    };
    let end = h.at.unwrap_or(body.len());
    // A parameter or a name of an arm keeps its own name. The `let` below is a new variable.
    let forget = h.decl.is_none();
    rename_free_in_stmts(&mut body[start..end], &h.from, &h.to, forget);
    if let Some(at) = h.at {
        let Statement::LetDecl(l) = &mut body[at] else {
            panic!("only a `let` hides an owner");
        };
        rename_free_in_expr(&mut l.expr, &h.from, &h.to, forget);
    } else if let Some(v) = value {
        rename_free_in_expr(v, &h.from, &h.to, forget);
    }
    let after_end = h.at.unwrap_or(body.len() + 1);
    for (_, stmts) in edits
        .lets
        .range_mut(start..=end)
        .chain(edits.before.range_mut(start..=end))
        .chain(edits.after.range_mut(h.decl.unwrap_or(0)..after_end))
    {
        rename_free_in_stmts(stmts, &h.from, &h.to, forget);
    }
    for (k, (stmts, _)) in edits.assign.iter_mut() {
        if (start..end).contains(k) {
            rename_free_in_stmts(stmts, &h.from, &h.to, forget);
        }
    }
    h.decl
        .is_none()
        .then(|| let_stmt(&h.to, true, h.ty.clone(), ident(&h.from)))
}

/// Returns `owner` under the name `rename_hidden_owner` gave it when an inner block hid it.
fn owner_for_drop<'o>(owner: &'o Owner, hidden: &[Hidden]) -> std::borrow::Cow<'o, Owner> {
    let Some(h) = hidden
        .iter()
        .find(|h| h.at.is_none() && h.decl == owner.decl && h.from == owner.name)
    else {
        return std::borrow::Cow::Borrowed(owner);
    };
    let mut renamed = owner.clone();
    renamed.name = h.to.clone();
    std::borrow::Cow::Owned(renamed)
}

/// `drop owner`, naming its flag when it may have been moved, and then the end of its slot's
/// lifetime. In a function with raw pointers, an owner with something to drop keeps its old
/// drop point, which can come before the end of its block, so its slot gets no end.
fn owner_drop(owner: &Owner, raw_pointers: bool) -> Vec<Statement> {
    let flag = match owner.moved {
        Moved::Maybe => owner.flag.as_deref(),
        _ if owner.starts_as_view => owner.flag.as_deref(),
        _ => None,
    };
    let mut out = owner_glue_drops(owner, flag);
    if owner.ends_lifetime && (owner.only_ends_lifetime() || !raw_pointers) {
        out.push(lifetime_end(&owner.name));
    }
    out
}

/// Whether the `drop` of the holder of `late` runs when the block is left now, and can then
/// read the owner that it borrows. `moved_now` are the owners the exit itself moves.
fn holder_drop_reads(
    late: &LateBorrow,
    owners: &[Owner],
    moved_now: &HashSet<(String, usize)>,
) -> bool {
    let live = |o: &Owner| o.moved != Moved::Yes && !moved_now_has(moved_now, &o.name, o.scope);
    live(&owners[late.holder]) && live(&owners[late.borrowed])
}

/// The order in which a block that is left drops its owners, as positions in `owners`: the
/// reverse of the order they are declared in. An owner that only frees memory, and that a
/// holder declared before it borrows, moves to just after that holder. The program cannot see
/// when memory is freed, and the `drop` of the holder can still read the owner.
fn drop_order(
    owners: &[Owner],
    late_borrows: &[LateBorrow],
    moved_now: &HashSet<(String, usize)>,
) -> Vec<usize> {
    // For each owner that moves, the first holder that borrows it.
    let mut after: HashMap<usize, usize> = HashMap::new();
    for late in late_borrows {
        if holder_drop_reads(late, owners, moved_now) && !owners[late.borrowed].runs_a_drop_impl() {
            let holder = after.entry(late.borrowed).or_insert(late.holder);
            *holder = (*holder).min(late.holder);
        }
    }
    if after.is_empty() {
        return (0..owners.len()).rev().collect();
    }
    let mut order = Vec::with_capacity(owners.len());
    for k in (0..owners.len()).rev() {
        if after.contains_key(&k) {
            continue;
        }
        order.push(k);
        order.extend(
            (k + 1..owners.len())
                .rev()
                .filter(|j| after.get(j) == Some(&k)),
        );
    }
    order
}

/// The late borrows that are an error when the block is left now, as positions in
/// `late_borrows`. The `drop` of the borrowed owner runs code, so it keeps its place before
/// the `drop` of the holder, which could then read a value that is gone.
fn late_borrows_dropped_too_soon(
    owners: &[Owner],
    late_borrows: &[LateBorrow],
    moved_now: &HashSet<(String, usize)>,
) -> Vec<usize> {
    (0..late_borrows.len())
        .filter(|&k| {
            let late = &late_borrows[k];
            !late.reported
                && holder_drop_reads(late, owners, moved_now)
                && owners[late.borrowed].runs_a_drop_impl()
        })
        .collect()
}

/// Whether `owner` is dropped at the end of its block. In a function with raw pointers, a
/// struct with nothing to drop waits for it, as in Rust.
fn waits_for_block_end(owner: &Owner, raw_pointers: bool) -> bool {
    owner.to_block_end || (raw_pointers && owner.only_ends_lifetime())
}

/// The drops of what `owner` still holds: a field moved out is left out, and one that may
/// have been is dropped under its own flag.
fn owner_glue_drops(owner: &Owner, flag: Option<&str>) -> Vec<Statement> {
    let mut out = Vec::new();
    for part in &owner.glue {
        let moved = owner.fields.iter().find(|f| {
            f.moved != Moved::No
                && part.path.len() >= f.path.len()
                && part
                    .path
                    .iter()
                    .zip(&f.path)
                    .all(|((field, _), moved)| field.as_ref() == moved)
        });
        match moved {
            Some(f) if f.moved == Moved::Yes => {}
            Some(f) => out.extend(glue_drops(
                &owner.name,
                std::slice::from_ref(part),
                f.flag.as_deref(),
            )),
            None => out.extend(glue_drops(&owner.name, std::slice::from_ref(part), flag)),
        }
    }
    out
}

/// `match place { E::V(p0, _) => { drops of p0 } .. _ => {} }`: the active variant's payload
/// dropped, element by element. `name` keeps the names it binds apart from others.
fn payload_match(name: &str, place: Expr, payload: &EnumGlue) -> Expr {
    let mut arms = Vec::new();
    for (variant, elems) in &payload.arms {
        let mut patterns = Vec::new();
        let mut body = Vec::new();
        for (k, glue) in elems.iter().enumerate() {
            match glue {
                Some(glue) => {
                    let bound = format!("{name}__payload{k}");
                    patterns.push(Pattern::Identifier(bound.as_str().into(), None));
                    body.extend(glue_drops(&bound, glue, None));
                }
                None => patterns.push(Pattern::Wildcard),
            }
        }
        arms.push(MatchArm {
            pattern: Pattern::variant_of(&payload.ty, variant.clone(), Some(patterns)),
            body,
            span: Span::default(),
        });
    }
    arms.push(MatchArm {
        pattern: Pattern::Wildcard,
        body: Vec::new(),
        span: Span::default(),
    });
    Expr::Match(MatchExpr::new(Box::new(place), arms, Span::default()))
}

/// The drops that run `glue` on `name`.
fn glue_drops(name: &str, glue: &[GluePart], flag: Option<&str>) -> Vec<Statement> {
    glue_drops_at(name, None, glue, flag)
}

/// The drops that run `glue` on the value at `base`, a place reached from the variable `name`
/// (`b.v`, `*out`), or on `name` itself when `base` is `None`.
fn glue_drops_at(
    name: &str,
    base: Option<&Expr>,
    glue: &[GluePart],
    flag: Option<&str>,
) -> Vec<Statement> {
    glue.iter()
        .map(|part| {
            let mut place = base.cloned().unwrap_or_else(|| ident(name));
            for (field, struct_ty) in &part.path {
                let mut access =
                    MemberAccessExpr::new(Box::new(place), field.clone(), Span::default());
                access.struct_ty = Some(struct_ty.clone());
                place = Expr::MemberAccess(access);
            }
            if let Some(payload) = &part.payload {
                return Statement::Drop(DropStmt {
                    name: name.into(),
                    path: part.path.iter().map(|(f, _)| f.clone()).collect(),
                    call: None,
                    limit: None,
                    expr: Some(Box::new(payload_match(name, place, payload))),
                    flag: flag.map(Into::into),
                    after_value: false,
                    ends_lifetime: false,
                    span: Span::default(),
                    placement: None,
                });
            }
            // `wait_limit_nanos(&place)`, which the code before the call of `drop` asks. An impl
            // has a copy of it only when the resolver saw `core::ops`, so without one the limit
            // is the default itself.
            let limit = part.call.as_ref().map(|_| {
                Box::new(match &part.limit {
                    Some(limit) => Expr::FunctionCall(FunctionCallExpr::new(
                        limit.clone(),
                        None,
                        vec![Expr::Borrow(BorrowExpr::new(
                            Box::new(place.clone()),
                            false,
                            Span::default(),
                        ))],
                        Span::default(),
                    )),
                    None => Expr::Number(NumberExpr::new(
                        (DEFAULT_WAIT_LIMIT_SECS * 1_000_000_000).to_string(),
                        Some(ElementType::I64),
                        Span::default(),
                    )),
                })
            });
            let expr = match &part.call {
                Some(call) => Some(Expr::FunctionCall(FunctionCallExpr::new(
                    call.clone(),
                    None,
                    vec![Expr::Borrow(BorrowExpr::new(
                        Box::new(place),
                        true,
                        Span::default(),
                    ))],
                    Span::default(),
                ))),
                None if part.path.is_empty() && base.is_none() => None,
                None => Some(place),
            };
            Statement::Drop(DropStmt {
                name: name.into(),
                path: part.path.iter().map(|(f, _)| f.clone()).collect(),
                call: part.call.clone(),
                limit,
                expr: expr.map(Box::new),
                flag: flag.map(Into::into),
                after_value: false,
                ends_lifetime: false,
                span: Span::default(),
                placement: part.placement.clone(),
            })
        })
        .collect()
}

impl<'a> TypeChecker<'a> {
    /// Whether drops are written into the function being checked.
    /// A body that already holds its drops is checked again without being rewritten; its drops
    /// were printed the first time.
    fn printing(&self) -> bool {
        printing_requested() && self.drops_rewriting()
    }

    pub(crate) fn drops_rewriting(&self) -> bool {
        !self.speculating
            && self.borrow.drops.frames.iter().rev().find_map(|f| match f {
                FrameKind::Function { rewrite, .. } => Some(*rewrite),
                _ => None,
            }) == Some(true)
    }

    /// `for n in it { .. }` over an iterator whose items need dropping: the loop binds a hidden
    /// name, and the body starts with `let n = <hidden>;`. `n` is then a variable of the body,
    /// dropped at the end of each pass and on `break`, `continue` and `return`, as in Rust.
    pub(crate) fn drops_bind_loop_item(
        &mut self,
        iter: &mut String,
        local: &mut Option<crate::syntax::LocalId>,
        body: &mut Vec<Statement>,
        item_ty: &Type,
    ) {
        if !self.drops_rewriting() || self.drops_glue(item_ty).is_empty() {
            return;
        }
        let item = self.drops_fresh("item");
        let user = std::mem::replace(iter, item.clone());
        let is_mut = crate::hir::check::raw::body_reassigns(body, &user);
        let mut user_let = let_stmt(&user, is_mut, item_ty.clone(), ident(&item));
        // The program's loop variable is now this `let`.
        if let Statement::LetDecl(l) = &mut user_let {
            l.local = local.take();
        }
        body.insert(0, user_let);
    }

    pub(crate) fn drops_fresh(&mut self, what: &str) -> String {
        self.borrow.drops.counter += 1;
        format!("__vx_{what}_{}", self.borrow.drops.counter)
    }

    /// What dropping a value of type `ty` does, in order: its `Drop` impl's `drop`, then each
    /// field's, in declaration order. Empty for a type with nothing to drop.
    pub(crate) fn drops_glue(&mut self, ty: &Type) -> Vec<GluePart> {
        self.drops_glue_at(ty, 0)
    }

    fn drops_glue_at(&mut self, ty: &Type, depth: usize) -> Vec<GluePart> {
        assert!(depth < 64, "a struct that holds itself: {ty:?}");
        match ty {
            Type::Tensor(..) => vec![GluePart {
                path: Vec::new(),
                call: None,
                limit: None,
                payload: None,
                placement: ty.placement().cloned(),
            }],
            // The same value as the type inside, with a proof attached.
            Type::Verified(inner) | Type::Distinct(inner) | Type::DisjointRanges(inner) => {
                self.drops_glue_at(inner, depth)
            }
            // A tensor pinned to a device is in that device's memory, so its plugin frees it.
            // A struct field is not a transfer's result, so the pin on its type is all the drop
            // has to go on. A part with a `call` frees through its own `Drop` impl instead.
            Type::Pinned(inner, topology) => {
                let mut glue = self.drops_glue_at(inner, depth);
                for part in glue.iter_mut().filter(|p| p.call.is_none()) {
                    if part.placement.is_none() {
                        part.placement = Some(crate::syntax::Placement::on(topology.clone()));
                    }
                }
                glue
            }
            // A type is often written as a struct before anything knows it names an enum, so
            // the declarations decide.
            _ if self.drops_enum_decl(ty).is_some() => self.drops_enum_glue(ty, depth),
            Type::Struct(..) | Type::GenericInstance(..) => {
                if self.is_copy(ty) {
                    return Vec::new();
                }
                // A closure's environment holds references and copies, which need no drop, and
                // each value that its body moves. A call of the closure takes those values, so
                // the closure frees them only when no call ran. Its fields give that glue.
                // `core::mem::ManuallyDrop` is the one struct whose value is never dropped:
                // `forget` is built on it, as in Rust.
                let name = ty.to_string();
                if name == "ManuallyDrop" || name.starts_with("ManuallyDrop<") {
                    return Vec::new();
                }
                let Some(fields) = self.drops_struct_fields(ty) else {
                    return Vec::new();
                };
                let mut glue = Vec::new();
                if let Some(call) = self.drops_impl_call(ty) {
                    glue.push(GluePart {
                        path: Vec::new(),
                        call: Some(call),
                        limit: self.drops_impl_method(ty, "wait_limit_nanos"),
                        payload: None,
                        placement: None,
                    });
                }
                let struct_ty = ty.clone();
                for (field, field_ty) in fields {
                    for mut part in self.drops_glue_at(&field_ty, depth + 1) {
                        part.path.insert(0, (field.clone(), struct_ty.clone()));
                        glue.push(part);
                    }
                }
                glue
            }
            _ => Vec::new(),
        }
    }

    /// A task that takes `name`, an owner of the block of frame `k`, holds each channel end in
    /// it from its start. So the task tells the runtime at its start, for the deadlock report
    /// (docs/discussions/deadlock_report_cycle_of_waits.md, option B).
    fn drops_task_holds_ends(&mut self, name: &str, k: usize, idx: usize, top: usize) {
        let frames = &self.borrow.drops.frames;
        let Some(t) = (k + 1..top).find(|&i| matches!(frames[i], FrameKind::Task { .. })) else {
            return;
        };
        let FrameKind::Block(block) = &frames[k] else {
            unreachable!("a moved owner is in the block of its frame");
        };
        let ty = block.owners[idx].ty.clone();
        let mut paths = Vec::new();
        self.drops_channel_end_paths(&ty, &mut Vec::new(), &mut paths, 0);
        let frames = &mut self.borrow.drops.frames;
        let FrameKind::Task { holds, calls } = &mut frames[t] else {
            unreachable!("frame {t} is a task");
        };
        if paths.is_empty() || holds.iter().any(|h| h == name) {
            return;
        }
        holds.push(name.to_string());
        calls.extend(paths.into_iter().map(|(path, end_ty, sender)| {
            let mut place = ident(name);
            for (field, struct_ty) in path {
                let mut access = MemberAccessExpr::new(Box::new(place), field, Span::default());
                access.struct_ty = Some(struct_ty);
                place = Expr::MemberAccess(access);
            }
            let mut words = MemberAccessExpr::new(Box::new(place), "words".into(), Span::default());
            words.struct_ty = Some(end_ty);
            let kind = NumberExpr::new(
                i32::from(sender).to_string(),
                Some(ElementType::I32),
                Span::default(),
            );
            Statement::ExprStmt(ExprStmtStmt::new(
                Expr::FunctionCall(FunctionCallExpr::new(
                    TASK_HOLDS_AN_END.into(),
                    None,
                    vec![Expr::MemberAccess(words), Expr::Number(kind)],
                    Span::default(),
                )),
                true,
                Span::default(),
            ))
        }));
    }

    /// Each `Sender` and `Receiver` in a value of type `ty`, through the fields of structs: the
    /// path of fields to it, each with the type of its struct, the type of the end, and whether
    /// it is a `Sender`. An end in an enum, behind a pointer or in a collection is not found.
    fn drops_channel_end_paths(
        &mut self,
        ty: &Type,
        path: &mut Vec<(crate::symbol::Symbol, Type)>,
        found: &mut Vec<ChannelEndPath>,
        depth: usize,
    ) {
        assert!(depth < 64, "a struct that holds itself: {ty:?}");
        if !matches!(ty, Type::Struct(..) | Type::GenericInstance(..))
            || self.drops_enum_decl(ty).is_some()
        {
            return;
        }
        for (marker, sender) in [(SENDER_OF_A_CHANNEL, true), (RECEIVER_OF_A_CHANNEL, false)] {
            let blocks = self.env.impls.get(marker).cloned().unwrap_or_default();
            if blocks
                .iter()
                .any(|ib| self.unify_types(&ib.target_type, ty, &mut HashMap::new()))
            {
                found.push((path.clone(), ty.clone(), sender));
                return;
            }
        }
        for (field, field_ty) in self.drops_struct_fields(ty).unwrap_or_default() {
            path.push((field, ty.clone()));
            self.drops_channel_end_paths(&field_ty, path, found, depth + 1);
            path.pop();
        }
    }

    /// The declaration of the enum `ty` names, and its type arguments.
    fn drops_enum_decl(&self, ty: &Type) -> Option<(decl::EnumDecl, Vec<Type>)> {
        let (name, args): (&crate::symbol::Symbol, Vec<Type>) = match ty {
            Type::Enum(name, _) | Type::Struct(name, _) => (name, Vec::new()),
            Type::GenericInstance(base, args) => match base.as_ref() {
                Type::Enum(name, _) | Type::Struct(name, _) => (name, args.clone()),
                _ => return None,
            },
            _ => return None,
        };
        let base = name.split('<').next().unwrap_or(name);
        let decl = (*self.env.enums.get(base)?).clone();
        Some((decl, args))
    }

    /// An enum's glue: its `Drop` impl's `drop`, then the active variant's payload.
    fn drops_enum_glue(&mut self, ty: &Type, depth: usize) -> Vec<GluePart> {
        if self.is_copy(ty) {
            return Vec::new();
        }
        let Some((decl, args)) = self.drops_enum_decl(ty) else {
            return Vec::new();
        };
        let mapping: HashMap<crate::symbol::Symbol, Type> = decl
            .generics
            .iter()
            .map(|g| crate::symbol::Symbol::from(g.name()))
            .zip(args.iter().cloned())
            .collect();
        let mut arms = Vec::new();
        for (variant, payload) in &decl.variants {
            let elems: Vec<Option<Vec<GluePart>>> = payload
                .iter()
                .flatten()
                .map(|t| {
                    let glue = self.drops_glue_at(&t.substitute(&mapping), depth + 1);
                    (!glue.is_empty()).then_some(glue)
                })
                .collect();
            if elems.iter().any(Option::is_some) {
                arms.push((variant.clone(), elems));
            }
        }
        let mut glue = Vec::new();
        if let Some(call) = self.drops_impl_call(ty) {
            glue.push(GluePart {
                path: Vec::new(),
                call: Some(call),
                limit: self.drops_impl_method(ty, "wait_limit_nanos"),
                payload: None,
                placement: None,
            });
        }
        if !arms.is_empty() {
            glue.push(GluePart {
                path: Vec::new(),
                call: None,
                limit: None,
                payload: Some(EnumGlue {
                    ty: ty.clone(),
                    arms,
                }),
                placement: None,
            });
        }
        glue
    }

    /// The fields of struct type `ty`, with its type arguments put in. `None` when `ty` is not
    /// a struct.
    fn drops_struct_fields(&self, ty: &Type) -> Option<Vec<(crate::symbol::Symbol, Type)>> {
        let (name, args): (&crate::symbol::Symbol, &[Type]) = match ty {
            Type::Struct(name, _) => (name, &[]),
            Type::GenericInstance(base, args) => match base.as_ref() {
                Type::Struct(name, _) => (name, args.as_slice()),
                _ => return None,
            },
            _ => return None,
        };
        let base = name.split('<').next().unwrap_or(name);
        let decl = match self.env.structs.get(base) {
            Some(s) => (*s).clone(),
            None => self
                .mono
                .generated_structs
                .iter()
                .find(|s| s.name.as_ref() == base)?
                .clone(),
        };
        let mapping: HashMap<crate::symbol::Symbol, Type> = decl
            .generics
            .iter()
            .map(|g| crate::symbol::Symbol::from(g.name()))
            .zip(args.iter().cloned())
            .collect();
        Some(
            decl.fields
                .iter()
                .map(|(n, t)| (n.clone(), t.substitute(&mapping)))
                .collect(),
        )
    }

    /// The mangled name of `ty`'s `Drop::drop`, instantiated for `ty` when the impl is
    /// generic, or `None` when `ty` does not implement `Drop`.
    pub(crate) fn drops_impl_call(&mut self, ty: &Type) -> Option<crate::symbol::Symbol> {
        self.drops_impl_method(ty, "drop")
    }

    /// The mangled name of the method `method` of `ty`'s `Drop` impl, as for `drop`. A default
    /// method, such as `wait_limit`, is in the impl too.
    pub(crate) fn drops_impl_method(
        &mut self,
        ty: &Type,
        method: &str,
    ) -> Option<crate::symbol::Symbol> {
        let impls: Vec<&decl::ImplBlock> = self.env.impls.get("Drop")?.clone();
        let base_name = |t: &Type| -> Option<String> {
            match t {
                Type::Struct(n, _) | Type::Enum(n, _) => {
                    Some(n.split('<').next().unwrap_or(n).to_string())
                }
                Type::GenericInstance(b, _) => match b.as_ref() {
                    Type::Struct(n, _) | Type::Enum(n, _) => {
                        Some(n.split('<').next().unwrap_or(n).to_string())
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        let want = base_name(ty)?;
        let ib = impls
            .into_iter()
            .find(|ib| base_name(&ib.target_type).as_deref() == Some(want.as_str()))?;
        let method = ib
            .methods
            .iter()
            .find(|m| m.name.as_ref() == method)?
            .clone();
        let mut mapping = HashMap::new();
        self.unify_types(&ib.target_type, ty, &mut mapping);
        let (_, name) = self.instantiate_impl_method(&method, &mapping, ty, ib)?;
        Some(name.into())
    }

    /// A function or closure body begins. `params` are its parameters taken by value.
    pub(crate) fn drops_enter_function(&mut self, params: Vec<(String, Type)>, body: &[Statement]) {
        let scope = self.scopes.len() - 1;
        let params: Vec<(String, Vec<GluePart>, bool, Type)> = params
            .into_iter()
            .map(|(name, ty)| {
                let glue = self.drops_glue(&ty);
                (name, glue, self.drop_reads_a_reference(&ty), ty)
            })
            .filter(|(_, glue, _, _)| !glue.is_empty())
            .collect();
        let already = body.iter().any(|s| {
            let mut uses = HashSet::new();
            Self::extract_uses_stmt(s, &mut uses);
            uses.contains(DROP_MARK)
        });
        let rewrite = !already;
        let d = &mut self.borrow.drops;
        d.frames.push(FrameKind::Function {
            rewrite,
            raw_pointers: false,
        });
        d.pending = params
            .into_iter()
            .map(|(p, glue, reads, ty)| (p, scope, glue, reads, ty))
            .collect();
        d.pending_by = "the function";
    }

    /// A `match` arm takes the value it matched: the names it binds own their parts of it, and
    /// the arm's block drops them, as a function body drops its parameters.
    pub(crate) fn drops_bind_arm(&mut self, names: &[crate::symbol::Symbol]) {
        let scope = self.scopes.len() - 1;
        let mut pending = Vec::new();
        for name in names {
            let Some(ty) = self.lookup(name).map(|(t, _)| t.clone()) else {
                continue;
            };
            let glue = self.drops_glue(&ty);
            if !glue.is_empty() {
                let reads = self.drop_reads_a_reference(&ty);
                pending.push((name.to_string(), scope, glue, reads, ty));
            }
        }
        let d = &mut self.borrow.drops;
        d.pending = pending;
        d.pending_by = "the arm";
    }

    /// A `match` arm takes the value that `take` moves, and another arm may not.
    pub(crate) fn drops_arm_takes(&mut self, take: impl FnOnce(&mut Self)) {
        self.borrow.drops.arm_takes = true;
        take(self);
        self.borrow.drops.arm_takes = false;
    }

    pub(crate) fn drops_exit_function(&mut self) {
        let d = &mut self.borrow.drops;
        while let Some(f) = d.frames.pop() {
            if matches!(f, FrameKind::Function { .. }) {
                break;
            }
        }
        d.pending.clear();
    }

    pub(crate) fn drops_enter_loop(&mut self) {
        self.borrow.drops.frames.push(FrameKind::Loop);
    }

    pub(crate) fn drops_enter_spawn(&mut self) {
        self.borrow.drops.frames.push(FrameKind::Spawn);
    }

    pub(crate) fn drops_exit_spawn(&mut self) {
        let popped = self.borrow.drops.frames.pop();
        assert!(
            matches!(popped, Some(FrameKind::Spawn)),
            "a spawn frame closes a spawn region"
        );
    }

    pub(crate) fn drops_enter_task(&mut self) {
        self.borrow.drops.frames.push(FrameKind::Task {
            holds: Vec::new(),
            calls: Vec::new(),
        });
    }

    /// Closes the task body, and gives the calls for its start that `drops_task_holds_ends`
    /// made. The move may be in the last value of the body, which is checked after its block
    /// closes, so the caller puts them in the body.
    pub(crate) fn drops_exit_task(&mut self) -> Vec<Statement> {
        match self.borrow.drops.frames.pop() {
            Some(FrameKind::Task { calls, .. }) => calls,
            _ => unreachable!("a task frame closes a task body"),
        }
    }

    pub(crate) fn drops_enter_tasks(&mut self) {
        self.borrow.drops.frames.push(FrameKind::Tasks);
        self.borrow.drops.tasks_joins.push(None);
    }

    /// Returns the statement of the block's body that joins its tasks, if it has one.
    pub(crate) fn drops_exit_tasks(&mut self) -> Option<usize> {
        let popped = self.borrow.drops.frames.pop();
        assert!(
            matches!(popped, Some(FrameKind::Tasks)),
            "a tasks frame closes a tasks block"
        );
        self.borrow
            .drops
            .tasks_joins
            .pop()
            .expect("each tasks block has an entry")
    }

    pub(crate) fn drops_exit_loop(&mut self) {
        let popped = self.borrow.drops.frames.pop();
        assert!(
            matches!(popped, Some(FrameKind::Loop)),
            "a loop frame closes a loop"
        );
    }

    pub(crate) fn drops_enter_block(&mut self, body: &[Statement], value: Option<&Expr>) {
        let d = &mut self.borrow.drops;
        let given_by = d.pending_by;
        let mut edits: Box<Edits> = Box::default();
        let sets = std::mem::take(&mut d.pending_sets);
        if !sets.is_empty() {
            edits.before.insert(0, sets);
        }
        let owners = std::mem::take(&mut d.pending)
            .into_iter()
            .map(|(name, scope, glue, drop_reads_borrows, ty)| Owner {
                name,
                given_by: Some(given_by),
                decl: None,
                to_block_end: glue.iter().any(GluePart::calls),
                drop_reads_borrows,
                scope,
                moved: Moved::No,
                moved_at: None,
                flag: None,
                glue,
                fields: Vec::new(),
                ends_lifetime: false,
                hidden: false,
                starts_as_view: false,
                ty,
            })
            .collect();
        // A block in a statement, such as the `Err` arm of a `?`, runs after what the statement
        // moved before it. A function, closure or task body starts with nothing moved.
        let moved_before = match d.frames.last() {
            Some(FrameKind::Block(_) | FrameKind::Loop) => Box::new(d.moved_now.clone()),
            _ => Box::default(),
        };
        let id = d.counter;
        d.counter += 1;
        d.frames.push(FrameKind::Block(Rc::new(BlockFrame {
            id,
            exits_in: BTreeSet::new(),
            late_borrows: Vec::new(),
            owners,
            uses: Rc::new(BlockUseList::new(body, value)),
            lines: body
                .iter()
                .map(|s| s.span().line)
                .chain(value.map(|v| v.span().line))
                .collect(),
            stmt: 0,
            edits,
            value_at: value.map(|_| body.len()),
            hidden: Vec::new(),
            moved_before,
        })));
    }

    /// The drop state, to put back after checking code that never runs.
    pub(crate) fn drops_save(&self) -> DropFrames {
        self.borrow.drops.clone()
    }

    /// Put back a state from [`Self::drops_save`]. The counter stays, so the names of the
    /// locals added since are not given out again.
    pub(crate) fn drops_restore(&mut self, saved: DropFrames) {
        let counter = self.borrow.drops.counter;
        self.borrow.drops = saved;
        self.borrow.drops.counter = counter;
    }

    pub(crate) fn drops_set_stmt(&mut self, i: usize) {
        let d = &mut self.borrow.drops;
        d.moved_now = match d.frames.last_mut() {
            Some(FrameKind::Block(block)) => {
                // Copy a shared frame only when the assignment below changes `stmt`.
                if block.stmt != i {
                    Rc::make_mut(block).stmt = i;
                }
                (*block.moved_before).clone()
            }
            _ => MovedNow::default(),
        };
    }

    /// `tensor_view_1d(..)` or `tensor_view_2d(..)`, also as the value of an `unsafe` block: a
    /// view of memory the program got from elsewhere, which no drop frees.
    pub(crate) fn views_foreign_memory(expr: &Expr) -> bool {
        Self::foreign_view_pointer(expr).is_some()
    }

    /// The pointer that `tensor_view_1d(p, ..)` or `tensor_view_2d(p, ..)` views, also as the
    /// value of an `unsafe` block.
    pub(crate) fn foreign_view_pointer(expr: &Expr) -> Option<&Expr> {
        match expr {
            Expr::FunctionCall(c) if crate::syntax::expr::tensor_view_rank(&c.name).is_some() => {
                c.args.first()
            }
            Expr::UnsafeBlock(u) => u.ret.as_deref().and_then(Self::foreign_view_pointer),
            _ => None,
        }
    }

    /// `let name = ..` bound a value that owns something to drop: a tensor that is not a
    /// view, or a struct that implements `Drop` or holds one. A value whose drop runs a `Drop`
    /// impl waits for the end of its block, as in Rust, since what the impl does may be part
    /// of what the program means; one that only frees memory is freed after its last use.
    /// A struct or enum with nothing to drop is an owner too, so that its stack slot's
    /// lifetime ends after its last use.
    pub(crate) fn drops_note_owner(&mut self, name: &str, ty: &Type, is_mut: bool) {
        // An owner of this name in this block keeps its drop, also when the new variable owns
        // nothing.
        self.drops_hide_owner(name);
        if self.view_for(name).is_some() {
            self.drops_note_view_that_can_own(name, ty, is_mut);
            return;
        }
        // `let (a, b) = e` holds `e` in a `$tuple` local and moves each part out of it, so the
        // parts are dropped as `a` and `b`, and the local owns nothing.
        // The same for the `$value` an `unsafe` block's value is moved into.
        if name.starts_with("$tuple") || name.starts_with("$value") {
            return;
        }
        let glue = self.drops_glue(ty);
        let ends_lifetime = Self::lives_in_a_stack_slot(ty);
        if glue.is_empty() && !ends_lifetime {
            return;
        }
        let scope = self.scopes.len() - 1;
        let drop_reads_borrows = self.drop_reads_a_reference(ty);
        if let Some(block) = self
            .borrow
            .drops
            .frames
            .last_mut()
            .and_then(FrameKind::block_mut)
        {
            block.owners.push(Owner {
                name: name.to_string(),
                given_by: None,
                decl: Some(block.stmt),
                to_block_end: glue.iter().any(GluePart::calls),
                drop_reads_borrows,
                scope,
                moved: Moved::No,
                moved_at: None,
                flag: None,
                glue,
                fields: Vec::new(),
                ends_lifetime,
                hidden: false,
                starts_as_view: false,
                ty: ty.clone(),
            });
        }
    }

    /// `let mut v = t.reshape(..)` holds a view, which owns nothing. A later `v = ..` or
    /// `v += ..` gives `v` a tensor of its own, which nothing else frees. So such a `v` is an
    /// owner whose moved flag starts true, as after a move: the flag guards each drop of `v`,
    /// and each assignment clears it.
    fn drops_note_view_that_can_own(&mut self, name: &str, ty: &Type, is_mut: bool) {
        let assigned_later = match self.borrow.drops.frames.last() {
            Some(FrameKind::Block(block)) => block.uses.assigned_after(name, block.stmt),
            _ => false,
        };
        if !is_mut || !assigned_later || !matches!(ty, Type::Tensor(_, d, _) if !d.is_empty()) {
            return;
        }
        let glue = self.drops_glue(ty);
        if glue.is_empty() {
            return;
        }
        let flag = self.drops_fresh("moved");
        let declare = let_stmt(&flag, true, Type::Scalar(ElementType::Bool), ident("true"));
        let scope = self.scopes.len() - 1;
        if let Some(BlockFrame {
            owners,
            stmt,
            edits,
            ..
        }) = self
            .borrow
            .drops
            .frames
            .last_mut()
            .and_then(FrameKind::block_mut)
        {
            edits.after.entry(*stmt).or_default().push(declare);
            owners.push(Owner {
                name: name.to_string(),
                given_by: None,
                decl: Some(*stmt),
                to_block_end: false,
                drop_reads_borrows: false,
                scope,
                moved: Moved::Maybe,
                moved_at: None,
                flag: Some(flag),
                glue,
                fields: Vec::new(),
                ends_lifetime: false,
                hidden: false,
                starts_as_view: true,
                ty: ty.clone(),
            });
        }
    }

    /// Finds the frame and index of the live owner `name` at `scope`, stopping at `boundary`.
    fn drops_owner_pos_at(
        &self,
        name: &str,
        scope: usize,
        boundary: OwnerBoundary,
    ) -> Option<(usize, usize)> {
        for (k, f) in self.borrow.drops.frames.iter().enumerate().rev() {
            match f {
                FrameKind::Function { .. } => return None,
                FrameKind::Spawn if matches!(boundary, OwnerBoundary::WithinRegion) => return None,
                FrameKind::Tasks | FrameKind::Task { .. }
                    if matches!(boundary, OwnerBoundary::Buffer) =>
                {
                    return None;
                }
                FrameKind::Block(block) => {
                    let owners = &block.owners;
                    if let Some(i) = owners.iter().rposition(|o| !o.hidden && o.name == name) {
                        return (owners[i].scope == scope).then_some((k, i));
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// The owner that `name` means now: its frame, and its position in the `owners` of that
    /// frame. `None` when a variable of an inner block has the name.
    fn drops_owner_position(&self, name: &str) -> Option<(usize, usize)> {
        self.drops_owner_pos_at(name, self.scope_depth_of(name), OwnerBoundary::CrossSpawn)
    }

    /// Run after each statement, and before the drops of a `return`. It reads the borrows
    /// that the statement gave to a holder. The `drop` of a holder can read what the holder
    /// borrows, so an owner of the same block that a holder borrows waits for the end of the
    /// block. An owner declared after the holder would still be dropped first there. Such a
    /// borrow is kept with `at`, the statement that made it, for `drop_order` and
    /// `late_borrows_dropped_too_soon`.
    pub(crate) fn drops_note_borrows_of_holders(&mut self, at: Span) {
        let mut made = std::mem::take(&mut self.borrow.drops.given);
        if self.speculating {
            return;
        }
        // The order of the errors must not come from the order of a hash map.
        made.sort();
        made.dedup();
        for (base, borrower) in made {
            // A borrow that ended with its call is not held.
            if !self.borrow.holds_borrow(&base, &borrower) {
                continue;
            }
            let Some((k, h)) = self.drops_owner_position(&borrower) else {
                continue;
            };
            // The holder reaches `base`, and what `base` borrows, and so on.
            let mut reached = vec![base];
            let mut next = 0;
            while next < reached.len() {
                for (behind, _) in self.borrow.borrowed_by(&reached[next]) {
                    if !reached.contains(&behind) {
                        reached.push(behind);
                    }
                }
                next += 1;
            }
            for name in reached {
                let Some((frame, j)) = self.drops_owner_position(&name) else {
                    continue;
                };
                let FrameKind::Block(block) = &mut self.borrow.drops.frames[k] else {
                    unreachable!("an owner is in a block frame");
                };
                if frame != k || j == h || !block.owners[h].drop_reads_borrows {
                    continue;
                }
                let known = block
                    .late_borrows
                    .iter()
                    .any(|l| l.holder == h && l.borrowed == j);
                // Keep in step with the changes below: the skip is right only when setting
                // `to_block_end` and pushing a `LateBorrow` would change nothing.
                if block.owners[j].to_block_end && (j <= h || known) {
                    continue;
                }
                let BlockFrame {
                    owners,
                    late_borrows,
                    ..
                } = Rc::make_mut(block);
                owners[j].to_block_end = true;
                if j > h && !known {
                    late_borrows.push(LateBorrow {
                        holder: h,
                        borrowed: j,
                        holder_name: owners[h].name.clone(),
                        borrowed_name: owners[j].name.clone(),
                        holder_has_no_let: owners[h].given_by.is_some(),
                        at,
                        reported: false,
                    });
                }
            }
        }
    }

    /// `borrowed` is declared after `holder`, so it is dropped first, and its own `drop` runs
    /// code, so the order of the two drops cannot change.
    fn drops_report_late_borrow(&mut self, late: &LateBorrow) {
        let (h, b) = (&late.holder_name, &late.borrowed_name);
        let advice = if late.holder_has_no_let {
            format!("Move `{h}` into a new variable, with a `let` after the `let` of `{b}`")
        } else {
            format!("Declare `{b}` before `{h}`")
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4005,
            format!(
                "`{h}` may hold a reference to `{b}` after this statement. The declaration of \
                 `{b}` comes after `{h}`, so the block drops `{b}` first. The `drop` of `{h}` \
                 can then read `{b}`. {advice}"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&late.at)),
        );
    }

    /// A `let name` hides an owner of the same block. Mark it hidden so later lookups of `name`
    /// do not match it. When its drop can run after the `let` -- at the end of the block, or
    /// after the last use of something that borrows it -- give it a name of its own, and rename
    /// it in the code up to the `let` when the block ends.
    fn drops_hide_owner(&mut self, name: &str) {
        let borrowed = !self.borrow.borrowers_of(name).is_empty();
        let Some(FrameKind::Block(block)) = self.borrow.drops.frames.last_mut() else {
            return;
        };
        let Some(i) = block
            .owners
            .iter()
            .rposition(|o| !o.hidden && o.name == name)
        else {
            return;
        };
        let BlockFrame {
            owners,
            stmt,
            hidden,
            ..
        } = Rc::make_mut(block);
        owners[i].hidden = true;
        if let Some(h) = hidden
            .iter_mut()
            .find(|h| h.at.is_none() && h.decl == owners[i].decl && h.from == name)
        {
            h.at = Some(*stmt);
            owners[i].name = h.to.clone();
            owners[i].to_block_end = true;
            return;
        }
        if owners[i].moved == Moved::Yes || (!owners[i].to_block_end && !borrowed) {
            return;
        }
        let to = self.drops_fresh("hidden");
        let Some(BlockFrame {
            owners,
            stmt,
            hidden,
            ..
        }) = self
            .borrow
            .drops
            .frames
            .last_mut()
            .and_then(FrameKind::block_mut)
        else {
            unreachable!("checked above");
        };
        let owner = &mut owners[i];
        hidden.push(Hidden {
            from: name.to_string(),
            to: to.clone(),
            decl: owner.decl,
            at: Some(*stmt),
            ty: owner.ty.clone(),
        });
        owner.name = to;
        owner.to_block_end = true;
    }

    /// Whether a local of type `ty` lives in a stack slot of its own: a struct or an enum. A
    /// number lives in a register, and a tensor's buffer has lifetime markers of its own.
    fn lives_in_a_stack_slot(ty: &Type) -> bool {
        match ty {
            Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => Self::lives_in_a_stack_slot(inner),
            // A closure's environment holds borrows of what it captured. A `void` holds nothing.
            Type::Struct(name, _) => {
                !name.starts_with("Closure_") && !crate::syntax::is_void_ty(ty)
            }
            Type::Enum(..) => true,
            Type::GenericInstance(base, _) => {
                matches!(base.as_ref(), Type::Struct(..) | Type::Enum(..))
            }
            _ => false,
        }
    }

    pub(crate) fn is_raw_pointer(ty: &Type) -> bool {
        match ty {
            Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => Self::is_raw_pointer(inner),
            Type::Pointer(..) => true,
            _ => false,
        }
    }

    /// `name` was moved, or (`again`) given a new value after a move.
    pub(crate) fn drops_note_move(&mut self, name: &str, again: bool) {
        let owner_scope = self.scope_depth_of(name);
        self.drops_note_move_at(name, owner_scope, None, again);
    }

    /// The field `name.path` was moved out, or (`again`) given a new value after that.
    pub(crate) fn drops_note_field_move(&mut self, name: &str, path: &[String], again: bool) {
        let owner_scope = self.scope_depth_of(name);
        self.drops_note_move_at(name, owner_scope, Some(path), again);
    }

    /// A call, a struct literal or an enum variant starts. With `defers`, its arguments move
    /// nothing until it runs.
    pub(crate) fn drops_enter_call(&mut self, defers: bool) {
        let call = CallMoves {
            defers,
            frames: self.borrow.drops.frames.len(),
            scopes: self.scopes.len(),
            moves: Vec::new(),
        };
        self.borrow.drops.calls.push(call);
    }

    /// The call runs: the moves of its arguments happen now.
    pub(crate) fn drops_exit_call(&mut self) {
        let call = self.borrow.drops.calls.pop().expect("a call was entered");
        // A call around this one takes the result, not these values. So the moves happen now,
        // also when that call is still being checked.
        let outer = std::mem::take(&mut self.borrow.drops.calls);
        for (name, scope, field) in call.moves {
            self.drops_note_move_at(&name, scope, field.as_deref(), false);
        }
        self.borrow.drops.calls = outer;
    }

    fn drops_note_move_at(
        &mut self,
        name: &str,
        owner_scope: usize,
        field: Option<&[String]>,
        again: bool,
    ) {
        // A speculative check only asks what a type is; it moves nothing.
        if self.speculating {
            return;
        }
        let (frames, scopes) = (self.borrow.drops.frames.len(), self.scopes.len());
        if !again && !self.borrow.drops.arm_takes {
            if let Some(call) = self.borrow.drops.calls.last_mut() {
                if call.defers && (call.frames, call.scopes) == (frames, scopes) {
                    call.moves
                        .push((name.to_string(), owner_scope, field.map(<[String]>::to_vec)));
                    return;
                }
            }
        }
        // A new value after a move that waits for its call: the move came first.
        if again {
            let mut waiting = Vec::new();
            for call in self.borrow.drops.calls.iter_mut() {
                call.moves.retain(|m| {
                    let this = m.0 == name && m.1 == owner_scope;
                    if this {
                        waiting.push(m.clone());
                    }
                    !this
                });
            }
            let outer = std::mem::take(&mut self.borrow.drops.calls);
            for (name, scope, field) in waiting {
                self.drops_note_move_at(&name, scope, field.as_deref(), false);
            }
            self.borrow.drops.calls = outer;
        }
        // A move at the top of a task body happens at its `spawn` (T4). The task runs on a
        // thread of its own, so a flag that the task set would come too late for a drop after
        // the `spawn`.
        let mut here = self.scopes.len() - 1;
        while let Some(outer) = self.tasks.spawn_scope_of_body(here) {
            here = outer;
        }
        let rewriting = self.drops_rewriting();
        let arm = self.borrow.drops.arm_takes;
        let top = self.borrow.drops.frames.len();
        let Some((k, idx)) =
            self.drops_owner_pos_at(name, owner_scope, OwnerBoundary::WithinRegion)
        else {
            return;
        };
        // The flag of an arm that takes the value is set at the arm's start, and the take must
        // not reach the other arms of the `match`.
        if !again && !arm {
            let now = &mut self.borrow.drops.moved_now;
            match field {
                None => now.owners.insert((name.to_string(), owner_scope)),
                Some(path) => now
                    .fields
                    .insert((name.to_string(), owner_scope, path.to_vec())),
            };
        }
        // Keep in step with the code below: a value given again to an owner that is not moved
        // leaves `moved` at `Moved::No`, changes no field, and returns before any flag.
        if again && field.is_none() {
            if let FrameKind::Block(block) = &self.borrow.drops.frames[k] {
                if block.owners[idx].moved == Moved::No {
                    return;
                }
            }
        }
        let Some(BlockFrame { owners, stmt, .. }) = self.borrow.drops.frames[k].block_mut() else {
            unreachable!("an owner is in a block frame");
        };
        let o = &mut owners[idx];
        let (scope, decl) = (o.scope, o.decl);
        let needs_no_flag = o.only_ends_lifetime();
        // `o.p = v` after `let y = o.p.a`: the new `o.p` holds an `a` of its own.
        if let (true, Some(path)) = (again && scope == here, field) {
            o.fields
                .retain(|f| f.path.len() <= path.len() || !f.path.starts_with(path));
        }
        let (moved, moved_at, flag) = o.state(field);
        // A value given in a nested block only reaches the paths through it:
        // a move before it stays possible.
        *moved = if again {
            if scope == here || *moved == Moved::No {
                Moved::No
            } else {
                Moved::Maybe
            }
        } else if scope == here && !arm {
            *moved_at = Some(*stmt);
            Moved::Yes
        } else {
            Moved::Maybe
        };
        let (moved, flag, moved_at) = (*moved, flag.clone(), *moved_at);
        if !again && field.is_none() && rewriting {
            self.drops_task_holds_ends(name, k, idx, top);
        }
        if moved != Moved::Maybe {
            return;
        }
        // The end of a lifetime frees nothing, so it needs no flag (see `lifetime_end`).
        if !rewriting || (again && flag.is_some()) || needs_no_flag {
            return;
        }
        // The first move inside a nested block gives the owner a flag, declared beside it.
        let flag = match flag {
            Some(f) => f,
            None => {
                let f = self.drops_fresh("moved");
                let declare = let_stmt(&f, true, Type::Scalar(ElementType::Bool), ident("false"));
                if let Some(BlockFrame { owners, edits, .. }) =
                    self.borrow.drops.frames[k].block_mut()
                {
                    *owners[idx].state(field).2 = Some(f.clone());
                    match decl {
                        Some(i) => edits.after.entry(i).or_default().push(declare),
                        None => edits.before.entry(0).or_default().insert(0, declare),
                    }
                }
                f
            }
        };
        // Given a value again in a nested block after a certain move: the flag is set at that
        // move, and the assignment clears it.
        if again {
            if let (Some(i), Some(BlockFrame { edits, .. })) =
                (moved_at, self.borrow.drops.frames[k].block_mut())
            {
                edits
                    .after
                    .entry(i)
                    .or_default()
                    .push(assign_stmt(&flag, ident("true")));
            }
            return;
        }
        // A move in a task happens at its `spawn`, so the flag is set after the `spawn`, in the
        // block around it. In the task the flag would be set too late, or not at all when the
        // move is in the task's last value, which is checked after the task's block closes.
        let first_task =
            (k + 1..top).find(|&i| matches!(self.borrow.drops.frames[i], FrameKind::Task { .. }));
        let at = match first_task {
            Some(t) => (k..t)
                .rev()
                .find(|&i| matches!(self.borrow.drops.frames[i], FrameKind::Block(_)))
                .expect("the owner's block is below the task"),
            None => top - 1,
        };
        // The arm takes the value before its first statement, in a block not opened yet.
        if arm && first_task.is_none() {
            let set = assign_stmt(&flag, ident("true"));
            self.borrow.drops.pending_sets.push(set);
            return;
        }
        if let Some(BlockFrame { stmt, edits, .. }) = self
            .borrow
            .drops
            .frames
            .get_mut(at)
            .and_then(FrameKind::block_mut)
        {
            edits
                .after
                .entry(*stmt)
                .or_default()
                .push(assign_stmt(&flag, ident("true")));
        }
    }

    /// E4015 when `value` names an owner from outside a `spawn` region, or a field of one, and
    /// the place it goes to owns it: a variable, a struct field or a parameter that takes it by
    /// value. That owner would drop it in the region, and the function after the region.
    pub(crate) fn check_spawn_capture_moved(&mut self, value: &Expr) {
        if self.speculating {
            return;
        }
        let Some((name, _)) = Self::extract_base_and_path(value) else {
            return;
        };
        if !matches!(value, Expr::Identifier(_) | Expr::MemberAccess(_))
            || !self.drops_owner_outside_spawn(&name)
        {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4015,
            format!(
                "this `spawn` region moves '{name}', which belongs to the code around the \
                 region. The function drops '{name}' after the region, so it would be dropped \
                 twice. Borrow it (`&{name}`), or clone it (`{name}.clone()`)"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&value.span())),
        );
    }

    /// Whether `name` is an owner from outside a `spawn` region that the code is in.
    fn drops_owner_outside_spawn(&self, name: &str) -> bool {
        let Some((k, i)) = self.drops_owner_position(name) else {
            return false;
        };
        let FrameKind::Block(block) = &self.borrow.drops.frames[k] else {
            unreachable!("an owner is in a block frame");
        };
        // A struct with nothing to drop is not dropped twice.
        !block.owners[i].only_ends_lifetime()
            && self.borrow.drops.frames[k + 1..]
                .iter()
                .any(|f| matches!(f, FrameKind::Spawn))
    }

    /// `obj.as_ptr()`: the owner behind `obj` now waits for the end of its block.
    pub(crate) fn drops_note_raw_pointer(&mut self, obj: &Expr) {
        let Some((root, _)) = Self::extract_base_and_path(obj) else {
            return;
        };
        let mut names = vec![root.clone()];
        if let Some(view) = self.view_for(root.as_str()) {
            names.extend(
                view.owners
                    .iter()
                    .chain(&view.behind)
                    .map(|(o, _)| o.clone()),
            );
        }
        names.extend(self.borrow.borrowed_by(&root).into_iter().map(|(o, _)| o));
        for f in self.borrow.drops.frames.iter_mut().rev() {
            match f {
                FrameKind::Function { .. } => return,
                // A raw pointer taken inside a region still points into the owner outside it.
                FrameKind::Loop | FrameKind::Spawn | FrameKind::Tasks | FrameKind::Task { .. } => {}
                FrameKind::Block(block) => {
                    let changes =
                        |o: &Owner| !o.hidden && !o.to_block_end && names.contains(&o.name);
                    // The same `changes` picks the owners that the loop below changes.
                    if !block.owners.iter().any(changes) {
                        continue;
                    }
                    for o in Rc::make_mut(block).owners.iter_mut().filter(|o| changes(o)) {
                        o.to_block_end = true;
                    }
                }
            }
        }
    }

    /// Whether `name` is an owner, and whether its value was moved. Read before an assignment
    /// to it clears the mark.
    /// Whether dropping a `ty` can run a `drop` that reads a reference the value holds. A
    /// reference behind a type's own raw pointer, as in `Vec<&i32>`, counts only when the
    /// element has a `drop` of its own that can read it, as Rust's `#[may_dangle]` allows.
    pub(crate) fn drop_reads_a_reference(&mut self, ty: &Type) -> bool {
        self.drop_reads_a_reference_in(ty, &mut HashSet::new())
    }

    fn drop_reads_a_reference_in(&mut self, ty: &Type, seen: &mut HashSet<String>) -> bool {
        let parts = match ty {
            Type::Pointer(inner, ..)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => {
                return self.drop_reads_a_reference_in(inner, seen);
            }
            Type::Struct(name, _) | Type::Enum(name, _) => self.declared_part_types(name, &[]),
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => self.declared_part_types(name, args),
                _ => return false,
            },
            _ => return false,
        };
        if !seen.insert(ty.to_string()) {
            return false;
        }
        if self.drops_impl_call(ty).is_some()
            && parts
                .iter()
                .any(|p| !matches!(p, Type::Pointer(..)) && self.type_can_hold_reference(p))
        {
            return true;
        }
        parts
            .iter()
            .any(|p| self.drop_reads_a_reference_in(p, seen))
    }

    pub(crate) fn drops_owner_state(&self, name: &str) -> Option<Moved> {
        self.drops_owner(name).map(|o| o.moved)
    }

    pub(crate) fn drops_owner_reads_borrows(&self, name: &str) -> bool {
        self.drops_owner(name)
            .is_some_and(|o| o.drop_reads_borrows && o.moved != Moved::Yes)
    }

    /// `name` holds a whole new value: none of its fields is moved out any more.
    fn drops_clear_fields(&mut self, name: &str) {
        let Some((k, i)) =
            self.drops_owner_pos_at(name, self.scope_depth_of(name), OwnerBoundary::WithinRegion)
        else {
            return;
        };
        if let FrameKind::Block(block) = &mut self.borrow.drops.frames[k] {
            // Copy a shared frame only when the `clear` below changes `fields`.
            if !block.owners[i].fields.is_empty() {
                Rc::make_mut(block).owners[i].fields.clear();
            }
        }
    }

    /// The fields of `name` moved out of it, or that may have been, with the flag of each.
    /// Read before `p.a = v` gives one of them a value again, which clears its mark.
    pub(crate) fn drops_moved_fields(&self, name: &str) -> Vec<MovedField> {
        self.drops_owner(name)
            .map(|o| {
                o.fields
                    .iter()
                    .filter(|f| f.moved != Moved::No)
                    .map(|f| (f.path.clone(), f.moved, f.flag.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn drops_owner(&self, name: &str) -> Option<&Owner> {
        let (k, i) =
            self.drops_owner_pos_at(name, self.scope_depth_of(name), OwnerBoundary::WithinRegion)?;
        let FrameKind::Block(block) = &self.borrow.drops.frames[k] else {
            unreachable!("an owner is in a block frame");
        };
        Some(&block.owners[i])
    }

    /// Whether `name` holds a buffer of its own that no path to here moved out: an owner, not a
    /// view. A `spawn` region runs while an owner outside it holds its value, so the owner is
    /// found through the region. A task may run at another time, so an owner outside one is not.
    /// A move inside the region is in `is_moved`, which sees through the region too. An owner
    /// that held a view first can still hold it.
    pub(crate) fn holds_its_buffer(&self, name: &str) -> bool {
        if self.is_moved(name) {
            return false;
        }
        self.drops_owner_pos_at(name, self.scope_depth_of(name), OwnerBoundary::Buffer)
            .is_some_and(|(k, i)| match &self.borrow.drops.frames[k] {
                FrameKind::Block(block) => !block.owners[i].starts_as_view,
                _ => false,
            })
    }

    /// Whether `name = rhs` writes the value into the buffer that `name` holds, when it holds
    /// one. That is `c = a @ b` with neither operand `c`, or `c = a + b` (or `-`, `*`, `/`) on
    /// tensors of the shape of `c`. Each operand is a name or a borrow of one, and no operand is
    /// a view of raw memory, which can share the memory of `c`. For `+`, every extent is a
    /// number. For `@`, an extent may be `?`, which agrees with any other.
    ///
    /// Each element of `a + b` reads only the same element of each operand, so `c = c + a` is
    /// right in place. A matmul fills `c` with zero first, so `c` cannot be an operand of it.
    pub(crate) fn writes_in_place(&self, name: &str, rhs: &Expr) -> bool {
        let Expr::BinaryOp(b) = rhs else {
            return false;
        };
        // Each extent, or `None` for one known only at run time.
        let extents = |dims: &[Dim]| -> Vec<Option<i64>> {
            dims.iter()
                .map(|d| d.literal().and_then(|v| v.parse().ok()))
                .collect()
        };
        let Some((Type::Tensor(elem, dims, _), _)) = self.lookup(name) else {
            return false;
        };
        let c = extents(dims);
        // The operand's name, element type and extents, and whether it is a borrow.
        let operand = |e: &Expr| -> Option<(String, ElementType, Vec<Option<i64>>, bool)> {
            let root = crate::syntax::matmul_operand_root(e)?;
            if self.borrow.foreign_views.contains_key(root) {
                return None;
            }
            let (ty, borrowed) = match &self.lookup(root)?.0 {
                Type::Borrow { inner, .. } => (inner.as_ref().clone(), true),
                t => (t.clone(), false),
            };
            let Type::Tensor(el, d, _) = ty else {
                return None;
            };
            Some((root.to_string(), el, extents(&d), borrowed))
        };
        let (Some(l), Some(r)) = (operand(&b.lhs), operand(&b.rhs)) else {
            return false;
        };
        match b.op {
            // A name declared a borrow may be `c` under another name.
            BinaryOp::MatMul => {
                let agree = |x: &Option<i64>, y: &Option<i64>| x.is_none() || y.is_none() || x == y;
                !l.3 && !r.3
                    && l.0 != name
                    && r.0 != name
                    && matches!((&l.2[..], &r.2[..], &c[..]),
                        ([m, k], [k2, n], [cm, cn])
                            if agree(k, k2) && agree(m, cm) && agree(n, cn))
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                let known = |e: &[Option<i64>]| e.iter().all(Option::is_some);
                known(&c) && l.1 == *elem && r.1 == *elem && l.2 == c && r.2 == c
            }
            _ => false,
        }
    }

    /// Removes any queued drop of `name` after the current statement, returning whether one was
    /// present. Leaves a shared block frame uncopied when nothing matches.
    fn drops_remove_queued_after(&mut self, name: &str) -> bool {
        let Some(FrameKind::Block(block)) = self.borrow.drops.frames.last_mut() else {
            return false;
        };
        let stmt = block.stmt;
        let has_drop = block.edits.after.get(&stmt).is_some_and(|drops| {
            drops
                .iter()
                .any(|s| matches!(s, Statement::Drop(d) if d.name.as_ref() == name))
        });
        // `has_drop` matches the same drops that the `retain` below removes.
        if has_drop {
            if let Some(drops) = Rc::make_mut(block).edits.after.get_mut(&stmt) {
                drops.retain(|s| !matches!(s, Statement::Drop(d) if d.name.as_ref() == name));
            }
        }
        has_drop
    }

    /// `name = ..` on `line`, where `before` is what `drops_owner_state` said first: the old
    /// value is dropped once the new one is computed, before it is stored. When the value is
    /// written in place, the old value is the new one, and nothing is dropped.
    pub(crate) fn drops_note_assign(
        &mut self,
        name: &str,
        before: Option<Moved>,
        line: usize,
        in_place: bool,
    ) {
        // Written in place, the old value is the new one. In `c = c + a` the operator moved `c`
        // and queued its drop after the statement, where it would free the new value.
        if in_place {
            if !self.speculating && self.drops_rewriting() {
                self.drops_remove_queued_after(name);
            }
            return;
        }
        let Some(moved) = before else {
            return;
        };
        // The old value has nothing to drop, and the slot keeps its lifetime.
        if self
            .drops_owner(name)
            .is_some_and(Owner::only_ends_lifetime)
        {
            return;
        }
        let scope = self.scope_depth_of(name);
        let moved_by_stmt = moved_now_has(&self.borrow.drops.moved_now.owners, name, scope);
        // `t = t + b` moved the old value into the operator, which queued its drop after the
        // statement, where it would free the new value. The drop moves before the store.
        let operand_drop = !self.speculating
            && self.drops_rewriting()
            && moved_by_stmt
            && self.drops_remove_queued_after(name);
        // `t = f(t)` moved the old value into the call; a flag still has to be cleared.
        if !operand_drop && (moved == Moved::Yes || moved_by_stmt) {
            if self.speculating || !self.drops_rewriting() {
                return;
            }
            let flag = self.drops_owner(name).and_then(|o| o.flag.clone());
            if let (Some(f), Some(BlockFrame { stmt, edits, .. })) = (
                flag,
                self.borrow
                    .drops
                    .frames
                    .last_mut()
                    .and_then(FrameKind::block_mut),
            ) {
                edits.assign.insert(*stmt, (Vec::new(), Some(f)));
            }
            return;
        }
        if self.speculating {
            return;
        }
        // The operator's drop was printed where the operator moved it.
        if self.printing() && !operand_drop {
            let flag = if moved == Moved::Maybe {
                " if it was not moved"
            } else {
                ""
            };
            eprintln!(
                "drop in {}: the old value of {name}{flag}, before the assignment on line {line}",
                self.current_function
            );
        }
        if !self.drops_rewriting() {
            return;
        }
        let Some(owner) = self.drops_owner(name) else {
            return;
        };
        let flag = owner.flag.clone();
        let old_flag = flag
            .as_deref()
            .filter(|_| moved == Moved::Maybe || owner.starts_as_view);
        let drop_old: Vec<Statement> = owner_glue_drops(owner, old_flag)
            .into_iter()
            .map(after_value)
            .collect();
        if let Some(BlockFrame { stmt, edits, .. }) = self
            .borrow
            .drops
            .frames
            .last_mut()
            .and_then(FrameKind::block_mut)
        {
            edits.assign.insert(*stmt, (drop_old, flag));
        }
        self.drops_clear_fields(name);
    }

    /// `place = rhs` where `place` is a field (`b.v`, `r.v`) or a dereference (`*out`): the
    /// value it held is dropped once `rhs` is computed, before it is stored, as for a variable.
    /// A tensor is left alone, since a store into one may write into its buffer, and so is a
    /// place behind a raw pointer, whose memory may hold no value yet.
    pub(crate) fn drops_note_place_assign(
        &mut self,
        place: &Expr,
        rhs: &Expr,
        ty: &Type,
        line: usize,
        moved_before: &[MovedField],
    ) {
        if self.speculating || matches!(ty, Type::Tensor(..)) {
            return;
        }
        let mut root = place;
        let mut fields = Vec::new();
        while let Expr::MemberAccess(m) = root {
            fields.push(m.member.to_string());
            root = &m.base;
        }
        fields.reverse();
        // `*f() = v`, and `p[i] = v` through `IndexMut`, which is `*p.index_mut(i) = v`. The old
        // value is dropped through the reference the call returns, so the call runs once.
        let call = match root {
            Expr::Dereference(d) if matches!(*d.expr, Expr::FunctionCall(_)) => Some(&*d.expr),
            _ => None,
        };
        // `*w.a = v`, where the field `w.a` is a `&mut`: the old value is behind that reference.
        let field = match root {
            Expr::Dereference(d) if matches!(*d.expr, Expr::MemberAccess(_)) => Some(&*d.expr),
            _ => None,
        };
        let (name, through_reference) = match root {
            Expr::Identifier(id) => (id.name.to_string(), false),
            Expr::Dereference(d) => match &*d.expr {
                Expr::Identifier(id) => (id.name.to_string(), true),
                Expr::FunctionCall(f) => (format!("{}(..)", f.name), true),
                Expr::MemberAccess(_) => match crate::hir::places::base_and_path(&d.expr) {
                    Some((base, path)) => (crate::hir::places::display_place(&base, &path), true),
                    None => return,
                },
                _ => return,
            },
            _ => return,
        };
        let root_ty = match call.or(field) {
            Some(reference) => Some(self.check_expr_type_probe(reference)),
            None => self.lookup(&name).map(|(t, _)| t.clone()),
        };
        let is_mut_borrow = matches!(root_ty, Some(Type::Borrow { is_mut: true, .. }));
        if (call.is_some() || field.is_some()) && !is_mut_borrow {
            return;
        }
        // The old value lives in a variable this function owns, or behind a `&mut`, which
        // always points at a value.
        let flag = if is_mut_borrow {
            None
        } else if through_reference {
            return;
        } else {
            match self.drops_owner(&name).map(|o| (o.moved, o.flag.clone())) {
                Some((Moved::No, _)) => None,
                Some((Moved::Maybe, Some(f))) => Some(f),
                _ => return,
            }
        };
        // A part of the old value moved out (`let x = p.a; p.a = v;`) is not dropped again, and
        // one that may have been is dropped under its own flag.
        let mut parts = Vec::new();
        for part in self.drops_glue(ty) {
            let at: Vec<&str> = fields
                .iter()
                .map(String::as_str)
                .chain(part.path.iter().map(|(field, _)| field.as_ref()))
                .collect();
            let moved = moved_before.iter().find(|(path, _, _)| {
                at.len() >= path.len() && at.iter().zip(path).all(|(a, m)| *a == m)
            });
            match moved {
                Some((_, Moved::Yes, _)) => {}
                Some((_, _, f)) => parts.push((part, f.clone())),
                None => parts.push((part, flag.clone())),
            }
        }
        if parts.is_empty() {
            return;
        }
        if self.printing() {
            eprintln!(
                "drop in {}: the old value of {}{}, before the assignment on line {line}",
                self.current_function,
                if through_reference { "*" } else { "" },
                crate::hir::places::display_place(&name, &fields)
            );
        }
        if !self.drops_rewriting() {
            return;
        }
        let mut place = place.clone();
        let mut lets = Vec::new();
        let mut reroot = None;
        if let (Some(call), Some(ref_ty)) = (call, root_ty) {
            let (reference, value) = (self.drops_fresh("element"), self.drops_fresh("value"));
            lets.push(let_stmt(&value, false, ty.clone(), rhs.clone()));
            lets.push(let_stmt(&reference, false, ref_ty, call.clone()));
            reroot_place(&mut place, &reference);
            reroot = Some((reference, value));
        }
        let drop_old: Vec<Statement> = parts
            .iter()
            .flat_map(|(part, f)| {
                glue_drops_at(
                    &name,
                    Some(&place),
                    std::slice::from_ref(part),
                    f.as_deref(),
                )
            })
            .map(after_value)
            .collect();
        if let Some(BlockFrame { stmt, edits, .. }) = self
            .borrow
            .drops
            .frames
            .last_mut()
            .and_then(FrameKind::block_mut)
        {
            edits.assign.insert(*stmt, (drop_old, None));
            if let Some(r) = reroot {
                edits.lets.entry(*stmt).or_default().extend(lets);
                edits.reroot.insert(*stmt, r);
            }
        }
    }

    /// The operands of a tensor operator, `a @ b`, `a + b` or `-a`, that it moved: dropped
    /// right after it. When the statement is a `let` of the same name, the drop runs before
    /// the new binding, once the right-hand side has its value.
    pub(crate) fn drops_note_operands(&mut self, operands: &[(&Expr, &Type)]) {
        if self.speculating {
            return;
        }
        let rewriting = self.drops_rewriting();
        let Some(FrameKind::Block(block)) = self.borrow.drops.frames.last() else {
            return;
        };
        let (line, at) = (
            block.lines.get(block.stmt).copied().unwrap_or(0),
            block.stmt,
        );
        let uses = Rc::clone(&block.uses);
        let mut before = Vec::new();
        let mut after = Vec::new();
        for &(e, ty) in operands {
            let Expr::Identifier(id) = e else { continue };
            let scope = self.scope_depth_of(id.name.as_ref());
            if !matches!(ty, Type::Tensor(..))
                || !moved_now_has(&self.borrow.drops.moved_now.owners, id.name.as_ref(), scope)
                || self.drops_owner_state(id.name.as_ref()).is_none()
            {
                continue;
            }
            // A variable that can hold a view frees only a tensor of its own, as its flag says.
            let flag = self
                .drops_owner(id.name.as_ref())
                .and_then(|o| o.flag.clone());
            if self.printing() {
                let if_not_moved = if flag.is_some() {
                    " if it was not moved"
                } else {
                    ""
                };
                eprintln!(
                    "drop in {}: {}{if_not_moved}, after the operator it is moved into on line \
                     {line}",
                    self.current_function, id.name
                );
            }
            let drop = drop_stmt(id.name.as_ref(), flag.as_deref());
            if uses
                .lets
                .get(id.name.as_ref())
                .is_some_and(|ls| ls.contains(&at))
            {
                before.push(after_value(drop));
            } else {
                after.push(drop);
            }
        }
        // Copy a shared frame only when the `extend` calls below add a drop.
        if rewriting && (!before.is_empty() || !after.is_empty()) {
            if let Some(BlockFrame { edits, .. }) = self
                .borrow
                .drops
                .frames
                .last_mut()
                .and_then(FrameKind::block_mut)
            {
                if !before.is_empty() {
                    edits.before.entry(at).or_default().extend(before);
                }
                if !after.is_empty() {
                    edits.after.entry(at).or_default().extend(after);
                }
            }
        }
    }

    /// `name` and everything that borrows it, or borrows something that does. A task holds its
    /// borrows until its join, so the handle of a task counts as well.
    fn drops_users(&self, name: &str) -> Vec<String> {
        let mut seen = vec![name.to_string()];
        let mut i = 0;
        while i < seen.len() {
            let mut next = self.borrow.borrowers_of(&seen[i]);
            next.extend(self.tasks.handles_of(&seen[i]));
            for b in next {
                if !seen.contains(&b) {
                    seen.push(b);
                }
            }
            i += 1;
        }
        seen
    }

    /// Whether a task that is still running borrows `owner`, or something that borrows it.
    fn drops_held_by_running_task(&self, owner: &Owner) -> bool {
        self.drops_users(&owner.name)
            .iter()
            .any(|u| self.borrow.is_running_task(u))
    }

    /// The last statement of a block that uses `owner` or what borrows it. A later `let` of
    /// the same name hides the owner, so only the statements up to that `let` count. The `let`
    /// itself counts, as `let a = f(a)` reads the owner.
    fn drops_last_use(&self, owner: &Owner, uses: &BlockUseList) -> Option<usize> {
        let users = self.drops_users(&owner.name);
        let start = owner.decl.map_or(0, |d| d + 1);
        let end = uses
            .hidden_at(&owner.name, owner.decl)
            .unwrap_or(uses.used.len() - 1);
        (start..=end)
            .rev()
            .find(|&i| users.iter().any(|n| uses.used[i].contains(n)))
    }

    /// Prints the drops that free something or run a `Drop` impl.
    fn drops_print(&self, owner: &Owner, at: String) {
        if !self.printing() || owner.only_ends_lifetime() {
            return;
        }
        let flag = if owner.moved == Moved::Maybe || owner.starts_as_view {
            " if it was not moved"
        } else {
            ""
        };
        eprintln!(
            "drop in {}: {}{flag}, {at}",
            self.current_function, owner.name
        );
    }

    /// The block ends. `terminated_at` is its `return`, `break` or `continue`, whose own drops
    /// were found when it was checked. When drops are written into the program, the block's
    /// edits are made now.
    /// `value_used`: something takes the value of the block's last statement. `value` is the
    /// block's separate value and its type, as in `unsafe { ..; v }` or the body of a closure.
    pub(crate) fn drops_exit_block(
        &mut self,
        body: &mut Vec<Statement>,
        value: Option<(&mut Expr, Type)>,
        terminated_at: Option<usize>,
        value_used: bool,
    ) {
        let rewriting = self.drops_rewriting();
        let Some(FrameKind::Block(block)) = self.borrow.drops.frames.pop() else {
            panic!("a block frame closes a block");
        };
        let BlockFrame {
            owners,
            uses,
            lines,
            mut edits,
            value_at,
            hidden,
            late_borrows,
            moved_before,
            id,
            exits_in,
            ..
        } = Rc::unwrap_or_clone(block);
        let mut value = value;
        self.borrow.drops.moved_now = *moved_before;
        if self.speculating {
            return;
        }
        // After a `return`, `break` or `continue` nothing is dropped here: the exit dropped it.
        let no_moves = HashSet::new();
        if terminated_at.is_none() {
            for k in late_borrows_dropped_too_soon(&owners, &late_borrows, &no_moves) {
                self.drops_report_late_borrow(&late_borrows[k]);
            }
        }
        let mut moves = Vec::new();
        // The temporaries of the block's separate value: their `let`s end the block, and they
        // are dropped once the value is computed. Only when the value is a number: another
        // value, such as `&String::from_c_str(..)`, can point at a temporary after the block.
        let mut value_lets = Vec::new();
        let mut value_drops = Vec::new();
        if rewriting {
            for h in &hidden {
                let v = value.as_mut().map(|(v, _)| &mut **v);
                moves.extend(rename_hidden_owner(body, &mut edits, v, h));
            }
            let mark = exit_mark_name(id);
            let marked = |i: usize| exits_in.contains(&i).then(|| mark.clone());
            self.drops_hoist_temporaries(body, &mut edits, value_used, &marked);
            if let Some((value, Type::Scalar(e) | Type::Simd(e, _))) = &mut value {
                if !matches!(e, ElementType::Generic(_)) {
                    (value_lets, value_drops) =
                        self.drops_hoist_value_temporaries(value, marked(body.len()));
                }
            }
            // Each mark has its drops now.
            let mut remove = |stmts: &mut Vec<Statement>| stmts.retain(|s| !is_exit_mark(s, &mark));
            for &i in &exits_in {
                // The value of a block that moved out into a `let` took its exits with it.
                let lets = edits.lets.get_mut(&i).into_iter().flatten();
                let value_lets = value_lets.iter_mut().filter(|_| i == body.len());
                for stmt in lets.chain(value_lets) {
                    blocks_in_stmt(stmt, &mut remove);
                }
                match (body.get_mut(i), &mut value) {
                    (Some(stmt), _) => blocks_in_stmt(stmt, &mut remove),
                    (None, Some((value, _))) => blocks_in_expr(value, &mut remove),
                    (None, None) => {}
                }
            }
        }
        // A parameter or a name of an arm moves to its new name before the block starts.
        if !moves.is_empty() {
            let lets = edits.lets.entry(0).or_default();
            lets.splice(0..0, moves);
        }
        let raw_pointers = self.borrow.drops.uses_raw_pointers();
        // The body of a `tasks` block: a task that runs until the block ends can use its owners.
        let tasks_body = matches!(self.borrow.drops.frames.last(), Some(FrameKind::Tasks));
        let mut after_tasks = Vec::new();
        for k in drop_order(&owners, &late_borrows, &no_moves) {
            let owner = &owners[k];
            if owner.moved == Moved::Yes {
                continue;
            }
            if tasks_body && self.drops_held_by_running_task(owner) {
                // An exit waited for the tasks and then dropped it.
                if terminated_at.is_some() {
                    continue;
                }
                self.drops_print(owner, "once the tasks of its `tasks` block end".to_string());
                after_tasks.extend(owner_drop(&owner_for_drop(owner, &hidden), raw_pointers));
                continue;
            }
            let at = if waits_for_block_end(owner, raw_pointers) {
                if terminated_at.is_some() {
                    continue;
                }
                self.drops_print(owner, "at the end of its block".to_string());
                // An empty block, as `fn drop<T>(_x : T) {}` has, drops it where it starts.
                value_at.or(body.len().checked_sub(1))
            } else {
                match self.drops_last_use(owner, &uses) {
                    Some(i) if terminated_at.is_some_and(|t| i >= t) => continue,
                    // `let a = f(a)`: after it, `a` names the new value. The old one is
                    // dropped before it, once its value is computed.
                    Some(i) if uses.hidden_at(&owner.name, owner.decl) == Some(i) => {
                        self.drops_print(
                            owner,
                            format!(
                                "once the `let` on line {} that hides it has its value",
                                lines[i]
                            ),
                        );
                        let stmts = owner_drop(&owner_for_drop(owner, &hidden), raw_pointers)
                            .into_iter()
                            .map(after_value);
                        edits.before.entry(i).or_default().extend(stmts);
                        continue;
                    }
                    Some(i) if Some(i) == value_at => {
                        self.drops_print(
                            owner,
                            format!("after the value of its block on line {}", lines[i]),
                        );
                        Some(i)
                    }
                    Some(i) => {
                        self.drops_print(
                            owner,
                            format!("after the statement on line {}", lines[i]),
                        );
                        Some(i)
                    }
                    None => match owner.given_by {
                        Some(by) => {
                            self.drops_print(owner, format!("at the start of {by}"));
                            None
                        }
                        None => {
                            self.drops_print(owner, "where it is made".to_string());
                            owner.decl
                        }
                    },
                }
            };
            let stmts = owner_drop(&owner_for_drop(owner, &hidden), raw_pointers);
            match at {
                Some(i) => edits.after.entry(i).or_default().extend(stmts),
                None => edits.before.entry(0).or_default().extend(stmts),
            }
        }
        if rewriting {
            // The block's separate value comes after its statements, so what waits for it goes
            // at the end of the block. It runs once the value is computed.
            // The temporaries of the value are dropped before the owners of the block.
            let mut after_the_value = value_drops;
            if let Some(v) = value_at {
                after_the_value.extend(edits.before.remove(&v).unwrap_or_default());
                after_the_value.extend(edits.after.remove(&v).unwrap_or_default());
            }
            self.drops_apply(body, *edits);
            body.extend(value_lets);
            if !after_tasks.is_empty() {
                let span = body.last().map_or_else(Span::default, |s| s.span());
                *self
                    .borrow
                    .drops
                    .tasks_joins
                    .last_mut()
                    .expect("a tasks block is open") = Some(body.len());
                body.push(crate::syntax::tasks_join_stmt(span));
                if value_at.is_some() {
                    after_the_value.extend(after_tasks);
                } else {
                    body.extend(after_tasks);
                }
            }
            body.extend(after_the_value.into_iter().map(after_value));
            for owner in &owners {
                let value = value.as_mut().map(|(v, _)| &mut **v);
                set_field_flags_with_owner(&owner_for_drop(owner, &hidden), body, value);
            }
        }
    }

    /// A struct that a statement makes and nothing names -- `make()` in `look(&make())`,
    /// `make().id`, or `make();` -- is dropped at the end of the statement, as in Rust. It is
    /// moved into a `let` of its own just before the statement, and dropped after it. So the
    /// order things happen in does not change, every call the statement makes before it moves
    /// out too, in order, into a `let` that is dropped after the statement only when its
    /// value was just read. Nothing moves out of a branch or a loop, and a temporary after one,
    /// or after a call whose type is not known, stays where it is and is not dropped. The
    /// condition of an `if` and the value of a `match` run before the branch, so their
    /// temporaries move out too. A `&&` or `||` whose sides make temporaries becomes an `if`.
    /// An operand of a call that a later operand can leave, as `make()` in `take(make(), f()?)`,
    /// moves out too, and the exit drops it. `marked` gives the mark that the exits inside a
    /// statement left, by the statement's position.
    fn drops_hoist_temporaries(
        &mut self,
        body: &mut [Statement],
        edits: &mut Edits,
        value_used: bool,
        marked: &dyn Fn(usize) -> Option<String>,
    ) {
        let last = body.len().saturating_sub(1);
        for (i, stmt) in body.iter_mut().enumerate() {
            // The block's value goes to whatever takes it, so it is not a temporary.
            let taken =
                value_used && i == last && matches!(stmt, Statement::ExprStmt(e) if !e.has_semi);
            // `for n in it` moves `it` into the loop, which drops what it has not handed out
            // when it ends. The loop advances a variable of its own, made here, in memory.
            if let Statement::ForLoop(f) = stmt {
                if let (Some(_), Expr::Identifier(id)) = (&f.next_fn, &*f.iterable) {
                    let ty = self.lookup(id.name.as_ref()).map(|(t, _)| t.clone());
                    let glue = ty.as_ref().map(|t| self.drops_glue(t)).unwrap_or_default();
                    if let (Some(ty), false) = (ty, glue.is_empty()) {
                        let name = self.drops_fresh("temp");
                        let value = std::mem::replace(&mut *f.iterable, ident(&name));
                        edits
                            .lets
                            .entry(i)
                            .or_default()
                            .push(let_stmt(&name, true, ty, value));
                        let drops = glue_drops(&name, &glue, None);
                        // A `return` in the loop leaves it too.
                        if let Some(mark) = marked(i) {
                            blocks_in_list(&mut f.body, &mut |stmts| {
                                drops_before_marks(stmts, &mark, &drops)
                            });
                        }
                        let after = edits.after.entry(i).or_default();
                        for (k, drop) in drops.into_iter().enumerate() {
                            after.insert(k, drop);
                        }
                        continue;
                    }
                }
            }
            // Where the last temporary that can move out is, counted in calls.
            let mut probe = TempScan::new(None, marked(i));
            let mut copy = copy_for_the_probe(stmt);
            self.drops_scan_stmt(&mut copy, taken, &mut probe);
            let Some(last_temp) = probe.last_temp else {
                // Only the right side of a `&&` or `||` made a temporary, and its `if` drops it.
                if probe.short_circuit_rewritten {
                    take_the_probe(stmt, copy);
                }
                continue;
            };
            let mut scan = TempScan::new(Some(last_temp), marked(i));
            self.drops_scan_stmt(stmt, taken, &mut scan);
            for t in scan.found {
                // Mutable, so it has a place in memory: the loop advances it there, and its
                // `drop` changes it before its fields are dropped.
                edits
                    .lets
                    .entry(i)
                    .or_default()
                    .push(let_stmt(&t.name, true, t.ty, t.value));
                if t.held {
                    continue;
                }
                let after = edits.after.entry(i).or_default();
                for (k, drop) in glue_drops(&t.name, &t.glue, None).into_iter().enumerate() {
                    after.insert(k, drop);
                }
            }
        }
    }

    /// `drops_hoist_temporaries` for the separate value of a block, which something takes.
    /// Gives the `let`s that go before the value, and the drops that go after it.
    fn drops_hoist_value_temporaries(
        &mut self,
        value: &mut Expr,
        mark: Option<String>,
    ) -> (Vec<Statement>, Vec<Statement>) {
        let mut probe = TempScan::new(None, mark.clone());
        let mut copy = value.clone();
        self.drops_scan_temps(&mut copy, false, &mut probe);
        let Some(last_temp) = probe.last_temp else {
            if probe.short_circuit_rewritten {
                *value = copy;
            }
            return (Vec::new(), Vec::new());
        };
        let mut scan = TempScan::new(Some(last_temp), mark);
        self.drops_scan_temps(value, false, &mut scan);
        let mut lets = Vec::new();
        let mut drops = Vec::new();
        for t in scan.found {
            lets.push(let_stmt(&t.name, true, t.ty, t.value));
            if !t.held {
                // A later temporary is dropped first.
                drops.splice(0..0, glue_drops(&t.name, &t.glue, None));
            }
        }
        (lets, drops)
    }

    fn drops_scan_stmt(&mut self, stmt: &mut Statement, taken: bool, scan: &mut TempScan) {
        match stmt {
            Statement::LetDecl(l) => self.drops_scan_temps(&mut l.expr, false, scan),
            Statement::Return(r) => {
                if let Some(e) = &mut r.expr {
                    self.drops_scan_temps(e, false, scan);
                }
            }
            Statement::ExprStmt(e) => self.drops_scan_temps(&mut e.expr, !taken, scan),
            Statement::Assign(a) => self.drops_scan_temps(&mut a.rhs, false, scan),
            Statement::Assert(a) => self.drops_scan_temps(&mut a.expr, false, scan),
            // An iterator the loop makes, `for n in v.into_iter()`, lives until the loop ends.
            Statement::ForLoop(f) => {
                let iterator = f.next_fn.is_some();
                self.drops_scan_temps(&mut f.iterable, iterator, scan);
                // A `return` in the loop leaves the iterator.
                scan.drop_live_at_exits_in_list(&mut f.body);
            }
            _ => {}
        }
    }

    fn drops_lift_unsafe_block_borrow(&mut self, e: &mut Expr) -> Option<(Span, Type)> {
        let ty = match e {
            Expr::UnsafeBlock(u) if u.task.is_none() && !u.stmts.is_empty() => {
                match u.ret.as_deref() {
                    Some(Expr::Borrow(b))
                        if matches!(
                            b.expr.as_ref(),
                            Expr::FunctionCall(_) | Expr::StructInit(_)
                        ) =>
                    {
                        let ty = self.check_expr_type_probe(&b.expr);
                        self.drops_frees_a_temporary_of(&ty).then_some(ty)
                    }
                    _ => None,
                }
            }
            _ => None,
        }?;
        let old = std::mem::replace(e, ident("$lifted"));
        let Expr::UnsafeBlock(mut u) = old else {
            unreachable!("the expression was an `unsafe` block");
        };
        let Some(boxed) = u.ret.take() else {
            unreachable!("the value of the block was a borrow");
        };
        let Expr::Borrow(b) = *boxed else {
            unreachable!("the value of the block was a borrow");
        };
        u.ret = Some(b.expr);
        let block = Expr::UnsafeBlock(u);
        let span = block.span();
        *e = Expr::Borrow(BorrowExpr::new(Box::new(block), b.is_mut, b.span));
        Some((span, ty))
    }

    /// Walk `e` in the order it is evaluated, counting its calls. Probing (`scan.upto` is
    /// `None`), note the last temporary every call before which could move out; otherwise move
    /// out each call up to that one. `borrowed`: `e`'s value is only read or discarded.
    fn drops_scan_temps(&mut self, e: &mut Expr, borrowed: bool, scan: &mut TempScan) {
        if let Some((span, ty)) = self.drops_lift_unsafe_block_borrow(e) {
            let previous = self.borrow.drops.borrowed_block_values.insert(span, ty);
            self.drops_scan_temps(e, borrowed, scan);
            if scan.upto.is_none() {
                match previous {
                    Some(previous) => {
                        self.borrow
                            .drops
                            .borrowed_block_values
                            .insert(span, previous);
                    }
                    None => {
                        self.borrow.drops.borrowed_block_values.remove(&span);
                    }
                }
            }
            return;
        }
        let held = std::mem::take(&mut scan.held_next);
        // The value of an `if`, a `match` or an `unsafe` block that `&` borrows moves out as a
        // whole, as a call does. Its branches run in it as before.
        let block_value = if borrowed {
            self.drops_borrowed_block_value(e)
        } else {
            None
        };
        let ty = match e {
            Expr::FunctionCall(fc) => {
                self.drops_scan_operands(fc.args.iter_mut().collect(), scan);
                self.drops_return_type(&fc.name)
            }
            // A `tasks` block that can fail gives its failure when it fails, also when nothing
            // uses its value. So it is dropped as a call result is.
            Expr::UnsafeBlock(u)
                if u.task == Some(crate::syntax::TaskBlockKind::Tasks) && u.fails_as.is_some() =>
            {
                let ty = u.fails_as.clone();
                scan.drop_live_at_exits_in(e);
                ty
            }
            Expr::StructInit(si) => {
                self.drops_scan_operands(si.fields.iter_mut().map(|(_, f)| f).collect(), scan);
                Some(si.ty())
            }
            // The type of an enum value is not needed here: nothing after it moves out.
            Expr::EnumVariant(v) => {
                let payload = v.payload.iter_mut().flatten().collect();
                self.drops_scan_operands(payload, scan);
                None
            }
            Expr::Borrow(b) => return self.drops_scan_temps(&mut b.expr, true, scan),
            Expr::MemberAccess(m) => return self.drops_scan_temps(&mut m.base, true, scan),
            Expr::IndexAccess(ix) => {
                self.drops_scan_temps(&mut ix.base, true, scan);
                return self.drops_scan_temps(&mut ix.index, false, scan);
            }
            Expr::BinaryOp(b) => {
                self.drops_scan_temps(&mut b.lhs, false, scan);
                return self.drops_scan_temps(&mut b.rhs, false, scan);
            }
            Expr::RelationalOp(r) => {
                self.drops_scan_temps(&mut r.lhs, false, scan);
                return self.drops_scan_temps(&mut r.rhs, false, scan);
            }
            Expr::UnaryOp(u) => return self.drops_scan_temps(&mut u.expr, false, scan),
            // An `as` conversion reads its operand, like a unary operator. Walk into it so a
            // temporary there, as in `make(1).n as f32`, is dropped after the statement
            // (`edits.after`), as the `println!` comment below it says.
            Expr::AsCast(c) => return self.drops_scan_temps(&mut c.expr, false, scan),
            Expr::Identifier(_) | Expr::Number(_) | Expr::StringLiteral(_) => return,
            // `print!` and `println!` only read what they print. So a value that a call gives
            // them, as in `println!("{}", make())`, is dropped after the statement, as the value
            // of `&make()` is.
            Expr::Print(p) => {
                for arg in p.args.iter_mut() {
                    self.drops_scan_temps(arg, true, scan);
                }
                return;
            }
            Expr::Println(p) => {
                for arg in p.args.iter_mut() {
                    self.drops_scan_temps(arg, true, scan);
                }
                return;
            }
            // The condition of an `if`, and so of a `while`, runs before either branch. Its
            // temporaries move out, and each branch drops them first, as in Rust.
            Expr::If(i) if !i.is_comptime => {
                let first = scan.found.len();
                self.drops_scan_temps(&mut i.cond, false, scan);
                let mut drops = Vec::new();
                for t in scan.found[first..].iter_mut().filter(|t| !t.held) {
                    drops.extend(glue_drops(&t.name, &std::mem::take(&mut t.glue), None));
                }
                if !drops.is_empty() {
                    i.then_block.splice(0..0, drops.clone());
                    i.else_block
                        .get_or_insert_with(Vec::new)
                        .splice(0..0, drops);
                }
                // The condition was scanned: only its branches are left.
                scan.drop_live_at_exits_in_list(&mut i.then_block);
                if let Some(b) = &mut i.else_block {
                    scan.drop_live_at_exits_in_list(b);
                }
                if block_value.is_none() {
                    scan.blocked = true;
                    return;
                }
                block_value
            }
            // The value that a `match` matches runs before its arms. Its temporaries drop after
            // the statement, as Rust drops them at the end of the `match`.
            Expr::Match(m) => {
                self.drops_scan_temps(&mut m.expr, false, scan);
                for arm in &mut m.arms {
                    scan.drop_live_at_exits_in_list(&mut arm.body);
                }
                if block_value.is_none() {
                    scan.blocked = true;
                    return;
                }
                block_value
            }
            Expr::UnsafeBlock(_) if block_value.is_some() => {
                scan.drop_live_at_exits_in(e);
                block_value
            }
            // An `unsafe` block keeps a value such as `&make()` until the end of the
            // statement, so the statement drops the temporary inside its value.
            Expr::UnsafeBlock(u) if u.task.is_none() && u.stmts.is_empty() && u.ret.is_some() => {
                if let Some(r) = &mut u.ret {
                    self.drops_scan_temps(r, false, scan);
                }
                scan.drop_live_at_exits_in(e);
                return;
            }
            Expr::UnsafeBlock(u) if u.task.is_none() && !u.stmts.is_empty() => {
                let ty = u
                    .ret
                    .as_deref()
                    .map(|r| self.check_expr_type_probe(r))
                    .filter(|t| !matches!(t, Type::Unknown));
                scan.drop_live_at_exits_in(e);
                ty
            }
            // Each side of `&&` or `||` drops its temporaries when it ends, as in Rust. The right
            // side runs only sometimes, so the expression becomes an `if` that holds the drops:
            // `if a { b } else { false }`, or `if a { true } else { b }`.
            Expr::LogicalOp(l) => {
                let first = scan.found.len();
                self.drops_scan_temps(&mut l.lhs, false, scan);
                let mut drops = Vec::new();
                for t in scan.found[first..].iter_mut().filter(|t| !t.held) {
                    drops.extend(glue_drops(&t.name, &std::mem::take(&mut t.glue), None));
                }
                let rhs = std::mem::replace(&mut *l.rhs, ident("false"));
                let mut rhs = vec![Statement::ExprStmt(ExprStmtStmt::new(
                    rhs,
                    false,
                    Span::default(),
                ))];
                let mut edits = Edits::default();
                let mark = scan.mark.clone();
                self.drops_hoist_temporaries(&mut rhs, &mut edits, true, &|_| mark.clone());
                self.drops_apply(&mut rhs, edits);
                if drops.is_empty() && rhs.len() == 1 {
                    let Some(Statement::ExprStmt(s)) = rhs.pop() else {
                        unreachable!("the right side is one expression")
                    };
                    *l.rhs = s.expr;
                } else {
                    let constant = |value: &str| {
                        vec![Statement::ExprStmt(ExprStmtStmt::new(
                            ident(value),
                            false,
                            Span::default(),
                        ))]
                    };
                    let (mut then_block, mut else_block) = match l.op {
                        LogicalOp::And => (rhs, constant("false")),
                        LogicalOp::Or => (constant("true"), rhs),
                    };
                    then_block.splice(0..0, drops.clone());
                    else_block.splice(0..0, drops);
                    let lhs = std::mem::replace(&mut *l.lhs, ident("false"));
                    *e = Expr::If(IfExpr::new(
                        false,
                        Box::new(lhs),
                        then_block,
                        Some(else_block),
                        l.span,
                    ));
                    scan.short_circuit_rewritten = true;
                }
                scan.blocked = true;
                // The left side was scanned: only the right side is left, now perhaps the
                // branches of an `if`.
                match e {
                    Expr::LogicalOp(l) => scan.drop_live_at_exits_in(&mut l.rhs),
                    Expr::If(i) => {
                        scan.drop_live_at_exits_in_list(&mut i.then_block);
                        if let Some(b) = &mut i.else_block {
                            scan.drop_live_at_exits_in_list(b);
                        }
                    }
                    _ => unreachable!("a `&&` or `||` stays one or becomes an `if`"),
                }
                return;
            }
            // A branch or a loop runs its parts only sometimes, and a closure later: nothing at
            // or after it moves out.
            _ => {
                scan.blocked = true;
                scan.drop_live_at_exits_in(e);
                return;
            }
        };
        let index = scan.calls;
        scan.calls += 1;
        // A `void` call is not a value to keep.
        let ty = ty.filter(|t| !crate::syntax::is_void_ty(t));
        if ty.is_none() {
            scan.blocked = true;
        }
        let glue = match &ty {
            Some(t) if borrowed || held => self.drops_glue(t),
            _ => Vec::new(),
        };
        let is_struct_temp = !glue.is_empty() && !matches!(ty, Some(Type::Tensor(..)));
        match scan.upto {
            None => {
                if is_struct_temp && !scan.blocked {
                    scan.last_temp = Some(index);
                }
            }
            Some(last) if index <= last => {
                let ty = ty.expect("every call up to the last temporary has a type");
                let name = self.drops_fresh("temp");
                let value = std::mem::replace(e, ident(&name));
                if !glue.is_empty() {
                    scan.live.push(scan.found.len());
                }
                let held = held && !glue.is_empty();
                scan.found.push(Temp {
                    name,
                    ty,
                    value,
                    glue,
                    held,
                });
            }
            Some(_) => {}
        }
    }

    /// The operands of a call, a struct literal or an enum variant, in the order they are
    /// evaluated. The call takes them only when it runs. So an operand that a later operand can
    /// leave, as `make()` in `take(make(), f()?)`, is held until then: it moves out, and the
    /// exit drops it.
    fn drops_scan_operands(&mut self, mut operands: Vec<&mut Expr>, scan: &mut TempScan) {
        let leaves: Vec<bool> = match &scan.mark {
            Some(mark) => operands
                .iter_mut()
                .map(|e| has_exit_mark(e, mark))
                .collect(),
            None => vec![false; operands.len()],
        };
        let first = scan.found.len();
        for (k, e) in operands.into_iter().enumerate() {
            scan.held_next = leaves[k + 1..].contains(&true);
            self.drops_scan_temps(e, false, scan);
        }
        // The call runs, and takes what it held.
        let TempScan { live, found, .. } = scan;
        live.retain(|&i| i < first || !found[i].held);
    }

    /// Whether `e`, a call or struct literal borrowed with no name (`&make()`), is dropped at
    /// the end of its statement, as `drops_scan_temps` arranges for a struct that needs it. So
    /// is the value of a block that `&` borrows, as in `&make()?`.
    pub(crate) fn drops_frees_borrowed_temporary(&mut self, e: &Expr) -> bool {
        let ty = match e {
            Expr::FunctionCall(fc) => self.drops_return_type(&fc.name),
            Expr::StructInit(si) => Some(si.ty()),
            _ => return self.drops_borrowed_block_value(e).is_some(),
        };
        ty.is_some_and(|t| self.drops_frees_a_temporary_of(&t))
    }

    /// Whether a value of type `ty` that nothing names has something to drop at the end of its
    /// statement. A tensor does not: its buffer has drops of its own.
    fn drops_frees_a_temporary_of(&mut self, ty: &Type) -> bool {
        !matches!(ty, Type::Tensor(..)) && !self.drops_glue(ty).is_empty()
    }

    /// Whether `e` is the value of a block: an `if`, a `match` (which a `?` becomes), or an
    /// `unsafe` block.
    pub(crate) fn is_a_block_value(e: &Expr) -> bool {
        match e {
            Expr::If(i) => !i.is_comptime,
            Expr::Match(_) => true,
            Expr::UnsafeBlock(u) => u.task.is_none(),
            _ => false,
        }
    }

    /// `&` borrows `e`, of type `ty`. When `e` is the value of a block with something to drop,
    /// its statement drops it at the end. A generic function is checked once per type, so each
    /// check replaces what the one before it noted.
    pub(crate) fn drops_note_borrowed_value(&mut self, e: &Expr, ty: &Type) {
        let span = e.span();
        if self.speculating || !Self::is_a_block_value(e) || span == Span::default() {
            return;
        }
        if self.drops_frees_a_temporary_of(ty) {
            self.borrow
                .drops
                .borrowed_block_values
                .insert(span, ty.clone());
        } else {
            self.borrow.drops.borrowed_block_values.remove(&span);
        }
    }

    /// The type of `e` when it is the value of a block that `&` borrows, and that its statement
    /// drops at the end.
    fn drops_borrowed_block_value(&self, e: &Expr) -> Option<Type> {
        if !Self::is_a_block_value(e) {
            return None;
        }
        self.borrow
            .drops
            .borrowed_block_values
            .get(&e.span())
            .cloned()
    }

    /// The declared return type of the function `name`, once the checker has resolved it.
    fn drops_return_type(&self, name: &crate::symbol::Symbol) -> Option<Type> {
        if let Some(f) = self.env.functions.get(name) {
            return Some(f.0.clone());
        }
        self.mono
            .functions
            .iter()
            .find(|(f, _)| &f.name == name)
            .map(|(f, _)| f.return_type.clone())
    }

    /// Make a block's edits, from its last statement back so the indices hold.
    fn drops_apply(&mut self, body: &mut Vec<Statement>, mut edits: Edits) {
        if body.is_empty() {
            body.extend(edits.before.remove(&0).unwrap_or_default());
            return;
        }
        let last = body.len().checked_sub(1);
        let mut at: Vec<usize> = edits
            .lets
            .keys()
            .chain(edits.before.keys())
            .chain(edits.after.keys())
            .chain(edits.assign.keys())
            .copied()
            .collect();
        at.sort_unstable();
        at.dedup();
        for i in at.into_iter().rev() {
            if i >= body.len() {
                continue;
            }
            let lets = edits.lets.remove(&i).unwrap_or_default();
            let before = edits.before.remove(&i).unwrap_or_default();
            let after = edits.after.remove(&i).unwrap_or_default();
            let mut out = before;
            let drops_only =
                |v: Vec<Statement>| v.into_iter().filter(|s| matches!(s, Statement::Drop(_)));
            match &body[i] {
                // Leaving with a value: the drops wait for it. A flag set after the statement
                // could not be reached, and the drops it guards are leaving too.
                Statement::Return(ReturnStmt { expr: Some(_), .. }) => {
                    out = out.into_iter().map(after_value).collect();
                    out.extend(drops_only(after).map(after_value));
                    out.push(body[i].clone());
                }
                Statement::Return(_) | Statement::Break(_) | Statement::Continue(_) => {
                    out.extend(drops_only(after));
                    out.push(body[i].clone());
                }
                // The block's value: its drops wait for it, and a flag is set before it, since
                // the value is always computed in full.
                Statement::ExprStmt(e) if Some(i) == last && !e.has_semi => {
                    let (flags, drops): (Vec<_>, Vec<_>) = after
                        .into_iter()
                        .partition(|s| matches!(s, Statement::Assign(_)));
                    out.extend(flags);
                    out.extend(drops.into_iter().map(after_value));
                    out.push(body[i].clone());
                }
                _ => {
                    let assign = edits.assign.remove(&i);
                    if let Some((drop_old, _)) = &assign {
                        out.extend(drop_old.iter().cloned());
                    }
                    if let Some((reference, value)) = edits.reroot.remove(&i) {
                        let Statement::Assign(a) = &mut body[i] else {
                            unreachable!("only an assignment writes through a call")
                        };
                        reroot_place(&mut a.lhs, &reference);
                        a.rhs = ident(&value);
                    }
                    out.push(body[i].clone());
                    out.extend(after);
                    if let Some((_, Some(f))) = assign {
                        out.push(assign_stmt(&f, ident("false")));
                    }
                }
            }
            body.splice(i..=i, lets.into_iter().chain(out));
        }
    }

    /// Gives an outer owner a name of its own across its block when an exit inside a nested
    /// block that shadows its name drops it. Reuses the name if an earlier exit already did.
    fn drops_hide_outer_owner(
        &mut self,
        frame: usize,
        name: &str,
        decl: Option<usize>,
        ty: Type,
    ) -> String {
        if let FrameKind::Block(block) = &self.borrow.drops.frames[frame] {
            if let Some(h) = block
                .hidden
                .iter()
                .find(|h| h.at.is_none() && h.decl == decl && h.from == name)
            {
                return h.to.clone();
            }
        }
        let to = self.drops_fresh("hidden");
        let Some(BlockFrame { hidden, .. }) = self.borrow.drops.frames[frame].block_mut() else {
            unreachable!("an owner is in a block frame");
        };
        hidden.push(Hidden {
            from: name.to_string(),
            to: to.clone(),
            decl,
            at: None,
            ty,
        });
        to
    }

    /// An exit at `span` to `to`: the owners it leaves that are still alive are dropped first.
    /// When it leaves a `tasks` block, it first waits for the tasks of that block, which can
    /// still use these owners.
    pub(crate) fn drops_exit(&mut self, what: &str, span: &Span, to: ExitTo) {
        if self.speculating {
            return;
        }
        let line = span.line;
        let rewriting = self.drops_rewriting();
        let mut dropped = Vec::new();
        let mut tasks_blocks = 0;
        // An owner outside the inner `tasks` block that the exit leaves.
        let mut outside_inner = None;
        let mut lifetime_ends = Vec::new();
        // The `return` can make a borrow itself, as in `return keep(&mut p, &b);`.
        self.drops_note_borrows_of_holders(self.errors.at);
        // The frame of each late borrow that is an error at this exit, and its position.
        let mut too_soon = Vec::new();
        let raw_pointers = self.borrow.drops.uses_raw_pointers();
        // The blocks whose statement the exit leaves from inside, and that statement.
        let mut marked = Vec::new();
        let frame_count = self.borrow.drops.frames.len();
        let innermost = frame_count.saturating_sub(1);
        'frames: for at in (0..frame_count).rev() {
            let (id, cur_stmt, order) = match &self.borrow.drops.frames[at] {
                // A `return` inside a region leaves the region, not the function.
                FrameKind::Function { .. } | FrameKind::Spawn | FrameKind::Task { .. } => {
                    break 'frames;
                }
                FrameKind::Loop if to == ExitTo::Loop => break 'frames,
                FrameKind::Loop => continue,
                FrameKind::Tasks if to == ExitTo::TasksBlock => {
                    tasks_blocks += 1;
                    break 'frames;
                }
                FrameKind::Tasks => {
                    tasks_blocks += 1;
                    continue;
                }
                FrameKind::Block(block) => {
                    let moved_now = &self.borrow.drops.moved_now.owners;
                    let (owners, late_borrows) = (&block.owners, &block.late_borrows);
                    let late = late_borrows_dropped_too_soon(owners, late_borrows, moved_now);
                    too_soon.extend(late.into_iter().map(|k| (at, k)));
                    (
                        block.id,
                        block.stmt,
                        drop_order(owners, late_borrows, moved_now),
                    )
                }
            };
            if at != innermost {
                dropped.push(exit_mark(id));
                marked.push((at, cur_stmt));
            }
            for k in order {
                let (only_lifetime, needs_rename, mut drop_owner) = {
                    let FrameKind::Block(block) = &self.borrow.drops.frames[at] else {
                        unreachable!("an owner is in a block frame");
                    };
                    let (owner, uses) = (&block.owners[k], &block.uses);
                    if owner.moved == Moved::Yes
                        || moved_now_has(
                            &self.borrow.drops.moved_now.owners,
                            &owner.name,
                            owner.scope,
                        )
                    {
                        continue;
                    }
                    // Not used from this statement on, or never: dropped already.
                    if !waits_for_block_end(owner, raw_pointers)
                        && !self.drops_held_by_running_task(owner)
                        && self
                            .drops_last_use(owner, uses)
                            .is_none_or(|i| i < cur_stmt)
                    {
                        continue;
                    }
                    let needs_rename = rewriting
                        && at != innermost
                        && !owner.hidden
                        && self.scope_depth_of(&owner.name) != owner.scope;
                    if owner.only_ends_lifetime() {
                        (true, needs_rename, owner.clone())
                    } else {
                        self.drops_print(owner, format!("before the {what} on line {line}"));
                        if tasks_blocks > 0 && outside_inner.is_none() {
                            outside_inner = Some(owner.name.clone());
                        }
                        let drop_owner = self
                            .borrow
                            .drops
                            .moved_now
                            .without_moved_fields(owner)
                            .into_owned();
                        (false, needs_rename, drop_owner)
                    }
                };
                if needs_rename {
                    drop_owner.name = self.drops_hide_outer_owner(
                        at,
                        &drop_owner.name,
                        drop_owner.decl,
                        drop_owner.ty.clone(),
                    );
                }
                if only_lifetime {
                    lifetime_ends.extend(owner_drop(&drop_owner, raw_pointers));
                } else {
                    dropped.extend(owner_drop(&drop_owner, raw_pointers));
                }
            }
        }
        for (at, k) in too_soon {
            let Some(BlockFrame { late_borrows, .. }) = self.borrow.drops.frames[at].block_mut()
            else {
                unreachable!("only a block frame has late borrows");
            };
            late_borrows[k].reported = true;
            let late = late_borrows[k].clone();
            self.drops_report_late_borrow(&late);
        }
        // The wait is for the inner block only. A task of an outer block can still run.
        if let (true, Some(name)) = (tasks_blocks > 1, outside_inner) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E4014,
                format!(
                    "this `{what}` leaves two `tasks` blocks, and it drops '{name}' first. A \
                     task of the outer block can still use '{name}' then. Move the `{what}` out \
                     of the inner `tasks` block"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
        if !rewriting {
            return;
        }
        for (at, s) in marked {
            if let FrameKind::Block(block) = &mut self.borrow.drops.frames[at] {
                // Copy a shared frame only when the `insert` below adds `s`.
                if !block.exits_in.contains(&s) {
                    Rc::make_mut(block).exits_in.insert(s);
                }
            }
        }
        if tasks_blocks > 0 {
            dropped.insert(0, crate::syntax::tasks_wait_stmt(*span));
        }
        // A task of the outer `tasks` block can still use a struct, so its slot keeps its
        // lifetime on this path.
        if tasks_blocks <= 1 {
            dropped.extend(lifetime_ends);
        }
        // Copy a shared frame only when the `extend` below adds a drop.
        if !dropped.is_empty() {
            if let Some(BlockFrame { stmt, edits, .. }) = self
                .borrow
                .drops
                .frames
                .last_mut()
                .and_then(FrameKind::block_mut)
            {
                edits.before.entry(*stmt).or_default().extend(dropped);
            }
        }
    }
}

/// A copy of `stmt` for the probe of `drops_hoist_temporaries`. The probe of an `if` reads and
/// changes only its condition, so the copy of an `if` statement has no branches. Otherwise each
/// link of an `else if` chain would copy the rest of the chain.
fn copy_for_the_probe(stmt: &Statement) -> Statement {
    match stmt {
        Statement::ExprStmt(s) => match &s.expr {
            Expr::If(i) if !i.is_comptime => Statement::ExprStmt(ExprStmtStmt {
                expr: Expr::If(IfExpr::new(
                    false,
                    i.cond.clone(),
                    Vec::new(),
                    i.else_block.as_ref().map(|_| Vec::new()),
                    i.span,
                )),
                has_semi: s.has_semi,
                span: s.span,
            }),
            _ => stmt.clone(),
        },
        _ => stmt.clone(),
    }
}

/// Puts the probe's changes of `copy` into `stmt`: the condition of an `if` statement, or else
/// the whole statement.
fn take_the_probe(stmt: &mut Statement, copy: Statement) {
    match (stmt, copy) {
        (
            Statement::ExprStmt(ExprStmtStmt {
                expr: Expr::If(i), ..
            }),
            Statement::ExprStmt(ExprStmtStmt {
                expr: Expr::If(c), ..
            }),
        ) if !i.is_comptime => i.cond = c.cond,
        (stmt, copy) => *stmt = copy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::env::{GlobalAstEnv, TypeChecker};

    fn body_of(src: &str) -> Vec<Statement> {
        let tokens = crate::lexer::Lexer::new(src).tokenize();
        let mut program = crate::parser::Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        program.functions.remove(0).body
    }

    fn block(drops: &DropFrames, k: usize) -> &Rc<BlockFrame> {
        match &drops.frames[k] {
            FrameKind::Block(block) => block,
            _ => panic!("frame {k} is a block"),
        }
    }

    /// A copy of the drop state shares each block frame. A change to a frame copies only that
    /// frame, and the copy keeps sharing what the block uses and its lines.
    #[test]
    fn a_copy_of_the_drop_state_shares_the_frames_it_does_not_change() {
        let outer = body_of("fn f() -> i32 { let a = 1; let b = a + 1; return b; }");
        let inner = body_of("fn g() -> i32 { let c = 2; return c; }");
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.drops_enter_block(&outer, None);
        checker.drops_enter_loop();
        checker.drops_enter_block(&inner, None);
        let saved = checker.drops_save();
        assert!(Rc::ptr_eq(
            block(&saved, 0),
            block(&checker.borrow.drops, 0)
        ));
        assert!(Rc::ptr_eq(
            block(&saved, 2),
            block(&checker.borrow.drops, 2)
        ));

        // The inner block is at its first statement already: nothing changes.
        checker.drops_set_stmt(0);
        assert!(Rc::ptr_eq(
            block(&saved, 2),
            block(&checker.borrow.drops, 2)
        ));

        // The next statement of the inner block changes the inner frame only.
        checker.drops_set_stmt(1);
        assert!(!Rc::ptr_eq(
            block(&saved, 2),
            block(&checker.borrow.drops, 2)
        ));
        assert!(Rc::ptr_eq(
            block(&saved, 0),
            block(&checker.borrow.drops, 0)
        ));
        assert_eq!(block(&saved, 2).stmt, 0, "the copy keeps its statement");

        // A change to the outer frame copies it, but not what the block uses or its lines.
        checker.borrow.drops.frames[0]
            .block_mut()
            .expect("frame 0 is a block")
            .stmt = 2;
        let (was, now) = (block(&saved, 0), block(&checker.borrow.drops, 0));
        assert!(!Rc::ptr_eq(was, now));
        assert!(Rc::ptr_eq(&was.uses, &now.uses));
        assert!(Rc::ptr_eq(&was.lines, &now.lines));
        assert_eq!(was.stmt, 0, "the copy keeps its statement");
        assert_eq!(now.stmt, 2);

        checker.drops_restore(saved);
        assert_eq!(block(&checker.borrow.drops, 0).stmt, 0);
        assert_eq!(block(&checker.borrow.drops, 2).stmt, 0);
    }

    /// Reassigning an unmoved outer owner inside a loop does not copy the outer block frame.
    #[test]
    fn reassigning_an_unmoved_outer_owner_keeps_the_outer_frame_shared() {
        let outer = body_of("fn f() -> i32 { let a = 1; return a; }");
        let inner = body_of("fn g() -> i32 { return 0; }");
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.push_scope();
        let outer_scope = checker.scopes.len() - 1;
        let a = checker.new_local("a", crate::syntax::LocalKind::Let);
        checker.insert_local("a".into(), Type::Struct("Box".into(), None), a);
        checker.drops_enter_block(&outer, None);
        checker.borrow.drops.frames[0]
            .block_mut()
            .expect("frame 0 is a block")
            .owners
            .push(Owner {
                name: "a".into(),
                given_by: None,
                decl: Some(0),
                to_block_end: false,
                drop_reads_borrows: false,
                scope: outer_scope,
                moved: Moved::No,
                moved_at: None,
                flag: None,
                glue: Vec::new(),
                fields: Vec::new(),
                ends_lifetime: true,
                hidden: false,
                starts_as_view: false,
                ty: Type::Struct("Box".into(), None),
            });
        checker.drops_enter_loop();
        checker.push_scope();
        checker.drops_enter_block(&inner, None);
        let saved = checker.drops_save();
        assert!(Rc::ptr_eq(
            block(&saved, 0),
            block(&checker.borrow.drops, 0)
        ));

        // Unmarking an already-unmoved outer owner changes nothing, so the outer frame stays shared.
        checker.drops_note_move("a", true);
        assert!(Rc::ptr_eq(
            block(&saved, 0),
            block(&checker.borrow.drops, 0)
        ));
    }

    /// The checker writes the default of `Drop::wait_limit` when an impl has no copy of it, so
    /// the two must say the same number.
    #[test]
    fn the_default_wait_limit_is_the_one_in_core_ops() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/stdlib/core/ops.vx");
        let ops = std::fs::read_to_string(path).expect("stdlib/core/ops.vx can be read");
        let method = ops
            .find("fn wait_limit(self : &Self) -> Duration {")
            .expect("`Drop` has `wait_limit` with a default body");
        let body = ops[method..].lines().nth(1).unwrap_or_default().trim();
        let secs = super::DEFAULT_WAIT_LIMIT_SECS;
        assert_eq!(body, format!("return Duration::from_secs({secs});"));
    }
}
