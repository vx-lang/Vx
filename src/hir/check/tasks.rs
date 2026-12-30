//===- check submodule - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `tasks { .. }` and `spawn { .. }`: T1 to T5 and S5 in
// docs/discussions/cpu_tasks_send_sync_and_shared_atomics.md.
//
// After the checks a `tasks` block and a task body are blocks with a `task` mark,
// `let h = spawn { e }` is `let h = { e }`, and `h.join()` is `$task_join(h)`, a read of `h`
// that waits for the task there. For a task that can fail, it is a `match` on `h` whose `Err` arm
// leaves the `tasks` block. Each pass treats them as plain blocks, which T7 allows. The flat code
// generator runs each task on a thread of its own, and a read of `h` waits for the task. The checks are for the tasks that run at the same time: a task
// holds a borrow of each variable that it uses, from its `spawn` until its join.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::diagnostic::DiagnosticCode;
use crate::hir::check::thread_safety::ThreadTrait;
use crate::syntax::{Span, TaskBlockExpr, TaskBlockKind};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// What the checker knows about the `tasks` blocks and tasks around the code it checks.
#[derive(Default, Clone)]
pub(crate) struct TaskCx {
    /// The open `tasks` blocks and task bodies, innermost last.
    frames: Vec<Frame>,
    /// The task handles that `let h = spawn { .. }` made, in the order of their `let`s.
    handles: Vec<Handle>,
    next_id: usize,
    /// The number of the next `tasks` block, unique in the program as task names are.
    next_block: usize,
    /// The `spawn`s whose task a later statement of the same block always joins.
    joined_in_block: HashSet<Span>,
    /// The `h.join()` calls that always run after the `spawn` of `h`, in the same block. Such a
    /// join ends the borrows of the task. Any other join leaves them until the `tasks` block ends.
    ending_joins: HashSet<Span>,
    /// Where the `spawn` about to be checked is. Only these two places may hold one (T3).
    spawn_place: Option<SpawnPlace>,
    /// The result type of the last `spawn` in a `let`, with the name of its task.
    last_spawn: Option<(String, Type)>,
    /// True while the receiver of `h.join()` is checked.
    joining: bool,
    /// True while the checker checks an argument that the `atomic` clause of the called function
    /// names: a use of a tensor in an atomic operation.
    pub(crate) atomic_operand: bool,
    /// The tasks started in a loop that is in their `tasks` block.
    loop_tasks: Vec<LoopTask>,
    /// The `spawn` of each task, by its name, and where the task first uses each variable from
    /// outside it. A borrow error names them when a task holds the borrow.
    sites: HashMap<String, TaskSite>,
    /// `placement_order` at the join that always runs after the `spawn` of each task, by the
    /// number of the task. The task has ended there.
    ended: HashMap<usize, usize>,
}

#[derive(Clone)]
struct TaskSite {
    spawn: Span,
    used_at: BTreeMap<crate::symbol::Symbol, Span>,
    /// For a variable that the task borrows through another one, that other one: `t` gives `r`
    /// after `let r = &mut t;`.
    through: BTreeMap<String, crate::symbol::Symbol>,
}

#[derive(Clone)]
enum Frame {
    Tasks {
        block: usize,
        /// `scopes.len()` in the block. A task's borrow made at this depth lasts until the end
        /// of the block.
        scope_len: usize,
        closures: usize,
        loops: usize,
        tasks: Vec<String>,
        /// The tasks of the block that can fail.
        failures: Vec<Failure>,
        /// The error type and the place of each `?` that passes an error up to the block.
        passed_up: Vec<(Type, Span)>,
        /// The borrows that a variable from before the block holds at each `?`, or at each join
        /// of a task that failed. They reach the code after the block.
        borrows_at_exit: Vec<(
            crate::hir::borrow_cx::BorrowedVar,
            crate::hir::env::BorrowRecord,
        )>,
    },
    Spawn {
        run: TaskRun,
        /// `scopes.len()` before the body. A variable of a lower scope is from outside the task.
        depth: usize,
        closures: usize,
        loops: usize,
        /// Each variable from outside that the body names, by its name and its ID, with its type.
        used: BTreeMap<(crate::symbol::Symbol, crate::syntax::LocalId), Type>,
        /// Where the body first names each variable of `used`.
        used_at: BTreeMap<crate::symbol::Symbol, Span>,
        /// The variables of `used` that the body passes to an atomic operation.
        atomic: BTreeSet<crate::syntax::LocalId>,
        /// The variables of `used` that the body uses in another way.
        plain: BTreeSet<crate::syntax::LocalId>,
        /// The error type and the place of each `?` that passes an error up to the task.
        passed_up: Vec<(Type, Span)>,
        /// What takes the value of the task, as `h` in `let h = spawn { .. }`.
        value_target: crate::hir::env::AssignmentTarget,
        /// The borrows that a `return` gives to `value_target`. `h` is not declared until the
        /// body ends, so they are added back then.
        returned_borrows: Vec<(
            crate::hir::borrow_cx::BorrowedVar,
            crate::hir::env::BorrowRecord,
        )>,
    },
}

impl TaskCx {
    /// Each `tasks` block around the code being checked, outermost first, with the task of that
    /// block that the code is in.
    pub(crate) fn task_chain(&self) -> Vec<TaskLevel> {
        let mut chain: Vec<TaskLevel> = Vec::new();
        for f in &self.frames {
            match f {
                Frame::Tasks { block, .. } => chain.push(TaskLevel {
                    block: *block,
                    run: None,
                }),
                Frame::Spawn { run, .. } => {
                    if let Some(last) = chain.last_mut() {
                        last.run = Some(*run);
                    }
                }
            }
        }
        chain
    }

    /// The scope of the `spawn` of the task body whose top scope is `scope`.
    pub(crate) fn spawn_scope_of_body(&self, scope: usize) -> Option<usize> {
        self.frames.iter().find_map(|f| match f {
            Frame::Spawn { depth, .. } if *depth == scope && *depth > 0 => Some(depth - 1),
            _ => None,
        })
    }
}

#[derive(Clone)]
struct Handle {
    name: crate::symbol::Symbol,
    /// The variable of the `let`. A later variable of the same name is not the handle.
    local: crate::syntax::LocalId,
    /// The scope of the `let`.
    depth: usize,
    task: String,
    result: Type,
    /// The `T` and `E` of a task whose body gives `Result<T, E>`: a task that can fail (F1).
    fails: Option<(Type, Type)>,
}

/// A task that can fail, in its `tasks` block.
#[derive(Clone)]
struct Failure {
    handle: crate::symbol::Symbol,
    /// The variable of the handle.
    local: crate::syntax::LocalId,
    err: Type,
    spawn: Span,
    /// A join of the task always runs after its `spawn`.
    joined: bool,
}

/// The `T` and `E` of core's `Result<T, E>`. The compiler knows `Result` by its name.
pub(crate) fn result_parts(ty: &Type) -> Option<(Type, Type)> {
    let Type::GenericInstance(base, args) = ty else {
        return None;
    };
    let named_result =
        matches!(&**base, Type::Enum(n, _) | Type::Struct(n, _) if n.as_ref() == "Result");
    match args.as_slice() {
        [t, e] if named_result => Some((t.clone(), e.clone())),
        _ => None,
    }
}

/// How a task takes a variable from outside it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Take {
    Moves,
    Copies,
    Writes,
    Reads,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpawnPlace {
    Let,
    Statement,
}

/// A `tasks` block that code is in, and the task of the block that the code is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TaskLevel {
    pub(crate) block: usize,
    /// `None` is the code of the block itself.
    pub(crate) run: Option<TaskRun>,
}

/// A `spawn`, and how many of its tasks can run at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TaskRun {
    /// The number in the name of the task.
    pub(crate) task: usize,
    /// A `spawn` in a loop of the block starts a task in each pass, and nothing ends them before
    /// the block ends. `None` when the count of passes is not known at compile time.
    pub(crate) copies: Option<u64>,
    /// `placement_order` when the first of the tasks can start: at the `spawn`, or at the start of
    /// the outermost loop of the block around it.
    pub(crate) start: usize,
    pub(crate) spawn: Span,
}

#[derive(Clone)]
struct LoopTask {
    task: String,
    /// The loops around the `spawn`, counted as `loop_exits.len()`.
    loops: usize,
    /// Each variable the task borrows: its name, its local, the scope that declares it, and
    /// whether the task writes it.
    uses: Vec<(String, crate::syntax::LocalId, usize, bool)>,
}

impl TaskCx {
    /// Start the check of a function body, and return the state of the code around it. The
    /// task names stay unique, so that a task of the function never ends one of its caller.
    pub(crate) fn enter_function(&mut self) -> TaskCx {
        let (next_id, next_block) = (self.next_id, self.next_block);
        let outer = std::mem::take(self);
        self.next_id = next_id;
        self.next_block = next_block;
        outer
    }

    pub(crate) fn exit_function(&mut self, outer: TaskCx) {
        let (next_id, next_block) = (self.next_id, self.next_block);
        *self = outer;
        self.next_id = next_id;
        self.next_block = next_block;
    }

    /// The handle in the variable `local`, when it holds one.
    fn handle_of(&self, local: crate::syntax::LocalId) -> Option<&Handle> {
        self.handles.iter().rev().find(|h| h.local == local)
    }

    /// The names of the handles of the task that holds the borrow `borrower`: the task, or its
    /// hold on what it copied.
    pub(crate) fn handles_of(&self, borrower: &str) -> Vec<crate::hir::env::Holder> {
        let task = task_of_holder(borrower);
        (self.handles.iter())
            .filter(|h| h.task == task)
            .map(|h| crate::hir::env::Holder {
                name: h.name.to_string(),
                local: Some(h.local),
            })
            .collect()
    }

    /// Whether the code being checked is in a task body, and `depth` is the scope of a variable
    /// from outside that body. The code around the task runs at the same time as such a use.
    pub(crate) fn outside_the_task(&self, depth: usize) -> bool {
        self.frames
            .iter()
            .rev()
            .find_map(|f| match f {
                Frame::Spawn { depth: d, .. } => Some(depth < *d),
                _ => None,
            })
            .unwrap_or(false)
    }

    /// What takes the value of the task that the code is in, if no closure starts between them.
    pub(crate) fn value_target(
        &self,
        closures: usize,
    ) -> Option<crate::hir::env::AssignmentTarget> {
        match self.innermost_spawn(closures)? {
            Frame::Spawn { value_target, .. } => Some(value_target.clone()),
            Frame::Tasks { .. } => None,
        }
    }

    /// Keep `held`, the borrows that a `return` in the task gives to what takes its value.
    pub(crate) fn keep_returned_borrows(
        &mut self,
        closures: usize,
        held: Vec<(
            crate::hir::borrow_cx::BorrowedVar,
            crate::hir::env::BorrowRecord,
        )>,
    ) {
        let spawn = self
            .frames
            .iter_mut()
            .rev()
            .find(|f| matches!(f, Frame::Spawn { .. }));
        if let Some(Frame::Spawn {
            closures: c,
            returned_borrows,
            ..
        }) = spawn
        {
            if *c == closures {
                returned_borrows.extend(held);
            }
        }
    }

    /// The innermost task body, if no closure starts between it and the code being checked.
    fn innermost_spawn(&self, closures: usize) -> Option<&Frame> {
        self.frames
            .iter()
            .rev()
            .find(|f| matches!(f, Frame::Spawn { .. }))
            .filter(|f| matches!(f, Frame::Spawn { closures: c, .. } if *c == closures))
    }
}

/// The name of the borrower that a task's borrows have.
const TASK_PREFIX: &str = "task#";

/// The end of the borrower name of a task's hold on a variable that it copied.
const COPY_SUFFIX: &str = "/copy";

/// The end of the borrower name of a task's hold on a tensor that it changes only with atomic
/// operations. Another atomic operation does not conflict with it.
const ATOMIC_SUFFIX: &str = "/atomic";

/// The task of the borrower `name`: the task itself, or its hold on what it copied or changes
/// with atomic operations.
fn task_of_holder(name: &str) -> &str {
    name.strip_suffix(COPY_SUFFIX)
        .or_else(|| name.strip_suffix(ATOMIC_SUFFIX))
        .unwrap_or(name)
}

/// Whether `b` is the hold of a task on a tensor that the task changes only with atomic
/// operations.
pub(crate) fn is_atomic_hold(b: &crate::hir::env::BorrowRecord) -> bool {
    b.holder_name()
        .is_some_and(|n| n.starts_with(TASK_PREFIX) && n.ends_with(ATOMIC_SUFFIX))
}

/// Whether `b` is the hold of a task.
pub(crate) fn is_task_hold(b: &crate::hir::env::BorrowRecord) -> bool {
    b.holder_name().is_some_and(|n| n.starts_with(TASK_PREFIX))
}

impl TypeChecker<'_> {
    /// Sentences to add to a borrow error on `var` when the borrow `b` belongs to a task. They
    /// name the `spawn` of the task, the line where it uses `var`, and the join that ends it.
    fn held_by_task_note(&self, b: &crate::hir::env::BorrowRecord, var: &str) -> String {
        let Some(task) = b.holder_name().filter(|n| n.starts_with(TASK_PREFIX)) else {
            return String::new();
        };
        let copied = task.ends_with(COPY_SUFFIX);
        let atomic = task.ends_with(ATOMIC_SUFFIX);
        let task = task_of_holder(task);
        let site = self.tasks.sites.get(task);
        let which = match site {
            Some(site) => format!("The task from the `spawn` at line {}", site.spawn.line),
            None => "A task".to_string(),
        };
        let through = site.and_then(|s| s.through.get(var));
        let used_at = site
            .and_then(|s| s.used_at.get(through.map_or(var, |t| t.as_ref())))
            .map(|at| format!(" at line {}", at.line))
            .unwrap_or_default();
        let uses = match through {
            Some(name) => format!("borrows it through '{name}'{used_at}"),
            None => format!("uses it{used_at}"),
        };
        let join = match self.tasks.handles.iter().find(|h| h.task == task) {
            Some(h) => format!(" Call `{}.join()` before this line.", h.name),
            None => String::new(),
        };
        if atomic {
            format!(
                " {which} changes it with atomic operations{used_at}, and it is not joined yet. \
                 Until then, other code may use it only in atomic operations.{join}"
            )
        } else if copied {
            format!(
                " {which} copied it{used_at}, and it is not joined yet. So it must not change \
                 until the task ends.{join} To give the task the value that it has now, copy it \
                 into a new variable before the `spawn`. To share a value that changes, use an \
                 atomic."
            )
        } else {
            format!(
                " {which} {uses}, and it is not joined yet. A task holds what it uses \
                 until its `join()`, or until the end of its `tasks` block.{join}"
            )
        }
    }

    /// [`held_by_task_note`], or a note that names the closure that holds the borrow on `var`.
    pub(crate) fn held_by_note(
        &self,
        b: &crate::hir::env::BorrowRecord,
        var: &crate::hir::borrow_cx::BorrowedVar,
    ) -> String {
        let task = self.held_by_task_note(b, &var.name);
        if !task.is_empty() {
            return task;
        }
        if let Some((method, _)) = self.borrow.receiver_hold(var, b) {
            return format!(
                " The call of `{method}` borrows '{var}' before its arguments run, and uses it \
                 after them."
            );
        }
        let Some(holder) = b.borrower.as_ref() else {
            return String::new();
        };
        let holder_ty = (holder.local)
            .and_then(|local| self.local_with_depth(&use_of_local(&holder.name, local)))
            .map(|(_, ty, _)| ty);
        match holder_ty {
            Some(Type::Struct(name, _)) if name.starts_with("Closure_") => {}
            Some(Type::Closure(..)) => {}
            _ => return String::new(),
        }
        let holder = &holder.name;
        format!(
            " The closure '{holder}' {} it, so it holds it until the last use of '{holder}'.",
            if b.is_mut { "changes" } else { "reads" }
        )
    }

    fn task_ends_here(&mut self, task: &str) {
        let number = task
            .strip_prefix(TASK_PREFIX)
            .and_then(|n| n.parse().ok())
            .expect("a task name is the prefix and a number");
        self.traffic.placement_order += 1;
        self.tasks
            .ended
            .insert(number, self.traffic.placement_order);
    }

    /// Where each task that a join ends has ended, by the number of the task.
    pub(crate) fn ended_tasks(&self) -> &HashMap<usize, usize> {
        &self.tasks.ended
    }

    /// The count of passes of `for _ in iterable` when the range has constant bounds.
    pub(crate) fn pass_count(&self, iterable: &Expr) -> Option<u64> {
        let Expr::Range(r) = iterable else {
            return None;
        };
        let (a, b) = (self.known_int(&r.start)?, self.known_int(&r.end)?);
        Some(b.saturating_sub(a).max(0) as u64)
    }

    fn known_int(&self, e: &Expr) -> Option<i64> {
        match e {
            Expr::Number(n) => n.value.as_ref().parse::<i64>().ok(),
            Expr::BinaryOp(b) => {
                let (l, r) = (self.known_int(&b.lhs)?, self.known_int(&b.rhs)?);
                match b.op {
                    BinaryOp::Add => l.checked_add(r),
                    BinaryOp::Sub => l.checked_sub(r),
                    BinaryOp::Mul => l.checked_mul(r),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// Whether `e` is `spawn { .. }`.
pub(crate) fn is_spawn(e: &Expr) -> bool {
    matches!(
        e,
        Expr::TaskBlock(TaskBlockExpr {
            kind: TaskBlockKind::Spawn,
            ..
        })
    )
}

impl TypeChecker<'_> {
    pub(crate) fn check_task_block_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let Expr::TaskBlock(tb) = expr else {
            unreachable!("only a task block reaches here")
        };
        match tb.kind {
            TaskBlockKind::Tasks => self.check_tasks_block(expr, consume),
            TaskBlockKind::Spawn => {
                let loops = std::mem::take(&mut self.cancel_loops);
                let ty = self.check_spawn(expr, consume);
                self.cancel_loops = loops;
                ty
            }
        }
    }

    /// Check the statements and the last value of a task block in a scope of its own.
    fn check_task_body(
        &mut self,
        expr: &mut Expr,
        consume: bool,
        before: impl FnOnce(&mut Self),
    ) -> Type {
        let unused = std::mem::replace(&mut self.value_unused, false);
        let Expr::TaskBlock(TaskBlockExpr {
            stmts,
            ret,
            kind,
            span: block_span,
            ..
        }) = expr
        else {
            unreachable!("only a task block reaches here")
        };
        let block_span = *block_span;
        // As in an `unsafe` block: the block's drops are placed when its statements are checked,
        // so a last value that a variable of the block holds moves into a `$value` first.
        let held = match ret.as_deref() {
            Some(Expr::Identifier(id)) => !id.name.starts_with("$value"),
            Some(Expr::MethodCall(m)) => {
                m.method_name.as_ref() == "join" && matches!(&*m.base, Expr::Identifier(_))
            }
            _ => false,
        };
        if held && !stmts.is_empty() {
            let value = ret.take().expect("matched above");
            let span = value.span();
            let local = self.new_local("$value", crate::syntax::LocalKind::Let);
            stmts.push(Statement::LetDecl(crate::syntax::stmt::LetDeclStmt {
                local: Some(local),
                name: "$value".into(),
                is_mut: false,
                ty_ann: None,
                expr: *value,
                span,
            }));
            *ret = Some(Box::new(Expr::Identifier(IdentifierExpr {
                local: Some(local),
                name: "$value".into(),
                span,
            })));
        }
        self.push_scope();
        before(self);
        self.value_unused = unused;
        // A task can free memory at any point until its join, and its body starts with no fact
        // of its parent.
        let outer_pointers = matches!(kind, TaskBlockKind::Spawn).then(|| {
            self.pointer_facts_event(block_span, |_| {
                "the `spawn`, whose task can free memory".to_string()
            });
            self.pointer_facts_enter_body()
        });
        let running = self.pointer_facts_running_tasks();
        // The last value of the block is checked in the block, as in an `unsafe` block. So a task
        // that it starts, or a `return` in it, is known when the drops are placed.
        let ty = match ret.as_deref_mut() {
            Some(r) => {
                // A `return` of a task gives the type of its last value, as in a closure.
                self.closure_body_next = *kind == TaskBlockKind::Spawn;
                self.check_expr_block_with_value(stmts, r, unused, consume)
            }
            None => self.check_expr_block(stmts, None, consume),
        };
        match outer_pointers {
            Some(outer) => {
                self.pointer_facts_leave_body(outer);
                self.pointer_facts_task_started(block_span);
            }
            None => self.pointer_facts_tasks_ended(&running),
        }
        if !self.speculating {
            let holds_ref = !unused && self.type_can_hold_reference(&ty);
            let part = self.open_block_value_provenance(stmts, ret.as_deref(), holds_ref);
            let key = Self::body_value_key(block_span, stmts);
            self.keep_block_value_provenance(key, vec![part]);
        }
        ty
    }

    /// Make the checked task block `expr` a plain block for the code generators.
    fn task_block_to_plain_block(
        &self,
        expr: &mut Expr,
        ret: Option<Expr>,
        fails_as: Option<Type>,
        cancels_on_err: Option<Type>,
        value_ty: Option<Type>,
    ) {
        if self.speculating {
            return;
        }
        let Expr::TaskBlock(tb) = expr else {
            unreachable!("only a task block reaches here")
        };
        let mut stmts = std::mem::take(&mut tb.stmts);
        // A new value replaces the last expression, which must still run.
        if ret.is_some() {
            if let Some(last) = tb.ret.take() {
                let span = last.span();
                stmts.push(Statement::ExprStmt(ExprStmtStmt {
                    expr: *last,
                    has_semi: true,
                    span,
                }));
            }
        }
        let ret = ret.map(Box::new).or_else(|| tb.ret.take());
        *expr = Expr::UnsafeBlock(UnsafeBlockExpr {
            stmts,
            ret,
            span: tb.span,
            generated: true,
            task: Some(tb.kind),
            fails_as,
            cancels_on_err,
            value_ty,
            closure_body: false,
            takes: Vec::new(),
        });
    }

    fn check_tasks_block(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let unused = self.value_unused;
        if let Expr::TaskBlock(tb) = &*expr {
            find_ending_joins(
                &tb.stmts,
                &mut self.tasks.joined_in_block,
                &mut self.tasks.ending_joins,
            );
        }
        let closures = self.mono.closure_depths.len();
        let loops = self.borrow.loop_exits.len();
        self.drops_enter_tasks();
        let ty = self.check_task_body(expr, consume, |me| {
            me.tasks.next_block += 1;
            me.tasks.frames.push(Frame::Tasks {
                block: me.tasks.next_block,
                scope_len: me.scopes.len(),
                closures,
                loops,
                tasks: Vec::new(),
                failures: Vec::new(),
                passed_up: Vec::new(),
                borrows_at_exit: Vec::new(),
            });
        });
        if let Some(join_at) = self.drops_exit_tasks() {
            value_before_tasks_join(expr, join_at, &ty, &mut self.locals);
        }
        // The end of the block joins each task that the program did not join (T2).
        let Some(Frame::Tasks {
            scope_len,
            tasks,
            failures,
            passed_up,
            borrows_at_exit,
            ..
        }) = self.tasks.frames.pop()
        else {
            unreachable!("pushed above")
        };
        for task in &tasks {
            self.borrow.end_task(task);
        }
        self.tasks.loop_tasks.retain(|t| !tasks.contains(&t.task));
        self.tasks.handles.retain(|h| h.depth < scope_len - 1);
        self.pop_scope();
        self.borrow.add_back(borrows_at_exit);
        let fails_as = self.check_block_failures(&failures, &passed_up, &ty, &expr.span());
        if unused && fails_as.is_some() && !self.speculating {
            self.errors.warn(
                DiagnosticCode::W1038,
                format!(
                    "this `tasks` block can fail, but nothing uses its value, a '{ty}'. When the \
                     block fails, the code after it goes on, and nothing sees the error. Use the \
                     value, as in `let r = tasks {{ .. }};`"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&expr.span())),
            );
        }
        let has_value = matches!(&*expr, Expr::TaskBlock(tb) if tb.ret.is_some())
            && !crate::syntax::types::is_void_ty(&ty);
        let value_ty = has_value.then(|| ty.clone());
        self.task_block_to_plain_block(expr, None, fails_as, None, value_ty);
        ty
    }

    /// F1: a `tasks` block with a task that can fail gives `Result<U, E>`, with the `E` of each
    /// such task. Each of these tasks has a join that always runs, which gives the block the
    /// task's failure. So no failure is lost. Returns the type of the block when it can fail.
    fn check_block_failures(
        &mut self,
        failures: &[Failure],
        passed_up: &[(Type, Span)],
        block_ty: &Type,
        span: &Span,
    ) -> Option<Type> {
        if failures.is_empty() && passed_up.is_empty() {
            return None;
        }
        for f in failures.iter().filter(|f| !f.joined) {
            self.task_error(
                DiagnosticCode::E3060,
                format!(
                    "the task of '{}' can fail, so the `tasks` block must join it. Write `{}.join()` \
                     after the `spawn`, in the same block, where it always runs",
                    f.handle, f.handle
                ),
                &f.spawn,
            );
        }
        let block_err = result_parts(block_ty).map(|(_, e)| e);
        for f in failures {
            if !block_err
                .as_ref()
                .is_some_and(|e| self.is_assignable(e, &f.err))
            {
                self.task_error(
                    DiagnosticCode::E3060,
                    format!(
                        "the task of '{}' can fail with '{}', so its `tasks` block must give a \
                         `Result<_, {}>`. The block gives '{block_ty}'",
                        f.handle, f.err, f.err
                    ),
                    span,
                );
                return None;
            }
        }
        for (err, at) in passed_up {
            if !block_err
                .as_ref()
                .is_some_and(|e| self.is_assignable(e, err))
            {
                self.task_error(
                    DiagnosticCode::E3063,
                    format!(
                        "this `?` passes up an error of type '{err}', so its `tasks` block must \
                         give a `Result<_, {err}>`. The block gives '{block_ty}'"
                    ),
                    at,
                );
                return None;
            }
        }
        Some(block_ty.clone())
    }

    /// `x?` (F2): `match x { Ok(v) => v, Err(e) => .. }`, where the `Err` arm passes `e` up
    /// unchanged. It passes it to the innermost function or closure with a `return`, or to the
    /// innermost `tasks` block as the failure of the block.
    pub(crate) fn check_try(&mut self, expr: &mut Expr) -> Type {
        let Expr::UnaryOp(UnaryOpExpr {
            expr: inner, span, ..
        }) = &*expr
        else {
            unreachable!("only `?` reaches here")
        };
        let span = *span;
        let inner_ty = self.operand_type_without_diagnostics(inner);
        let Some((ok_ty, err_ty)) = result_parts(&inner_ty) else {
            let Expr::UnaryOp(UnaryOpExpr { expr: inner, .. }) = expr else {
                unreachable!("matched above")
            };
            let ty = self.check_expr_type(inner);
            if ty != Type::Unknown {
                let is_option = matches!(&ty, Type::GenericInstance(base, _)
                    if matches!(&**base, Type::Enum(n, _) | Type::Struct(n, _) if n.as_ref() == "Option"));
                let hint = if is_option {
                    ". For an `Option`, use a `match`, or `.ok_or(e)?` with an error `e`"
                } else {
                    ""
                };
                self.task_error(
                    DiagnosticCode::E3063,
                    format!("`?` takes a `Result<T, E>`. This value has the type '{ty}'{hint}"),
                    &span,
                );
            }
            return Type::Unknown;
        };
        if self.speculating {
            return ok_ty;
        }
        let closures = self.mono.closure_depths.len();
        let target = self.tasks.frames.last().filter(|f| match f {
            Frame::Tasks { closures: c, .. } | Frame::Spawn { closures: c, .. } => *c == closures,
        });
        let fn_ret = self.current_return_type.clone().unwrap_or(Type::Unknown);
        let refused = match target {
            Some(Frame::Tasks { .. } | Frame::Spawn { .. }) => None,
            // The closure's type comes from its body, which the `?` is in.
            None if closures > 0 && fn_ret == Type::Unknown => Some((
                DiagnosticCode::E3063,
                format!(
                    "a `?` in a closure needs the type that the closure returns. Write it: \
                     `|..| -> Result<T, {err_ty}> {{ .. }}`"
                ),
            )),
            None if result_parts(&fn_ret).is_some_and(|(_, e)| self.is_assignable(&e, &err_ty)) => {
                None
            }
            None => Some((
                DiagnosticCode::E3063,
                format!(
                    "this `?` passes up an error of type '{err_ty}', so the {} must return a \
                     `Result<_, {err_ty}>`. It returns '{fn_ret}'. `?` does not convert the \
                     error: use `.map_err(..)` for that",
                    if closures > 0 { "closure" } else { "function" }
                ),
            )),
        };
        // The task or the block checks the error type at its end, where its type is known.
        let leaves_region = target.is_some();
        if let Some((code, message)) = refused {
            self.task_error(code, message, &span);
            let Expr::UnaryOp(UnaryOpExpr { expr: inner, .. }) = expr else {
                unreachable!("matched above")
            };
            self.check_expr_type(inner);
            return ok_ty;
        }
        let (ok, err) = self.result_variables(span);
        let ident = |id: &IdentifierExpr| Expr::Identifier(id.clone());
        let pass_up = if leaves_region {
            if let Some(Frame::Tasks { passed_up, .. } | Frame::Spawn { passed_up, .. }) =
                self.tasks.frames.last_mut()
            {
                passed_up.push((err_ty.clone(), span));
            }

            let mut leave = BreakStmt::new(span);
            leave.tasks_value = Some(Box::new(ident(&err)));
            Statement::Break(leave)
        } else {
            Statement::Return(ReturnStmt {
                expr: Some(Expr::EnumVariant(crate::syntax::failure_of(
                    &fn_ret,
                    ident(&err),
                    span,
                ))),
                span,
            })
        };
        let arm = |variant: &str, bind: &IdentifierExpr, body: Statement| MatchArm {
            pattern: Pattern::variant_of(
                &inner_ty,
                variant.into(),
                Some(vec![Pattern::Identifier(bind.name.clone(), bind.local)]),
            ),
            body: vec![body],
            span: Span::default(),
        };
        let Expr::UnaryOp(UnaryOpExpr { expr: inner, .. }) = &*expr else {
            unreachable!("matched above")
        };
        let mut lowered = Expr::Match(MatchExpr::new(
            inner.clone(),
            vec![
                arm(
                    "Ok",
                    &ok,
                    Statement::ExprStmt(ExprStmtStmt {
                        expr: ident(&ok),
                        has_semi: false,
                        span,
                    }),
                ),
                arm("Err", &err, pass_up),
            ],
            span,
        ));
        let ty = self.check_expr_type_flag(&mut lowered, true);
        *expr = lowered;
        ty
    }

    /// The variables that the `match` of a `?`, or of a join of a task that can fail, binds:
    /// `$okN` for the value and `$errN` for the error. Each gets a new ID. No program can write
    /// these names.
    fn result_variables(&mut self, span: Span) -> (IdentifierExpr, IdentifierExpr) {
        let n = self.tasks.next_id;
        self.tasks.next_id += 1;
        let mut variable = |name: String| {
            let local = self.new_local(&name, crate::syntax::LocalKind::Pattern);
            IdentifierExpr {
                local: Some(local),
                ..IdentifierExpr::new(name.into(), span)
            }
        };
        (variable(format!("$ok{n}")), variable(format!("$err{n}")))
    }

    fn check_spawn(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let span = expr.span();
        let place = self.tasks.spawn_place.take();
        let closures = self.mono.closure_depths.len();
        let context = match self.tasks.frames.last() {
            Some(Frame::Tasks {
                scope_len,
                closures: c,
                loops,
                ..
            }) if *c == closures => Ok((*scope_len, *loops)),
            Some(Frame::Spawn { closures: c, .. }) if *c == closures => Err(
                "a `spawn` directly in a task is not in a `tasks` block. Put it in a \
                 `tasks { .. }` block in the task",
            ),
            Some(_) => Err(
                "a `spawn` in a closure is not in a `tasks` block, also when the closure is. Put \
                 it in a `tasks { .. }` block in the closure",
            ),
            None => Err(
                "`spawn { .. }` must be in a `tasks { .. }` block. The end of the block waits for \
                 the task",
            ),
        };
        let (tasks_scope_len, tasks_loops) = match context {
            Ok(found) => found,
            Err(message) => {
                self.task_error(DiagnosticCode::E3056, message.to_string(), &span);
                let ty = self.check_task_body(expr, consume, |_| {});
                self.pop_scope();
                self.task_block_to_plain_block(expr, None, None, None, None);
                // A handle all the same, so that its `join()` reports nothing more.
                if place == Some(SpawnPlace::Let) {
                    let id = format!("{TASK_PREFIX}{}", self.tasks.next_id);
                    self.tasks.next_id += 1;
                    self.tasks.last_spawn = Some((id, ty));
                }
                return Type::Unknown;
            }
        };
        if place.is_none() {
            self.task_error(
                DiagnosticCode::E3057,
                "a task must not leave its `tasks` block, so a `spawn` must be the value of a \
                 `let` or a statement of its own: `let h = spawn { .. };`"
                    .to_string(),
                &span,
            );
        }

        // Nothing reads the result of a task that is a statement, so its last value is a
        // statement too. A statement drops its value. The last value of a block does not.
        let mut tail_is_a_statement = false;
        if place != Some(SpawnPlace::Let) {
            if let Expr::TaskBlock(tb) = &mut *expr {
                if let Some(tail) = tb.ret.take() {
                    let span = tail.span();
                    tb.stmts.push(Statement::ExprStmt(ExprStmtStmt {
                        expr: *tail,
                        has_semi: true,
                        span,
                    }));
                    tail_is_a_statement = true;
                }
            }
        }
        // `let h = spawn { ..; return v; }` is `let h = spawn { ..; v }`.
        if let (Expr::TaskBlock(tb), Some(SpawnPlace::Let)) = (&mut *expr, place) {
            if tb.ret.is_none() {
                if let Some(Statement::Return(ReturnStmt { expr: Some(_), .. })) = tb.stmts.last() {
                    let Some(Statement::Return(ReturnStmt { expr: Some(v), .. })) = tb.stmts.pop()
                    else {
                        unreachable!("matched above")
                    };
                    tb.ret = Some(Box::new(v));
                }
            }
        }
        let ended_by_join = self.tasks.joined_in_block.contains(&span);
        if !ended_by_join {
            self.move_locals_that_end_first(expr, tasks_scope_len);
        }
        let task = self.tasks.next_id;
        let id = format!("{TASK_PREFIX}{task}");
        self.tasks.next_id += 1;
        let changed_outside = std::mem::take(&mut self.changed_vars);
        let depth = self.scopes.len();
        let loops = self.borrow.loop_exits.len();
        // A join in the same block ends the task of a pass before the next pass starts.
        let in_loops = if ended_by_join {
            &[][..]
        } else {
            &self.borrow.loop_exits[tasks_loops..loops]
        };
        let run = TaskRun {
            task,
            copies: in_loops
                .iter()
                .try_fold(1u64, |n, l| n.checked_mul(l.passes?)),
            start: in_loops
                .first()
                .map_or(self.traffic.placement_order, |l| l.order),
            spawn: span,
        };
        self.tasks.frames.push(Frame::Spawn {
            run,
            depth,
            closures,
            loops,
            used: BTreeMap::new(),
            used_at: BTreeMap::new(),
            atomic: BTreeSet::new(),
            plain: BTreeSet::new(),
            passed_up: Vec::new(),
            value_target: self.current_assignment_target.clone(),
            returned_borrows: Vec::new(),
        });
        // A `return` in the body leaves the task, and its value is the value of the task. The
        // first `return` gives the type that the others must have, as in a closure.
        let outer_ret = self.current_return_type.replace(Type::Unknown);
        let outer_ensures = std::mem::take(&mut self.consteval.current_ensures);
        self.drops_enter_task();
        let mut ty = self.check_task_body(expr, consume, |this| {
            this.last_statement_type_next = tail_is_a_statement;
        });
        // A task that can fail needs a handle, so that its join gives the failure to the block.
        // The check of the body gave the type of the last value, which reads the variables of
        // the task.
        let tail_ty = self.last_statement_type.take();
        if let Some((_, err)) = tail_ty.as_ref().and_then(result_parts) {
            self.task_error(
                DiagnosticCode::E3060,
                format!(
                    "this task can fail with '{err}', so it needs a handle that the `tasks` \
                     block joins: `let h = spawn {{ .. }};` and then `h.join()`"
                ),
                &span,
            );
        }
        let holds = self.drops_exit_task();
        if let Expr::TaskBlock(tb) = &mut *expr {
            tb.stmts.splice(0..0, holds);
        }
        let returned = std::mem::replace(&mut self.current_return_type, outer_ret);
        self.consteval.current_ensures = outer_ensures;
        self.pop_scope();
        let Some(Frame::Spawn {
            mut used,
            used_at,
            atomic,
            plain,
            passed_up,
            returned_borrows,
            ..
        }) = self.tasks.frames.pop()
        else {
            unreachable!("pushed above")
        };
        self.borrow.add_back(returned_borrows);
        self.tasks.sites.insert(
            id.clone(),
            TaskSite {
                spawn: span,
                used_at,
                through: BTreeMap::new(),
            },
        );
        self.check_task_exits(&ty, returned, &passed_up, place, &span);
        let changed_in_task = std::mem::replace(&mut self.changed_vars, changed_outside);
        self.changed_vars.extend(changed_in_task.iter().cloned());
        // An assignment writes a variable without reading it. A local of the task is not
        // visible here.
        for &local in &changed_in_task {
            let Some(name) = self.name_if_visible(local) else {
                continue;
            };
            let var = use_of_local(name, local);
            if let Some((_, t, d)) = self.local_with_depth(&var) {
                if d < depth {
                    used.entry((var.name, local)).or_insert_with(|| t.clone());
                }
            }
        }

        // A reference that the task gives must name the variable, not a copy of it in the task.
        // So when the value can hold a reference, the task reads each variable it borrows in place.
        let borrowed = if self.type_can_hold_reference(&ty) {
            borrowed_variables(expr)
        } else {
            HashSet::new()
        };
        let mut uses = Vec::new();
        // What the task moves or copies. The code generator copies each one into the task at
        // its `spawn`, so the task never reads a slot that the code around it can change.
        let mut takes = Vec::new();
        for (&(ref name, local), var_ty) in &used {
            let var = use_of_local(name, local);
            let Some(var_depth) = self.local_with_depth(&var).map(|(_, _, d)| d) else {
                continue;
            };
            if self.tasks.handle_of(local).is_some() {
                continue;
            }
            let moved = self.is_moved_use(&var);
            // A task that uses a `&mut`, or a value that holds one, can write through it. A task
            // that uses a variable both in an atomic operation and in another way writes it too.
            let changes_atomically = atomic.contains(&local);
            let only_atomic = changes_atomically && !plain.contains(&local);
            let writes = changed_in_task.contains(&local)
                || self.can_hold_mut_reference(var_ty, &mut HashSet::new())
                || (changes_atomically && !only_atomic);
            // The `spawn` evaluates what the task takes (T4): a `Copy` value that the task only
            // reads is copied into it.
            let take = if moved {
                Take::Moves
            } else if writes {
                Take::Writes
            } else if self.is_copy(var_ty) && !borrowed.contains(&local) {
                Take::Copies
            } else {
                Take::Reads
            };
            self.check_task_takes(name, var_ty, take, &span);
            // A reference is the address of what it borrows: the task copies the address, and
            // must not copy what it points to.
            if matches!(take, Take::Moves | Take::Copies) && !matches!(var_ty, Type::Borrow { .. })
            {
                takes.push(var.clone());
            }
            if take == Take::Moves {
                self.task_holds_borrows_of(&var, &id, tasks_scope_len, false, ended_by_join, &span);
                continue;
            }
            if take == Take::Copies {
                self.task_holds_borrows_of(
                    &var,
                    &id,
                    tasks_scope_len,
                    only_atomic,
                    ended_by_join,
                    &span,
                );
                // The code around the task must not write the variable until the task ends, so
                // the copy is always the current value. The variable may end first. A reference
                // that the task uses only in atomic operations is an atomic hold: other code may
                // use it only in atomic operations.
                let (holder, is_mut) = if only_atomic {
                    (format!("{id}{ATOMIC_SUFFIX}"), true)
                } else {
                    (format!("{id}{COPY_SUFFIX}"), false)
                };
                self.borrow.record(
                    &self.borrowed_local(local),
                    crate::hir::env::BorrowRecord {
                        carried_from: None,
                        through_reference: false,
                        is_mut,
                        scope_depth: tasks_scope_len.max(var_depth + 1),
                        borrower: Some(crate::hir::env::Holder {
                            name: holder,
                            local: None,
                        }),
                        path: Vec::new(),
                    },
                );
                uses.push((name.to_string(), local, var_depth, false));
                continue;
            }
            // The variable's scope ends before the `tasks` block, and nothing joins the task
            // before then. The variable of scope `i` lives while `scopes.len() > i`.
            if var_depth + 1 > tasks_scope_len && !ended_by_join {
                self.report_ends_before_task(name, None, &span);
                continue;
            }
            self.task_holds_borrows_of(
                &var,
                &id,
                tasks_scope_len,
                only_atomic,
                ended_by_join,
                &span,
            );
            // A task that changes a variable only with atomic operations holds it as `&mut`, but
            // under a name that another atomic operation does not conflict with.
            let holder = if only_atomic {
                format!("{id}{ATOMIC_SUFFIX}")
            } else {
                id.clone()
            };
            self.borrow.record(
                &self.borrowed_local(local),
                crate::hir::env::BorrowRecord {
                    carried_from: None,
                    through_reference: false,
                    is_mut: writes || only_atomic,
                    scope_depth: tasks_scope_len,
                    borrower: Some(crate::hir::env::Holder {
                        name: holder,
                        local: None,
                    }),
                    path: Vec::new(),
                },
            );
            uses.push((name.to_string(), local, var_depth, writes));
        }
        self.borrow.start_task(&id);
        if let Some(Frame::Tasks { tasks, .. }) = self.tasks.frames.last_mut() {
            tasks.push(id.clone());
        }
        if loops > tasks_loops {
            self.tasks.loop_tasks.push(LoopTask {
                task: id.clone(),
                loops,
                uses,
            });
        }

        // A task that can fail cancels its block when it ends with an `Err` (F3).
        let cancels_on_err =
            (place == Some(SpawnPlace::Let) && result_parts(&ty).is_some()).then(|| ty.clone());
        // A `let` of a task with no result holds a `bool` that nothing reads.
        let mut ret = None;
        if place == Some(SpawnPlace::Let) {
            self.tasks.last_spawn = Some((id, ty.clone()));
            if crate::syntax::types::is_void_ty(&ty) {
                ret = Some(Expr::Identifier(IdentifierExpr::new("false".into(), span)));
                ty = Type::Scalar(ElementType::Bool);
            }
        } else {
            ty = Type::Struct("void".into(), None);
        }
        // The type of the value of a task with a handle, for an exit that gives it early.
        let value_ty = (place == Some(SpawnPlace::Let)).then(|| ty.clone());
        self.task_block_to_plain_block(expr, ret, None, cancels_on_err, value_ty);
        if let Expr::UnsafeBlock(block) = expr {
            block.takes = takes;
        }
        ty
    }

    /// Each `return` of a task gives the type of its last value, and each `?` passes up the `E`
    /// of that type `Result<T, E>`. `returned` is the type of the first `return`, if any.
    fn check_task_exits(
        &mut self,
        ty: &Type,
        returned: Option<Type>,
        passed_up: &[(Type, Span)],
        place: Option<SpawnPlace>,
        span: &Span,
    ) {
        let returned = returned.filter(|t| *t != Type::Unknown && *ty != Type::Unknown);
        if place != Some(SpawnPlace::Let) {
            if returned.is_some_and(|t| !crate::syntax::types::is_void_ty(&t)) {
                self.task_error(
                    DiagnosticCode::E3058,
                    "nothing reads the result of this task, so a `return` in it takes no value. \
                     To keep the result, write `let h = spawn { .. };`"
                        .to_string(),
                    span,
                );
            }
            if let Some((err, _)) = passed_up.first() {
                self.task_error(
                    DiagnosticCode::E3060,
                    format!(
                        "this task can fail with '{err}', so it needs a handle that the `tasks` \
                         block joins: `let h = spawn {{ .. }};` and then `h.join()`"
                    ),
                    span,
                );
            }
            return;
        }
        // What a reference borrows is not part of its type here. The borrows that the task's
        // handle holds check it.
        let any_region = |t: &Type| match t {
            Type::Borrow {
                inner,
                mem_space,
                is_mut,
                ..
            } => Type::Borrow {
                inner: inner.clone(),
                mem_space: mem_space.clone(),
                is_mut: *is_mut,
                region_id: 0,
            },
            t => t.clone(),
        };
        if let Some(returned) =
            returned.filter(|t| !self.is_assignable(&any_region(ty), &any_region(t)))
        {
            self.task_error(
                DiagnosticCode::E3002,
                format!(
                    "a `return` in this task gives '{returned}', so the last value of the task \
                     must have that type. It gives '{ty}'"
                ),
                span,
            );
            return;
        }
        let task_err = result_parts(ty).map(|(_, e)| e);
        for (err, at) in passed_up {
            if *ty != Type::Unknown
                && !task_err
                    .as_ref()
                    .is_some_and(|e| self.is_assignable(e, err))
            {
                self.task_error(
                    DiagnosticCode::E3063,
                    format!(
                        "this `?` passes up an error of type '{err}', so its task must give a \
                         `Result<_, {err}>`. The task gives '{ty}'"
                    ),
                    at,
                );
                return;
            }
        }
    }

    /// K2: a task moves each local that is not `Copy` and that ends before the task's join. The
    /// body then starts with `let v = v;`, so the checks of moves and drops see the move.
    fn move_locals_that_end_first(&mut self, expr: &mut Expr, tasks_scope_len: usize) {
        let Expr::TaskBlock(tb) = expr else {
            unreachable!("only a task block reaches here")
        };
        // Each variable that the body names, by its name and its ID.
        let mut vars = std::collections::BTreeSet::new();
        let mut note = |e: &Expr| {
            if let Expr::Identifier(IdentifierExpr {
                name,
                local: Some(local),
                ..
            }) = e
            {
                vars.insert((name.clone(), *local));
            }
        };
        crate::syntax::visit_exprs(&tb.stmts, &mut note);
        if let Some(r) = &tb.ret {
            crate::syntax::visit_expr(r, &mut note);
        }
        let mut moves = Vec::new();
        for (name, outer) in vars {
            let Some((ty, depth)) = self
                .local_with_depth(&use_of_local(&name, outer))
                .map(|(_, t, d)| (t.clone(), d))
            else {
                continue;
            };
            // A reference keeps what it points at borrowed, so the task cannot take it away.
            let movable = depth + 1 > tasks_scope_len
                && !self.is_copy(&ty)
                && !matches!(ty, Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..))
                && self.tasks.handle_of(outer).is_none()
                && !binds(&tb.stmts, &name)
                && !tb.ret.as_deref().is_some_and(|r| binds_in_expr(r, &name));
            if movable {
                // The uses in the task are now uses of the new variable.
                let local = self.new_local(&name, crate::syntax::LocalKind::Let);
                let ret = tb.ret.as_deref_mut();
                crate::syntax::locals::move_uses(&mut tb.stmts, ret, outer, local);
                self.task_copies.insert(local, outer);
                moves.push(Statement::LetDecl(LetDeclStmt {
                    local: Some(local),
                    name: name.clone(),
                    is_mut: self.is_mutable_local(outer),
                    ty_ann: None,
                    expr: Expr::Identifier(IdentifierExpr {
                        local: Some(outer),
                        name,
                        span: tb.span,
                    }),
                    span: tb.span,
                }));
            }
        }
        tb.stmts.splice(0..0, moves);
    }

    /// The task holds each borrow that `var` holds until its join, whether it moves, copies,
    /// writes or reads `var`: `t` after `let r = &mut t;`, or after `let rd = Reader { r : &t };`.
    /// The task `task` holds what `var` borrows. A task that uses `var` only in atomic
    /// operations, `atomic`, changes what it points at, and holds it as `&mut` under the name of
    /// its atomic hold.
    fn task_holds_borrows_of(
        &mut self,
        var: &IdentifierExpr,
        task: &str,
        tasks_scope_len: usize,
        atomic: bool,
        ended_by_join: bool,
        at: &Span,
    ) {
        let name = var.name.as_ref();
        let source = self.holder_of_use(var);
        for (base, _) in self.borrow.borrowed_by(&source) {
            let base_depth = (base.local)
                .and_then(|local| self.local_with_depth(&use_of_local(&base.name, local)))
                .map(|(_, _, d)| d);
            if base_depth.is_some_and(|d| d + 1 > tasks_scope_len) && !ended_by_join {
                self.report_ends_before_task(name, Some(&base.name), at);
            }
            if let Some(site) = self.tasks.sites.get_mut(task) {
                site.through
                    .entry(base.name.to_string())
                    .or_insert_with(|| name.into());
            }
        }
        // A task is no variable, so it has no ID.
        let holder = crate::hir::env::Holder {
            name: if atomic {
                format!("{task}{ATOMIC_SUFFIX}")
            } else {
                task.to_string()
            },
            local: None,
        };
        self.borrow.copy_borrows(&source, &holder, tasks_scope_len);
        if atomic {
            self.borrow.make_borrows_mut(&holder);
        }
    }

    /// E4014: the task borrows `name`, or what the reference `name` points at, `base`. That
    /// variable ends before the `tasks` block does.
    fn report_ends_before_task(&mut self, name: &str, base: Option<&str>, at: &Span) {
        let ends = base.unwrap_or(name);
        let what = match base {
            Some(base) => format!("'{name}', which points at '{base}'"),
            None => format!("'{name}'"),
        };
        self.task_error(
            DiagnosticCode::E4014,
            format!(
                "the task uses {what}, but '{ends}' ends before its `tasks` block does, and the \
                 task can still run then. Join the task in the block that declares '{ends}': \
                 `let h = spawn {{ .. }};` and then `h.join();`"
            ),
            at,
        );
    }

    /// Whether a value of type `ty` can hold a `&mut`: the reference itself, or a struct, an
    /// enum or a tuple with one in a field, at any depth.
    pub(crate) fn can_hold_mut_reference(&self, ty: &Type, seen: &mut HashSet<String>) -> bool {
        match ty {
            Type::Borrow { is_mut, .. } => *is_mut,
            Type::Struct(name, _) | Type::Enum(name, _) => {
                seen.insert(name.to_string())
                    && self
                        .declared_part_types(name, &[])
                        .iter()
                        .any(|t| self.can_hold_mut_reference(t, seen))
            }
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => {
                    seen.insert(ty.to_string())
                        && self
                            .declared_part_types(name, args)
                            .iter()
                            .any(|t| self.can_hold_mut_reference(t, seen))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// S5: a task that moves or copies a value into itself, or writes a variable, needs its type
    /// to be `Send`. A task that reads a variable in place shares it, so its type must be `Sync`.
    fn check_task_takes(&mut self, name: &str, ty: &Type, take: Take, at: &Span) {
        let (which, what) = match take {
            Take::Moves => (ThreadTrait::Send, format!("moves '{name}' into itself")),
            Take::Copies => (ThreadTrait::Send, format!("copies '{name}' into itself")),
            Take::Writes => (ThreadTrait::Send, format!("writes '{name}'")),
            Take::Reads => (
                ThreadTrait::Sync,
                format!("reads '{name}', which the code around the task can read at the same time"),
            ),
        };
        if let Some(why) = self.why_not_thread_trait(ty, which) {
            let trait_name = if which == ThreadTrait::Send {
                "Send"
            } else {
                "Sync"
            };
            self.task_error(
                DiagnosticCode::E3055,
                format!("the task {what}, so its type '{ty}' must be `{trait_name}`: {why}"),
                at,
            );
        }
    }

    /// `let h = spawn { .. };`: check it, and remember `h` as the handle of the task.
    pub(crate) fn check_spawn_let(&mut self, decl: &mut LetDeclStmt, consume: bool) {
        let annotation = decl.ty_ann.take();
        self.tasks.spawn_place = Some(SpawnPlace::Let);
        self.tasks.last_spawn = None;
        self.check_let_decl_stmt(decl, consume);
        self.tasks.spawn_place = None;
        let Some((task, result)) = self.tasks.last_spawn.take() else {
            return;
        };
        self.pointer_facts_name_the_task(&decl.name, decl.local);
        if let Some(ann) = annotation {
            let matches = match &ann {
                Type::GenericInstance(base, args) => {
                    matches!(&**base, Type::Struct(n, _) if n.as_ref() == "Task")
                        && args.len() == 1
                        && args[0] == result
                }
                _ => false,
            };
            if !matches {
                self.task_error(
                    DiagnosticCode::E3001,
                    format!(
                        "'{}' is a task handle of type 'Task<{result}>', not '{ann}'",
                        decl.name
                    ),
                    &decl.span,
                );
            }
        }
        let local = decl.local.expect("a `let` has the ID of its variable");
        let depth = (self.local_with_depth(&use_of_local(&decl.name, local))).map(|(_, _, d)| d);
        let fails = result_parts(&result);
        if let (Some((_, err)), Some(Frame::Tasks { failures, .. })) =
            (&fails, self.tasks.frames.last_mut())
        {
            failures.push(Failure {
                handle: decl.name.clone(),
                local,
                err: err.clone(),
                spawn: decl.span,
                joined: false,
            });
        }
        if let Some(depth) = depth {
            self.tasks.handles.push(Handle {
                name: decl.name.clone(),
                local,
                depth,
                task,
                result,
                fails,
            });
        }
    }

    /// The statement `spawn { .. };` is one of the two places that may hold a `spawn`.
    pub(crate) fn allow_spawn_statement(&mut self, expr: &Expr) {
        if is_spawn(expr) {
            self.tasks.spawn_place = Some(SpawnPlace::Statement);
        }
    }

    /// The use `id` of a variable. A task handle has one use, `h.join()` (T3). In a task body, a
    /// variable from outside is something the task takes.
    pub(crate) fn note_task_use(&mut self, id: &IdentifierExpr, span: &Span) {
        let found = (self.local_with_depth(id)).map(|(local, t, d)| (local, t.clone(), d));
        let Some((local, ty, depth)) = found else {
            return;
        };
        let name = id.name.as_ref();
        if !self.tasks.joining && self.tasks.handle_of(local).is_some() {
            self.task_error(
                DiagnosticCode::E3057,
                format!(
                    "'{name}' is a task handle. A task must not leave its `tasks` block, so the \
                     only use of a handle is `{name}.join()`"
                ),
                span,
            );
        }
        let (speculating, atomic_operand) = (self.speculating, self.tasks.atomic_operand);
        for frame in &mut self.tasks.frames {
            if let Frame::Spawn {
                depth: d,
                used,
                used_at,
                atomic,
                plain,
                ..
            } = frame
            {
                if depth < *d {
                    used.entry((name.into(), local))
                        .or_insert_with(|| ty.clone());
                    used_at.entry(name.into()).or_insert(*span);
                    if !speculating {
                        if atomic_operand { atomic } else { plain }.insert(local);
                    }
                }
            }
        }
    }

    /// `h.join()` on a task handle `h`: the value of the task. `None` for any other call.
    /// `consume` is false when the code around the join does not take its value.
    pub(crate) fn check_task_join(&mut self, expr: &mut Expr, consume: bool) -> Option<Type> {
        let Expr::MethodCall(MethodCallExpr {
            base,
            method_name,
            args,
            span,
            ..
        }) = &*expr
        else {
            return None;
        };
        let Expr::Identifier(id) = &**base else {
            return None;
        };
        if method_name.as_ref() != "join" || !args.is_empty() {
            return None;
        }
        let local = self.local_with_depth(id).map(|(local, _, _)| local)?;
        let handle = self.tasks.handle_of(local)?;
        let (task, result, handle_depth, fails) = (
            handle.task.clone(),
            handle.result.clone(),
            handle.depth,
            handle.fails.clone(),
        );
        let (span, mut receiver) = (*span, (**base).clone());
        let closures = self.mono.closure_depths.len();
        let in_other_task = matches!(
            self.tasks.innermost_spawn(closures),
            Some(Frame::Spawn { depth, .. }) if handle_depth < *depth
        );
        if in_other_task {
            self.task_error(
                DiagnosticCode::E3058,
                format!(
                    "a task cannot join another task yet. Join '{}' in the `tasks` block",
                    id.name
                ),
                &span,
            );
        }
        if !self.speculating {
            self.pointer_facts_task_joined(id);
        }
        if let (Some((ok_ty, _)), false) = (fails, in_other_task) {
            let handle = IdentifierExpr {
                local: Some(local),
                ..id.clone()
            };
            return Some(self.check_failing_join(
                expr,
                &handle,
                handle_depth,
                &task,
                &result,
                ok_ty,
            ));
        }
        // The join reads `h`. Only code that takes the value moves it out of `h`. Otherwise
        // `h` still owns the value and drops it at the end of its scope.
        self.tasks.joining = true;
        self.check_identifier_expr(&mut receiver, consume);
        self.tasks.joining = false;
        // A second join of the same task is a use after a move, also for a `Copy` result.
        if !consume {
            self.mark_used_keep_drop(&id.name);
        }
        if self.tasks.ending_joins.contains(&span) && !in_other_task {
            self.borrow.end_task(&task);
            self.tasks.loop_tasks.retain(|t| t.task != task);
            self.task_ends_here(&task);
        }
        // The code waits for the task here, not where it first reads the value.
        if !self.speculating {
            *expr = crate::syntax::task_join_expr(receiver, span);
        }
        Some(result)
    }

    /// `h.join()` of a task that can fail (F1): `match h { Ok(v) => { v } Err(e) => .. }`, where
    /// the `Err` arm leaves the `tasks` block, and `e` is the failure of the block. Its type is
    /// the `T` of the task's `Result<T, E>`.
    fn check_failing_join(
        &mut self,
        expr: &mut Expr,
        handle: &IdentifierExpr,
        handle_depth: usize,
        task: &str,
        result: &Type,
        ok_ty: Type,
    ) -> Type {
        let span = expr.span();
        let local = handle
            .local
            .expect("the handle of a join has its variable ID");
        let closures = self.mono.closure_depths.len();
        // The `Err` arm leaves the innermost `tasks` block, so that must be the task's own block.
        let in_own_block = self.tasks.frames.iter().rev().find_map(|f| match f {
            Frame::Tasks {
                scope_len,
                closures: c,
                ..
            } => Some(*c == closures && handle_depth + 1 >= *scope_len),
            Frame::Spawn { .. } => None,
        });
        if in_own_block != Some(true) {
            self.task_error(
                DiagnosticCode::E3060,
                format!(
                    "the task of '{}' can fail, so a join of it must be in its own `tasks` \
                     block, not in a `tasks` block or a closure inside that block",
                    handle.name
                ),
                &span,
            );
            // One error for the handle is enough.
            self.note_failure_joined(local);
            return ok_ty;
        }
        let (ok, err) = self.result_variables(span);
        let ident = |id: &IdentifierExpr| Expr::Identifier(id.clone());
        let arm = |variant: &str, bind: &IdentifierExpr, body: Statement| MatchArm {
            pattern: Pattern::variant_of(
                result,
                variant.into(),
                Some(vec![Pattern::Identifier(bind.name.clone(), bind.local)]),
            ),
            body: vec![body],
            span: Span::default(),
        };
        let mut leave = BreakStmt::new(span);
        leave.tasks_value = Some(Box::new(ident(&err)));
        let subject = IdentifierExpr {
            span,
            ..handle.clone()
        };
        let mut joined = Expr::Match(MatchExpr::new(
            Box::new(Expr::Identifier(subject)),
            vec![
                arm(
                    "Ok",
                    &ok,
                    Statement::ExprStmt(ExprStmtStmt {
                        expr: ident(&ok),
                        has_semi: false,
                        span,
                    }),
                ),
                arm("Err", &err, Statement::Break(leave)),
            ],
            span,
        ));
        self.tasks.joining = true;
        let ty = self.check_expr_type_flag(&mut joined, true);
        self.tasks.joining = false;
        if self.tasks.ending_joins.contains(&span) {
            self.borrow.end_task(task);
            self.tasks.loop_tasks.retain(|t| t.task != task);
            self.task_ends_here(task);
            self.note_failure_joined(local);
        }
        if !self.speculating {
            *expr = joined;
        }
        ty
    }

    /// The task of the handle in the variable `local`, which can fail, has a join that always
    /// runs.
    fn note_failure_joined(&mut self, local: crate::syntax::LocalId) {
        let failures = self.tasks.frames.iter_mut().rev().find_map(|f| match f {
            Frame::Tasks { failures, .. } if failures.iter().any(|f| f.local == local) => {
                Some(failures)
            }
            _ => None,
        });
        if let Some(f) = failures.and_then(|fs| fs.iter_mut().find(|f| f.local == local)) {
            f.joined = true;
        }
    }

    /// A `?`, or the join of a task that failed, ends the `tasks` block here. The rest of the
    /// block does not run. So each borrow that a variable from before the block holds here
    /// reaches the code after the block.
    pub(crate) fn note_borrows_at_tasks_exit(&mut self) {
        if self.speculating {
            return;
        }
        let closures = self.mono.closure_depths.len();
        let outer_depth = match self.tasks.frames.last() {
            Some(Frame::Tasks {
                scope_len,
                closures: c,
                ..
            }) if *c == closures => scope_len - 1,
            _ => return,
        };
        let held = self.borrows_of_outer_holders(outer_depth);
        if let Some(Frame::Tasks {
            borrows_at_exit, ..
        }) = self.tasks.frames.last_mut()
        {
            borrows_at_exit.extend(held);
        }
    }

    /// A `break` or `continue` that leaves a task body (E3058). A `return` leaves the task.
    pub(crate) fn check_task_exit(&mut self, stmt: &Statement) {
        let closures = self.mono.closure_depths.len();
        let Some(Frame::Spawn { loops, .. }) = self.tasks.innermost_spawn(closures) else {
            return;
        };
        let (what, span) = match stmt {
            Statement::Break(b) if *loops == self.borrow.loop_exits.len() => ("`break`", b.span),
            Statement::Continue(c) if *loops == self.borrow.loop_exits.len() => {
                ("`continue`", c.span)
            }
            _ => return,
        };
        self.task_error(
            DiagnosticCode::E3058,
            format!("a {what} cannot leave a task. Use `return` to end the task"),
            &span,
        );
    }

    /// At the end of a loop: a task that a pass started and did not join runs at the same time
    /// as the next pass (T5). `outer_depth` is `scopes.len()` before the loop, and `changed`
    /// holds the variables that the loop body changes.
    pub(crate) fn check_tasks_in_loop(
        &mut self,
        outer_depth: usize,
        changed: &HashSet<crate::syntax::LocalId>,
        span: &Span,
    ) {
        let level = self.borrow.loop_exits.len() + 1;
        let mut found = Vec::new();
        for t in self
            .tasks
            .loop_tasks
            .iter_mut()
            .filter(|t| t.loops == level)
        {
            for (name, local, depth, writes) in &t.uses {
                if *depth >= outer_depth {
                    continue;
                }
                if *writes {
                    found.push(format!(
                        "a task that this loop starts writes '{name}', and the pass that starts \
                         it does not join it. So the task of the next pass can use '{name}' at \
                         the same time"
                    ));
                } else if changed.contains(local) {
                    found.push(format!(
                        "a task that this loop starts reads '{name}', and the pass that starts it \
                         does not join it. So the next pass can change '{name}' while the task \
                         reads it"
                    ));
                }
            }
            t.loops -= 1;
        }
        found.sort();
        found.dedup();
        for message in found {
            self.task_error(DiagnosticCode::E4014, message, span);
        }
    }

    /// The tasks whose ending join is in `rhs`. An assignment runs its right side first, so
    /// these tasks end before the assignment writes.
    pub(crate) fn tasks_joined_in(&self, rhs: &Expr) -> Vec<String> {
        self.tasks
            .handles
            .iter()
            .filter(|h| join_in(rhs, h.local).is_some_and(|s| self.tasks.ending_joins.contains(&s)))
            .map(|h| h.task.clone())
            .collect()
    }

    fn task_error(&mut self, code: DiagnosticCode, message: String, at: &Span) {
        if self.speculating {
            return;
        }
        self.errors.error_with_code(
            code,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }
}

/// The checked `tasks` block `expr` joins its tasks at statement `join_at`, and then drops what
/// they use. Its last value of type `ty` moves before the join, so it still runs while the tasks
/// do. A value that names a variable only reads it, so it stays. A new variable of `locals`
/// holds a value that is not `void`.
fn value_before_tasks_join(
    expr: &mut Expr,
    join_at: usize,
    ty: &Type,
    locals: &mut Vec<crate::syntax::LocalInfo>,
) {
    let Expr::TaskBlock(tb) = expr else {
        unreachable!("only a task block reaches here")
    };
    if crate::syntax::types::is_never_ty(ty)
        || matches!(tb.ret.as_deref(), None | Some(Expr::Identifier(_)))
    {
        return;
    }
    let value = *tb.ret.take().expect("matched above");
    let span = value.span();
    let stmt = if crate::syntax::types::is_void_ty(ty) {
        // The block has no value now, so the drops after the join wait for nothing.
        for s in &mut tb.stmts[join_at..] {
            if let Statement::Drop(d) = s {
                d.after_value = false;
            }
        }
        Statement::ExprStmt(ExprStmtStmt {
            expr: value,
            has_semi: true,
            span,
        })
    } else {
        let local =
            crate::syntax::locals::add_local(locals, "$value", crate::syntax::LocalKind::Let);
        tb.ret = Some(Box::new(Expr::Identifier(IdentifierExpr {
            local: Some(local),
            name: "$value".into(),
            span,
        })));
        Statement::LetDecl(LetDeclStmt {
            local: Some(local),
            name: "$value".into(),
            is_mut: false,
            ty_ann: Some(ty.clone()),
            expr: value,
            span,
        })
    };
    tb.stmts.insert(join_at, stmt);
}

/// Find the joins that end a task's borrows: for `let h = spawn { .. }` in a block, the first
/// later statement of that block that always runs `h.join()`. Blocks inside `if`, loops and
/// `unsafe` are searched too, but not the bodies of tasks and closures.
fn find_ending_joins(stmts: &[Statement], spawns: &mut HashSet<Span>, joins: &mut HashSet<Span>) {
    for (i, stmt) in stmts.iter().enumerate() {
        if let Statement::LetDecl(l) = stmt {
            if is_spawn(&l.expr) {
                for later in &stmts[i + 1..] {
                    let handle = l.local.expect("a `let` has the ID of its variable");
                    if let Some(join) = join_that_always_runs(later, handle) {
                        spawns.insert(l.expr.span());
                        joins.insert(join);
                        break;
                    }
                    if matches!(later, Statement::LetDecl(l2) if l2.name == l.name) {
                        break;
                    }
                }
            }
        }
        for block in nested_blocks(stmt) {
            find_ending_joins(block, spawns, joins);
        }
    }
}

/// The blocks of statements directly inside `stmt` that `find_ending_joins` searches.
fn nested_blocks(stmt: &Statement) -> Vec<&[Statement]> {
    let mut blocks: Vec<&[Statement]> = Vec::new();
    match stmt {
        Statement::ForLoop(f) => blocks.push(&f.body),
        Statement::Loop(l) => blocks.push(&l.body),
        Statement::ExprStmt(ExprStmtStmt { expr, .. }) => match expr {
            Expr::If(i) => {
                blocks.push(&i.then_block);
                if let Some(e) = &i.else_block {
                    blocks.push(e);
                }
            }
            Expr::Match(m) => blocks.extend(m.arms.iter().map(|a| a.body.as_slice())),
            Expr::UnsafeBlock(u) => blocks.push(&u.stmts),
            _ => {}
        },
        _ => {}
    }
    blocks
}

/// The span of `h.join()` in `stmt`, with `h` the variable `handle`, if it runs each time `stmt`
/// runs.
fn join_that_always_runs(stmt: &Statement, handle: crate::syntax::LocalId) -> Option<Span> {
    match stmt {
        Statement::ExprStmt(ExprStmtStmt { expr, .. }) => join_in(expr, handle),
        Statement::LetDecl(l) => join_in(&l.expr, handle),
        Statement::Assign(a) => join_in(&a.rhs, handle),
        Statement::CompoundAssign(a) => join_in(&a.rhs, handle),
        Statement::Return(r) => r.expr.as_ref().and_then(|e| join_in(e, handle)),
        _ => None,
    }
}

/// The span of `name.join()` in `e` if it runs each time `e` runs. The other side of `&&` and
/// `||`, the arms of `if` and `match`, and closures may not run, so they are not searched.
fn join_in(e: &Expr, handle: crate::syntax::LocalId) -> Option<Span> {
    let first = |es: Vec<&Expr>| es.into_iter().find_map(|e| join_in(e, handle));
    match e {
        Expr::MethodCall(m) => {
            if m.method_name.as_ref() == "join"
                && m.args.is_empty()
                && matches!(&*m.base, Expr::Identifier(id) if id.local == Some(handle))
            {
                return Some(m.span);
            }
            first(std::iter::once(&*m.base).chain(m.args.iter()).collect())
        }
        Expr::FunctionCall(c) => first(c.args.iter().collect()),
        Expr::BinaryOp(b) => first(vec![&*b.lhs, &*b.rhs]),
        Expr::RelationalOp(r) => first(vec![&*r.lhs, &*r.rhs]),
        Expr::LogicalOp(l) => join_in(&l.lhs, handle),
        Expr::UnaryOp(u) => join_in(&u.expr, handle),
        Expr::AsCast(a) => join_in(&a.expr, handle),
        Expr::If(i) => join_in(&i.cond, handle),
        Expr::Print(p) => first(p.args.iter().collect()),
        Expr::Println(p) => first(p.args.iter().collect()),
        _ => None,
    }
}

/// Whether `stmts` declare a variable `name` anywhere, so that a use of `name` in them may not
/// be the variable outside.
fn binds(stmts: &[Statement], name: &str) -> bool {
    let here = stmts.iter().any(|s| match s {
        Statement::LetDecl(l) => l.name.as_ref() == name,
        Statement::ForLoop(l) => l.iter == name,
        _ => false,
    });
    let mut found = false;
    crate::syntax::visit_exprs(stmts, &mut |e| found |= binds_in_expr(e, name));
    here || found
}

fn binds_in_expr(e: &Expr, name: &str) -> bool {
    match e {
        Expr::If(i) => {
            binds(&i.then_block, name) || i.else_block.as_ref().is_some_and(|b| binds(b, name))
        }
        Expr::Match(m) => m
            .arms
            .iter()
            .any(|a| pattern_binds(&a.pattern, name) || binds(&a.body, name)),
        Expr::UnsafeBlock(b) => binds(&b.stmts, name),
        Expr::ComptimeBlock(b) => binds(&b.stmts, name),
        Expr::SpawnOn(b) => binds(&b.stmts, name),
        Expr::TaskBlock(b) => binds(&b.stmts, name),
        Expr::Closure(c) => c.params.iter().any(|(p, _)| p.as_ref() == name),
        _ => false,
    }
}

/// A use of the variable `local`, whose name is `name`.
fn use_of_local(name: &str, local: crate::syntax::LocalId) -> IdentifierExpr {
    IdentifierExpr {
        name: name.into(),
        span: Span::default(),
        local: Some(local),
    }
}

/// The variables that the task `expr` borrows with `&` or `&mut`, as `x` in `&x` and `&x.a`. A
/// borrow through a dereference, as `&*p`, borrows what `p` points to, not `p`.
fn borrowed_variables(expr: &Expr) -> HashSet<crate::syntax::LocalId> {
    let mut found = HashSet::new();
    if let Expr::TaskBlock(tb) = expr {
        let mut add = |e: &Expr| {
            if let Expr::Borrow(b) = e {
                if let Some((root, false)) = crate::hir::places::root_use_through(&b.expr) {
                    found.extend(root.local);
                }
            }
        };
        crate::syntax::visit_exprs(&tb.stmts, &mut add);
        if let Some(tail) = &tb.ret {
            crate::syntax::visit_expr(tail, &mut add);
        }
    }
    found
}

fn pattern_binds(p: &crate::syntax::Pattern, name: &str) -> bool {
    use crate::syntax::Pattern;
    match p {
        Pattern::Identifier(n, _) => n.as_ref() == name,
        Pattern::EnumVariant {
            payload: Some(ps), ..
        }
        | Pattern::Tuple(ps) => ps.iter().any(|p| pattern_binds(p, name)),
        Pattern::Wildcard | Pattern::Literal(_) | Pattern::EnumVariant { payload: None, .. } => {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::syntax::{visit_exprs, Expr, TaskBlockKind};

    /// Checks the function `main` of `src`, and gives the names that its tasks take at their
    /// `spawn`: the names that the task moves or copies. Fails when `main` has no task, so an
    /// empty list always comes from a task that takes nothing.
    fn names_taken_at_spawn(src: &str) -> Vec<String> {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut program = parser.parse().expect("the program parses");
        program.module_path = "crate::t".into();
        let mut modules = vec![program];
        let symbol_map = crate::resolver::build_symbol_map(&modules);
        modules[0].resolve_names(&symbol_map, &[]);
        let env_modules = modules.clone();
        let env = crate::hir::GlobalAstEnv::build(&env_modules);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = crate::hir::TypeChecker::new(&env, &mut worker);
        let main = modules[0]
            .functions
            .iter_mut()
            .find(|f| f.name.as_ref() == "main")
            .expect("the program has a `main`");
        checker.check_function(main);
        assert_eq!(
            checker.errors.error_count(),
            0,
            "the program has errors: {:?}",
            checker.errors
        );
        let mut names = Vec::new();
        let mut tasks = 0;
        visit_exprs(&main.body, &mut |e| {
            if let Expr::UnsafeBlock(block) = e {
                if matches!(block.task, Some(TaskBlockKind::Spawn)) {
                    tasks += 1;
                }
                names.extend(block.takes.iter().map(|n| n.name.to_string()));
            }
        });
        assert!(tasks > 0, "the checker made no task from a `spawn`");
        names.sort();
        names
    }

    const TYPES: &str = "
        struct Holder { id : i64 }
        struct Point { x : i64 }
        impl Copy for Point {}
        fn take(h : Holder) -> void {}
        fn show(n : i64) -> void {}
    ";

    #[test]
    fn a_task_takes_a_variable_that_it_moves() {
        let src = format!(
            "{TYPES}
            fn main() -> i32 {{
              let h = Holder {{ id: 1 }};
              tasks {{
                spawn {{ take(h); }};
              }};
              return 0;
            }}"
        );
        assert_eq!(names_taken_at_spawn(&src), ["h"]);
    }

    #[test]
    fn a_task_takes_a_copy_value_that_it_only_reads() {
        let src = format!(
            "{TYPES}
            fn main() -> i32 {{
              let p = Point {{ x: 1 }};
              let n : i64 = 2;
              tasks {{
                spawn {{ show(p.x + n); }};
              }};
              return 0;
            }}"
        );
        assert_eq!(names_taken_at_spawn(&src), ["n", "p"]);
    }

    #[test]
    fn a_task_does_not_take_a_variable_that_it_writes() {
        let src = format!(
            "{TYPES}
            fn main() -> i32 {{
              let mut h = Holder {{ id: 1 }};
              tasks {{
                let t = spawn {{ h.id = h.id + 1; }};
                t.join();
              }};
              show(h.id);
              return 0;
            }}"
        );
        assert_eq!(names_taken_at_spawn(&src), Vec::<String>::new());
    }

    // A `Copy` variable that the task writes. The task must write the variable outside, so the
    // rule for a written variable wins over the rule for a `Copy` value.
    #[test]
    fn a_task_does_not_take_a_copy_variable_that_it_writes() {
        let src = format!(
            "{TYPES}
            fn main() -> i32 {{
              let mut n : i64 = 1;
              tasks {{
                let t = spawn {{ n = n + 1; }};
                t.join();
              }};
              show(n);
              return 0;
            }}"
        );
        assert_eq!(names_taken_at_spawn(&src), Vec::<String>::new());
    }

    #[test]
    fn a_task_does_not_take_a_reference_that_it_copies() {
        let src = format!(
            "{TYPES}
            fn main() -> i32 {{
              let h = Holder {{ id: 1 }};
              let r = &h;
              tasks {{
                spawn {{ show(r.id); }};
              }};
              return 0;
            }}"
        );
        assert_eq!(names_taken_at_spawn(&src), Vec::<String>::new());
    }

    // A task that gives `&n` gives a reference that must name `n`, not a copy of `n` in the task.
    // The task still copies `m`, which it only reads.
    #[test]
    fn a_task_does_not_take_a_copy_variable_that_its_value_borrows() {
        let src = format!(
            "{TYPES}
            fn main() -> i32 {{
              let n : i64 = 1;
              let m : i64 = 2;
              tasks {{
                let t = spawn {{
                  show(m);
                  &n
                }};
                let r = t.join();
                show(*r);
              }};
              return 0;
            }}"
        );
        assert_eq!(names_taken_at_spawn(&src), ["m"]);
    }
}
