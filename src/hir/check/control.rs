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
//===----------------------------------------------------------------------===//

use super::super::*;
use super::old_values::{OldValues, Place};
use super::raw::expr_mentions;
use crate::hir::check::else_if_uses;
use crate::hir::check_state::{
    ComptimeCheck, ComptimeCheckProblem, ComptimeCheckProblemKind, ComptimeEvalFlow, Fact,
};
use crate::hir::fact_list::FactList;
use crate::hir::prover::substitute_names;
use crate::symbol::Symbol;
use crate::syntax::expr::visit_expr;
use std::collections::HashMap;
use std::rc::Rc;

/// What running a `comptime` block produced.
enum ComptimeFold {
    /// A value, which replaces the block. Boxed because it dwarfs the other two.
    Folded(Box<Expr>),
    /// It ran and left no value, so the block goes away entirely.
    NoValue,
    /// It could not be run. Reported already, unless this is a closure body -- which is not
    /// asked to fold where it is written.
    Refused,
}

/// The names that `pattern` binds, in order.
pub(crate) fn pattern_names(pattern: &Pattern, out: &mut Vec<crate::symbol::Symbol>) {
    let mut binders = Vec::new();
    pattern_binders(pattern, &mut binders);
    out.extend(binders.into_iter().map(|b| b.name));
}

/// The variables that `pattern` binds, in order, each as a use with its local.
pub(crate) fn pattern_binders(pattern: &Pattern, out: &mut Vec<IdentifierExpr>) {
    match pattern {
        Pattern::Identifier(name, local) => out.push(IdentifierExpr {
            local: *local,
            name: name.clone(),
            span: crate::syntax::Span::default(),
        }),
        Pattern::EnumVariant {
            payload: Some(parts),
            ..
        }
        | Pattern::Tuple(parts) => {
            for part in parts {
                pattern_binders(part, out);
            }
        }
        _ => {}
    }
}

impl<'a> TypeChecker<'a> {
    /// The constant environment as one map, the innermost scope winning.
    /// A variable without a known value hides the values of outer variables with its name.
    pub(crate) fn consteval_snapshot(&self) -> HashMap<crate::symbol::Symbol, Value> {
        self.fold_consteval_scopes(|env, _, known| {
            for (name, value) in known {
                env.insert(name.clone(), value.clone());
            }
        })
    }

    /// The constant values that `expr` reads: the values of the names in it. `eval_expr` runs
    /// the body of a called function with only its parameters, so a call reads no other value.
    pub(crate) fn consteval_values_for(
        &self,
        expr: &Expr,
    ) -> HashMap<crate::symbol::Symbol, Value> {
        let mut values = HashMap::new();
        visit_expr(expr, &mut |e| {
            if let Expr::Identifier(id) = e {
                if let Some(value) = self.known_value_of(id) {
                    values.insert(id.name.clone(), value.clone());
                }
            }
        });
        values
    }

    /// [`Self::consteval_values_for`] for several expressions that are evaluated together.
    pub(crate) fn consteval_values_for_all(
        &self,
        exprs: &[&Expr],
    ) -> HashMap<crate::symbol::Symbol, Value> {
        let mut values = HashMap::new();
        for expr in exprs {
            values.extend(self.consteval_values_for(expr));
        }
        values
    }

    /// Evaluate `expr` with the constant values that the checker knows now.
    pub(crate) fn eval_with_known_values(&self, expr: &Expr) -> Option<Value> {
        self.eval_expr(expr, &self.consteval_values_for(expr))
    }

    /// Run a `comptime` block and answer the constant it produced, if it has one.
    ///
    /// A block that cannot be run is reported here. It exists to run during compilation and
    /// leave nothing behind, so there is no such thing as one that half-ran: until now those
    /// were emitted as ordinary run-time code, which is how a loop or a call the evaluator
    /// skipped stayed invisible.
    /// `return_is_value`: the block is a closure's whole body or the value of a `return`, so a
    /// `return` in it gives the block's value.
    fn fold_comptime_block(
        &mut self,
        stmts: &[Statement],
        ret: Option<&Expr>,
        block_span: Span,
        before: &HashMap<crate::symbol::Symbol, Value>,
        return_is_value: bool,
    ) -> ComptimeFold {
        let interpretation = self.observe_comptime_block(stmts, ret, before);
        // At the block's last expression; at the `comptime` keyword when there is none, when it
        // has no place, or when it is a number, which cannot be what went wrong.
        let span = ret
            .filter(|r| !matches!(r, Expr::Number(_)))
            .map(|r| r.span())
            .filter(|span| *span != Span::default())
            .unwrap_or(block_span);

        // A check that fails every time the block runs stops the build. Each one is reported,
        // so a block of asserts reports every assert that fails.
        let failed: Vec<_> = interpretation
            .check_problems
            .iter()
            .filter(|problem| problem.kind == ComptimeCheckProblemKind::Fails)
            .collect();
        if !failed.is_empty() {
            for problem in failed {
                self.report_comptime_check_failure(problem);
            }
            return ComptimeFold::Refused;
        }
        // Anything it writes that outlives it would have to survive, and the block does not.
        if let Some(name) = interpretation.escaping_write {
            self.report_comptime_block_failure(
                &format!(
                    "it writes to '{}', which is declared outside it -- the block disappears, \
                     so the write would have to disappear with it",
                    name
                ),
                &span,
            );
            return ComptimeFold::Refused;
        }
        if interpretation.call_depth_exceeded {
            self.report_comptime_depth_exceeded(&span);
            return ComptimeFold::Refused;
        }
        if interpretation.call_limit_reached {
            self.report_comptime_call_limit(&span);
            return ComptimeFold::Refused;
        }
        if let Some(loop_span) = interpretation.loop_limit_reached_at {
            self.report_comptime_loop_limit(&loop_span);
            return ComptimeFold::Refused;
        }
        if interpretation.outcome.requires_refusal || !interpretation.outcome.support.is_supported()
        {
            self.report_comptime_block_failure(
                "it holds a statement the evaluator cannot run",
                &span,
            );
            return ComptimeFold::Refused;
        }
        // Any other check would disappear with the block, and never run.
        if !interpretation.check_problems.is_empty() {
            for problem in &interpretation.check_problems {
                self.report_comptime_check_failure(problem);
            }
            return ComptimeFold::Refused;
        }
        // A `return` inside the block, where the block is a closure or function body, is
        // that body's value -- `|| comptime { ..; return x; }` is how the closure fixtures
        // are written. Answer with it, the same as a trailing expression.
        if interpretation.outcome.flow == ComptimeEvalFlow::Return {
            if !return_is_value {
                self.report_comptime_block_failure(
                    "a `return` in it leaves the function, which a block that runs while \
                     compiling cannot do",
                    &span,
                );
                return ComptimeFold::Refused;
            }
            return self.fold_value(interpretation.outcome.value.concrete, &span);
        }
        if interpretation.outcome.flow != ComptimeEvalFlow::Normal {
            self.report_comptime_block_failure(
                "its control flow does not complete normally",
                &span,
            );
            return ComptimeFold::Refused;
        }
        if ret.is_none() {
            return ComptimeFold::NoValue;
        }
        self.fold_value(interpretation.outcome.value.concrete, &span)
    }

    fn report_comptime_depth_exceeded(&mut self, span: &Span) {
        if self.speculating
            || self.consteval.closure_body_depth > 0
            || self
                .errors
                .has_error(crate::diagnostic::DiagnosticCode::E8004)
        {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E8004,
            format!(
                "compile-time evaluation went more than {} calls deep and was stopped. A \
                 recursive function whose base case is never reached is the usual cause.",
                crate::hir::check_state::MAX_CALL_DEPTH
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    fn fold_value(&mut self, value: Option<Value>, span: &Span) -> ComptimeFold {
        let Some(value) = value else {
            self.report_comptime_block_failure("its value cannot be worked out", span);
            return ComptimeFold::Refused;
        };
        match Self::value_to_expr(&value, span) {
            Some(expr) => ComptimeFold::Folded(Box::new(expr)),
            None => {
                self.report_comptime_block_failure(
                    "its value is not one that can be written as a constant",
                    span,
                );
                ComptimeFold::Refused
            }
        }
    }

    /// A false assert on a path that always runs is E8002. Every other check that a block
    /// cannot show to pass is E3033.
    pub(crate) fn report_comptime_check_failure(&mut self, problem: &ComptimeCheckProblem) {
        use ComptimeCheckProblemKind::*;
        let why = match (&problem.check, problem.kind) {
            (ComptimeCheck::Assert(message), Fails) => {
                if self.speculating || self.consteval.closure_body_depth > 0 {
                    return;
                }
                let message = message.as_deref().unwrap_or("Comptime assertion failed");
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E8002,
                    format!("Comptime assert failed: {}", message),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&problem.span)),
                );
                return;
            }
            (ComptimeCheck::Assert(_), MayFail) => {
                "this assert is false on a path that depends on a value known only when the \
                 program runs"
            }
            (ComptimeCheck::Assert(_), Undecided) => {
                "this assert depends on a value known only when the program runs"
            }
            (ComptimeCheck::Assert(_), OutOfRange) => {
                "this assert has no value, because an operation it depends on gives a result \
                 outside its type, such as an overflow"
            }
            (ComptimeCheck::Division, Fails) => {
                "this division stops the program: it divides by zero, or it divides the \
                 minimum value by -1"
            }
            (ComptimeCheck::Division, MayFail) => {
                "this division stops the program on a path that depends on a value known only \
                 when the program runs"
            }
            (ComptimeCheck::Division, OutOfRange) => {
                "this division has no value, because an operation it depends on gives a result \
                 outside its type, such as an overflow"
            }
            (ComptimeCheck::Division, Undecided) => {
                "this division depends on a value known only when the program runs, and it may \
                 stop the program"
            }
        };
        self.report_comptime_block_failure(why, &problem.span);
    }

    /// E8005, once. The checker's own evaluator may have reported it at the same loop.
    pub(crate) fn report_comptime_loop_limit(&mut self, span: &Span) {
        if self.speculating
            || self.consteval.closure_body_depth > 0
            || self
                .errors
                .has_error(crate::diagnostic::DiagnosticCode::E8005)
        {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E8005,
            format!(
                "compile-time evaluation ran more than {} loop iterations and was stopped. A \
                 loop whose end condition is never reached is the usual cause.",
                crate::hir::check_state::MAX_LOOP_STEPS
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// E8017, for a block or an assert that made more calls than the limit.
    pub(crate) fn report_comptime_call_limit(&mut self, span: &Span) {
        if self.speculating || self.consteval.closure_body_depth > 0 {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E8017,
            format!(
                "compile-time evaluation made more than {} calls here, so the compiler \
                 stopped it. Usually a function calls itself two or more times, so its calls \
                 grow at each level.",
                crate::hir::check_state::MAX_COMPTIME_CALLS
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    fn report_comptime_block_failure(&mut self, why: &str, span: &Span) {
        // A closure body is not asked to fold where it is written -- its parameters have no
        // values yet. The call is what has to fold, and that is reported at the call.
        if self.speculating || self.consteval.closure_body_depth > 0 {
            return;
        }
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3033,
            format!("this `comptime` block cannot be evaluated: {}", why),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    /// Whether a statement binds a lambda whose body is a `comptime` block.
    ///
    /// Every call to one has folded by now, so nothing is left to call and the binding is
    /// dropped. Keeping it would emit the closure and its generated body, which is exactly
    /// the run-time code a `comptime` block must not leave behind.
    pub(crate) fn binds_a_comptime_lambda(stmt: &Statement) -> bool {
        let Statement::LetDecl(decl) = stmt else {
            return false;
        };
        let Expr::Closure(closure) = &decl.expr else {
            return false;
        };
        matches!(&*closure.body, Expr::ComptimeBlock(_))
    }

    /// Write a computed value back as a constant expression.
    ///
    /// Only immutable values: numbers, booleans and arrays of them. Anything else has no
    /// spelling that survives to run time on its own.
    /// Give each untyped number in a folded value the element type of `ty`. A whole number
    /// such as 0.0 is written `0`, which is an `i32` without a type, and in an array that
    /// first element made the whole array an `i32` array.
    pub(crate) fn give_numbers_the_type(value: &mut Expr, ty: &Type) {
        let elem = match ty {
            Type::Scalar(elem) | Type::Tensor(elem, _, _) => elem,
            _ => return,
        };
        match value {
            Expr::Number(n) => {
                n.ty.get_or_insert_with(|| elem.clone());
            }
            Expr::Array(array) => {
                for element in &mut array.elements {
                    Self::give_numbers_the_type(element, ty);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn value_to_expr(value: &Value, span: &Span) -> Option<Expr> {
        match value {
            Value::Int(i) => Some(Expr::Number(NumberExpr {
                written: None,
                value: i.to_string().into(),
                ty: None,
                span: *span,
            })),
            Value::Number(n) => Some(Expr::Number(NumberExpr {
                written: None,
                value: n.to_string().into(),
                ty: None,
                span: *span,
            })),
            Value::CStr(text) => Some(Expr::StringLiteral(StringLiteralExpr {
                value: text.as_str().into(),
                span: *span,
            })),
            Value::Bool(b) => Some(Expr::Identifier(IdentifierExpr {
                local: None,
                name: if *b { "true".into() } else { "false".into() },
                span: *span,
            })),
            Value::Array(items) => {
                let mut elements = Vec::with_capacity(items.len());
                for item in items {
                    elements.push(Self::value_to_expr(item, span)?);
                }
                Some(Expr::Array(ArrayExpr {
                    elements,
                    span: *span,
                }))
            }
            _ => None,
        }
    }

    pub(crate) fn check_comptimeblock_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let unused = std::mem::replace(&mut self.value_unused, false);
        match expr {
            Expr::ComptimeBlock(ComptimeBlockExpr {
                stmts,
                ret,
                span: block_span,
            }) => {
                let block_span = *block_span;
                let return_is_value = std::mem::take(&mut self.consteval.comptime_return_is_value);
                // What is known before the block runs. Its own `let`s live in the scope
                // pushed below and are gone by the time the fold needs them, so the block
                // is run again from here rather than read out of the checker's environment.
                // One `comptime` inside another asks for nothing the outer one does not
                // already do, and it is what put a closure's body out of the evaluator's
                // reach: the inner block's value needed a call to a closure declared in the
                // outer block.
                if self.consteval.comptime_depth > 0 && !self.speculating {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3034,
                        "a `comptime` block inside another one: the outer block already runs \
                         while compiling, so remove the inner `comptime`"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&block_span)),
                    );
                }
                let before = self.consteval_snapshot();
                self.push_scope();
                // Each block has its own loop budget, as in the `comptime` interpreter.
                let outer_steps = self.consteval.loop_steps.replace(0);
                self.consteval.comptime_depth += 1;
                self.value_unused = unused;
                let mut ret_ty = self.check_expr_block(stmts, ret.as_deref(), consume);
                if let Some(r) = ret {
                    ret_ty = self.check_expr_type(r);
                }
                self.consteval.comptime_depth -= 1;
                self.consteval.loop_steps.set(outer_steps);
                self.pop_scope();
                let folded = self.fold_comptime_block(
                    stmts,
                    ret.as_deref(),
                    block_span,
                    &before,
                    return_is_value,
                );
                // An assertion the placement fold answered `true` is discharged here: nothing
                // at run time holds a placement, so nothing is left to check. (The fold
                // reported a false one.) Asserts on anything else stay, as the program wrote
                // them.
                stmts.retain(|s| {
                    !matches!(s, Statement::Assert(a)
                        if matches!(&*a.expr, Expr::Identifier(id) if id.name.as_ref() == "true"))
                });
                stmts.retain(|s| !Self::binds_a_comptime_lambda(s));
                // The block ran while compiling and must leave nothing behind, so what it
                // worked out replaces it. A block with no value becomes an empty one, which
                // the statement walk then drops.
                match folded {
                    // The value it worked out replaces it, as a literal of the block's type:
                    // an untyped literal is an `i32` to the legacy code generator, which cut
                    // an `i64` like 20! down to its low 32 bits.
                    ComptimeFold::Folded(mut value) => {
                        Self::give_numbers_the_type(&mut value, &ret_ty);
                        *expr = *value
                    }
                    // It ran and produced nothing, so nothing is left to emit.
                    ComptimeFold::NoValue => {
                        *expr = Expr::ComptimeBlock(ComptimeBlockExpr {
                            stmts: Vec::new(),
                            ret: None,
                            span: block_span,
                        })
                    }
                    // Left as written: either the error above stops the build, or this is a
                    // closure body, which folds at its call rather than here.
                    ComptimeFold::Refused => {}
                }
                ret_ty
            }

            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// Whether a block leaves the function, so that nothing after the `if` it belongs to is
    /// reached along this path.
    ///
    /// Only `return` counts. `break` and `continue` also stop the code right after the `if`
    /// from running, but they go somewhere else in the same function -- the statement after
    /// the loop, or its next turn -- and a value moved on the way there is just as moved when
    /// it arrives. Treating them like `return` would drop a mark that is still true.
    ///
    /// A block that ends some other way is answered `false`, including one whose last
    /// statement is an `if` both of whose arms return. That is the conservative direction:
    /// the mark is kept and the program refused, rather than a moved value let through.
    /// The moves at the end of a branch that was just checked, when it reaches the code after
    /// it. A branch that ends in `break` or `continue` instead hands its moves to the loop it
    /// leaves or restarts; one that ends in `return` hands them to nobody.
    pub(crate) fn branch_end(
        &mut self,
        stmts: &[Statement],
    ) -> Option<crate::hir::borrow_cx::MovedMarks> {
        let exit = stmts.iter().find_map(|s| match s {
            // The leave of a failed join goes out of a `tasks` block, not out of a loop.
            Statement::Return(_) => Some(0),
            Statement::Break(b) if b.tasks_value.is_some() => Some(0),
            Statement::Break(_) => Some(1),
            Statement::Continue(_) => Some(2),
            _ => None,
        });
        let marks = self.moved_snapshot();
        let slot = match (exit, self.borrow.loop_exits.last_mut()) {
            (None, _) => return Some(marks),
            (Some(1), Some(l)) => &mut l.at_break,
            (Some(2), Some(l)) => &mut l.at_continue,
            _ => return None,
        };
        *slot = Some(match slot.take() {
            Some(j) => Self::union_moved(j, marks),
            None => marks,
        });
        None
    }

    /// Reports a `match` that can end, when its value is used and no arm gives a value: the code
    /// that uses the `match` would read a value that nothing wrote. Such a `match` ends when no
    /// arm takes the value (E3020). An arm also ends when a `match` in it has no arm for the value
    /// (E3028), and `arm_that_can_end` is the first such arm.
    fn refuse_a_used_match_that_can_end(
        &mut self,
        arms: &[crate::syntax::MatchArm],
        matched: &Type,
        span: &Span,
        arm_that_can_end: Option<Span>,
    ) {
        // The `match` takes the type that a `return` gives. In a `void` function, and in a closure
        // before its first `return`, that is no value, so nothing reads one. A `let` in a function
        // that never returns does read one, and `is_void_ty` is true for `!` too.
        let read = self.current_return_type.as_ref().is_some_and(|ty| {
            *ty != Type::Unknown
                && (!crate::syntax::is_void_ty(ty) || crate::syntax::is_never_ty(ty))
        });
        if self.speculating || !read {
            return;
        }
        if !crate::syntax::arms_cover_every_value(arms) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3020,
                format!(
                    "this `match` has no arm for some values of type `{matched}`, so it can \
                     end with no value. Add a `_` arm."
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
        if let Some(arm) = arm_that_can_end {
            // An arm that the compiler wrote has no place in the source.
            let at = if arm == Span::default() { *span } else { arm };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3028,
                "the last `match` in this arm has no `_` arm, so the arm can end with no value \
                 and no `return`. The `match` that this arm belongs to must give a value. Add the `_` \
                 arm, or a `return` at the end of this arm."
                    .to_string(),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
            );
        }
    }

    /// Whether `stmts`, the body of a `match` arm, can end only because a `match` in its last
    /// statement has no arm for some values. Any other arm that can end is not reported: it can
    /// end in a way that this check does not see, such as a call to a method that never returns.
    fn ends_only_past_a_match_with_no_default_arm(&self, stmts: &[Statement]) -> bool {
        stmts.last().is_some_and(|last| {
            self.no_path_reaches_the_end(std::slice::from_ref(last), true)
                && !self.no_path_reaches_the_end(stmts, false)
        })
    }

    /// Ends the scope of a branch whose value is the last expression of `block`. A variable of the
    /// branch that the value names gives its borrows to the variable that takes the value, as in
    /// `let s = if c { let q = v.get_ref(0); q } else { .. }`. So its borrows stay after the scope,
    /// for the `let` to copy. They end when nothing uses the name.
    pub(crate) fn pop_branch_scope(&mut self, block: &[Statement]) {
        let holders: Vec<_> = match block.last() {
            Some(Statement::ExprStmt(e)) if !e.has_semi => Self::value_variables(&e.expr),
            _ => Vec::new(),
        }
        .iter()
        .map(|id| self.holder_of_use(id))
        .collect();
        let kept = self.borrows_held_by(&holders);
        self.pop_scope();
        let depth = self.scopes.len();
        let kept = kept
            .into_iter()
            .map(|(base, mut r)| {
                r.scope_depth = r.scope_depth.min(depth);
                (base, r)
            })
            .collect();
        self.borrow.add_back(kept);
    }

    /// Each borrow that one of `holders` holds.
    pub(crate) fn borrows_held_by(
        &self,
        holders: &[crate::hir::env::Holder],
    ) -> Vec<(
        crate::hir::borrow_cx::BorrowedVar,
        crate::hir::env::BorrowRecord,
    )> {
        if holders.is_empty() {
            return Vec::new();
        }
        self.borrow
            .added_since(&HashMap::new())
            .into_iter()
            .filter(|(_, r)| holders.iter().any(|h| r.is_held_by(h)))
            .collect()
    }

    /// Whether control never reaches the end of `stmts`: it returns, breaks, continues, panics,
    /// aborts or calls a function declared `-> !` on every path.
    pub(crate) fn branch_ends_early(&self, stmts: &[Statement]) -> bool {
        let functions = &self.env.functions;
        let never = |name: &str| {
            functions
                .get(name)
                .is_some_and(|f| crate::syntax::is_never_ty(&f.0))
        };
        stmts.iter().any(|s| {
            matches!(
                s,
                Statement::Return(_) | Statement::Break(_) | Statement::Continue(_)
            ) || crate::syntax::expr::statement_always_exits(s, &never)
        })
    }

    /// Whether no path reaches the end of `stmts`. This is `branch_ends_early`, but it also looks
    /// for a `break` or a `continue` in each `if`, `match` and `unsafe` block, and it knows
    /// `while true`. With `every_value_has_an_arm`, each `match` counts as if one of its arms ran
    /// for every value.
    fn no_path_reaches_the_end(&self, stmts: &[Statement], every_value_has_an_arm: bool) -> bool {
        let ends =
            |block: &[Statement]| self.no_path_reaches_the_end(block, every_value_has_an_arm);
        stmts.iter().any(|s| match s {
            Statement::ExprStmt(ExprStmtStmt {
                expr:
                    Expr::If(IfExpr {
                        then_block,
                        else_block: Some(else_block),
                        ..
                    }),
                ..
            }) => ends(then_block) && ends(else_block),
            Statement::ExprStmt(ExprStmtStmt {
                expr: Expr::Match(m),
                ..
            }) => {
                let covered = if every_value_has_an_arm {
                    !m.arms.is_empty()
                } else {
                    crate::syntax::arms_cover_every_value(&m.arms)
                };
                covered && m.arms.iter().all(|arm| ends(&arm.body))
            }
            Statement::ExprStmt(ExprStmtStmt {
                expr: Expr::UnsafeBlock(u),
                ..
            }) => ends(&u.stmts),
            // The parser writes `while true { .. }` as `loop { if true { .. } else { break } }`.
            Statement::Loop(l) => match l.body.as_slice() {
                [Statement::ExprStmt(ExprStmtStmt {
                    expr:
                        Expr::If(IfExpr {
                            cond,
                            then_block,
                            else_block: Some(_),
                            ..
                        }),
                    ..
                })] if matches!(&**cond, Expr::Identifier(id) if id.name.as_ref() == "true") => {
                    !crate::syntax::expr::breaks_out_of_loop(then_block)
                }
                _ => self.branch_ends_early(std::slice::from_ref(s)),
            },
            _ => self.branch_ends_early(std::slice::from_ref(s)),
        })
    }

    /// The values known after paths join: a value stays known only when every path leaves it
    /// the same. Each path is the checker's scopes of known values at the join.
    fn join_known_values(
        paths: Vec<Vec<crate::hir::scope_values::ScopeValues>>,
    ) -> Vec<crate::hir::scope_values::ScopeValues> {
        let mut paths = paths.into_iter();
        let mut joined = paths.next().unwrap_or_default();
        for path in paths {
            assert_eq!(
                joined.len(),
                path.len(),
                "paths join at the same scope depth"
            );
            for (scope, other) in joined.iter_mut().zip(&path) {
                scope.keep_the_values_of_both(other);
            }
        }
        joined
    }

    /// The value of an `if` condition when the checker knows it. A condition that calls a
    /// function is not evaluated: the call could run a whole function body while checking.
    fn known_condition(&self, cond: &Expr) -> Option<bool> {
        if !calls_nothing(cond) {
            return None;
        }
        match self.eval_expr(cond, &self.consteval_values_for(cond)) {
            Some(Value::Bool(b)) => Some(b),
            _ => None,
        }
    }

    /// Check the condition of an `if` or the value a `match` tests, with `branch_uses` still in
    /// use: the branches run after it, so a borrow they use must not end while it is checked.
    fn check_head_of_branches(
        &mut self,
        branch_uses: std::collections::HashSet<crate::hir::env::Use>,
        check: impl FnOnce(&mut Self) -> Type,
    ) -> Type {
        let mut head = crate::hir::borrow_cx::BlockUses::default();
        for u in branch_uses {
            head.note_use(u, 1);
        }
        self.borrow.enter_block(head);
        let ty = check(self);
        self.borrow.exit_block();
        ty
    }

    fn has_borrowing_temporary_drop(&mut self, expr: &Expr) -> bool {
        let mut made = Vec::new();
        crate::syntax::visit_expr(expr, &mut |e| match e {
            Expr::FunctionCall(_) | Expr::StructInit(_) => {
                made.push(self.check_expr_type_probe(e));
            }
            Expr::EnumVariant(v) => made.push(v.ty()),
            _ => {}
        });
        made.iter().any(|t| {
            self.drop_reads_a_reference(t)
                || self.holds_a_tensor(t, &mut std::collections::HashSet::new(), 0)
        })
    }

    fn holds_a_tensor(
        &self,
        ty: &Type,
        seen: &mut std::collections::HashSet<String>,
        depth: usize,
    ) -> bool {
        let parts = match ty {
            Type::Tensor(..) => return true,
            _ if depth > super::access::MAX_TYPE_RECURSION_DEPTH => return true,
            Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => return self.holds_a_tensor(inner, seen, depth),
            Type::Struct(name, _) | Type::Enum(name, _) => self.declared_part_types(name, &[]),
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => self.declared_part_types(name, args),
                _ => return false,
            },
            _ => return false,
        };
        seen.insert(ty.to_string())
            && parts
                .iter()
                .any(|p| self.holds_a_tensor(p, seen, depth + 1))
    }

    pub(crate) fn check_if_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        // A later link of an `else if` chain forgets its kept names before its check changes it.
        // The first `if` of a chain keeps the names of the later links (see `else_if_uses`).
        let Expr::If(i) = &*expr else {
            panic!("Expected If, got {:?}", expr);
        };
        let chain = (!else_if_uses::forget_link(i))
            .then(|| else_if_uses::keep_the_names_of_later_links(i, Self::extract_uses_expr));
        let ty = self.check_one_if(expr, consume);
        if let Some(chain) = chain {
            else_if_uses::forget(&chain);
        }
        ty
    }

    fn check_one_if(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let unused = std::mem::replace(&mut self.value_unused, false);
        let overwritten = self.borrow.overwritten_on_branch.take();
        let if_expr = match expr {
            Expr::If(e) => e,
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        };

        // A name that a branch declares with its own `let` is a different variable there.
        let mut branch_uses = std::collections::HashSet::new();
        Self::extract_uses_block(&if_expr.then_block, None, &mut branch_uses);
        if let Some(else_block) = &if_expr.else_block {
            Self::extract_uses_block(else_block, None, &mut branch_uses);
        }
        // The condition is a `bool`: its borrows end before a branch runs, and the variable of
        // `let x = if ...` does not hold them.
        let target = std::mem::take(&mut self.current_assignment_target);
        let borrows_before_cond = self.borrow.snapshot();
        let cond_ty =
            self.check_head_of_branches(branch_uses, |c| c.check_expr_type(&mut if_expr.cond));
        self.check_frame_escape_of_branch_head(&if_expr.cond);
        self.end_unheld_borrows_since(&borrows_before_cond);
        self.current_assignment_target = target;
        // A comparison of two vectors or two tensors gives a `bool` for each element.
        let each = match &cond_ty {
            Type::Simd(ElementType::Bool, _) => {
                Some("Write `.all()` to ask whether each lane is true, or `.any()` for any lane")
            }
            Type::Tensor(ElementType::Bool, dims, _) if !dims.is_empty() => {
                Some("Write `.reduce(true, |all, x| all && x)` to ask whether each element is true")
            }
            _ => None,
        };
        if let Some(hint) = each {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3004,
                format!("an `if` takes one `bool`, and this condition is a {cond_ty}. {hint}"),
                Some(crate::diagnostic::SourceSpan::from_ast_span(
                    &if_expr.cond.span(),
                )),
            );
        } else if cond_ty != Type::Scalar(ElementType::Bool) {
            self.errors
                .push("Condition in if expression must be of type bool (i1)".to_string());
        }

        let mut taken = None;
        if if_expr.is_comptime {
            if let Some(Value::Bool(b)) = self.eval_with_known_values(&if_expr.cond) {
                taken = Some(b);
                if b {
                    else_if_uses::forget_the_links_after(if_expr);
                    if_expr.else_block = None;
                } else {
                    if_expr.then_block.clear();
                }
            } else {
                self.errors
                    .push("Cannot statically evaluate comptime if condition".to_string());
            }
        }

        // Each branch starts from the moves made before the `if`. Afterwards a variable is
        // moved if a branch that reaches the code after the `if` moved it; a branch that
        // returns or breaks does not count.
        let marks_before = self.moved_snapshot();
        // The same for borrows: the `else` branch does not see what the `then` branch borrowed,
        // and still sees what the `then` branch ended.
        let borrows_before = self.borrow.snapshot();
        // The prover's facts follow the paths: the `then` branch knows the condition and the
        // `else` branch its negation, and what a branch learns ends with it.
        let start = BranchStart {
            facts: self.consteval.constraints.clone(),
            old_value_count: self.old_values.len(),
        };
        let facts_before = start.facts.len();
        let pointers_before = self.pointer_facts.clone();
        let cond_fact = (!if_expr.is_comptime)
            .then(|| self.with_local_ids_if_modelled(&if_expr.cond))
            .flatten();
        if let Some(c) = &cond_fact {
            self.add_fact(c.clone());
        }
        // Each branch starts from the values known before the `if`, and the paths join after it.
        let taken = taken.or_else(|| self.known_condition(&if_expr.cond));
        let values_before = self.consteval.env.clone();
        // A branch that is only numbers with no suffix, such as `else { 0.0 }`, `else { 2 * 3 }`
        // or `else { if d { 1 } else { 2 } }`, takes the type of the other branch.
        let then_literal = untyped_number_value(&mut if_expr.then_block);
        let else_literal = if_expr
            .else_block
            .as_mut()
            .is_some_and(|b| untyped_number_value(b));
        let (then_name, else_name) = Self::pointer_branch_names(if_expr).unzip();
        let named = then_name.is_some();
        self.pointer_branches.extend(then_name);
        self.record_loop_branch_start();
        self.push_releasing_scope();
        // The block of `if false` and the `else` block of `if true` never run. So a `break` or
        // a `continue` in them takes no borrow out of a pass of the loop.
        let literal_cond = bool_literal(&if_expr.cond).map(|c| c.as_ref() == "true");
        let mut then_ty = Type::Struct("void".into(), None);
        if !self.speculating && !if_expr.then_block.is_empty() {
            if let Some(holder) = overwritten
                .as_ref()
                .filter(|h| !Self::branch_reads_or_exits(&if_expr.then_block, h))
            {
                self.borrow.end_reassigned_borrows(holder, false);
                self.record_loop_kill_holder(holder);
            }
            self.value_unused = unused;
            let uncertain = (taken != Some(true)) as u32;
            self.consteval.uncertain_branch_depth += uncertain;
            let exit_borrows = self.borrow.loop_exit_borrow_count();
            then_ty = self.check_expr_block(&mut if_expr.then_block, None, consume);
            if literal_cond == Some(false) {
                self.borrow.forget_loop_exit_borrows_since(exit_borrows);
            }
            self.consteval.uncertain_branch_depth -= uncertain;
        }
        // The value of each branch is found while its variables are in scope.
        let mut value_parts = Vec::new();
        if !self.speculating {
            let holds_ref = self.type_can_hold_reference(&then_ty);
            let part = self.open_block_value_provenance(&if_expr.then_block, None, holds_ref);
            value_parts.push(part);
        }
        let mut branch_tail = crate::hir::check::views::ExprTailSummary::default();
        self.capture_block_tail(&if_expr.then_block, &then_ty, &mut branch_tail);
        self.pop_branch_scope(&if_expr.then_block);
        let then_ends = self.no_path_reaches_the_end(&if_expr.then_block, false);
        self.record_loop_branch_next(then_ends);
        if named {
            self.pointer_branches.pop();
        }
        let then_facts = self.consteval.constraints.split_off(facts_before);
        // An assignment in the `then` branch renames the facts from before the `if` in place, so
        // the `else` branch starts from a copy of them.
        let then_prefix = std::mem::replace(&mut self.consteval.constraints, start.facts.clone());
        let pointers_then = std::mem::replace(&mut self.pointer_facts, pointers_before);
        if let Some(c) = &cond_fact {
            self.add_fact(crate::hir::prover::negate(c));
        }
        let marks_after_then = self.branch_end(&if_expr.then_block);
        let values_after_then = std::mem::replace(&mut self.consteval.env, values_before);
        self.restore_moved(marks_before.clone());
        let then_borrows = self.borrow.next_branch(&borrows_before);
        let mut marks_after_else = Some(marks_before.clone());

        let mut else_ty = Type::Struct("void".into(), None);
        if let Some(else_b) = if_expr.else_block.as_mut() {
            if !else_b.is_empty() {
                self.pointer_branches.extend(else_name);
                self.push_releasing_scope();
                if !self.speculating {
                    if let Some(holder) = overwritten
                        .as_ref()
                        .filter(|h| !Self::branch_reads_or_exits(else_b, h))
                    {
                        self.borrow.end_reassigned_borrows(holder, false);
                        self.record_loop_kill_holder(holder);
                    }
                    self.value_unused = unused;
                    let uncertain = (taken != Some(false)) as u32;
                    self.consteval.uncertain_branch_depth += uncertain;
                    let exit_borrows = self.borrow.loop_exit_borrow_count();
                    else_ty = self.check_expr_block(else_b, None, consume);
                    if literal_cond == Some(true) {
                        self.borrow.forget_loop_exit_borrows_since(exit_borrows);
                    }
                    self.consteval.uncertain_branch_depth -= uncertain;
                }
                if !self.speculating {
                    let holds_ref = self.type_can_hold_reference(&else_ty);
                    value_parts.push(self.open_block_value_provenance(else_b, None, holds_ref));
                }
                self.capture_block_tail(else_b, &else_ty, &mut branch_tail);
                self.pop_branch_scope(else_b);
                if named {
                    self.pointer_branches.pop();
                }
                marks_after_else = self.branch_end(else_b);

                // A branch that never finishes, `todo()`, has no value: the other branch decides.
                // So does a branch that ends in `continue` when the value is used. A `while` is
                // an unused `if` with an `else { break }`, and its body must still give no value.
                if crate::syntax::is_never_ty(&then_ty)
                    || (!unused && self.branch_ends_early(&if_expr.then_block))
                {
                    then_ty = else_ty.clone();
                } else if crate::syntax::is_never_ty(&else_ty)
                    || (!unused && self.branch_ends_early(else_b))
                {
                    else_ty = then_ty.clone();
                }
                // The other branch decides even when the context suggests a type, as the
                // operand of `as` does: `(if c { a } else { 0.0 }) as bf16` is an `if` of `a`'s
                // type.
                if then_ty != else_ty && then_literal != else_literal {
                    let (literal_block, other_ty) = if then_literal {
                        (&mut if_expr.then_block, &else_ty)
                    } else {
                        (&mut *else_b, &then_ty)
                    };
                    // The checker gave the numbers the type `i32` or `f64`. They had no suffix
                    // before it, so they take the type of the other branch instead.
                    let mut parts = NumberParts::default();
                    let fits = number_value(literal_block, &mut parts)
                        && parts.numbers.iter().all(|n| {
                            crate::hir::expr::expected_numeric_elem(other_ty, &n.value).is_some()
                        });
                    if let (true, Type::Scalar(e)) = (fits, other_ty) {
                        for n in parts.numbers {
                            n.ty = Some(e.clone());
                        }
                        for operand_ty in parts.operations {
                            *operand_ty = Some(e.clone());
                        }
                        if then_literal {
                            then_ty = else_ty.clone();
                        } else {
                            else_ty = then_ty.clone();
                        }
                    }
                }
                // Each branch type must fit where the other one is expected. One enum has two
                // spellings: a call gives `Struct("Shape")`, and a variant gives `Enum("Shape")`.
                let one_type = self.is_assignable(&then_ty, &else_ty)
                    && self.is_assignable(&else_ty, &then_ty);
                if !if_expr.is_comptime && !one_type {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3007,
                        format!(
                            "If expression branches have incompatible types: {} and {}",
                            then_ty, else_ty
                        ),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&if_expr.span)),
                    );
                }
            }
        } else if !if_expr.is_comptime {
            // After the error the `if` keeps its `then` branch's type, so that one mistake
            // gives one error.
            if !unused {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3048,
                    "this `if` has no `else`, so it has no value when its condition is false; \
                     add an `else`, or use the `if` as a statement"
                        .to_string(),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&if_expr.span)),
                );
            } else {
                then_ty = Type::Struct("void".into(), None);
            }
        }
        self.record_expr_tail_summary(if_expr.span, branch_tail);
        let else_facts = self.consteval.constraints.split_off(facts_before);
        let pointers_else = std::mem::take(&mut self.pointer_facts);
        // When one branch ends early, the code after the `if` is reached only through the other,
        // so what that branch knew at its end still holds. When both end early, it is not reached.
        let else_ends = if_expr
            .else_block
            .as_ref()
            .is_some_and(|b| self.no_path_reaches_the_end(b, false));
        let values_after_else = std::mem::take(&mut self.consteval.env);
        self.consteval.env = match (taken, then_ends, else_ends) {
            (Some(true), _, _) | (None, false, true) => values_after_then,
            (Some(false), _, _) | (None, true, false) => values_after_else,
            (None, _, _) => Self::join_known_values(vec![values_after_then, values_after_else]),
        };
        self.pointer_facts = match (then_ends, else_ends) {
            (true, false) => pointers_else,
            (false, true) => pointers_then,
            _ => pointers_then.join(&pointers_else),
        };
        let else_prefix = std::mem::take(&mut self.consteval.constraints);
        let ends = [
            BranchEnd {
                before: then_prefix,
                learned: then_facts,
            },
            BranchEnd {
                before: else_prefix,
                learned: else_facts,
            },
        ];
        // A branch that ends early does not reach the code after the `if`.
        let reaching: Vec<BranchEnd> = ends
            .into_iter()
            .zip([then_ends, else_ends])
            .filter(|(_, ends_early)| !ends_early)
            .map(|(end, _)| end)
            .collect();
        self.consteval.constraints = facts_after_branches(start, reaching, &mut self.old_values);
        let joined = match (marks_after_then, marks_after_else) {
            (Some(a), Some(b)) => Self::union_moved(a, b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => marks_before,
        };
        self.restore_moved(joined);
        self.record_loop_branch_end(else_ends);
        // A branch that ends in `return`, `break` or `continue` leaves no borrow for the code
        // after the `if`. The loop keeps what a `break` or a `continue` holds.
        match (then_ends, else_ends) {
            (false, false) => self.borrow.add_back_branch(then_borrows),
            (false, true) => {
                self.borrow.restore(HashMap::new());
                self.borrow.add_back_branch(then_borrows);
            }
            (true, false) => {}
            // Neither branch reaches the code after the `if`, so neither adds a borrow after it.
            (true, true) => self.borrow.restore(HashMap::new()),
        }

        self.keep_block_value_provenance(Self::if_value_key(if_expr), value_parts);
        // If it was comptime evaluated to false, the return type should just be the else block type
        if if_expr.is_comptime {
            if if_expr.then_block.is_empty() {
                return else_ty;
            } else {
                return then_ty;
            }
        }

        then_ty
    }

    /// Notes that an operation needing `unsafe` was found (W1010 reads this), and returns true
    /// when nothing around the operation allows it, so the caller should report an error.
    pub(crate) fn unsafe_is_missing(&mut self) -> bool {
        self.unsafe_op_seen = true;
        !self.in_unsafe_block && !self.speculating
    }

    /// `unsafe { let v = ..; v }`, as `vec![..]` writes: the block's drops are placed when its
    /// statements are checked, so the value is moved out of `v` by one of them, into a `$value`
    /// that owns nothing. The `let` of `$value` and the new last value get one new variable ID.
    fn move_the_last_value_into_a_variable(
        &mut self,
        stmts: &mut Vec<Statement>,
        ret_expr: &mut Option<Box<Expr>>,
    ) {
        let Some(Expr::Identifier(id)) = ret_expr.as_deref() else {
            return;
        };
        if id.name.starts_with("$value") || stmts.is_empty() {
            return;
        }
        let local = self.new_local("$value", crate::syntax::LocalKind::Let);
        let span = id.span;
        stmts.push(Statement::LetDecl(crate::syntax::stmt::LetDeclStmt {
            local: Some(local),
            name: "$value".into(),
            is_mut: false,
            ty_ann: None,
            expr: Expr::Identifier(id.clone()),
            span,
        }));
        *ret_expr = Some(Box::new(Expr::Identifier(IdentifierExpr {
            local: Some(local),
            name: "$value".into(),
            span,
        })));
    }

    pub(crate) fn check_unsafeblock_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        let unused = std::mem::replace(&mut self.value_unused, false);
        match expr {
            Expr::UnsafeBlock(UnsafeBlockExpr {
                stmts,
                ret: ret_expr,
                span,
                generated,
                closure_body,
                ..
            }) => {
                let block_span = *span;
                let closure_body = *closure_body;
                // The block body of a closure is a plain block: it allows nothing more than the
                // code around it.
                let written = !*generated && !closure_body;
                let prev_unsafe = self.in_unsafe_block;
                self.in_unsafe_block = prev_unsafe || !closure_body;
                // A block the compiler made is transparent here: what it holds counts for the
                // written block around it.
                let prev_written = self.in_written_unsafe_block;
                let prev_op_seen = self.unsafe_op_seen;
                if written {
                    self.in_written_unsafe_block = true;
                    self.unsafe_op_seen = false;
                }
                let errors_before = self.errors.error_count();
                // Vx has no plain `{ .. }` block, so one that declares a variable may be there to
                // end the variable's life early. Removing it would change the program.
                let declares_a_variable = stmts
                    .iter()
                    .any(|s| matches!(s, Statement::LetDecl(l) if !l.name.starts_with("$value")));
                // A value nothing takes is the block's last statement, which the block drops
                // as it drops `make();`.
                if unused {
                    if let Some(value) = ret_expr.take() {
                        let span = value.span();
                        stmts.push(Statement::ExprStmt(crate::syntax::stmt::ExprStmtStmt {
                            expr: *value,
                            has_semi: false,
                            span,
                        }));
                    }
                }
                self.move_the_last_value_into_a_variable(stmts, ret_expr);
                self.push_scope();
                self.value_unused = unused;
                // A `return` of the closure, or its written return type, gives the last value of
                // its body its type, as the return type of a function does.
                self.closure_body_next = closure_body;
                let ret_ty = match ret_expr {
                    Some(r) => self.check_expr_block_with_value(stmts, r, unused, consume),
                    None => self.check_expr_block(stmts, None, consume),
                };
                self.closure_body_next = false;
                if !self.speculating {
                    let holds_ref = !unused && self.type_can_hold_reference(&ret_ty);
                    let part =
                        self.open_block_value_provenance(stmts, ret_expr.as_deref(), holds_ref);
                    let key = Self::body_value_key(block_span, stmts);
                    self.keep_block_value_provenance(key, vec![part]);
                }
                self.pop_scope();
                if written {
                    // An error inside may hide the operation that needed `unsafe`, so only a
                    // block with no errors in it warns.
                    if !self.speculating
                        && !declares_a_variable
                        && self.errors.error_count() == errors_before
                    {
                        let message = if !self.unsafe_op_seen {
                            Some("this `unsafe` block holds nothing that needs `unsafe`, so it can go")
                        } else if prev_written {
                            Some(
                                "this `unsafe` block is inside another one, which already allows \
                                 what it holds",
                            )
                        } else {
                            None
                        };
                        if let Some(message) = message {
                            self.errors.warn(
                                crate::diagnostic::DiagnosticCode::W1010,
                                message,
                                Some(crate::diagnostic::SourceSpan::from_ast_span(&block_span)),
                            );
                        }
                    }
                    // What this block holds also needs the block around it, if there is one.
                    self.unsafe_op_seen |= prev_op_seen;
                    self.in_written_unsafe_block = prev_written;
                }
                self.in_unsafe_block = prev_unsafe;
                ret_ty
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// Run `check` on `expr`, which stands where a range can be: the bound of a `for` loop, or
    /// an index. Anywhere else, `check_range_expr` refuses a range.
    pub(crate) fn where_a_range_can_be<T>(
        &mut self,
        expr: &mut Expr,
        check: impl FnOnce(&mut Self, &mut Expr) -> T,
    ) -> T {
        self.range_can_be_here = matches!(expr, Expr::Range(_));
        let result = check(self, expr);
        self.range_can_be_here = false;
        result
    }

    pub(crate) fn check_range_expr(&mut self, expr: &mut Expr) -> Type {
        // A range in its bounds, as in `for i in 0..f(1..2)`, is not where a range can be.
        let can_be_here = std::mem::replace(&mut self.range_can_be_here, false);
        if !can_be_here && !self.speculating {
            self.errors.push(
                "a range (`a..b`) cannot be a value. Use it as the bound of a `for` loop"
                    .to_string(),
            );
        }
        match expr {
            Expr::Range(RangeExpr {
                start,
                end,
                span: _,
            }) => {
                // Reconcile the bounds so an untyped literal adopts the other bound's type
                // (`0..n` with `n: i64` → `0` becomes i64), mirroring binary-operand inference (#240).
                let (start_ty, end_ty) = self.check_operand_pair(start, end, true);
                if start_ty != end_ty {
                    self.errors.push(format!(
                        "Range start and end types must match, got {:?} and {:?}",
                        start_ty, end_ty
                    ));
                }
                start_ty
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// The variant names of `ty`'s enum declaration, or `None` when it is not an enum this
    /// compilation declares (so exhaustiveness cannot be decided by enumeration). A reference
    /// to an enum has the variants of the enum.
    fn enum_variants_of(&self, mut ty: &Type) -> Option<Vec<crate::symbol::Symbol>> {
        while let Type::Borrow { inner, .. } = ty {
            ty = inner;
        }
        let name = match ty {
            Type::Enum(n, _) | Type::Struct(n, _) => n.clone(),
            Type::GenericInstance(inner, _) => match &**inner {
                Type::Enum(n, _) | Type::Struct(n, _) => n.clone(),
                _ => return None,
            },
            _ => return None,
        };
        let base = match name.find('<') {
            Some(i) => crate::symbol::Symbol::from(&name[..i]),
            None => name,
        };
        self.env
            .enums
            .get(base.as_ref())
            .map(|d| d.variants.iter().map(|v| v.0.clone()).collect())
    }

    /// Refuse a `match` arm whose integer literal cannot be represented in the scrutinee's type.
    ///
    /// Such an arm can never be selected. Codegen parses the literal with a zero fallback, which
    /// silently turns it into a comparison against 0 -- so the arm fires for scrutinee 0 instead
    /// of never. Reported here, where the scrutinee's type is known.
    pub(crate) fn check_literal_pattern_range(
        &mut self,
        pattern: &Pattern,
        expr_ty: &Type,
        span: &Span,
    ) {
        if self.speculating {
            return;
        }
        let Pattern::Literal(lit) = pattern else {
            return;
        };
        let Expr::Number(n) = &**lit else {
            return;
        };
        let elem = match expr_ty {
            Type::Scalar(e) => e,
            _ => return,
        };
        if elem.accepts_integer_literal(n.value.as_ref()) == Some(false) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3019,
                format!(
                    "match arm literal '{}' is not representable in the scrutinee's type '{}', \
                     so the arm can never be selected",
                    n.value, elem
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
    }

    /// Whether `expr` is a field of a variable, as `h.e` or `h.a.e`.
    fn is_a_field_of_a_variable(expr: &Expr) -> bool {
        match expr {
            Expr::MemberAccess(m) => {
                matches!(*m.base, Expr::Identifier(_)) || Self::is_a_field_of_a_variable(&m.base)
            }
            _ => false,
        }
    }

    /// Whether `pattern`, matched against a value of type `ty`, takes a part that has to move:
    /// it binds a name to something linear that is not `Copy`, or to a `&mut`, which a copy
    /// would duplicate. The names get their types as in `bind_pattern_variables`.
    fn pattern_moves(&mut self, pattern: &Pattern, ty: &Type) -> bool {
        match pattern {
            Pattern::Identifier(_, _) => {
                ty.is_linear() && !self.is_copy(ty)
                    || matches!(ty, Type::Borrow { is_mut: true, .. })
            }
            Pattern::Tuple(parts) => parts.iter().enumerate().any(|(i, part)| {
                ty.tuple_element_binding_type(i, self.scopes.len())
                    .is_some_and(|part_ty| self.pattern_moves(part, &part_ty))
            }),
            Pattern::EnumVariant {
                enum_name,
                variant_name: variant,
                payload: Some(parts),
                ..
            } => self
                .payload_types(enum_name, variant, ty)
                .is_some_and(|types| {
                    parts
                        .iter()
                        .zip(&types)
                        .any(|(p, t)| self.pattern_moves(p, t))
                }),
            Pattern::Wildcard
            | Pattern::Literal(_)
            | Pattern::EnumVariant { payload: None, .. } => false,
        }
    }

    /// The variables of `pattern`, just bound by a `match` on a reference, are parts of a value
    /// that someone else owns.
    fn mark_bound_behind_ref(&mut self, pattern: &Pattern) {
        let mut bound = Vec::new();
        pattern_binders(pattern, &mut bound);
        for binder in &bound {
            let local = binder
                .local
                .expect("the numbering pass gives each binder an ID");
            if !self.borrow.bound_behind_ref.contains(&local) {
                Rc::make_mut(&mut self.borrow.bound_behind_ref).insert(local);
            }
        }
    }

    /// E4008 when `place` is, or is part of, a variable that a `match` on a reference bound.
    /// `root` is the use of that variable. The value stays with its owner, which drops it.
    /// Answers whether it refused.
    pub(crate) fn refuse_move_behind_ref(
        &mut self,
        root: &IdentifierExpr,
        place: &str,
        span: &Span,
    ) -> bool {
        if self.speculating || !self.is_bound_behind_ref(root) {
            return false;
        }
        let root = root.name.as_ref();
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E4008,
            format!(
                "`{place}` cannot be moved out: `{root}` is part of a value behind a reference, and \
                 the reference does not own that value. Borrow it (`&{place}`) or clone it"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
        true
    }

    /// An arm of `match scrutinee` took its value: the variable is moved, and what a
    /// reference points at cannot be.
    fn match_moves(&mut self, scrutinee: &Expr) {
        match scrutinee {
            Expr::Identifier(id) => self.consume_use(id),
            Expr::Dereference(d) => {
                let inner = self.check_expr_type_flag(&mut (*d.expr).clone(), false);
                if let Type::Borrow { inner, .. } = inner {
                    if !self.is_copy(&inner) {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4008,
                            format!(
                                "this moves a value of type `{inner}` out from behind a \
                                 reference, which does not own it; copy or clone it instead"
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&d.span)),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    /// E3050: a payload pattern that requires an inner test. Tuple bindings need only the
    /// outer variant test, but `Val(3)` must not be taken for every `Val`.
    fn refuse_payload_subpattern(&mut self, pattern: &Pattern, span: &Span) {
        let Pattern::EnumVariant {
            variant_name: variant,
            payload: Some(parts),
            ..
        } = pattern
        else {
            return;
        };
        let refutable = parts.iter().any(|p| !p.is_binding_pattern());
        if refutable && !self.speculating {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3050,
                format!(
                    "a payload pattern of `{variant}` can hold only names, `_` and tuples of these. \
                     The compiler does not test a value or a variant inside a payload. \
                     Bind the payload to a name and test it in the arm"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
    }

    /// A variant pattern must name the matched value's enum and one of its variants. An arm
    /// is chosen by its variant name alone, so `Other::Red` was taken for a `Color::Red`.
    fn check_variant_pattern(&mut self, pattern: &Pattern, expr_ty: &Type, span: &Span) {
        let Pattern::EnumVariant {
            enum_name,
            type_args,
            variant_name: variant,
            payload,
        } = pattern
        else {
            return;
        };
        assert!(
            !enum_name.contains('<'),
            "the pattern `{enum_name}::{variant}` has its type arguments in its name"
        );
        if self.speculating {
            return;
        }
        let at = Some(crate::diagnostic::SourceSpan::from_ast_span(span));
        let base = |name: &str| -> crate::symbol::Symbol {
            name.find('<').map_or(name, |i| &name[..i]).into()
        };
        let pattern_enum = enum_name.clone();
        let Some(decl) = self.env.enums.get(pattern_enum.as_ref()) else {
            let poisoned = self.worker.global.registry.poisoned_reason(&pattern_enum)
                == Some(crate::registry::PoisonKind::EnumVariant);
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E2003,
                if poisoned {
                    crate::registry::ambiguous_import_message("Enum", &pattern_enum)
                } else {
                    let written = match type_args.as_deref() {
                        Some(args) if !args.is_empty() => Type::GenericInstance(
                            Box::new(Type::Struct(enum_name.clone(), None)),
                            args.to_vec(),
                        )
                        .to_string(),
                        _ => enum_name.to_string(),
                    };
                    format!("Unknown enum {written}")
                },
                at,
            );
            return;
        };
        let Some((_, fields)) = decl.variants.iter().find(|v| v.0 == *variant) else {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E2004,
                format!("Enum {} does not have variant {}", pattern_enum, variant),
                at,
            );
            return;
        };
        let mut matched = expr_ty;
        while let Type::Borrow { inner, .. } = matched {
            matched = inner;
        }
        // A number has no variants. So this arm is not a case that the coverage check counts.
        if let Type::Scalar(_) = matched {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3051,
                format!(
                    "this pattern is a variant of `{pattern_enum}`, but the value matched has \
                     the type `{expr_ty}`"
                ),
                at,
            );
            return;
        }
        let matched_enum = match matched {
            Type::Enum(n, _) | Type::Struct(n, _) => base(n),
            Type::GenericInstance(inner, _) => match &**inner {
                Type::Enum(n, _) | Type::Struct(n, _) => base(n),
                _ => return,
            },
            _ => return,
        };
        if matched_enum != pattern_enum && self.env.enums.contains_key(matched_enum.as_ref()) {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3051,
                format!(
                    "this pattern is a variant of `{pattern_enum}`, but the value matched is a \
                     `{matched_enum}`; write `{matched_enum}::{variant}`"
                ),
                at,
            );
            return;
        }
        // A bare variant ignores its entire payload. A written list must account for every
        // field. A single `void` field can also be written as `()`, as in the constructor.
        if let Some(parts) = payload {
            let expected = fields.as_ref().map_or(0, Vec::len);
            let given = parts.len();
            let omitted_void = given == 0
                && expected == 1
                && self
                    .payload_types(enum_name, variant, matched)
                    .is_some_and(|types| types.first().is_some_and(crate::syntax::is_void_ty));
            if given != expected && !omitted_void {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3009,
                    format!(
                        "this pattern has {given} payload patterns, but `{pattern_enum}::{variant}` has {expected}"
                    ),
                    at,
                );
            }
        }
    }

    /// Refuse `true` or `false` in a `match` on a value that is not a `bool`, a number in a
    /// `match` on a `bool`, and a float in a `match` on an integer. The arm would compare values
    /// of two types.
    fn check_literal_pattern_kind(&mut self, pattern: &Pattern, expr_ty: &Type, span: &Span) {
        let Pattern::Literal(lit) = pattern else {
            return;
        };
        if self.speculating || matches!(expr_ty, Type::Unknown | Type::Generic(..)) {
            return;
        }
        let is_bool = *expr_ty == Type::Scalar(ElementType::Bool);
        let is_integer = !is_bool && matches!(expr_ty, Type::Scalar(e) if e.int_bits().is_some());
        let message = match (bool_literal(lit), &**lit) {
            (Some(b), _) if !is_bool => {
                format!("`{b}` is a `bool`, but the value matched has the type `{expr_ty}`")
            }
            (None, Expr::Number(n)) if is_bool => format!(
                "`{}` is a number, but the value matched is a `bool`; write `true` or `false`",
                n.value
            ),
            (None, Expr::Number(n))
                if is_integer && crate::syntax::types::is_float_literal_spelling(&n.value) =>
            {
                format!(
                    "`{}` is a float, but the value matched has the type `{expr_ty}`",
                    n.value
                )
            }
            _ => return,
        };
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E3051,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
        );
    }

    fn branch_reads_or_exits(stmts: &[Statement], var: &crate::hir::env::Holder) -> bool {
        let mut uses = std::collections::HashSet::new();
        Self::extract_uses_block(stmts, None, &mut uses);
        if uses.iter().any(|u| var.may_be_used_as(&u.name, u.local)) {
            return true;
        }
        fn has_loop_exit(stmts: &[Statement]) -> bool {
            for stmt in stmts {
                match stmt {
                    Statement::Break(_) | Statement::Continue(_) => return true,
                    Statement::ForLoop(l) if has_loop_exit(&l.body) => return true,
                    Statement::Loop(l) if has_loop_exit(&l.body) => return true,
                    _ => {}
                }
            }
            let mut found = false;
            crate::syntax::visit_exprs(stmts, &mut |e| match e {
                Expr::If(i) => {
                    found |= has_loop_exit(&i.then_block)
                        || i.else_block.as_deref().is_some_and(has_loop_exit);
                }
                Expr::Match(m) => {
                    found |= m.arms.iter().any(|a| has_loop_exit(&a.body));
                }
                Expr::UnsafeBlock(u) => found |= has_loop_exit(&u.stmts),
                Expr::TaskBlock(t) => found |= has_loop_exit(&t.stmts),
                _ => {}
            });
            found
        }
        has_loop_exit(stmts)
    }

    /// The names of `pattern`, in a `match` on the reference `scrutinee`, are references into
    /// the same value. So each one holds what `scrutinee` holds, as after `let x = scrutinee`.
    /// `provenance` and `store_target` are those of `scrutinee`, found before the arm's names
    /// hide a variable of the same name.
    fn hold_what_the_matched_reference_holds(
        &mut self,
        pattern: &Pattern,
        scrutinee: &Expr,
        scrutinee_borrows: &[(
            crate::hir::borrow_cx::BorrowedVar,
            crate::hir::env::BorrowRecord,
        )],
        provenance: Option<crate::hir::env::RefProvenance>,
        store_target: Option<crate::hir::env::RefProvenance>,
    ) {
        if self.speculating {
            return;
        }
        let mut bound = Vec::new();
        pattern_binders(pattern, &mut bound);
        let depth = self.scopes.len();
        let root = crate::hir::places::root_use_through(scrutinee).map(|(r, _)| r.clone());
        for binder in bound {
            let binder_local = binder.local;
            let name = binder.name;
            let holder = crate::hir::env::Holder {
                name: name.to_string(),
                local: binder_local,
            };
            if let Some(from) = &root {
                let source = self.holder_of_use(from);
                self.copy_borrows_through_tracked(&source, &holder, depth);
                self.reborrow_mut_variable(from, &holder, None);
            }
            for (base, record) in scrutinee_borrows {
                // `&r.f` with `r` a reference points where `r` points, which the copy above gives.
                let through_a_reference = !crate::hir::places::is_whole(&record.path)
                    && self.is_reference_variable(&base.name);
                if base.name != name && !through_a_reference {
                    self.borrow.record(
                        base,
                        crate::hir::env::BorrowRecord {
                            borrower: Some(holder.clone()),
                            scope_depth: depth,
                            carried_from: None,
                            ..record.clone()
                        },
                    );
                }
            }
            let local = binder
                .local
                .expect("the numbering pass gives each binder an ID");
            self.set_ref_provenance_of(local, provenance);
            self.set_store_target_of(local, store_target);
        }
    }

    fn hold_what_the_matched_value_holds(
        &mut self,
        pattern: &Pattern,
        scrutinee: &Expr,
        scrutinee_borrows: &[(
            crate::hir::borrow_cx::BorrowedVar,
            crate::hir::env::BorrowRecord,
        )],
    ) {
        if self.speculating {
            return;
        }
        let mut bound = Vec::new();
        pattern_binders(pattern, &mut bound);
        let depth = self.scopes.len();
        let mut sources = Self::value_variables(scrutinee);
        if let Some((root, _)) = crate::hir::places::root_use_through(scrutinee) {
            if !sources
                .iter()
                .any(|s| s.name == root.name && s.local == root.local)
            {
                sources.push(root.clone());
            }
        }
        for binder in bound {
            let Some(ty) = self.lookup_local(&binder).map(|(t, _)| t.clone()) else {
                continue;
            };
            let binder_local = binder.local;
            let name = binder.name;
            if !self.type_can_hold_reference(&ty)
                && !self.holds_a_tensor(&ty, &mut std::collections::HashSet::new(), 0)
            {
                continue;
            }
            let holder = crate::hir::env::Holder {
                name: name.to_string(),
                local: binder_local,
            };
            for from in &sources {
                let source = self.holder_of_use(from);
                if source != holder {
                    self.copy_borrows_through_tracked(&source, &holder, depth);
                    if matches!(ty, Type::Borrow { is_mut: true, .. }) {
                        self.reborrow_mut_variable(from, &holder, Some(&ty));
                    }
                }
            }
            for (base, record) in scrutinee_borrows {
                // `&r.f` with `r` a reference points where `r` points, which the copy above gives.
                let through_a_reference = !crate::hir::places::is_whole(&record.path)
                    && self.is_reference_variable(&base.name);
                if base.name != name && !through_a_reference {
                    self.borrow.record(
                        base,
                        crate::hir::env::BorrowRecord {
                            borrower: Some(holder.clone()),
                            scope_depth: depth,
                            carried_from: None,
                            ..record.clone()
                        },
                    );
                }
            }
        }
    }

    pub(crate) fn bind_pattern_variables(&mut self, pattern: &mut Pattern, expr_ty: &Type) {
        match pattern {
            Pattern::Identifier(name, local) => {
                // As for a `let`: the borrows of an older variable of this name wait.
                self.shadow_borrows(name);
                let local = self.local_of_binder(local, name, crate::syntax::LocalKind::Pattern);
                self.insert_local(name.to_string(), expr_ty.clone(), local);
            }
            Pattern::Tuple(parts) => {
                for (i, part) in parts.iter_mut().enumerate() {
                    let ty = expr_ty
                        .tuple_element_binding_type(i, self.scopes.len())
                        .unwrap_or(Type::Unknown);
                    self.bind_pattern_variables(part, &ty);
                }
            }
            Pattern::EnumVariant {
                enum_name,
                variant_name,
                payload: Some(payloads),
                ..
            } => {
                if self.env.enums.contains_key(enum_name.as_ref()) {
                    // Even a refused payload pattern has its names bound, so E3050 does not
                    // cause further errors about undefined names.
                    let Some(types) = self.payload_types(enum_name, variant_name, expr_ty) else {
                        return;
                    };
                    for (i, p) in payloads.iter_mut().enumerate() {
                        let p_ty = self.pattern_part_type(
                            expr_ty,
                            types.get(i).cloned().unwrap_or(Type::Unknown),
                        );
                        self.bind_pattern_variables(p, &p_ty);
                    }
                } else {
                    for p in payloads {
                        self.bind_pattern_variables(p, &Type::Unknown);
                    }
                }
            }
            Pattern::Wildcard
            | Pattern::Literal(_)
            | Pattern::EnumVariant { payload: None, .. } => {}
        }
    }

    /// Through a reference, a pattern binds references to the parts, with the same access.
    fn pattern_part_type(&self, parent: &Type, part: Type) -> Type {
        match parent {
            Type::Borrow {
                mem_space,
                is_mut,
                region_id,
                ..
            } => Type::Borrow {
                inner: Box::new(part),
                mem_space: mem_space.clone(),
                is_mut: *is_mut,
                region_id: (*region_id).max(self.scopes.len()),
            },
            _ => part,
        }
    }

    /// Validate tuples at every payload position before binding their names. Refutable inner
    /// patterns are still refused separately by E3050.
    fn check_tuple_patterns(&mut self, pattern: &Pattern, ty: &Type, span: &Span) {
        match pattern {
            Pattern::Tuple(parts) => {
                let types = ty.tuple_elements();
                if !self.speculating && *ty.behind_refs() != Type::Unknown {
                    let message = match types {
                        None => Some(format!(
                            "a tuple pattern cannot match a value of type `{ty}`"
                        )),
                        Some(types) if types.len() != parts.len() => Some(format!(
                            "this tuple pattern has {} elements, but the value has {}",
                            parts.len(),
                            types.len()
                        )),
                        _ => None,
                    };
                    if let Some(message) = message {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3051,
                            message,
                            Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                        );
                    }
                }
                for (i, part) in parts.iter().enumerate() {
                    let part_ty = ty
                        .tuple_element_binding_type(i, self.scopes.len())
                        .unwrap_or(Type::Unknown);
                    self.check_tuple_patterns(part, &part_ty, span);
                }
            }
            Pattern::EnumVariant {
                enum_name,
                variant_name,
                payload: Some(parts),
                ..
            } => {
                let types = self.payload_types(enum_name, variant_name, ty);
                for (i, part) in parts.iter().enumerate() {
                    let part_ty = types
                        .as_ref()
                        .and_then(|types| types.get(i))
                        .cloned()
                        .unwrap_or(Type::Unknown);
                    let part_ty = self.pattern_part_type(ty, part_ty);
                    self.check_tuple_patterns(part, &part_ty, span);
                }
            }
            Pattern::Wildcard
            | Pattern::Identifier(..)
            | Pattern::Literal(_)
            | Pattern::EnumVariant { payload: None, .. } => {}
        }
    }

    /// The type of each part of the payload of `enum_name::variant_name`, in a value of type
    /// `expr_ty`. `None` when the enum or the variant is unknown, or the variant has no payload.
    fn payload_types(
        &self,
        enum_name: &crate::symbol::Symbol,
        variant_name: &crate::symbol::Symbol,
        expr_ty: &Type,
    ) -> Option<Vec<Type>> {
        let enum_decl = self.env.enums.get(enum_name.as_ref())?;
        let variant = enum_decl.variants.iter().find(|v| v.0 == *variant_name)?;
        let mut mapping = std::collections::HashMap::new();
        let matched = match expr_ty {
            Type::Borrow { inner, .. } => inner,
            other => other,
        };
        if let Type::GenericInstance(_, args) = matched {
            for (param, arg) in enum_decl.generics.iter().zip(args) {
                mapping.insert(param.name().into(), arg.clone());
            }
        }
        let types = variant.1.as_ref()?;
        // An earlier error, such as the use of a moved variable, made the matched type
        // unknown. The payload is then unknown too, not the enum's own `T`.
        if *matched == Type::Unknown {
            return Some(vec![Type::Unknown; types.len()]);
        }
        Some(types.iter().map(|t| t.substitute(&mapping)).collect())
    }

    /// An arm that takes its value owns all of it, also the parts that its pattern does not
    /// name: a `_`, or the payload of `One::It` written with no `(..)`. Each such part that
    /// needs a drop gets a hidden name, so that the arm drops it with its other names.
    fn name_the_parts_to_drop(&mut self, pattern: &mut Pattern, expr_ty: &Type) {
        match pattern {
            Pattern::Wildcard if !self.drops_glue(expr_ty).is_empty() => {
                let name = self.drops_fresh("rest");
                *pattern = Pattern::Identifier(name.into(), None);
                self.bind_pattern_variables(pattern, expr_ty);
            }
            // A tuple reached through a borrow still belongs to its original owner.
            Pattern::Tuple(parts) if !matches!(expr_ty, Type::Borrow { .. }) => {
                if let Some(types) = expr_ty.tuple_elements() {
                    for (part, ty) in parts.iter_mut().zip(types) {
                        self.name_the_parts_to_drop(part, ty);
                    }
                }
            }
            Pattern::EnumVariant {
                enum_name,
                variant_name: variant,
                payload: payloads,
                ..
            } => {
                let Some(types) = self.payload_types(enum_name, variant, expr_ty) else {
                    return;
                };
                let written = payloads.is_some();
                let parts = payloads.get_or_insert_with(|| vec![Pattern::Wildcard; types.len()]);
                for (part, ty) in parts.iter_mut().zip(&types) {
                    self.name_the_parts_to_drop(part, ty);
                }
                if !written && parts.iter().all(|p| matches!(p, Pattern::Wildcard)) {
                    *payloads = None;
                }
            }
            Pattern::Wildcard
            | Pattern::Tuple(_)
            | Pattern::Identifier(..)
            | Pattern::Literal(_) => {}
        }
    }

    /// A `match` with string literal arms as a chain of `if`s, since each arm compares the
    /// text with `==`. `match s { "a" => A, _ => B }` is `if s == "a" { A } else { B }`. A subject
    /// that is not a variable is bound to one first, by a match arm that only binds it, so it
    /// runs once. That variable gets a new ID, and a name that no program can write. `None` for
    /// any other `match`.
    fn string_match_as_ifs(&mut self, expr: &Expr) -> Option<Expr> {
        let Expr::Match(MatchExpr {
            expr: subject,
            arms,
            span,
            ..
        }) = expr
        else {
            return None;
        };
        let span = *span;
        if !arms
            .iter()
            .any(|arm| crate::syntax::is_string_pattern(&arm.pattern))
            || !arms.iter().all(|arm| {
                crate::syntax::is_string_pattern(&arm.pattern)
                    || matches!(arm.pattern, Pattern::Wildcard | Pattern::Identifier(_, _))
            })
        {
            return None;
        }
        // A first arm of `_` or a name is the only arm that can run.
        if !crate::syntax::is_string_pattern(&arms[0].pattern) {
            return Some(Expr::Match(MatchExpr::new(
                subject.clone(),
                vec![arms[0].clone()],
                span,
            )));
        }
        let (name, local): (crate::symbol::Symbol, _) = match &**subject {
            Expr::Identifier(id) => (id.name.clone(), id.local),
            _ => {
                let local = self.new_local("$match_subject", crate::syntax::LocalKind::Pattern);
                ("$match_subject".into(), Some(local))
            }
        };
        let value = || {
            Expr::Identifier(IdentifierExpr {
                local,
                name: name.clone(),
                span,
            })
        };
        // From the last arm to the first: each arm is an `if` whose `else` is the arms after it.
        let mut rest: Option<Vec<Statement>> = None;
        for arm in arms.iter().rev() {
            rest = Some(match &arm.pattern {
                Pattern::Wildcard => arm.body.clone(),
                Pattern::Identifier(bound, local) => {
                    let mut bind = crate::syntax::LetDeclStmt::new(
                        bound.to_string(),
                        false,
                        None,
                        value(),
                        span,
                    );
                    // The name of the arm is now this `let`.
                    bind.local = *local;
                    let mut body = vec![Statement::LetDecl(bind)];
                    body.extend(arm.body.iter().cloned());
                    body
                }
                Pattern::Literal(text) => {
                    let cond = Expr::RelationalOp(crate::syntax::RelationalOpExpr::new(
                        Box::new(value()),
                        crate::syntax::RelationalOp::Eq,
                        text.clone(),
                        span,
                    ));
                    let chain = IfExpr::new(false, Box::new(cond), arm.body.clone(), rest, span);
                    vec![Statement::ExprStmt(crate::syntax::ExprStmtStmt::new(
                        Expr::If(chain),
                        false,
                        span,
                    ))]
                }
                Pattern::EnumVariant { .. } | Pattern::Tuple(_) => {
                    unreachable!("only string, `_` and name arms")
                }
            });
        }
        // The first arm is a string literal, so `rest` is one `if`.
        let first = match rest?.pop()? {
            Statement::ExprStmt(e) => e.expr,
            _ => return None,
        };
        if matches!(&**subject, Expr::Identifier(_)) {
            return Some(first);
        }
        let arm = crate::syntax::MatchArm {
            pattern: Pattern::Identifier(name, local),
            body: vec![Statement::ExprStmt(crate::syntax::ExprStmtStmt::new(
                first, false, span,
            ))],
            span: Span::default(),
        };
        Some(Expr::Match(MatchExpr::new(
            subject.clone(),
            vec![arm],
            span,
        )))
    }

    pub(crate) fn check_match_expr(&mut self, expr: &mut Expr, consume: bool) -> Type {
        if let Some(chain) = self.string_match_as_ifs(expr) {
            *expr = chain;
            return self.check_expr_type_flag(expr, consume);
        }
        let unused = std::mem::replace(&mut self.value_unused, false);
        match expr {
            Expr::Match(MatchExpr {
                expr: match_expr,
                arms,
                span: match_span,
                binds_references,
            }) => {
                // Matching a variable, or what a reference points at, reads it: only an arm
                // that binds a value which has to move moves it (below). Any other scrutinee
                // is a value the match takes.
                let overwritten = self.borrow.overwritten_on_branch.take();
                let place = matches!(**match_expr, Expr::Identifier(_) | Expr::Dereference(_));
                let mut arm_uses = std::collections::HashSet::new();
                for arm in arms.iter() {
                    let mut uses = std::collections::HashSet::new();
                    Self::extract_uses_block(&arm.body, None, &mut uses);
                    let mut bound = Vec::new();
                    pattern_names(&arm.pattern, &mut bound);
                    uses.retain(|u| !bound.contains(&u.name));
                    arm_uses.extend(uses);
                }
                let target = std::mem::replace(
                    &mut self.current_assignment_target,
                    crate::hir::env::AssignmentTarget::Scrutinee(self.scopes.len()),
                );
                let borrows_before_scrutinee = self.borrow.snapshot();
                // `match h.e { E::M(_) => .. }` binds no name, so it only reads the field.
                let binds_nothing = Self::is_a_field_of_a_variable(match_expr)
                    && arms.iter().all(|arm| {
                        let mut bound = Vec::new();
                        pattern_names(&arm.pattern, &mut bound);
                        bound.is_empty()
                    });
                let outer_binds_nothing =
                    std::mem::replace(&mut self.borrow.scrutinee_binds_nothing, binds_nothing);
                let expr_ty = self.check_head_of_branches(arm_uses, |c| {
                    if place {
                        c.check_expr_type_flag(match_expr, false)
                    } else {
                        c.check_expr_type(match_expr)
                    }
                });
                self.borrow.scrutinee_binds_nothing = outer_binds_nothing;
                self.check_frame_escape_of_branch_head(match_expr);
                let from_a_raw_pointer =
                    self.may_give_a_reference_from_a_raw_pointer(match_expr, &Default::default());
                let scrutinee_borrows: Vec<_> = if self.speculating {
                    Vec::new()
                } else {
                    self.borrow
                        .added_copies_since(&borrows_before_scrutinee)
                        .into_iter()
                        .filter(|(_, r)| r.borrower.is_none())
                        .collect()
                };
                if !self.speculating && !self.has_borrowing_temporary_drop(match_expr) {
                    self.end_unheld_borrows_since(&borrows_before_scrutinee);
                }
                self.current_assignment_target = target;
                // A `match` on a reference moves nothing. Its names are parts of a value that
                // someone else owns, and so are the names of a `match` on one of them.
                self.warn_wait_again_after_cancel(&expr_ty, arms);
                let behind_ref = matches!(expr_ty, Type::Borrow { .. })
                    || matches!(&**match_expr, Expr::Identifier(id)
                        if self.is_bound_behind_ref(id));
                // Only a pattern with payload names binds a part of the value.
                *binds_references = matches!(expr_ty, Type::Borrow { .. })
                    && arms.iter().any(|arm| {
                        matches!(&arm.pattern, Pattern::EnumVariant { payload: Some(parts), .. } if !parts.is_empty())
                    });
                // When only some arms move a part, the value may still be there after the
                // `match`, as after an `if` that moves it in one branch.
                let every_arm_moves = place
                    && !self.speculating
                    && arms
                        .iter()
                        .all(|arm| self.pattern_moves(&arm.pattern, &expr_ty));

                let mut match_ty: Option<Type> = None;
                let mut covered: Vec<crate::symbol::Symbol> = Vec::new();
                let mut has_wildcard = false;
                // Each arm starts from the moves made before the `match`; afterwards a
                // variable is moved if an arm that reaches the following code moved it.
                let marks_before = self.moved_snapshot();
                let borrows_before = self.borrow.snapshot();
                let mut arm_borrows = Vec::new();
                let mut joined: Option<crate::hir::borrow_cx::MovedMarks> = None;
                // Each arm starts from the facts before the `match`, and the arms join after it.
                let start = BranchStart {
                    facts: self.consteval.constraints.clone(),
                    old_value_count: self.old_values.len(),
                };
                let facts_before = start.facts.len();
                let mut ends_after = Vec::new();
                let mut every_arm_ends = !arms.is_empty();
                let values_before = self.consteval.env.clone();
                let mut values_after_arms = Vec::new();
                let pointers_before = self.pointer_facts.clone();
                let mut pointers_after: Option<crate::hir::check::pointer_facts::PointerFacts> =
                    None;
                // Arms that are only a number with no suffix, such as `_ => { 0 }`. Their number
                // takes the type of the other arms once those are known.
                let mut literal_arms = Vec::new();
                let mut literal_ty = None;
                // A `match` on an integer that the prover models: each arm knows which pattern
                // matched, and which literal patterns above it did not.
                let integer = matches!(&expr_ty, Type::Scalar(e)
                    if e.int_bits().is_some() && *e != ElementType::Bool);
                // The value reads its names before an arm declares its own.
                let matched_number = integer
                    .then(|| self.with_local_ids_if_modelled(match_expr))
                    .flatten();
                let mut literals_above: Vec<Expr> = Vec::new();
                // The first arm that can end because a `match` in it has no arm for some values.
                let mut arm_that_can_end: Option<Span> = None;
                // The arms that can end with no value and no `return`.
                let mut arms_that_can_end: Vec<Span> = Vec::new();
                let uncertain = (arms.len() > 1) as u32;
                let mut prev_arm_ended_early = false;
                let mut arm_tail = crate::hir::check::views::ExprTailSummary::default();
                if !arms.is_empty() {
                    self.record_loop_branch_start();
                }
                let (scrutinee_provenance, scrutinee_store_target) =
                    if *binds_references && !self.speculating {
                        (
                            self.ref_provenance_of(match_expr),
                            self.store_target_of(match_expr),
                        )
                    } else {
                        (None, None)
                    };
                let mut value_parts = Vec::new();
                for (i, arm) in arms.iter_mut().enumerate() {
                    let literal_arm = self.expected_type.is_none()
                        && unsuffixed_number_tail(&mut arm.body).is_some_and(|n| n.ty.is_none());
                    self.consteval.env = values_before.clone();
                    self.pointer_facts = pointers_before.clone();
                    // An arm renames the facts from before the `match` in place, so each arm
                    // starts from a copy of them.
                    self.consteval.constraints = start.facts.clone();
                    self.restore_moved(marks_before.clone());
                    if i > 0 {
                        self.record_loop_branch_next(prev_arm_ended_early);
                        let prev = self.borrow.next_branch(&borrows_before);
                        if !prev_arm_ended_early {
                            arm_borrows.push(prev);
                        }
                    }
                    match &arm.pattern {
                        Pattern::Wildcard | Pattern::Identifier(_, _) => has_wildcard = true,
                        Pattern::EnumVariant {
                            variant_name: variant,
                            ..
                        } => covered.push(variant.clone()),
                        Pattern::Literal(lit) => covered.extend(bool_literal(lit)),
                        Pattern::Tuple(_) => {}
                    }
                    // `_ => {}` and an empty arm for an enum variant or a `bool` are there to make
                    // the match cover every case, so they stay quiet. Every arm the compiler
                    // writes is one of them.
                    if arm.body.is_empty()
                        && !matches!(arm.pattern, Pattern::Wildcard | Pattern::EnumVariant { .. })
                        && !matches!(&arm.pattern, Pattern::Literal(l) if bool_literal(l).is_some())
                        && !self.speculating
                    {
                        self.errors.warn(
                            crate::diagnostic::DiagnosticCode::W1008,
                            "this match arm's body is empty, so this case does nothing",
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&arm.span)),
                        );
                    }
                    self.refuse_payload_subpattern(&arm.pattern, &arm.span);
                    self.check_variant_pattern(&arm.pattern, &expr_ty, &arm.span);
                    self.check_literal_pattern_kind(&arm.pattern, &expr_ty, &arm.span);
                    self.check_tuple_patterns(&arm.pattern, &expr_ty, &arm.span);
                    self.pointer_branches
                        .push(Self::pointer_arm_name(&arm.pattern));
                    self.push_scope();
                    self.check_literal_pattern_range(&arm.pattern, &expr_ty, &arm.span);
                    self.bind_pattern_variables(&mut arm.pattern, &expr_ty);
                    let mut takes_value = !place;
                    if *binds_references {
                        self.hold_what_the_matched_reference_holds(
                            &arm.pattern,
                            match_expr,
                            &scrutinee_borrows,
                            scrutinee_provenance,
                            scrutinee_store_target,
                        );
                        takes_value = false;
                    } else if behind_ref {
                        self.mark_bound_behind_ref(&arm.pattern);
                        takes_value = false;
                    } else if place
                        && !self.speculating
                        && self.pattern_moves(&arm.pattern, &expr_ty)
                    {
                        // Moved before the arm's own names exist, which may hide it.
                        self.pop_scope();
                        if every_arm_moves {
                            self.match_moves(match_expr);
                        } else {
                            self.drops_arm_takes(|c| c.match_moves(match_expr));
                        }
                        self.push_scope();
                        self.bind_pattern_variables(&mut arm.pattern, &expr_ty);
                        // `match *p` takes nothing: through a reference the move is refused
                        // (E4008), and through a raw pointer the value stays with its owner.
                        takes_value = matches!(**match_expr, Expr::Identifier(_));
                    }
                    if from_a_raw_pointer {
                        let mut bound = Vec::new();
                        pattern_binders(&arm.pattern, &mut bound);
                        for binder in &bound {
                            let local = self.local_of_use(binder);
                            self.note_a_reference_from_a_raw_pointer(&binder.name, local, true);
                        }
                    }
                    if !*binds_references {
                        self.hold_what_the_matched_value_holds(
                            &arm.pattern,
                            match_expr,
                            &scrutinee_borrows,
                        );
                    }
                    if !self.speculating {
                        if let Some(holder) = overwritten
                            .as_ref()
                            .filter(|h| !Self::branch_reads_or_exits(&arm.body, h))
                        {
                            self.borrow.end_reassigned_borrows(holder, false);
                            self.record_loop_kill_holder(holder);
                        }
                    }
                    if takes_value && !self.speculating {
                        if self.drops_rewriting() {
                            self.name_the_parts_to_drop(&mut arm.pattern, &expr_ty);
                        }
                        let mut bound = Vec::new();
                        pattern_binders(&arm.pattern, &mut bound);
                        // Listed first, the parts with no name drop last. In Rust too, the end
                        // of a `match` drops the rest of the value that it took.
                        bound.sort_by_key(|b| !b.name.starts_with("__vx_rest_"));
                        self.drops_bind_arm(&bound);
                    }
                    if let Some(value) = &matched_number {
                        let facts = facts_of_a_pattern(value, &literals_above, &arm.pattern);
                        self.add_facts(facts);
                    }
                    if let Pattern::Literal(lit) = &arm.pattern {
                        literals_above.push((**lit).clone());
                    }

                    // The check keeps one branch of an `if comptime` and empties the other one,
                    // so this looks at the arm before the check too.
                    let ends_before_check = self.no_path_reaches_the_end(&arm.body, true);
                    let errors_before_arm = self.errors.error_count();
                    let (arm_ty, never_statement) = if !self.speculating {
                        self.value_unused = unused;
                        self.consteval.uncertain_branch_depth += uncertain;
                        let ty = self.check_expr_block(&mut arm.body, None, consume);
                        self.consteval.uncertain_branch_depth -= uncertain;
                        (ty, self.last_block_has_a_never_statement)
                    } else {
                        (Type::Struct("void".into(), None), false)
                    };
                    // An arm that has an error of its own gets no second error for its end.
                    if arm_that_can_end.is_none()
                        && self.errors.error_count() == errors_before_arm
                        && self.ends_only_past_a_match_with_no_default_arm(&arm.body)
                    {
                        arm_that_can_end = Some(arm.span);
                    }
                    if !ends_before_check
                        && !never_statement
                        && self.errors.error_count() == errors_before_arm
                        && !self.no_path_reaches_the_end(&arm.body, true)
                    {
                        arms_that_can_end.push(arm.span);
                    }
                    if !self.speculating {
                        let holds_ref = self.type_can_hold_reference(&arm_ty);
                        value_parts
                            .push(self.open_block_value_provenance(&arm.body, None, holds_ref));
                    }
                    self.capture_block_tail(&arm.body, &arm_ty, &mut arm_tail);
                    self.pop_branch_scope(&arm.body);
                    self.pointer_branches.pop();
                    prev_arm_ended_early = self.no_path_reaches_the_end(&arm.body, false);
                    every_arm_ends &= prev_arm_ended_early;
                    if !prev_arm_ended_early {
                        values_after_arms.push(self.consteval.env.clone());
                        let mut before = std::mem::take(&mut self.consteval.constraints);
                        let learned = before.split_off(facts_before);
                        ends_after.push(BranchEnd { before, learned });
                        let arm_pointers = std::mem::take(&mut self.pointer_facts);
                        pointers_after = Some(match pointers_after.take() {
                            Some(joined) => joined.join(&arm_pointers),
                            None => arm_pointers,
                        });
                    }
                    if let Some(after) = self.branch_end(&arm.body) {
                        joined = Some(match joined.take() {
                            Some(j) => Self::union_moved(j, after),
                            None => after,
                        });
                    }

                    // An arm contributes to the match's value type only if its block
                    // ends in a tail expression (a non-semicolon `ExprStmt`). Arms that
                    // end in `return`/`break`/`continue`, or in a statement like `assert`,
                    // diverge or yield unit and do not constrain the match value — this is
                    // what lets `Option::unwrap` (Some arm `return v`, None arm asserts)
                    // type-check as `-> T`. A last `match` whose arms all `return` is no value
                    // either.
                    let yields_value = crate::syntax::expr::block_gives_a_value(&arm.body);
                    if literal_arm {
                        literal_arms.push(i);
                        literal_ty.get_or_insert(arm_ty);
                    } else if yields_value && match_ty.is_none() {
                        match_ty = Some(arm_ty);
                    }
                }
                let key = Self::match_value_key(*match_span, arms);
                self.keep_block_value_provenance(key, value_parts);
                match &match_ty {
                    Some(ty) => {
                        for i in literal_arms {
                            let n = unsuffixed_number_tail(&mut arms[i].body)
                                .expect("a literal arm ends in a number");
                            if let Some(e) = crate::hir::expr::expected_numeric_elem(ty, &n.value) {
                                n.ty = Some(e);
                            }
                        }
                    }
                    None => match_ty = literal_ty,
                }
                self.restore_moved(joined.unwrap_or(marks_before));
                // The values of an enum or a `bool`. No other type has a list of its values.
                let cases = if expr_ty == Type::Scalar(ElementType::Bool) {
                    Some(vec!["true".into(), "false".into()])
                } else {
                    self.enum_variants_of(&expr_ty)
                };
                if !arms.is_empty() {
                    // One of the arms always runs: the borrows before the `match` reach the
                    // code after it only through an arm.
                    let an_arm_always_runs = has_wildcard
                        || cases
                            .as_ref()
                            .is_some_and(|all| all.iter().all(|v| covered.contains(v)));
                    self.record_loop_branch_end(prev_arm_ended_early);
                    let last = self.borrow.next_branch(&borrows_before);
                    if !prev_arm_ended_early {
                        arm_borrows.push(last);
                    }
                    if an_arm_always_runs {
                        self.borrow.restore(HashMap::new());
                    }
                }
                for arm in arm_borrows {
                    self.borrow.add_back_branch(arm);
                }
                self.record_expr_tail_summary(*match_span, arm_tail);
                // With no `_` arm, the value may match no arm at all.
                if !has_wildcard || values_after_arms.is_empty() {
                    values_after_arms.push(values_before);
                }
                self.pointer_facts = match pointers_after {
                    Some(joined) if has_wildcard => joined,
                    Some(joined) => joined.join(&pointers_before),
                    None => pointers_before,
                };
                self.consteval.env = Self::join_known_values(values_after_arms);
                // With no `_` arm, the code after the `match` can come from before it.
                if !has_wildcard {
                    ends_after.push(BranchEnd {
                        before: start.facts.clone(),
                        learned: FactList::default(),
                    });
                }
                // A value that matches no arm reaches the code after the `match`.
                if every_arm_ends && crate::syntax::arms_cover_every_value(arms) {
                    ends_after.clear();
                }
                self.consteval.constraints =
                    facts_after_branches(start, ends_after, &mut self.old_values);

                // Coverage. An enum or a `bool` can be enumerated, so a missing case is a fact
                // about the match wherever it sits: the uncovered value falls through, and if
                // every written arm returns, the function falls off its end carrying whatever
                // was in the return slot. A scrutinee that cannot be enumerated has no such
                // fact, so asking it for a wildcard stays limited to value position, where the
                // fall-through edge would otherwise have no value to carry.
                if !has_wildcard && !self.speculating {
                    let at = Some(crate::diagnostic::SourceSpan::from_ast_span(match_span));
                    match cases {
                        Some(all) => {
                            let missing: Vec<String> = all
                                .iter()
                                .filter(|v| !covered.contains(v))
                                .map(|v| v.to_string())
                                .collect();
                            if !missing.is_empty() {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3020,
                                    format!(
                                        "this `match` does not cover {}; add an arm for each, \
                                         or a `_` arm",
                                        missing.join(", ")
                                    ),
                                    at,
                                );
                            }
                        }
                        // An `Unknown` scrutinee already has its error, a use after a move
                        // say.
                        None => {
                            if match_ty.is_some() && expr_ty != Type::Unknown {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E3020,
                                    "this `match` produces a value but has no arm matching every \
                                     value; add a `_` arm so every path yields one"
                                        .to_string(),
                                    at,
                                );
                            }
                        }
                    }
                }
                // No arm gives a value, but the value of the `match` is used, as in
                // `return match ..`. The parser also writes that for a `match` at the end of
                // a function.
                if !unused && match_ty.is_none() {
                    self.refuse_a_used_match_that_can_end(
                        arms,
                        &expr_ty,
                        match_span,
                        arm_that_can_end,
                    );
                }

                // When no arm yields a value the match sits in diverging/statement
                // position (every arm returns or aborts). Type it as the expected return
                // type so an implicit `return match { ... }` type-checks; fall back to the
                // historical placeholder when there is no expected return type. A match
                // whose value nothing uses is a statement, and has no value at all.
                if unused && match_ty.is_none() {
                    return Type::Struct("void".into(), None);
                }
                // The parser writes a `match` at the end of a function as `return match ..`. A
                // `void` function reads no value, but `is_void_ty` is true for `!` too.
                let read = self.current_return_type.as_ref().is_some_and(|ty| {
                    *ty != Type::Unknown
                        && (!crate::syntax::is_void_ty(ty) || crate::syntax::is_never_ty(ty))
                });
                if match_ty.is_none() && read && !self.speculating {
                    for arm in arms_that_can_end {
                        // An arm that the compiler wrote has no place in the source.
                        let at = if arm == Span::default() {
                            *match_span
                        } else {
                            arm
                        };
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E3028,
                            "this arm can end with no value, but the code uses the value of the \
                             `match`. End the arm with a value or a `return`."
                                .to_string(),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
                        );
                    }
                }
                match_ty.unwrap_or_else(|| {
                    self.current_return_type.clone().unwrap_or(Type::Tensor(
                        ElementType::F32,
                        vec![],
                        None,
                    ))
                })
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }

    /// The end of a closure with a block body, whose `return` or written type gives `returned`:
    /// its last value, of type `ty`, must have that type, and it must not end with no value.
    fn check_closure_end(&mut self, body: &Expr, ty: &Type, returned: &Type, span: &Span) {
        if *ty == Type::Unknown || crate::syntax::is_never_ty(ty) {
            return;
        }
        // Only a block body can end in another way than its value: a `comptime` body returns.
        let Expr::UnsafeBlock(u) = body else {
            return;
        };
        if !u.closure_body {
            return;
        }
        let message = match body {
            Expr::UnsafeBlock(u) if u.ret.is_none() => {
                let functions = &self.env.functions;
                let never = |name: &str| {
                    functions
                        .get(name)
                        .is_some_and(|f| crate::syntax::is_never_ty(&f.0))
                };
                let exits = crate::syntax::block_always_exits(&u.stmts, &never);
                (!exits && !crate::syntax::types::is_void_ty(returned)).then(|| {
                    format!(
                        "this closure returns '{returned}', so its body must end with a value \
                         of that type or with a `return`"
                    )
                })
            }
            _ => (!self.is_assignable(returned, ty)).then(|| {
                format!(
                    "this closure returns '{returned}', so its last value must have that type. \
                     It gives '{ty}'"
                )
            }),
        };
        if let Some(message) = message {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3002,
                message,
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
    }

    pub(crate) fn check_closure_expr(&mut self, expr: &mut Expr, _consume: bool) -> Type {
        match expr {
            Expr::Closure(e) => {
                let struct_name = format!("Closure_{}", self.next_id);
                let func_name = format!("{}_call", struct_name);
                self.next_id += 1;

                let cloned_params = e.params.clone();
                // A `let` with a type makes the closure a value of that type, which copies.
                let typed = self.expected_type.is_some();
                // The `let` whose value this closure is. A `let` in the body changes the field.
                let in_let = (self.let_closure.take()).zip(self.current_assignment_target.holder());
                // The variable that holds the closure. A closure in another place, such as a
                // call argument, holds its borrows until the end of its statement.
                let holder = in_let.as_ref().map(|(_, closure)| closure.clone());

                let closure_depth = self.scopes.len();
                self.mono.closure_depths.push(closure_depth);
                self.mono.closure_captures_stack.push(HashMap::new());
                self.mono.closure_capture_uses.push(Vec::new());
                // What the body changes decides which captures the closure borrows `&mut`.
                let changed_outside = std::mem::take(&mut self.changed_vars);

                let old_ret = self.current_return_type.take();
                // `|x| -> T { .. }` returns `T`. Otherwise the first `return` gives the type.
                self.current_return_type = Some(e.ret_ty.clone().unwrap_or(Type::Unknown));
                // An `ensures` of the function is not about a `return` of the closure.
                let outer_ensures = std::mem::take(&mut self.consteval.current_ensures);

                self.push_scope();
                // The closure's call has its own parameters, which a returned reference may use.
                assert_eq!(
                    e.param_locals.len(),
                    cloned_params.len(),
                    "the parameters of a closure have IDs"
                );
                for (i, (name, ty)) in cloned_params.iter().enumerate() {
                    self.insert_local(name.to_string(), ty.clone(), e.param_locals[i]);
                    self.record_param(e.param_locals[i], ty.clone());
                }
                let mut b = e.body.clone();
                // A closure is a function, so its body starts a fresh compile-time context.
                // `comptime` directly inside `comptime` is the thing being refused; a lambda
                // whose body is a `comptime` block, written inside another one, is two
                // separate functions and is ordinary.
                let outer_comptime = std::mem::take(&mut self.consteval.comptime_depth);
                self.consteval.closure_body_depth += 1;
                // A `return` in the body leaves the closure, not the function around it.
                self.drops_enter_function(Vec::new(), &[]);
                // A `break` in the body needs a loop of the body.
                let outer_loops = std::mem::replace(
                    &mut self.borrow.loops_outside_the_closure,
                    self.borrow.loop_exits.len(),
                );
                let outer_loop_logs = std::mem::take(&mut self.borrow.loop_logs);
                self.traffic.closure_depth += 1;
                self.consteval.comptime_return_is_value = matches!(*b, Expr::ComptimeBlock(_));
                // The body runs when a call runs it, so it starts with no fact of its parent.
                let outer_pointers = self.pointer_facts_enter_body();
                // A borrow made in the body lasts for one call of the closure. What the closure
                // holds between calls is the borrow of its environment, made below.
                let outer_borrows = self.borrow.snapshot();
                // What the body learns, such as from an `assert`, holds only in a call.
                let outer_facts = self.consteval.constraints.len();
                let in_within = self.within_bodies.contains(&e.span);
                self.within_depth += usize::from(in_within);
                let outer_invariants = self.start_closure_invariant_proofs(&cloned_params);
                // A `return` in the body leaves the closure, and a captured variable keeps the
                // value that it had then.
                let first_block = self.borrow.block_count();
                self.borrow.closure_bodies.push(first_block);
                let expr_ret_ty = self.check_expr_type(&mut b);
                self.borrow.closure_bodies.pop();
                self.prove_invariants_at_the_end_of_a_closure(&b, &expr_ret_ty, &e.span);
                self.end_invariant_proofs(outer_invariants);
                // The body becomes a function of its own, so it reads its extents now.
                self.rewrite_extent_names_in(&mut b);
                self.within_depth -= usize::from(in_within);
                self.consteval.constraints.truncate(outer_facts);
                self.borrow.restore(outer_borrows);
                self.pointer_facts_leave_body(outer_pointers);
                self.consteval.comptime_return_is_value = false;
                self.traffic.closure_depth -= 1;
                self.borrow.loops_outside_the_closure = outer_loops;
                self.borrow.loop_logs = outer_loop_logs;
                self.drops_exit_function();
                self.consteval.closure_body_depth -= 1;
                self.consteval.comptime_depth = outer_comptime;

                self.consteval.current_ensures = outer_ensures;
                let mut ret_ty = expr_ret_ty;
                if let Some(returned) = self
                    .current_return_type
                    .clone()
                    .filter(|t| *t != Type::Unknown)
                {
                    self.check_closure_end(&b, &ret_ty, &returned, &e.span);
                    ret_ty = returned;
                }
                if !self.speculating
                    && self.type_can_hold_reference(&ret_ty)
                    && matches!(
                        self.ref_provenance_of(&b),
                        Some(crate::hir::env::RefProvenance::Local(d)) if d >= closure_depth
                    )
                {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E4005,
                        "this closure returns a value that points into the closure's own call: \
                         at a parameter, or at the copy the closure keeps of a variable it uses. \
                         That copy is gone once the call returns. Return the value itself, or a \
                         reference made outside the closure"
                            .to_string(),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&e.span)),
                    );
                }
                self.pop_scope();
                self.current_return_type = old_ret;

                let captured_vars_map = self.mono.closure_captures_stack.pop().unwrap_or_default();
                let capture_uses = self.mono.closure_capture_uses.pop().unwrap_or_default();
                self.mono.closure_depths.pop();
                let changed_in_body = std::mem::replace(&mut self.changed_vars, changed_outside);
                self.changed_vars.extend(changed_in_body.iter().cloned());

                let mut captured_vars: Vec<(crate::symbol::Symbol, Type)> = Vec::new();
                let mut capture_local = HashMap::new();
                for (local, (name, ty)) in captured_vars_map {
                    // The environment of the closure has a field for each capture, by its name.
                    let earlier = capture_local.insert(name.clone(), local);
                    assert!(
                        earlier.is_none(),
                        "two variables that a closure captures have the name `{name}`"
                    );
                    captured_vars.push((name, ty));
                }
                captured_vars.sort_by(|a, b| a.0.cmp(&b.0)); // Stable layout
                                                             // A use of the capture `name` where the closure is written.
                let closure_span = e.span;
                let capture_at = |name: &crate::symbol::Symbol| IdentifierExpr {
                    local: Some(capture_local[name]),
                    name: name.clone(),
                    span: closure_span,
                };
                self.check_captures_not_broadcasts(&captured_vars, &capture_uses, &b, &e.span);
                // The captures that the body changes. A variable that the body declares is
                // another local, also when it has the name of a capture.
                let changed_captures: std::collections::HashSet<crate::symbol::Symbol> =
                    (captured_vars.iter())
                        .filter(|(name, _)| changed_in_body.contains(&capture_local[name]))
                        .map(|(name, _)| name.clone())
                        .collect();

                // A body that moves a capture can run only once.
                let moved_capture = captured_vars
                    .iter()
                    .find(|(name, _)| self.is_moved_use(&capture_at(name)))
                    .map(|(name, _)| name.clone());
                if let Some(moved) = &moved_capture {
                    self.mono
                        .closures_that_run_once
                        .insert(struct_name.clone().into(), moved.clone());
                    // `std::sync::within` calls its body once.
                    if !self.speculating && (in_let.is_none() || typed) && !in_within {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E4017,
                            format!(
                                "this closure moves `{moved}`, a value that it captures, so it \
                                 can run only once. Write it in a `let` with no type, and call \
                                 it there"
                            ),
                            Some(crate::diagnostic::SourceSpan::from_ast_span(&e.span)),
                        );
                    }
                }

                // How the closure takes each capture: by value, or through `&` or `&mut` (C1 in
                // docs/discussions/closures_that_change_captured_locals.md).
                let borrows: HashMap<crate::symbol::Symbol, bool> = captured_vars
                    .iter()
                    .filter_map(|(name, ty)| {
                        if self.is_moved_use(&capture_at(name)) {
                            None
                        } else if changed_captures.contains(name) {
                            Some((name.clone(), true))
                        } else if matches!(ty, Type::Tensor(..))
                            || (is_struct_like(ty) && !self.is_copy(ty))
                        {
                            Some((name.clone(), false))
                        } else {
                            None
                        }
                    })
                    .collect();
                if let Some((changed, _)) = captured_vars
                    .iter()
                    .find(|(name, _)| changed_captures.contains(name))
                {
                    self.mono
                        .closures_that_change_captures
                        .insert(struct_name.clone().into(), changed.clone());
                }

                if !self.speculating {
                    // A closure whose body moves a capture takes it, so the code around the
                    // closure must not drop it too. The move in the body stopped at the body.
                    for (name, ty) in &captured_vars {
                        if !matches!(ty, Type::Tensor(..)) && self.is_moved_use(&capture_at(name)) {
                            self.drops_note_move_of(name.as_ref(), capture_local[name], false);
                        }
                    }
                    // A tensor that the body moves goes into the closure.
                    for (name, ty) in &captured_vars {
                        if matches!(ty, Type::Tensor(_, _, _))
                            && !borrows.contains_key(name)
                            && (self.is_copy(ty)
                                || !self.refuse_move_behind_ref(&capture_at(name), name, &e.span))
                        {
                            self.consume_use(&capture_at(name));
                        }
                    }
                    let copied: Vec<crate::syntax::LocalId> = captured_vars
                        .iter()
                        .filter(|(name, ty)| {
                            !borrows.contains_key(name)
                                && !matches!(ty, Type::Struct(_, _) | Type::Tensor(_, _, _))
                        })
                        .map(|(name, _)| capture_local[name])
                        .collect();
                    if let Some((at, closure)) = in_let {
                        self.note_closure_copies(closure, &copied, &at);
                    }
                }

                // The field of a borrowed capture holds the reference.
                let env_fields: Vec<(crate::symbol::Symbol, Type)> = captured_vars
                    .iter()
                    .map(|(name, ty)| match borrows.get(name) {
                        Some(&is_mut) => (
                            name.clone(),
                            Type::Borrow {
                                inner: Box::new(ty.clone()),
                                mem_space: None,
                                is_mut,
                                region_id: 0,
                            },
                        ),
                        None => (name.clone(), ty.clone()),
                    })
                    .collect();
                // Each use of a borrowed capture in the body reads through the reference. A field
                // access or a method call reads through a reference by itself, as on `self`.
                let mut through_reference: std::collections::HashSet<(
                    crate::symbol::Symbol,
                    crate::syntax::Span,
                )> = capture_uses
                    .into_iter()
                    .filter(|(name, _)| borrows.contains_key(name))
                    .collect();
                crate::syntax::visit_expr(&b, &mut |e| {
                    let base = match e {
                        Expr::MemberAccess(m) => &*m.base,
                        Expr::MethodCall(m) => &*m.base,
                        _ => return,
                    };
                    if let Expr::Identifier(id) = base {
                        through_reference.remove(&(id.name.clone(), id.span));
                    }
                });
                crate::syntax::visit_expr_mut(&mut b, &mut |use_| {
                    if let Expr::Identifier(id) = use_ {
                        if through_reference.contains(&(id.name.clone(), id.span)) {
                            let ty = captured_vars.iter().find(|(n, _)| *n == id.name);
                            *use_ = Expr::Dereference(crate::syntax::expr::DereferenceExpr {
                                expr: Box::new(Expr::Identifier(id.clone())),
                                ty: ty.map(|(_, t)| t.clone()),
                                span: id.span,
                            });
                        }
                    }
                });

                // Create StructDecl for the environment
                let struct_decl = decl::StructDecl {
                    name: struct_name.clone().into(),
                    generics: vec![],
                    field_levels: vec![decl::FieldLevel::PUBLIC; env_fields.len()],
                    fields: env_fields.clone(),
                    invariants: Vec::new(),
                    visibility: crate::gid::Visibility::Public,
                    place: Default::default(),
                    doc_comment: None,
                };
                self.mono.generated_structs.push(struct_decl);

                // Create the Function for calling the closure
                let mut env_params: Vec<(crate::symbol::Symbol, Type)> = vec![(
                    "_env".to_string().into(),
                    Type::Pointer(
                        Box::new(Type::Struct(struct_name.clone().into(), None)),
                        None,
                        true,
                    ), // &mut env
                )];

                for (name, ty) in &cloned_params {
                    env_params.push((name.clone(), ty.clone()));
                }

                let mut body_stmts = Vec::new();
                for (cap_name, cap_ty) in &env_fields {
                    let env_access = Expr::MemberAccess(MemberAccessExpr {
                        base: Box::new(Expr::Identifier(IdentifierExpr::new(
                            "_env".to_string().into(),
                            e.span,
                        ))),
                        member: cap_name.clone(),
                        struct_ty: Some(Type::Struct(struct_name.clone().into(), None)),
                        span: e.span,
                    });
                    // Only a moved capture that the body changes needs `mut`: a tensor. The
                    // others are borrowed, or copied and only read. A reference to a tensor is
                    // `mut` too, because the AST code generator reads it from the environment
                    // only into the cell of a `let mut`.
                    let tensor_reference = matches!(cap_ty, Type::Borrow { inner, .. }
                        if matches!(**inner, Type::Tensor(..)));
                    body_stmts.push(Statement::LetDecl(LetDeclStmt {
                        local: None,
                        name: cap_name.clone(),
                        is_mut: !borrows.contains_key(cap_name)
                            && (changed_captures.contains(cap_name) || tensor_reference),
                        ty_ann: Some(cap_ty.clone()),
                        expr: env_access,
                        span: e.span,
                    }));
                }

                body_stmts.push(Statement::Return(ReturnStmt {
                    expr: Some(*b),
                    span: e.span,
                }));

                let mut call_func = decl::Function {
                    locals: Vec::new(),
                    is_unsafe: false,
                    visibility: crate::gid::Visibility::Private,
                    exported: false,
                    without_invariant: false,
                    name: func_name.clone().into(),
                    generics: vec![],
                    params: env_params,
                    mut_params: Vec::new(),
                    topology: self.active_topology.clone(),
                    return_type: ret_ty.clone(),
                    requires: vec![],
                    ensures: vec![],
                    where_transfers: vec![],
                    body: body_stmts,
                    doc_comment: None,
                    span: e.span,
                    file: self.errors.file.clone(),
                    package: None,
                };
                // The body holds the IDs of the function around the closure. A parallel compile
                // does not check this function, so it gets its own IDs here.
                crate::syntax::locals::number_locals(&mut call_func);

                self.mono.functions.push((call_func, 0));

                // The environment is built where the closure is written, and the closure holds
                // the borrow of each borrowed capture from there. The body already reported each
                // conflict with a borrow made before the closure.
                let mut fields = Vec::new();
                for (cap_name, _) in &captured_vars {
                    let mut value = Expr::Identifier(capture_at(cap_name));
                    if let Some(&is_mut) = borrows.get(cap_name) {
                        value = Expr::Borrow(BorrowExpr {
                            expr: Box::new(value),
                            is_mut,
                            span: e.span,
                        });
                        if !self.speculating {
                            let base = self.borrowed_var_of_use(&capture_at(cap_name));
                            self.borrow.record(
                                &base,
                                crate::hir::env::BorrowRecord {
                                    carried_from: None,
                                    through_reference: false,
                                    is_mut,
                                    scope_depth: self.scopes.len(),
                                    borrower: holder.clone(),
                                    path: Vec::new(),
                                },
                            );
                            if is_mut {
                                self.consteval_forget(&capture_at(cap_name));
                            }
                            if holder.is_none() {
                                self.mono
                                    .closure_literal_borrows
                                    .entry(struct_name.clone().into())
                                    .or_default()
                                    .push((base, is_mut));
                            }
                        }
                    }
                    // In the body of a closure around this one, the value is a use of that
                    // closure's capture.
                    let outer = self.mono.closure_depths.last().copied();
                    let depth = (self.local_with_depth(&capture_at(cap_name))).map(|(_, _, d)| d);
                    if matches!((depth, outer), (Some(d), Some(o)) if d < o) {
                        if let Some(uses) = self.mono.closure_capture_uses.last_mut() {
                            uses.push((cap_name.clone(), e.span));
                        }
                    }
                    fields.push((cap_name.clone(), value));
                }

                *expr = Expr::StructInit(StructInitExpr {
                    name: struct_name.clone().into(),
                    type_args: Vec::new(),
                    fields,
                    type_id: None,
                    made_by_the_compiler: true,
                    span: e.span,
                });

                // Record the closure's call signature so a later `unify_types` can recover it:
                // `Struct("Closure_N")` erases the args/ret, but matching it against a
                // `ClosureK<Args.., Ret>` parameter (e.g. `.map`'s `Closure1<T, NewItem>`) needs
                // them to bind the method's generics. Keyed by the generated struct name.
                let param_tys: Vec<Type> = cloned_params.iter().map(|(_, ty)| ty.clone()).collect();
                self.mono
                    .closure_signatures
                    .insert(struct_name.clone().into(), (param_tys, ret_ty));

                Type::Struct(struct_name.into(), None)
            }
            _ => panic!("Expected IndexAccess, got {:?}", expr),
        }
    }
}

struct BranchStart {
    facts: FactList,
    old_value_count: usize,
}

/// What the prover knows where a branch reaches the code after the branches.
struct BranchEnd {
    /// The facts from before the branches, as the branch changed them.
    before: FactList,
    /// The facts that the branch learned, such as its condition.
    learned: FactList,
}

struct BranchOldValues<'a> {
    start: &'a BranchStart,
    old_values: &'a OldValues,
    firsts: Vec<HashMap<Place, Symbol>>,
    names: HashMap<Place, Symbol>,
}

struct UnifiedFact {
    fact: Expr,
    kept_by_branch: Vec<Vec<Place>>,
}

fn facts_after_branches(
    start: BranchStart,
    mut reaching: Vec<BranchEnd>,
    old_values: &mut OldValues,
) -> FactList {
    match reaching.len() {
        0 => {
            let mut facts = start.facts;
            facts.push(Fact::new(crate::hir::prover::unreachable_fact()));
            facts
        }
        1 => {
            let end = reaching.pop().expect("one branch");
            let mut facts = end.before;
            facts.extend(end.learned);
            facts
        }
        _ => join_facts_of_branches(&start, reaching, old_values),
    }
}

fn prefer_last_branch_name(firsts: &[HashMap<Place, Symbol>]) -> HashMap<Place, Symbol> {
    let mut names = HashMap::new();
    for first in firsts {
        names.extend(
            first
                .iter()
                .map(|(place, name)| (place.clone(), name.clone())),
        );
    }
    names
}

/// The name that a branch gives the value of `place` where the branch starts, from the `names` of
/// that value in the facts from before the branches, each with the fact that holds it.
///
/// The first change of `place` in the branch renames it in each fact that reads it. A write
/// `t[i] = x` or a push adds `j == i` to the facts about the other elements, and a later change of
/// `i` renames that `i` too. Such a name is a value of `i` inside the branch, and a fact can hold
/// several of them. So the name in a fact that read `place` before the branches is the value at
/// the start. Without such a fact, no fact from before the branches says what `place` was, so any
/// name will do, and the oldest one is taken.
fn value_at_branch_start(place: &Place, names: &[(usize, Symbol)], start: &BranchStart) -> Symbol {
    let (_, first) = &names[0];
    if names.iter().all(|(_, name)| name == first) {
        return first.clone();
    }
    let read_it = |k: usize| {
        let mut reads = false;
        visit_expr(&start.facts[k], &mut |e| {
            reads |= Place::of(e).as_ref() == Some(place);
        });
        reads
    };
    let age = |name: &Symbol| OldValues::index_of(name).expect("an old value");
    (names.iter())
        .min_by_key(|(k, name)| (!read_it(*k), age(name)))
        .map(|(_, name)| name.clone())
        .expect("a place with an old value has a name")
}

/// Gives each place's old value before the branches one shared `$old_N` name across all branches.
/// Picks the last branch's name so an inner `else if` chain moves its learned facts without a copy.
fn unify_branch_old_values<'a>(
    start: &'a BranchStart,
    ends: &mut [BranchEnd],
    old_values: &'a OldValues,
) -> BranchOldValues<'a> {
    let changed: Vec<Vec<usize>> = (ends.iter())
        .map(|end| end.before.changed_from(&start.facts))
        .collect();
    let mut firsts = Vec::with_capacity(ends.len());
    for (end, changed) in ends.iter().zip(&changed) {
        // Each name of the old value of a place, with the fact that holds it.
        let mut names: HashMap<Place, Vec<(usize, Symbol)>> = HashMap::new();
        for &k in changed {
            visit_new_old_values(&end.before[k], start, old_values, |place, name| {
                let names = names.entry(place).or_default();
                if !names.contains(&(k, name.clone())) {
                    names.push((k, name.clone()));
                }
            });
        }
        let first: HashMap<Place, Symbol> = (names.into_iter())
            .map(|(place, names)| {
                let name = value_at_branch_start(&place, &names, start);
                (place, name)
            })
            .collect();
        firsts.push(first);
    }
    let names = prefer_last_branch_name(&firsts);
    for ((end, first), changed) in ends.iter_mut().zip(&firsts).zip(&changed) {
        let mut renames = HashMap::new();
        for (place, old_name) in first {
            let name = &names[place];
            if name != old_name {
                assert_eq!(
                    old_values.type_of(old_name),
                    old_values.type_of(name),
                    "the old values of one place have one type"
                );
                renames.insert(old_name.clone(), ident(name));
            }
        }
        if renames.is_empty() {
            continue;
        }
        let mentions_renamed = |fact: &Expr| renames.keys().any(|name| expr_mentions(fact, name));
        for &k in changed {
            if mentions_renamed(&end.before[k]) {
                let renamed = Fact::new(substitute_names(&end.before[k], &renames));
                end.before.set(k, renamed);
            }
        }
        for k in 0..end.learned.len() {
            if mentions_renamed(&end.learned[k]) {
                let renamed = Fact::new(substitute_names(&end.learned[k], &renames));
                end.learned.set(k, renamed);
            }
        }
    }
    BranchOldValues {
        start,
        old_values,
        firsts,
        names,
    }
}

impl BranchOldValues<'_> {
    fn unify_prior_fact(
        &self,
        slot: usize,
        ends: &[BranchEnd],
        no_fact: &Expr,
    ) -> Option<UnifiedFact> {
        if ends.iter().any(|end| *end.before[slot] == *no_fact) {
            return None;
        }
        let mut places = Vec::new();
        for end in ends {
            visit_new_old_values(
                &end.before[slot],
                self.start,
                self.old_values,
                |place, _| {
                    if !places.contains(&place) {
                        places.push(place);
                    }
                },
            );
        }
        if places.is_empty() {
            return None;
        }
        fn with_names<'a>(
            e: &'a Expr,
            ps: &[Place],
            names: &HashMap<Place, Symbol>,
        ) -> std::borrow::Cow<'a, Expr> {
            let Some((first_place, rest)) = ps.split_first() else {
                return std::borrow::Cow::Borrowed(e);
            };
            let mut acc = first_place.replace_in(e, &ident(&names[first_place]));
            for p in rest {
                acc = p.replace_in(&acc, &ident(&names[p]));
            }
            std::borrow::Cow::Owned(acc)
        }
        let fact = with_names(&self.start.facts[slot], &places, &self.names).into_owned();
        let mut kept_by_branch = Vec::with_capacity(ends.len());
        for (end, first) in ends.iter().zip(&self.firsts) {
            let kept: Vec<Place> = places
                .iter()
                .filter(|p| !first.contains_key(*p))
                .cloned()
                .collect();
            if *with_names(&end.before[slot], &kept, &self.names) != fact {
                return None;
            }
            kept_by_branch.push(kept);
        }
        Some(UnifiedFact {
            fact,
            kept_by_branch,
        })
    }
}

/// Joins the prover's facts from branches that reach the code after them.
///
/// - A fact that no branch changed, or that every branch renamed to the same `$old_N`, stays as one
///   top-level fact.
/// - A fact that some branches renamed and others kept stays as one renamed fact, and each keeping
///   branch adds `place == $old_N`.
/// - When a branch ends a fact (for example through `&mut`), a fact changed in one branch keeps
///   that version at the top level and the original in other branches. A fact changed in several
///   branches moves into each branch's disjunct.
/// - Facts learned inside each branch combine into one `or` fact ("one branch or another").
/// - In that fact, a place that a branch gave a new value has a new name `$join_N`, and one more
///   fact says `place == $join_N`. A later assignment to the place renames only this short fact.
///   Without it, the assignment renamed the whole "one branch or another" fact, which is as long as
///   an `else if` chain, and each branch of a later chain kept a renamed copy.
fn join_facts_of_branches(
    start: &BranchStart,
    mut ends: Vec<BranchEnd>,
    old_values: &mut OldValues,
) -> FactList {
    assert!(
        ends.iter().all(|e| e.before.len() == start.facts.len()),
        "a branch keeps the facts before it"
    );
    let unified = unify_branch_old_values(start, &mut ends, &*old_values);

    let no_fact = crate::hir::check::raw::no_fact();
    let ended = Fact::new(no_fact.clone());
    // A fact that no branch changed stays as it was, so the join visits only the changed facts.
    let mut changed: Vec<usize> = (ends.iter())
        .flat_map(|end| end.before.changed_from(&start.facts))
        .collect();
    changed.sort_unstable();
    changed.dedup();
    let mut joined = start.facts.clone();
    let mut either: Vec<Vec<Fact>> = vec![Vec::new(); ends.len()];
    let mut kept: Vec<Vec<Place>> = vec![Vec::new(); ends.len()];
    let is_worth_keeping = |fact: &Expr| *fact != no_fact && is_a_condition(fact);
    let keep = |facts: &mut Vec<Fact>, fact: &Fact| {
        if is_worth_keeping(fact) {
            facts.push(fact.clone());
        }
    };
    for k in changed {
        let fact = &start.facts[k];
        if ends[1..].iter().all(|e| e.before[k] == ends[0].before[k]) {
            joined.set(k, ends[0].before[k].clone());
            continue;
        }
        if let Some(u) = unified.unify_prior_fact(k, &ends, &no_fact) {
            joined.set(k, Fact::new(u.fact));
            for (branch_kept, places) in kept.iter_mut().zip(u.kept_by_branch) {
                for p in places {
                    if !branch_kept.contains(&p) {
                        branch_kept.push(p);
                    }
                }
            }
            continue;
        }
        let changed_by: Vec<usize> = (0..ends.len())
            .filter(|&j| ends[j].before[k] != *fact)
            .collect();
        match changed_by[..] {
            [one] => {
                joined.set(k, ends[one].before[k].clone());
                for (j, facts) in either.iter_mut().enumerate() {
                    if j != one {
                        keep(facts, fact);
                    }
                }
            }
            _ => {
                joined.set(k, ended.clone());
                for (j, facts) in either.iter_mut().enumerate() {
                    keep(facts, &ends[j].before[k]);
                }
            }
        }
    }
    for (j, end) in ends.into_iter().enumerate() {
        for fact in end.learned {
            // A marker is a note for a later error, and the prover skips it.
            if crate::hir::stmt::read_lost_invariant(&fact).is_some() {
                joined.push(fact);
            } else if is_worth_keeping(&fact) {
                either[j].push(fact);
            }
        }
    }
    for (facts, places) in either.iter_mut().zip(kept) {
        for p in places {
            let name = &unified.names[&p];
            let place = old_values.place_of(name).clone();
            facts.push(Fact::new(equal(place, ident(name))));
        }
    }
    // The places that a branch gave a new value, by the name of their value before the branches.
    let mut changed_places: Vec<(Place, Symbol)> = unified.names.into_iter().collect();
    changed_places.sort_by(|(_, a), (_, b)| a.cmp(b));
    // A branch that knows nothing new makes "one branch or another" say nothing.
    if either.iter().all(|facts| !facts.is_empty()) {
        let mut links = Vec::new();
        for (place, before) in changed_places {
            if !either
                .iter()
                .flatten()
                .any(|fact| fact.mentions_var(&place.root))
            {
                continue;
            }
            let place_expr = old_values.place_of(&before).clone();
            // A branch that ends with an inner join of the place, as the `else` of an `else if`
            // does, has the fact `place == $join_N`. The other branches do not name `$join_N`, so
            // it can name the value after these branches too. Then a whole chain has one name.
            let inner = (either.iter().enumerate().rev()).find_map(|(j, facts)| {
                let at = facts.iter().position(|fact| {
                    is_a_link(fact, &place, |name| {
                        old_values.is_new_join_name(name, start.old_value_count)
                    })
                })?;
                Some((j, at))
            });
            let after = match inner {
                Some((j, at)) => {
                    let Expr::RelationalOp(link) = &*either[j][at] else {
                        unreachable!("a link is `place == $join_N`")
                    };
                    let after = (*link.rhs).clone();
                    if either[j].len() > 1 {
                        either[j].remove(at);
                    }
                    after
                }
                None => {
                    let ty = old_values
                        .type_of(&before)
                        .expect("an old value has a type")
                        .clone();
                    old_values.new_join_name(&ty, &place_expr)
                }
            };
            for fact in either.iter_mut().flatten() {
                if fact.mentions_var(&place.root) {
                    *fact = Fact::new(place.replace_in(fact, &after));
                }
            }
            links.push(Fact::new(equal(place_expr, after)));
        }
        let all = |facts: Vec<Fact>| {
            join_with(
                facts.into_iter().map(Fact::into_expr).collect(),
                LogicalOp::And,
            )
        };
        joined.push(Fact::new(join_with(
            either.into_iter().map(all).collect(),
            LogicalOp::Or,
        )));
        joined.extend(links);
    }
    joined
}

/// Whether `fact` is `place == name` for a name for which `is_join` is true.
fn is_a_link(fact: &Expr, place: &Place, is_join: impl Fn(&str) -> bool) -> bool {
    matches!(fact, Expr::RelationalOp(r) if r.op == RelationalOp::Eq
        && Place::of(&r.lhs).as_ref() == Some(place)
        && matches!(&*r.rhs, Expr::Identifier(id) if is_join(id.name.as_ref())))
}

/// `lhs == rhs`.
fn equal(lhs: Expr, rhs: Expr) -> Expr {
    Expr::RelationalOp(RelationalOpExpr {
        lhs: Box::new(lhs),
        op: RelationalOp::Eq,
        rhs: Box::new(rhs),
        span: Span::default(),
        operand_ty: None,
    })
}

/// Whether `expr` is only names, numbers and operators. It calls no function, and its value
/// depends only on the values of its names.
fn calls_nothing(expr: &Expr) -> bool {
    match expr {
        Expr::Identifier(_) | Expr::Number(_) => true,
        Expr::BinaryOp(op) => calls_nothing(&op.lhs) && calls_nothing(&op.rhs),
        Expr::RelationalOp(op) => calls_nothing(&op.lhs) && calls_nothing(&op.rhs),
        Expr::LogicalOp(op) => calls_nothing(&op.lhs) && calls_nothing(&op.rhs),
        Expr::UnaryOp(op) => calls_nothing(&op.expr),
        _ => false,
    }
}

fn ident(name: &Symbol) -> Expr {
    Expr::Identifier(IdentifierExpr::new(name.clone(), Span::default()))
}

fn visit_new_old_values(
    fact: &Expr,
    start: &BranchStart,
    old_values: &OldValues,
    mut visit: impl FnMut(Place, &Symbol),
) {
    visit_expr(fact, &mut |expr| {
        if let Expr::Identifier(id) = expr {
            if let Some(place) = old_values.place_if_new(&id.name, start.old_value_count) {
                visit(Place::of(place).expect("old value place"), &id.name);
            }
        }
    });
}

/// Whether the prover can read the fact `e` as true or false. It knows only numbers, so a `bool`
/// variable such as the `c` of `if c` is not one. Inside "one branch or another", such a fact
/// would make the prover ignore the whole fact.
pub(crate) fn is_a_condition(e: &Expr) -> bool {
    match e {
        Expr::RelationalOp(_) => true,
        Expr::LogicalOp(l) => is_a_condition(&l.lhs) && is_a_condition(&l.rhs),
        Expr::UnaryOp(u) if matches!(u.op, UnaryOp::Not) => is_a_condition(&u.expr),
        _ => false,
    }
}

/// `true` or `false`, when the literal of a pattern is one of them.
fn bool_literal(lit: &Expr) -> Option<crate::symbol::Symbol> {
    match lit {
        Expr::Identifier(id) if matches!(id.name.as_ref(), "true" | "false") => {
            Some(id.name.clone())
        }
        _ => None,
    }
}

/// The facts that an arm of a `match` on the number `value` knows from its pattern: `value == 5`
/// for the literal `5`, `n == value` for the name `n`, and `value != l` for each literal `l` of an
/// arm above it.
fn facts_of_a_pattern(value: &Expr, literals_above: &[Expr], pattern: &Pattern) -> Vec<Expr> {
    let number = |e: &Expr| matches!(e, Expr::Number(_));
    let relation = |lhs: Expr, op: RelationalOp, rhs: Expr| {
        Expr::RelationalOp(RelationalOpExpr {
            lhs: Box::new(lhs),
            op,
            rhs: Box::new(rhs),
            span: Span::default(),
            operand_ty: None,
        })
    };
    let mut facts: Vec<Expr> = literals_above
        .iter()
        .filter(|l| number(l))
        .map(|l| relation(value.clone(), RelationalOp::NotEq, l.clone()))
        .collect();
    match pattern {
        Pattern::Literal(l) if number(l) => {
            facts.push(relation(value.clone(), RelationalOp::Eq, (**l).clone()))
        }
        Pattern::Identifier(n, _) => {
            let name = Expr::Identifier(IdentifierExpr {
                local: None,
                name: n.clone(),
                span: Span::default(),
            });
            facts.push(relation(name, RelationalOp::Eq, value.clone()))
        }
        _ => {}
    }
    facts
}

/// `facts` joined with `op`. Each list here has at least one fact.
fn join_with(facts: Vec<Expr>, op: LogicalOp) -> Expr {
    facts
        .into_iter()
        .reduce(|lhs, rhs| {
            Expr::LogicalOp(LogicalOpExpr {
                lhs: Box::new(lhs),
                op: op.clone(),
                rhs: Box::new(rhs),
                span: Span::default(),
            })
        })
        .expect("a list with a fact")
}

/// The numbers of a value that is made only of numbers, and the operand types of the operations
/// between them.
#[derive(Default)]
struct NumberParts<'a> {
    numbers: Vec<&'a mut NumberExpr>,
    operations: Vec<&'a mut Option<ElementType>>,
}

/// Whether a block's value is only numbers with no suffix, as in `{ 0 }`, `{ -1 }`, `{ 2 * 3 }`
/// or `{ if d { 1 } else { 2 } }`.
fn untyped_number_value(body: &mut [Statement]) -> bool {
    let mut parts = NumberParts::default();
    number_value(body, &mut parts) && parts.numbers.iter().all(|n| n.ty.is_none())
}

/// Whether a block's value is only numbers. Its parts go into `out`.
fn number_value<'a>(body: &'a mut [Statement], out: &mut NumberParts<'a>) -> bool {
    match body.last_mut() {
        Some(Statement::ExprStmt(ExprStmtStmt {
            expr,
            has_semi: false,
            ..
        })) => numbers_only(expr, out),
        _ => false,
    }
}

/// Whether `e` is only numbers, with a `-` in front or joined by `+`, `-`, `*`, `/`, `%` or an
/// `if`. Its parts go into `out`.
fn numbers_only<'a>(e: &'a mut Expr, out: &mut NumberParts<'a>) -> bool {
    match e {
        Expr::Number(n) => {
            out.numbers.push(n);
            true
        }
        Expr::UnaryOp(UnaryOpExpr {
            op: UnaryOp::Neg,
            expr,
            ..
        }) => numbers_only(expr, out),
        Expr::BinaryOp(BinaryOpExpr {
            lhs,
            op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem,
            rhs,
            operand_ty,
            ..
        }) => {
            out.operations.push(operand_ty);
            numbers_only(lhs, out) && numbers_only(rhs, out)
        }
        Expr::If(IfExpr {
            is_comptime: false,
            then_block,
            else_block: Some(else_block),
            ..
        }) => number_value(then_block, out) && number_value(else_block, out),
        _ => false,
    }
}

/// The number that a block's value is, as in `{ 0 }` or `{ -1 }`.
fn unsuffixed_number_tail(body: &mut [Statement]) -> Option<&mut NumberExpr> {
    let Some(Statement::ExprStmt(ExprStmtStmt {
        expr,
        has_semi: false,
        ..
    })) = body.last_mut()
    else {
        return None;
    };
    match expr {
        Expr::Number(n) => Some(n),
        Expr::UnaryOp(UnaryOpExpr {
            op: UnaryOp::Neg,
            expr,
            ..
        }) => match expr.as_mut() {
            Expr::Number(n) => Some(n),
            _ => None,
        },
        _ => None,
    }
}

/// A struct, or an instance of a generic struct such as `Receiver<i64>`.
fn is_struct_like(ty: &Type) -> bool {
    match ty {
        Type::Struct(..) => true,
        Type::GenericInstance(base, _) => matches!(**base, Type::Struct(..)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_pattern_checker(test: impl FnOnce(&mut TypeChecker<'_>)) {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        test(&mut TypeChecker::new(&env, &mut worker));
    }

    fn tuple_binding_pattern() -> Pattern {
        Pattern::Tuple(vec![
            Pattern::Tuple(vec![
                Pattern::Identifier("a".into(), None),
                Pattern::Wildcard,
            ]),
            Pattern::Identifier("b".into(), None),
        ])
    }

    #[test]
    fn tuple_bindings_inherit_field_types_and_reference_access() {
        let tuple = crate::parser::types::parse_type_text("((i64, bool), i32)").unwrap();
        for is_mut in [None, Some(false), Some(true)] {
            with_pattern_checker(|checker| {
                let ty = match is_mut {
                    None => tuple.clone(),
                    Some(is_mut) => Type::Borrow {
                        inner: Box::new(tuple.clone()),
                        mem_space: None,
                        is_mut,
                        region_id: 5,
                    },
                };
                let mut pattern = tuple_binding_pattern();
                checker.check_tuple_patterns(&pattern, &ty, &Span::default());
                checker.bind_pattern_variables(&mut pattern, &ty);
                assert_eq!(checker.errors.error_count(), 0);
                for (name, field) in [("a", ElementType::I64), ("b", ElementType::I32)] {
                    let expected = match is_mut {
                        None => Type::Scalar(field),
                        Some(is_mut) => Type::Borrow {
                            inner: Box::new(Type::Scalar(field)),
                            mem_space: None,
                            is_mut,
                            region_id: 5,
                        },
                    };
                    assert_eq!(checker.lookup(name).map(|(ty, _)| ty), Some(&expected));
                }
                assert!(checker.lookup("_").is_none());
            });
        }
    }

    #[test]
    fn tuple_bindings_move_named_owned_fields_and_mutable_references() {
        with_pattern_checker(|checker| {
            let ty = crate::parser::types::parse_type_text("((Owned, bool), i32)").unwrap();
            let pattern = tuple_binding_pattern();
            assert!(checker.pattern_moves(&pattern, &ty));
            let with_mut_ref =
                crate::parser::types::parse_type_text("((&mut i64, bool), i32)").unwrap();
            assert!(checker.pattern_moves(&pattern, &with_mut_ref));
            let ignored = Pattern::Tuple(vec![Pattern::Wildcard, Pattern::Wildcard]);
            assert!(!checker.pattern_moves(&ignored, &ty));
            assert!(!checker.pattern_moves(&ignored, &with_mut_ref));
            let borrowed = Type::Borrow {
                inner: Box::new(ty),
                mem_space: None,
                is_mut: false,
                region_id: 0,
            };
            assert!(!checker.pattern_moves(&pattern, &borrowed));
        });
    }

    #[test]
    fn tuple_bindings_name_ignored_owned_parts_for_drops() {
        with_pattern_checker(|checker| {
            let tuple =
                |parts| Type::GenericInstance(Box::new(Type::Struct("Tuple2".into(), None)), parts);
            let tensor = Type::Tensor(ElementType::I32, Vec::new(), None);
            let ty = tuple(vec![
                tuple(vec![Type::Scalar(ElementType::I64), tensor.clone()]),
                Type::Scalar(ElementType::I32),
            ]);
            let mut pattern = tuple_binding_pattern();
            checker.bind_pattern_variables(&mut pattern, &ty);
            checker.name_the_parts_to_drop(&mut pattern, &ty);
            let mut names = Vec::new();
            pattern_names(&pattern, &mut names);
            assert_eq!(names.len(), 3);
            assert_eq!(names[0].as_ref(), "a");
            assert!(names[1].starts_with("__vx_rest_"));
            assert_eq!(names[2].as_ref(), "b");
            assert_eq!(
                checker.lookup(names[1].as_ref()).map(|(ty, _)| ty),
                Some(&tensor)
            );
        });
    }

    #[test]
    fn tuple_payloads_still_refuse_nested_tests() {
        for inner in [
            Pattern::Literal(Box::new(Expr::Number(NumberExpr::new(
                "3".into(),
                None,
                Span::default(),
            )))),
            Pattern::variant_of(&Type::Enum("Inner".into(), None), "A".into(), None),
        ] {
            with_pattern_checker(|checker| {
                let pattern = Pattern::variant_of(
                    &Type::Enum("Outer".into(), None),
                    "Wrap".into(),
                    Some(vec![Pattern::Tuple(vec![Pattern::Wildcard, inner])]),
                );
                checker.refuse_payload_subpattern(&pattern, &Span::default());
                assert!(checker
                    .errors
                    .has_error(crate::diagnostic::DiagnosticCode::E3050));
            });
        }
    }

    /// `unsafe { let v = ..; v }` moves `v` into a `$value` that the checker adds. The `let` of
    /// `$value` and the last value of the block have the same new variable ID. The check of the
    /// block would give a use with no ID the ID of its name, so the test looks before the check.
    #[test]
    fn the_value_of_an_unsafe_block_moves_into_a_variable_with_an_id() {
        let src = "fn f() -> i64 {
  let x = unsafe { let v = 5i64; v };
  return x;
}";
        let mut f = crate::parser::Parser::parse_fn_from_str(src);
        crate::syntax::locals::number_locals(&mut f);
        let env = crate::hir::env::GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.locals = std::mem::take(&mut f.locals);
        let Statement::LetDecl(x) = &mut f.body[0] else {
            panic!("the first statement is a `let`");
        };
        let Expr::UnsafeBlock(block) = &mut x.expr else {
            panic!("the value of `x` is an `unsafe` block");
        };
        let (v, x) = (Some(LocalId(0)), LocalId(1));
        checker.move_the_last_value_into_a_variable(&mut block.stmts, &mut block.ret);
        let Some(Statement::LetDecl(value)) = block.stmts.last() else {
            panic!("the block ends with a `let`");
        };
        let Some(Expr::Identifier(last)) = block.ret.as_deref() else {
            panic!("the block gives a variable");
        };
        assert!(matches!(&value.expr, Expr::Identifier(id) if id.local == v));
        assert_eq!(
            (value.name.as_ref(), last.name.as_ref()),
            ("$value", "$value")
        );
        let new = value.local.expect("the `let` of `$value` has an ID");
        assert!(new != x && v != Some(new), "`$value` is a new variable");
        assert_eq!(
            last.local,
            Some(new),
            "the last value is the `$value` of the `let`"
        );
    }

    fn fact_list<const N: usize>(facts: [Expr; N]) -> FactList {
        facts.into_iter().map(Fact::new).collect()
    }

    fn exprs(facts: &FactList) -> Vec<Expr> {
        facts.iter().map(|fact| (**fact).clone()).collect()
    }

    fn less_than(value: Expr, k: &str) -> Expr {
        let k = NumberExpr::new(k.into(), None, Span::default());
        Expr::RelationalOp(RelationalOpExpr::new(
            Box::new(value),
            RelationalOp::Lt,
            Box::new(Expr::Number(k)),
            Span::default(),
        ))
    }

    /// The number on the right of `t < k`, where the fact keeps it on the heap.
    fn right_side(fact: &Expr) -> &Expr {
        match fact {
            Expr::RelationalOp(r) => &r.rhs,
            _ => panic!("the fact is not a comparison: {fact:?}"),
        }
    }

    /// A branch can name several old values of `i`: a write `t[i] = x` adds `0 == i` to a fact
    /// about `t[0]`, and a later `i = i + 1` renames that `i`. The value where the branch starts
    /// is the name in a fact that read `i` before the branch, also when another name is older.
    /// Without such a fact, the oldest name is taken.
    #[test]
    fn the_value_at_a_branch_start_is_the_name_in_a_fact_that_read_the_place() {
        let i = ident(&"i".into());
        let place = Place::of(&i).expect("`i` is a place");
        let start = BranchStart {
            facts: fact_list([less_than(ident(&"t".into()), "1"), less_than(i, "5")]),
            old_value_count: 0,
        };
        let (older, newer): (Symbol, Symbol) = ("$old_1".into(), "$old_2".into());
        let names = [(0, older.clone()), (1, newer.clone())];
        assert_eq!(
            value_at_branch_start(&place, &names, &start),
            newer,
            "the second fact read `i`, so its name is the value at the start"
        );
        let names = [(0, newer), (0, older.clone())];
        assert_eq!(
            value_at_branch_start(&place, &names, &start),
            older,
            "no fact read `i`, so the oldest name is taken"
        );
    }

    /// The join moves the facts that each branch learned into the joined fact and does not copy
    /// them. In an `else if` chain, the facts of an `else` branch hold the facts of every `if`
    /// after it, so a copy at each link made the check slow.
    #[test]
    fn join_moves_the_learned_facts_of_each_branch() {
        let t = ident(&"t".into());
        let (then_fact, else_fact) = (less_than(t.clone(), "1"), less_than(t.clone(), "2"));
        let then_number: *const Expr = right_side(&then_fact);
        let else_number: *const Expr = right_side(&else_fact);
        let branches = vec![
            BranchEnd {
                before: FactList::default(),
                learned: fact_list([then_fact]),
            },
            BranchEnd {
                before: FactList::default(),
                learned: fact_list([else_fact]),
            },
        ];
        let start = BranchStart {
            facts: FactList::default(),
            old_value_count: 0,
        };
        let joined = join_facts_of_branches(&start, branches, &mut OldValues::default());
        let expected = join_with(
            vec![less_than(t.clone(), "1"), less_than(t, "2")],
            LogicalOp::Or,
        );
        assert_eq!(
            exprs(&joined),
            [expected],
            "the join gives `t < 1 || t < 2`"
        );
        let Expr::LogicalOp(or) = &*joined[0] else {
            unreachable!("the joined fact is `t < 1 || t < 2`")
        };
        assert!(
            std::ptr::eq(right_side(&or.lhs), then_number)
                && std::ptr::eq(right_side(&or.rhs), else_number),
            "the joined fact holds the facts of the branches, not copies of them"
        );
    }

    /// Each branch starts from a copy of the facts before the `if`. The copy shares each fact, and
    /// the join keeps a fact that no branch changed without a copy of it. A deep copy at each `if`
    /// made the check of a long function slow.
    #[test]
    fn join_shares_the_facts_that_no_branch_changed() {
        let t = ident(&"t".into());
        let start = BranchStart {
            facts: fact_list([less_than(t.clone(), "20"), less_than(t.clone(), "30")]),
            old_value_count: 0,
        };
        let branches = ["1", "2"].map(|bound| BranchEnd {
            before: start.facts.clone(),
            learned: fact_list([less_than(t.clone(), bound)]),
        });

        let joined = join_facts_of_branches(&start, Vec::from(branches), &mut OldValues::default());

        assert_eq!(joined.len(), 3, "the two facts and `t < 1 || t < 2`");
        for (after, before) in joined.iter().zip(&start.facts) {
            assert!(
                std::ptr::eq::<Expr>(&**after, &**before),
                "the join copied the fact {:?}",
                **before
            );
        }
    }

    #[test]
    fn join_gives_one_name_to_an_old_value_that_both_branches_name() {
        let t = ident(&"t".into());
        let start = BranchStart {
            facts: fact_list([less_than(t.clone(), "20")]),
            old_value_count: 0,
        };
        let mut old_values = OldValues::default();
        let first = old_values.new_name(&ElementType::I32, &t);
        let last = old_values.new_name(&ElementType::I32, &t);
        let branches = [first, last.clone()].map(|name| BranchEnd {
            before: fact_list([less_than(name, "20")]),
            learned: FactList::default(),
        });

        let joined = join_facts_of_branches(&start, Vec::from(branches), &mut old_values);

        assert_eq!(exprs(&joined), [less_than(last, "20")]);
    }

    #[test]
    fn join_says_a_branch_kept_the_value_that_another_branch_changed() {
        let field = Expr::MemberAccess(MemberAccessExpr::new(
            Box::new(ident(&"c".into())),
            "n".into(),
            Span::default(),
        ));
        let start = BranchStart {
            facts: fact_list([
                less_than(field.clone(), "20"),
                less_than(field.clone(), "10"),
            ]),
            old_value_count: 0,
        };
        let mut old_values = OldValues::default();
        let old = old_values.new_name(&ElementType::I32, &field);
        let learned = less_than(field.clone(), "2");
        let branches = vec![
            BranchEnd {
                before: fact_list([less_than(old.clone(), "20"), less_than(old.clone(), "10")]),
                learned: fact_list([learned.clone()]),
            },
            BranchEnd {
                before: start.facts.clone(),
                learned: FactList::default(),
            },
        ];

        let joined = join_facts_of_branches(&start, branches, &mut old_values);

        // "One branch or another" names the value of the field after the branches `$join_1`, and
        // the last fact says that the field has this value.
        let after = ident(&"$join_1".into());
        let learned = less_than(after.clone(), "2");
        let kept = equal(after.clone(), old.clone());
        assert_eq!(
            exprs(&joined),
            [
                less_than(old.clone(), "20"),
                less_than(old, "10"),
                join_with(vec![learned, kept], LogicalOp::Or),
                equal(field, after),
            ]
        );
    }

    #[test]
    fn join_keeps_a_fact_that_one_branch_ended_only_in_the_other_branches() {
        let t = ident(&"t".into());
        let start = BranchStart {
            facts: fact_list([less_than(t.clone(), "20")]),
            old_value_count: 0,
        };
        let mut old_values = OldValues::default();
        let old = old_values.new_name(&ElementType::I32, &t);
        let renamed = less_than(old, "20");
        let learned = less_than(t.clone(), "1");
        let no_fact = crate::hir::check::raw::no_fact();
        let branches = vec![
            BranchEnd {
                before: fact_list([no_fact.clone()]),
                learned: fact_list([learned.clone()]),
            },
            BranchEnd {
                before: fact_list([renamed.clone()]),
                learned: FactList::default(),
            },
            BranchEnd {
                before: start.facts.clone(),
                learned: FactList::default(),
            },
        ];

        let joined = join_facts_of_branches(&start, branches, &mut old_values);

        // The facts about `t` in "one branch or another" name its value after the branches.
        let after = ident(&"$join_1".into());
        let learned = less_than(after.clone(), "1");
        let original = less_than(after.clone(), "20");
        assert_eq!(
            exprs(&joined),
            [
                no_fact,
                join_with(vec![learned, renamed, original], LogicalOp::Or),
                equal(t, after),
            ]
        );
    }

    #[test]
    fn join_moves_the_facts_of_the_last_branch_when_it_renames_the_first() {
        let t = ident(&"t".into());
        let start = BranchStart {
            facts: fact_list([less_than(t.clone(), "20")]),
            old_value_count: 0,
        };
        let mut old_values = OldValues::default();
        let first = old_values.new_name(&ElementType::I32, &t);
        let last = old_values.new_name(&ElementType::I32, &t);
        let last_learned = less_than(last.clone(), "2");
        let last_number: *const Expr = right_side(&last_learned);
        let branches = vec![
            BranchEnd {
                before: fact_list([less_than(first.clone(), "20")]),
                learned: fact_list([less_than(first, "1")]),
            },
            BranchEnd {
                before: fact_list([less_than(last.clone(), "20")]),
                learned: fact_list([last_learned]),
            },
        ];

        let joined = join_facts_of_branches(&start, branches, &mut old_values);

        let expected = join_with(
            vec![less_than(last.clone(), "1"), less_than(last.clone(), "2")],
            LogicalOp::Or,
        );
        assert_eq!(exprs(&joined), [less_than(last, "20"), expected]);
        let Expr::LogicalOp(or) = &*joined[1] else {
            unreachable!("the joined fact holds the facts learned in both branches")
        };
        assert!(
            std::ptr::eq(right_side(&or.rhs), last_number),
            "the join keeps the last branch's fact without a copy"
        );
    }

    /// After a join, the only fact that names `t` is `t == $join_N`. So a later assignment to `t`
    /// renames this one short fact, and not "one branch or another".
    #[test]
    fn join_leaves_one_short_fact_about_a_changed_variable() {
        let t = ident(&"t".into());
        let start = BranchStart {
            facts: fact_list([less_than(t.clone(), "20")]),
            old_value_count: 0,
        };
        let mut old_values = OldValues::default();
        let old = old_values.new_name(&ElementType::I32, &t);
        let branches = vec![
            BranchEnd {
                before: fact_list([less_than(old.clone(), "20")]),
                learned: fact_list([less_than(t.clone(), "1")]),
            },
            BranchEnd {
                before: start.facts.clone(),
                learned: fact_list([less_than(t.clone(), "5")]),
            },
        ];

        let joined = join_facts_of_branches(&start, branches, &mut old_values);

        let naming_t: Vec<Expr> = exprs(&joined)
            .into_iter()
            .filter(|fact| expr_mentions(fact, "t"))
            .collect();
        assert_eq!(naming_t, [equal(t, ident(&"$join_1".into()))]);
    }

    /// The `else` branch of an `else if` ends with the join of the next link, and its fact
    /// `t == $join_5`. The join of this link names the value of `t` `$join_5` too, so a chain of
    /// links has one name for it, and "one branch or another" names only it.
    #[test]
    fn join_of_an_else_if_keeps_the_name_of_the_inner_join() {
        let t = ident(&"t".into());
        let start = BranchStart {
            facts: fact_list([less_than(t.clone(), "20")]),
            old_value_count: 0,
        };
        let mut old_values = OldValues::default();
        let old = old_values.new_name(&ElementType::I32, &t);
        let inner = old_values.new_join_name(&ElementType::I32, &t);
        let inner_or = join_with(
            vec![less_than(inner.clone(), "2"), less_than(inner.clone(), "3")],
            LogicalOp::Or,
        );
        let branches = vec![
            BranchEnd {
                before: fact_list([less_than(old.clone(), "20")]),
                learned: fact_list([less_than(t.clone(), "1")]),
            },
            BranchEnd {
                before: fact_list([less_than(old.clone(), "20")]),
                learned: fact_list([inner_or.clone(), equal(t.clone(), inner.clone())]),
            },
        ];
        let names_before = old_values.len();

        let joined = join_facts_of_branches(&start, branches, &mut old_values);

        assert_eq!(old_values.len(), names_before, "no new name");
        let expected = join_with(vec![less_than(inner.clone(), "1"), inner_or], LogicalOp::Or);
        assert_eq!(
            exprs(&joined),
            [less_than(old, "20"), expected, equal(t, inner)]
        );
    }

    #[test]
    fn join_keeps_facts_linear_over_sequential_branches() {
        let t = ident(&"t".into());
        let mut facts = fact_list([less_than(t.clone(), "20")]);
        let mut old_values = OldValues::default();
        for i in 0..32 {
            let start = BranchStart {
                facts,
                old_value_count: old_values.len(),
            };
            let branches = ["9", "10"].map(|bound| {
                let old = old_values.new_name(&ElementType::I32, &t);
                let names = HashMap::from([("t".into(), old)]);
                BranchEnd {
                    before: start
                        .facts
                        .iter()
                        .map(|fact| Fact::new(substitute_names(fact, &names)))
                        .collect(),
                    learned: fact_list([less_than(t.clone(), bound)]),
                }
            });
            facts = join_facts_of_branches(&start, Vec::from(branches), &mut old_values);
            // Each join adds "one branch or another" and the fact `t == $join_N`.
            assert_eq!(facts.len(), 1 + 2 * (i + 1));
            let mut nodes = 0;
            for fact in &facts {
                visit_expr(fact, &mut |_| nodes += 1);
            }
            assert!(nodes <= 3 + 10 * (i + 1), "too many fact nodes: {nodes}");
        }
    }
}
