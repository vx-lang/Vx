//===- parallel.rs - Vx Compiler ------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Whether the loop of a `spawn on` region can run its passes in parallel, and if not, why.
// The lowering asks it which loops to split; the checker asks it which loops to warn about,
// so the warning and what the program does cannot disagree.
//
//===----------------------------------------------------------------------===//

use crate::hir::flatten::{is_tensor_alloc_call, tensor_alloc_placement, SPAWN_COOP};
use crate::syntax::stmt::Statement;
use crate::syntax::{BinaryOp, ElementType, Expr, RelationalOp, Span, SpawnSplit, UnaryOp};
use std::collections::{HashMap, HashSet};

/// What stops the passes of a `spawn` loop from running at the same time, and where it is.
#[derive(Clone, Debug)]
pub(crate) struct Blocker {
    /// Finishes the sentence "this `spawn` loop runs on one thread: ...".
    pub why: String,
    pub span: Span,
}

/// What `outer_for` found out about a region.
/// The trip count of a parallel loop whose bounds are known only at run time. A loop with
/// literal bounds has at least one pass, so 0 is free to mean this.
pub(crate) const RUN_TIME_TRIP: u64 = 0;

enum Verdict {
    /// The loop at this statement index runs in parallel, with this many passes, or with
    /// `RUN_TIME_TRIP`.
    Parallel(usize, u64),
    /// The region is not one loop meant to be split: it has no single loop over a range, or
    /// its passes write memory another pass may write too.
    NotSplittable,
    /// Every pass writes only memory of its own, and something else stops the split.
    Blocked(Blocker),
}

impl crate::hir::TypeChecker<'_> {
    /// The same question answered only from the facts frozen before any body was checked, plus
    /// the scalar intrinsics that need no body. A `spawn` split is decided from this answer: the
    /// bodies of a program can be checked in any order, and a decision that changed with that
    /// order would let one code generator disagree with the warning.
    ///
    /// A checked body names an instance with a `$` and the types or topologies it was made for
    /// (`exp_helper$topology$...`), and a method with the receiver first (`f32$neg_infinity`),
    /// while the program may write the same method as a path (`f32::neg_infinity`). The fact is
    /// recorded under the receiver-first spelling, so every spelling of the name is asked about.
    /// That is sound because a source body whose parameter is a type parameter, or whose
    /// parameter reaches memory, is never in the set.
    ///
    /// A body proof belongs to the package the body is written in. A call site in another
    /// package may trust it only when the callee says `ensures writes_only()` in its signature,
    /// which does not depend on the body. The scalar intrinsics are trusted everywhere.
    pub(crate) fn spawn_pure_before_checking(&self, name: &str) -> bool {
        let base = name.split_once('$').map_or(name, |(base, _)| base);
        let caller = self.current_package.as_ref();
        [
            name,
            base,
            &name.replace("::", "$"),
            &base.replace("::", "$"),
        ]
        .into_iter()
        .any(|n| {
            parallel_pure_call(n)
                || self.env.writes_only_declared.contains(n)
                || self
                    .env
                    .spawn_pure
                    .get(n)
                    .is_some_and(|package| package.as_ref() == caller)
        })
    }

    /// Record, on every `spawn` region of `body`, how its loop runs, and warn (W1033) for a
    /// region that could have split but did not. Run on the checked body, which is the body both
    /// code generators lower, so the recorded decision and the warning name the same thing.
    ///
    /// This is the one place that decides a split. The two code generators read the decision
    /// instead of deciding again, so the warning and the program cannot disagree.
    ///
    /// The decision is recorded on every checked copy, including a copy checked during a
    /// speculative probe: the same instance may never be checked again, and that copy is the one
    /// that is lowered. The decision reads only facts frozen before any body was checked, so the
    /// copies cannot disagree. A speculative check warns nothing, because its diagnostics are
    /// thrown away and a real call would then warn twice.
    pub(crate) fn record_spawn_splits(&mut self, body: &mut [Statement]) {
        let mut found = Vec::new();
        {
            // The purity fact is frozen before any body is checked, so this only reads it, and
            // reads nothing that grows as bodies are checked: the driver checks some bodies a
            // second time and the answer has to be the same both times.
            let pure = |name: &str| self.spawn_pure_before_checking(name);
            crate::syntax::visit_exprs_mut(body, &mut |e| {
                let Expr::SpawnOn(sp) = e else {
                    return;
                };
                if std::env::var_os("VX_SPLIT_DEBUG").is_some() {
                    eprintln!("[split] ---- line {} ----", sp.span.line);
                }
                let split = decide_spawn_split(&sp.stmts, &pure);
                if std::env::var_os("VX_SPLIT_DEBUG").is_some() {
                    eprintln!("[split] line {} {:?}", sp.span.line, split);
                }
                if let SpawnSplit::Serial { why, span } = &split {
                    // An expression the compiler made may have no position of its own.
                    let at = if *span == Span::default() {
                        sp.span
                    } else {
                        *span
                    };
                    found.push((why.clone(), at, contains_barrier(&sp.stmts)));
                }
                sp.split = split;
            });
        }
        if self.speculating {
            return;
        }
        for (why, at, kernel) in found {
            let msg = if kernel {
                format!(
                    "this `spawn` region calls `barrier()`, but it runs on one thread: {why}. \
                     The compiler splits a region with `barrier()` into blocks and threads only \
                     when it can show that no two threads write the same memory"
                )
            } else {
                format!(
                    "this `spawn` loop runs on one thread: {why}. Each pass writes only its own \
                     rows, so without that its passes could run at the same time"
                )
            };
            self.errors.warn(
                crate::diagnostic::DiagnosticCode::W1033,
                msg,
                Some(crate::diagnostic::SourceSpan::from_ast_span(&at)),
            );
        }
    }
}

/// How one `spawn` region's loop runs, from the same two proofs the lowering applies, in the same
/// order: one loop whose passes run on threads or host workers, else a loop of blocks with loops
/// of threads in it, else one thread.
fn decide_spawn_split(stmts: &[Statement], pure: &dyn Fn(&str) -> bool) -> SpawnSplit {
    // A region with `across` loops of blocks maps its work to blocks and lanes itself; the
    // lowering does not offer it to these proofs.
    if crate::hir::flatten::across::across_block_lanes(stmts).is_some() {
        return SpawnSplit::NotOffered;
    }
    // A region with `across` loops of its own runs its passes its own way, so a loop that stays
    // serial there is not one to warn about.
    let quiet = stmts
        .iter()
        .any(crate::hir::check::across_lanes::holds_across);
    let serial = |why: String, span: Span| {
        if quiet {
            SpawnSplit::NotOffered
        } else {
            SpawnSplit::Serial { why, span }
        }
    };
    // A region with `barrier()` is meant to be split into blocks and threads, and nothing else:
    // the flat walk refuses the barrier, because every thread would meet it on its own stripe.
    if contains_barrier(stmts) {
        return match two_level(stmts, pure) {
            Ok(plan) => SpawnSplit::TwoLevel {
                block: plan.block,
                threads: plan.threads,
                trip: plan.trip,
            },
            Err(b) => serial(b.why, b.span),
        };
    }
    match outer_for(stmts, false, pure) {
        Verdict::Parallel(index, trip) => SpawnSplit::Flat { index, trip },
        Verdict::NotSplittable | Verdict::Blocked(_) => match two_level(stmts, pure) {
            Ok(plan) => SpawnSplit::TwoLevel {
                block: plan.block,
                threads: plan.threads,
                trip: plan.trip,
            },
            // Not a loop of blocks and threads either. Warn when the flat walk refused for a
            // reason that is not a shared write: a loop whose passes share memory asked for the
            // shape it got.
            Err(_) => match outer_for(stmts, true, pure) {
                Verdict::Blocked(b) => serial(b.why, b.span),
                Verdict::Parallel(..) | Verdict::NotSplittable => SpawnSplit::NotOffered,
            },
        },
    }
}

/// Whether everything after a region's loop, at `idx`, may run per-thread after each thread's
/// stripe: nothing, or drops of scratch declared before the loop, which each thread has a copy
/// of.
fn only_scratch_drops_after(stmts: &[Statement], idx: usize) -> bool {
    stmts[idx + 1..].iter().all(|s| match s {
        Statement::Drop(d) => stmts[..idx]
            .iter()
            .any(|p| matches!(p, Statement::LetDecl(l) if d.frees_the_local_of(l))),
        _ => false,
    })
}

/// Is the outermost `for` of this spawn region safe to grid-stride — run its iterations on
/// concurrent device threads instead of one (#251)?
///
/// Splitting a loop across threads is only sound when no iteration can observe another. The proof
/// obligation is mostly about **captured memory** — everything a thread declares itself is
/// thread-private on a GPU by construction (an entry-block alloca is in the thread's own local
/// depot). The region's pre-loop declarations replicate too, but one thread keeps its copy for
/// all of its passes. So the rule this walker enforces, conservatively and syntactically, is:
///
/// - the region is `[zero or more local declarations] for iv in lo..hi { body }` and nothing else.
///   Literal bounds give the trip count that sizes the launch. Other bounds must pass the same
///   no-side-door walk as a read in the body, and the trip is then `RUN_TIME_TRIP`;
/// - every write in the body lands either in a name declared inside the region, or in a captured
///   tensor indexed **first by `iv`** — each iteration then owns row `iv` and no other;
/// - a pass reads a name declared before the loop that the body writes only after it set that
///   name itself: a variable with `v = e` at the top of the body, an element with a write at the
///   top of the body to the same index. Else a thread would read what its own earlier pass left,
///   not what the pass before it left;
/// - a captured tensor the body writes is read only at the iteration's own row, since any other
///   row may be another iteration's, written at the same time;
/// - nothing in the body can write through a side door: no free calls, no prints, no transfers, no
///   nested spawns, no method calls rooted at a captured name (a `&mut self` method on captured
///   state is a write this walker cannot see);
/// - no `break` of the outer loop (a serial `break` stops every later iteration; a strided one
///   only stops the current thread's — different programs), and no shadowing that could make one
///   name mean "captured" at one point and "local" at another (a name referenced before a later
///   `let` of the same name rejects the region).
///
/// Returns the index of the `for` statement and the trip count, or `None` — and `None` costs
/// nothing: the region lowers exactly as it always did and runs serially.
///
/// The refusal above, with the check that made it, when `VX_SPLIT_DEBUG` is set.
fn not_splittable(which: &str) -> Verdict {
    if std::env::var_os("VX_SPLIT_DEBUG").is_some() {
        eprintln!("[split] not splittable: {which}");
    }
    Verdict::NotSplittable
}

/// The declared/used-captured distinction is tracked in program order, so the walker is immune to
/// shadowing tricks without needing scopes: a declaration is only accepted while its name has
/// never been read as captured.
/// With `explain` the walk goes on past the first thing that stops the split, to tell a loop
/// that writes shared memory from one stopped by something else; without it, it stops there.
fn outer_for(stmts: &[Statement], explain: bool, pure: &dyn Fn(&str) -> bool) -> Verdict {
    use crate::syntax::stmt::Statement as S;

    let mut for_idx: Option<usize> = None;
    for (i, s) in stmts.iter().enumerate() {
        if matches!(s, S::ForLoop(_)) {
            if for_idx.is_some() {
                return not_splittable("the region holds two loops, so neither owns it");
            }
            for_idx = Some(i);
        }
    }
    let Some(idx) = for_idx else {
        return not_splittable("the region has no loop");
    };
    let S::ForLoop(f) = &stmts[idx] else {
        return not_splittable("the region's loop is not a `for` loop");
    };
    let Expr::Range(r) = &*f.iterable else {
        return not_splittable("the loop is not over a range");
    };
    let mut scan = ParallelScan::fresh(f.iter.clone(), pure);
    scan.explain = explain;
    (scan.outside, scan.rows) = outside_memory(stmts);
    // A statement the compiler added, such as a drop, is not the program's to change.
    if !only_scratch_drops_after(stmts, idx) {
        match stmts[idx + 1..].iter().find(|s| !matches!(s, S::Drop(_))) {
            Some(after) if scan.refuse("the region does more after the loop", after.span()) => {}
            _ => return Verdict::NotSplittable,
        }
    }
    let bounds = parallel_int_literal(&r.start).zip(parallel_int_literal(&r.end));
    if let Some((lo, hi)) = bounds {
        if hi <= lo {
            return not_splittable("the loop's range is empty");
        }
    }

    for s in &stmts[..idx] {
        let S::LetDecl(d) = s else {
            if matches!(s, S::Drop(_))
                || !scan.refuse(
                    "the region does more than declare names before the loop",
                    s.span(),
                )
            {
                return not_splittable("the region does more than declare names before the loop");
            }
            continue;
        };
        // A pre-loop declaration replicates per thread, so its initializer may read anything but
        // must not be able to write: `Tensor<..>(..)` scratch is the intended shape, also inside
        // `unsafe { .. }`, and a plain expression passes through the same no-side-door walk as
        // body reads.
        let init_ok = match crate::syntax::bare_unsafe_value(&d.expr) {
            Expr::FunctionCall(fc)
                if is_tensor_alloc_call(fc) && fc.args.iter().all(|a| scan.expr(a)) =>
            {
                true
            }
            _ => scan.expr(&d.expr),
        };
        if !init_ok {
            return not_splittable(
                "a name declared before the loop has a value that cannot be copied into every pass",
            );
        }
        if !scan.declare(&d.name, d.span) {
            return not_splittable(
                "a name declared before the loop cannot be declared for the proof",
            );
        }
    }
    // A bound known only at run time is read once, before the loop, and every thread reads
    // the same value: the body cannot write a captured name, and a name declared before the
    // loop has a copy in each thread.
    if bounds.is_none() && !(scan.expr(&r.start) && scan.expr(&r.end)) {
        return not_splittable(
            "a bound known only at run time cannot be shown safe to read before the loop",
        );
    }
    if !scan.declare(&f.iter, f.span) {
        return not_splittable("the loop's own variable cannot be declared for the proof");
    }
    if !scan.split_body(&f.body) {
        return not_splittable("the loop body cannot be shown to write only memory of its own");
    }
    if scan.shared_write {
        return not_splittable("a pass writes memory that another pass may write");
    }
    if let Some(b) = scan.blocker {
        return Verdict::Blocked(b);
    }
    match (scan.shared_row(), bounds) {
        (Some((name, span)), _) => Verdict::Blocked(Blocker {
            why: format!("a pass reads a row of `{name}` that another pass writes"),
            span,
        }),
        (None, Some((lo, hi))) => Verdict::Parallel(idx, (hi - lo) as u64),
        (None, None) => Verdict::Parallel(idx, RUN_TIME_TRIP),
    }
}

/// What the two-level proof found: which loop is block-mapped and which are thread-mapped,
/// named by source position so the plan survives the copies the driver makes of the functions,
/// and the trip the launch is sized from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TwoLevelPlan {
    pub block: Span,
    pub threads: Vec<Span>,
    pub trip: u64,
}

/// Is this spawn region a sound two-level (block/thread) kernel (Vx#379)?
///
/// The accepted shape is
///
/// ```text
/// [local declarations]
/// for bq in 0..NB {            // block-mapped: iterations -> blocks
///     <items>
/// }
/// ```
///
/// where `<items>` is a sequence of: local declarations (each thread makes its own copy --
/// block-scope statements execute redundantly per thread, which is only sound because nothing at
/// block scope may write captured memory), `barrier()` calls, THREAD loops, sequential loops
/// whose bodies are again `<items>` (a tile loop around cooperative phases), and -- stage C --
/// COOPERATIVE thread loops: a thread loop with the barriers INSIDE it, so one thread's whole
/// walk (private accumulator, own-row fill, barrier, consume, barrier) is a single body and the
/// accumulator never leaves registers. A cooperative loop's trip must equal the launch width
/// exactly (each thread runs it once) and its barriers must sit in uniform positions; see
/// `coop_item`.
///
/// A THREAD loop is a literal-bound `for t in 0..K` whose body passes the single-level write
/// walk with one extension: a captured write's first index may be the loop's own IV, or the
/// affine form `bq * K + t` (either operand order) where `K` is EXACTLY this thread loop's trip
/// -- each (block, thread-iteration) pair then owns one row and no other. The multiplier
/// equaling the trip is what makes the partition exact; `bq * 8 + t` with `t in 0..4` would
/// leave rows unowned and `t in 0..16` would double-book them.
///
/// The degeneracy that keeps every existing guarantee: at a 1x1x1 launch, block and thread
/// strides are both 1 and offsets both 0, so the kernel IS the serial nest -- the host path and
/// the launcher's EXPECT check hold by construction, not by re-verification.
/// The two-level proof, and why not: the first thing that stopped the split, with where it is.
/// A reason with no position of its own uses the default span.
fn two_level(stmts: &[Statement], pure: &dyn Fn(&str) -> bool) -> Result<TwoLevelPlan, Blocker> {
    use crate::syntax::stmt::Statement as S;
    let no = |why: &str, span: Span| {
        Err(Blocker {
            why: why.to_string(),
            span,
        })
    };

    // Same region prologue rule as the single-level prover: declarations only, then the loop,
    // nothing after it.
    let mut for_idx: Option<usize> = None;
    for (i, s) in stmts.iter().enumerate() {
        if matches!(s, S::ForLoop(_)) {
            if for_idx.is_some() {
                return no("the region has more than one loop", s.span());
            }
            for_idx = Some(i);
        }
    }
    let Some(idx) = for_idx else {
        return no("the region has no loop", Span::default());
    };
    if !only_scratch_drops_after(stmts, idx) {
        let after = stmts[idx + 1..].iter().find(|s| !matches!(s, S::Drop(_)));
        return no(
            "the region does more after the loop",
            after.map(|s| s.span()).unwrap_or_default(),
        );
    }
    let S::ForLoop(f) = &stmts[idx] else {
        return no("the region has no loop", Span::default());
    };
    let block_bounds = "the loop over blocks does not go over `0..N`, with `N` a number known \
                        when compiling";
    let Expr::Range(r) = &*f.iterable else {
        return no(block_bounds, f.iterable.span());
    };
    let (Some(lo), Some(hi)) = (parallel_int_literal(&r.start), parallel_int_literal(&r.end))
    else {
        return no(block_bounds, f.iterable.span());
    };
    if lo != 0 || hi <= lo {
        return no(block_bounds, f.iterable.span()); // the affine ownership argument assumes lb 0
    }

    // A region with no thread loop or no barrier is not a cooperative kernel; let the flat
    // grid-stride path have it (it maps the same work with less machinery).
    let mut scan = ParallelScan::fresh(f.iter.clone(), pure);
    (scan.outside, scan.rows) = outside_memory(stmts);
    let why_not = |scan: ParallelScan<'_>, why: &str, span: Span| {
        Err(scan.refusal.unwrap_or(Blocker {
            why: why.to_string(),
            span,
        }))
    };
    for s in &stmts[..idx] {
        let S::LetDecl(d) = s else {
            return no(
                "the region does more than declare names before the loop",
                s.span(),
            );
        };
        if !scan.let_decl_two_level(d) {
            return why_not(
                scan,
                "a name declared before the loop cannot be split",
                d.span,
            );
        }
    }
    if !scan.declare(&f.iter, f.span) {
        return why_not(scan, "the loop over blocks reuses a name", f.span);
    }

    let mut walker = TwoLevelWalk {
        scan,
        block_iv: f.iter.to_string(),
        threads: Vec::new(),
        saw_thread_loop: false,
        max_thread_trip: 0,
        coop_trips: Vec::new(),
    };
    // Twice: the block loop grid-strides, so this body's END wraps to its BEGINNING in the same
    // block -- one thread's next-bq fill against another's lagging consume. The ledgers
    // surviving pass one are exactly that seam, and only a second pass walks a write into them.
    if !walker.items(&f.body) || !walker.items(&f.body) {
        return why_not(
            walker.scan,
            "a statement in the loop over blocks cannot be split",
            f.span,
        );
    }
    if !walker.saw_thread_loop {
        return no(
            "the loop over blocks holds no loop that the threads of a block can share",
            f.span,
        );
    }
    if let Some((name, span)) = walker.scan.shared_row() {
        return no(
            &format!("a pass reads a row of `{name}` that another pass writes"),
            span,
        );
    }
    let threads = walker.max_thread_trip.clamp(1, 1024) as u64;
    // A cooperative loop's barriers live INSIDE it, so every thread of the block must enter it:
    // its trip must BE the block shape, exactly. A wider sibling loop would leave threads
    // outside the bar, and the kernel hangs.
    if let Some(t) = walker.coop_trips.iter().find(|t| **t as u64 != threads) {
        return no(
            &format!(
                "a loop that holds a `barrier()` has {t} passes, but the block has {threads} \
                 threads, one for each pass of its widest loop"
            ),
            f.span,
        );
    }
    // The walks above ran twice (sequences twice per pass), so the plan vector carries
    // duplicates; membership is all `lower_for` asks of it.
    walker
        .threads
        .sort_by_key(|s| (s.line, s.column, s.length, s.expansion));
    walker.threads.dedup();
    // The code generator names a loop by comparing its span with the plan's, so a loop that
    // shares a span with another would take that loop's marks too: a `Span::default()` from a
    // span the compiler made, or one span for two loops a macro produced. Nothing here can tell
    // those loops apart, so the region keeps the serial shape rather than guess.
    let mut plan_spans = walker.threads.clone();
    plan_spans.push(f.span);
    if plan_spans.contains(&Span::default())
        || plan_spans.iter().filter(|s| **s == f.span).count() > 1
    {
        return Err(Blocker {
            why: "two loops of this region have the same source position, so the plan cannot \
                  name them apart"
                .to_string(),
            span: f.span,
        });
    }
    let coop = if walker.coop_trips.is_empty() {
        0
    } else {
        SPAWN_COOP
    };
    Ok(TwoLevelPlan {
        block: f.span,
        threads: walker.threads,
        trip: (hi - lo) as u64 | (threads << 32) | coop,
    })
}

/// The block-body grammar walk behind `two_level`. Wraps the single-level
/// `ParallelScan` for expression legality and adds the item grammar around it.
struct TwoLevelWalk<'p> {
    scan: ParallelScan<'p>,
    block_iv: String,
    threads: Vec<Span>,
    saw_thread_loop: bool,
    /// The widest thread-loop trip: the block shape the launch should use, so a TQ=64 kernel
    /// gets 64 threads instead of 64 working and 64 idling (Vx#379).
    max_thread_trip: i64,
    /// Trips of the COOPERATIVE thread loops accepted (Vx#379 stage C). Each must equal the
    /// final launch width -- checked at plan end, because a wider sibling loop scanned later
    /// could widen the block after this loop was accepted.
    coop_trips: Vec<i64>,
}

impl TwoLevelWalk<'_> {
    fn items(&mut self, stmts: &[Statement]) -> bool {
        use crate::syntax::stmt::Statement as S;
        let is_barrier = |s: &Statement| {
            matches!(s, S::ExprStmt(e) if matches!(
                &e.expr,
                Expr::FunctionCall(fc) if &*fc.name == "barrier" && fc.args.is_empty()
            ))
        };
        // A thread loop that wrote block-shared storage must be followed by a barrier --
        // including at the END of a sequence, because both a sequential loop's next
        // iteration and the block loop's next block-stride iteration reuse the same
        // storage. "The next statement is the barrier" is the whole v1 discipline.
        let mut need_barrier = false;
        let no_barrier = |scan: &mut ParallelScan, span: Span| {
            let mut names: Vec<&String> = scan.smem_written.iter().collect();
            names.sort();
            let name = names.first().map(|n| n.to_string()).unwrap_or_default();
            scan.fail(
                &format!(
                    "a loop writes the block-shared tensor `{name}`, and the next statement is \
                     not `barrier()`"
                ),
                span,
            )
        };
        let mut last_span = Span::default();
        for s in stmts {
            if need_barrier && !is_barrier(s) {
                return no_barrier(&mut self.scan, last_span);
            }
            last_span = s.span();
            need_barrier = false;
            let ok = match s {
                // Block-scope declaration: every thread evaluates it into its own copy --
                // unless its type names a space, which makes it one block-shared allocation
                // (Vx#379 stage B) that joins the shared-write discipline.
                S::LetDecl(d) => self.scan.let_decl_two_level(d),
                // Block-scope scalar assignment to a thread-private LOCAL is
                // redundant-per-thread and harmless; a captured or block-shared write at
                // block scope is every thread racing.
                S::Assign(a) => {
                    let ok = (matches!(&a.lhs, Expr::Identifier(id)
                        if self.scan.declared.contains(&*id.name)
                            && !self.scan.smem.contains(&*id.name))
                        || self.scan.fail(
                            "outside the loops that the threads share, it writes memory that \
                             every thread of the block would write",
                            a.span,
                        ))
                        && self.scan.expr(&a.rhs);
                    // Every thread sets it to the same value again.
                    if let Expr::Identifier(id) = &a.lhs {
                        self.scan.per_thread.remove(&*id.name);
                    }
                    ok
                }
                S::ExprStmt(_) => {
                    let b = is_barrier(s);
                    if b {
                        // The bar retires the dirt: everything written before it is visible
                        // to everyone after it, and every read before it has completed.
                        self.scan.smem_written.clear();
                        self.scan.smem_nonown_read.clear();
                    }
                    b || self.scan.fail(
                        "outside the loops that the threads share, it does something other \
                         than `barrier()`, which every thread of the block would do",
                        s.span(),
                    )
                }
                S::ForLoop(inner) => {
                    let ok = self.for_item(inner, s);
                    if ok && !self.scan.smem_written.is_empty() {
                        need_barrier = true;
                    }
                    ok
                }
                _ => self.scan.fail(
                    "outside the loops that the threads share, it holds a statement that every \
                     thread of the block would run",
                    s.span(),
                ),
            };
            if !ok {
                return false;
            }
        }
        !need_barrier || no_barrier(&mut self.scan, last_span)
    }

    fn for_item(&mut self, inner: &crate::syntax::ForLoopStmt, node: &Statement) -> bool {
        let bounds = "a loop inside the loop over blocks does not go over `0..N`, with `N` a \
                      number known when compiling";
        let Expr::Range(r) = &*inner.iterable else {
            return self.scan.fail(bounds, inner.iterable.span());
        };
        let (Some(lo), Some(hi)) = (parallel_int_literal(&r.start), parallel_int_literal(&r.end))
        else {
            return self.scan.fail(bounds, inner.iterable.span());
        };
        if lo != 0 || hi <= lo {
            return self.scan.fail(bounds, inner.iterable.span());
        }
        if *inner.iter == *self.block_iv {
            return self.scan.fail(
                "an inner loop reuses the name of the loop over blocks",
                inner.span,
            );
        }
        if !self.scan.declare(&inner.iter, inner.span) {
            return false;
        }
        // Decide the loop's role by whether its subtree synchronizes: a barrier anywhere
        // below makes this a sequence container or a COOPERATIVE thread loop, tried in that
        // order of specificity reversed -- coop first, because it is the shape worth having
        // (the accumulator stays in registers). No barrier anywhere makes it a plain
        // THREAD-loop candidate. Merely containing a `for` must NOT make a loop sequential
        // -- a thread loop legitimately nests serial walks (the key loop inside a consume
        // phase), and classifying it sequential sent its inner serial loop to the thread
        // rule, which rejected the whole region.
        let is_sequence = contains_barrier(&inner.body);
        if is_sequence {
            let refusal = self.scan.refusal.clone();
            if self.coop_item(inner, node, hi - lo) {
                return true;
            }
            // Twice for the same reason the block body walks twice: a sequence's end wraps
            // to its own beginning on the next iteration, and a dangling nonown read meeting
            // the next pass's fill is visible only to a second walk. When this fails too, the
            // warning keeps the reason the cooperative loop failed, which names the cause.
            if self.items(&inner.body) && self.items(&inner.body) {
                self.scan.refusal = refusal;
                return true;
            }
            return false;
        }
        let saved_iv = std::mem::replace(&mut self.scan.iv, inner.iter.to_string());
        let saved_affine = self.scan.affine.take();
        self.scan.affine = Some((self.block_iv.clone(), hi - lo));
        // The ledgers deliberately survive from the previous item -- no clear here: they are
        // "dirt since the last barrier", and a thread loop's writes meeting a neighbour's
        // un-barriered reads from the PREVIOUS loop are the same race as within one loop. The
        // access-time seam checks in `target` and `expr` enforce both directions.
        let ok = self.scan.split_body(&inner.body);
        self.scan.iv = saved_iv;
        self.scan.affine = saved_affine;
        if ok {
            self.saw_thread_loop = true;
            self.max_thread_trip = self.max_thread_trip.max(hi - lo);
            let at = match node {
                Statement::ForLoop(fl) => fl.span,
                _ => return false,
            };
            self.threads.push(at);
        }
        ok
    }

    /// A COOPERATIVE thread loop (Vx#379 stage C): `for qi in 0..K` with the barriers INSIDE
    /// it. The loop itself is thread-mapped, so one thread's whole walk -- private
    /// accumulator, own-row tile fill, barrier, consume, barrier -- is a single loop body,
    /// and the accumulator lives in registers instead of a shared tensor with per-tile
    /// spills. Soundness needs one fact the plain thread rule does not: every thread must
    /// meet every barrier the same number of times. `two_level` pins the launch to
    /// `threads == trip` (each thread runs the body exactly once), and the scan keeps
    /// barriers out of divergent positions -- conditionals, variable-bound loops, loops a
    /// `break` could leave early.
    fn coop_item(
        &mut self,
        inner: &crate::syntax::ForLoopStmt,
        node: &Statement,
        trip: i64,
    ) -> bool {
        if trip > 1024 {
            // The launcher clamps blocks at 1024 threads; a wider coop loop would stride,
            // and a strided loop's barrier counts diverge.
            return false;
        }
        // The sequence interpretation this falls back to must start from the state it would
        // have seen had this attempt never run; the scan mutates in place, so snapshot.
        let saved_declared = self.scan.declared.clone();
        let saved_captured = self.scan.used_captured.clone();
        let saved_written = self.scan.smem_written.clone();
        let saved_read = self.scan.smem_nonown_read.clone();
        let saved_per_thread = self.scan.per_thread.clone();
        let saved_iv = std::mem::replace(&mut self.scan.iv, inner.iter.to_string());
        let saved_affine = self.scan.affine.take();
        self.scan.affine = Some((self.block_iv.clone(), trip));
        self.scan.coop = true;
        self.scan.barrier_ok = true;
        // Twice: the block loop grid-strides, so this body's end wraps to its own beginning
        // (next bq, same block) -- pass two walks that seam.
        let ok = self.scan.split_body(&inner.body) && self.scan.split_body(&inner.body);
        self.scan.coop = false;
        self.scan.barrier_ok = false;
        self.scan.iv = saved_iv;
        self.scan.affine = saved_affine;
        if !ok {
            self.scan.declared = saved_declared;
            self.scan.used_captured = saved_captured;
            self.scan.smem_written = saved_written;
            self.scan.smem_nonown_read = saved_read;
            self.scan.per_thread = saved_per_thread;
            return false;
        }
        self.saw_thread_loop = true;
        self.max_thread_trip = self.max_thread_trip.max(trip);
        self.coop_trips.push(trip);
        let at = match node {
            Statement::ForLoop(fl) => fl.span,
            _ => return false,
        };
        self.threads.push(at);
        true
    }
}

/// The names that `body` gives a value to: by `let`, by assignment to them or to an element of
/// them, as a loop variable, or as a name in a `match` pattern. This includes the blocks of an
/// `if` or a `match` anywhere in an expression, such as `let v = match c { .. };`.
fn names_set(body: &[Statement], out: &mut HashSet<String>) {
    use crate::syntax::stmt::Statement as S;
    fn base(e: &Expr) -> Option<&str> {
        match e {
            Expr::Identifier(id) => Some(&id.name),
            Expr::IndexAccess(ix) => base(&ix.base),
            Expr::MemberAccess(m) => base(&m.base),
            _ => None,
        }
    }
    // The statements of `stmts` and of the loops in them. `visit_exprs` below reaches each
    // block inside an expression once, so this does not go into those blocks.
    fn statements(stmts: &[Statement], out: &mut HashSet<String>) {
        for s in stmts {
            match s {
                S::LetDecl(d) => {
                    out.insert(d.name.to_string());
                }
                S::Assign(a) => out.extend(base(&a.lhs).map(str::to_string)),
                S::CompoundAssign(a) => out.extend(base(&a.lhs).map(str::to_string)),
                S::ForLoop(f) => {
                    out.insert(f.iter.to_string());
                    statements(&f.body, out);
                }
                S::Loop(l) => statements(&l.body, out),
                _ => {}
            }
        }
    }
    statements(body, out);
    crate::syntax::expr::visit_exprs(body, &mut |e| match e {
        Expr::If(i) => {
            statements(&i.then_block, out);
            statements(i.else_block.as_deref().unwrap_or_default(), out);
        }
        Expr::Match(m) => {
            for arm in &m.arms {
                let mut bound = Vec::new();
                crate::hir::check::control::pattern_names(&arm.pattern, &mut bound);
                out.extend(bound.iter().map(|n| n.to_string()));
                statements(&arm.body, out);
            }
        }
        _ => {}
    });
}

/// For each name that a region gives a value to, the names from outside the region whose memory
/// that value may be: `out` for `let t = out;`, `let r = out[0];` or `let t = if c { out } else
/// { u };`. A new tensor, such as `Tensor<f32>([8])`, gives none.
///
/// A name keeps what each of its `let`s and assignments gives it, also one that comes later in
/// the loop: the next pass sees that value.
///
/// Also answers the locals that are a row of such a tensor, as `r` in `let r = out[i];`. Each
/// has one `let`, no assignment, and indices whose names keep their values.
#[allow(clippy::type_complexity)]
fn outside_memory(
    stmts: &[Statement],
) -> (
    HashMap<String, HashSet<String>>,
    HashMap<String, (String, Vec<Expr>)>,
) {
    let mut walk = OutsideMemory::default();
    loop {
        walk.changed = false;
        walk.lets.clear();
        walk.assigned.clear();
        walk.rows.clear();
        walk.block(stmts);
        if !walk.changed {
            break;
        }
    }
    let fixed = |n: &str| walk.lets.get(n).is_none_or(|&k| k == 1) && !walk.assigned.contains(n);
    let rows = walk
        .rows
        .iter()
        .filter(|(name, (_, prefix))| {
            fixed(name)
                && prefix.iter().all(|e| {
                    let mut ok = true;
                    crate::syntax::expr::visit_expr(e, &mut |e| {
                        if let Expr::Identifier(id) = e {
                            ok &= fixed(&id.name);
                        }
                    });
                    ok
                })
        })
        .map(|(name, row)| (name.clone(), row.clone()))
        .collect();
    (walk.of, rows)
}

#[derive(Default)]
struct OutsideMemory {
    of: HashMap<String, HashSet<String>>,
    /// The names that the region declares and that are in scope here.
    scope: Vec<String>,
    changed: bool,
    /// How many times the region declares each name.
    lets: HashMap<String, usize>,
    /// The names that an assignment gives a new value.
    assigned: HashSet<String>,
    /// For a `let t = out[e1]..[en];`, `t` and `(out, [e1, .., en])`.
    rows: HashMap<String, (String, Vec<Expr>)>,
}

impl OutsideMemory {
    /// Walks a block in a scope of its own. Answers what the block's value may be.
    fn block(&mut self, stmts: &[Statement]) -> HashSet<String> {
        let len = self.scope.len();
        let mut value = HashSet::new();
        for s in stmts {
            value.extend(self.stmt(s));
        }
        self.scope.truncate(len);
        value
    }

    fn stmt(&mut self, s: &Statement) -> HashSet<String> {
        use crate::syntax::stmt::Statement as S;
        match s {
            S::LetDecl(d) => {
                let v = self.value(&d.expr);
                self.give(&d.name, v);
                if let Some(row) = self.row(&d.expr) {
                    self.rows.insert(d.name.to_string(), row);
                }
                self.declare(&d.name);
            }
            S::Assign(a) => {
                let v = self.value(&a.rhs);
                self.assign(&a.lhs, v);
            }
            S::CompoundAssign(a) => {
                let v = self.value(&a.rhs);
                self.assign(&a.lhs, v);
            }
            S::ForLoop(f) => {
                self.value(&f.iterable);
                let len = self.scope.len();
                self.declare(&f.iter);
                self.block(&f.body);
                self.scope.truncate(len);
            }
            S::Loop(l) => {
                self.block(&l.body);
            }
            S::ExprStmt(e) => return self.value(&e.expr),
            S::Assert(a) => {
                self.value(&a.expr);
            }
            S::Return(r) => {
                if let Some(e) = &r.expr {
                    self.value(e);
                }
            }
            S::Break(_) | S::Continue(_) | S::MacroCall(_) | S::Drop(_) | S::Error(_) => {}
        }
        HashSet::new()
    }

    fn declare(&mut self, name: &str) {
        *self.lets.entry(name.to_string()).or_default() += 1;
        self.scope.push(name.to_string());
    }

    /// `out` and `[e1, .., en]` when `e` is `out[e1]..[en]` and `out` is from outside the region.
    fn row(&self, e: &Expr) -> Option<(String, Vec<Expr>)> {
        let mut prefix = Vec::new();
        let mut cur = crate::syntax::bare_unsafe_value(e);
        while let Expr::IndexAccess(ix) = cur {
            prefix.push((*ix.index).clone());
            cur = &ix.base;
        }
        let Expr::Identifier(id) = cur else {
            return None;
        };
        if prefix.is_empty() || self.scope.iter().any(|n| *n == *id.name) {
            return None;
        }
        prefix.reverse();
        Some((id.name.to_string(), prefix))
    }

    /// `lhs = v`: a name gets `v`. A write to an element does not change what its base is.
    fn assign(&mut self, lhs: &Expr, v: HashSet<String>) {
        match lhs {
            Expr::Identifier(id) => {
                self.assigned.insert(id.name.to_string());
                self.give(&id.name, v)
            }
            _ => {
                self.value(lhs);
            }
        }
    }

    fn give(&mut self, name: &str, v: HashSet<String>) {
        if v.is_empty() {
            return;
        }
        let names = self.of.entry(name.to_string()).or_default();
        for n in v {
            self.changed |= names.insert(n);
        }
    }

    /// A name of the region gives what it was given. Any other name is from outside it.
    fn name(&self, name: &str) -> HashSet<String> {
        if self.scope.iter().any(|n| n == name) {
            self.of.get(name).cloned().unwrap_or_default()
        } else {
            HashSet::from([name.to_string()])
        }
    }

    fn values<'e>(&mut self, es: impl IntoIterator<Item = &'e Expr>) -> HashSet<String> {
        let mut v = HashSet::new();
        for e in es {
            v.extend(self.value(e));
        }
        v
    }

    /// The names from outside the region whose memory the value of `e` may be.
    fn value(&mut self, e: &Expr) -> HashSet<String> {
        match crate::syntax::bare_unsafe_value(e) {
            Expr::Identifier(id) => self.name(&id.name),
            Expr::Number(_) | Expr::StringLiteral(_) | Expr::SizeOf(_) => HashSet::new(),
            // The index is a number, not memory.
            Expr::IndexAccess(ix) => {
                self.value(&ix.index);
                self.value(&ix.base)
            }
            Expr::FunctionCall(fc) if is_tensor_alloc_call(fc) => {
                self.values(&fc.args);
                HashSet::new()
            }
            Expr::FunctionCall(fc) => self.values(&fc.args),
            Expr::MethodCall(mc) => {
                let mut v = self.value(&mc.base);
                v.extend(self.values(&mc.args));
                v
            }
            Expr::EnumVariant(ev) => self.values(ev.payload.iter().flatten()),
            Expr::BinaryOp(b) => self.values([&*b.lhs, &*b.rhs]),
            Expr::RelationalOp(b) => self.values([&*b.lhs, &*b.rhs]),
            Expr::LogicalOp(b) => self.values([&*b.lhs, &*b.rhs]),
            Expr::Range(r) => self.values([&*r.start, &*r.end]),
            Expr::UnaryOp(u) => self.value(&u.expr),
            Expr::AsCast(c) => self.value(&c.expr),
            Expr::Borrow(b) => self.value(&b.expr),
            Expr::MemberAccess(m) => self.value(&m.base),
            Expr::Array(a) => self.values(&a.elements),
            Expr::StructInit(s) => self.values(s.fields.iter().map(|(_, e)| e)),
            Expr::If(i) => {
                self.value(&i.cond);
                let mut v = self.block(&i.then_block);
                v.extend(self.block(i.else_block.as_deref().unwrap_or_default()));
                v
            }
            Expr::Match(m) => {
                let tested = self.value(&m.expr);
                let mut v = HashSet::new();
                for arm in &m.arms {
                    let mut bound = Vec::new();
                    crate::hir::check::control::pattern_names(&arm.pattern, &mut bound);
                    let len = self.scope.len();
                    for n in &bound {
                        self.give(n, tested.clone());
                        self.declare(n);
                    }
                    v.extend(self.block(&arm.body));
                    self.scope.truncate(len);
                }
                v
            }
            // The proof refuses any other expression. Each name in it counts.
            other => {
                let mut names = Vec::new();
                crate::syntax::expr::visit_expr(other, &mut |e| {
                    if let Expr::Identifier(id) = e {
                        names.push(id.name.to_string());
                    }
                });
                names.iter().flat_map(|n| self.name(n)).collect()
            }
        }
    }
}

/// Whether each pass of a loop with this body sets `name` before it reads it: the first statement
/// at the top of the body that mentions `name` is `name = e`, and `e` does not mention `name`.
fn sets_first(body: &[Statement], name: &str) -> bool {
    use crate::hir::check::raw::expr_mentions;
    use crate::syntax::stmt::Statement as S;
    fn mentions(s: &Statement, name: &str) -> bool {
        match s {
            S::LetDecl(d) => *d.name == *name || expr_mentions(&d.expr, name),
            S::Assign(a) => expr_mentions(&a.lhs, name) || expr_mentions(&a.rhs, name),
            S::CompoundAssign(a) => expr_mentions(&a.lhs, name) || expr_mentions(&a.rhs, name),
            S::ExprStmt(e) => expr_mentions(&e.expr, name),
            S::ForLoop(f) => {
                *f.iter == *name
                    || expr_mentions(&f.iterable, name)
                    || f.body.iter().any(|s| mentions(s, name))
            }
            S::Loop(l) => l.body.iter().any(|s| mentions(s, name)),
            S::Break(_) | S::Continue(_) => false,
            S::Drop(d) => *d.name == *name,
            _ => true,
        }
    }
    match body.iter().find(|s| mentions(s, name)) {
        Some(S::Assign(a)) => {
            matches!(&a.lhs, Expr::Identifier(id) if *id.name == *name)
                && !expr_mentions(&a.rhs, name)
        }
        _ => false,
    }
}

/// Does a barrier statement appear anywhere below? This decides a loop's role in the
/// two-level walk (synchronizing loops are sequences or cooperative loops; barrier-free ones
/// are thread candidates) and which loops the coop scan must hold to uniform trips.
fn contains_barrier(stmts: &[Statement]) -> bool {
    use crate::syntax::stmt::Statement as S;
    stmts.iter().any(|s| match s {
        S::ExprStmt(e) => {
            matches!(&e.expr, Expr::FunctionCall(fc) if &*fc.name == "barrier")
        }
        S::ForLoop(f) => contains_barrier(&f.body),
        S::Loop(l) => contains_barrier(&l.body),
        _ => false,
    })
}

/// The indices of an access after its first index, which picks the row: `t[i][2]` gives
/// `[Some(2)]`. An index that is not a number is `None`.
fn columns(indices: &[&Expr]) -> Vec<Option<i64>> {
    // `indices` is outermost-last, so the row is the last one.
    let n = indices.len().saturating_sub(1);
    indices[..n]
        .iter()
        .map(|e| parallel_int_literal(e))
        .collect()
}

/// Whether two accesses to the same tensor, given by `columns`, always reach different
/// elements: they have the same number of indices, and in one position both are different
/// numbers.
fn columns_apart(a: &[Option<i64>], b: &[Option<i64>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .any(|(x, y)| matches!((x, y), (Some(x), Some(y)) if x != y))
}

/// An integer the compiler knows while compiling, for the flat walk's bounds: a literal, or
/// exact arithmetic over such literals, in the integer type the expression is computed at. The
/// checker writes a module `const` out as its literal before a split is decided, so an imported
/// constant times a number, `D * 16`, arrives here as `512 * 16` and has to fold like `512`
/// alone did.
///
/// `None` for anything the program works out at run time, such as a function parameter, and for
/// an arithmetic step whose result does not fit the expression's type or that divides by zero.
/// The trip is then a run-time value and the columns an access reaches are unknown; neither is a
/// guessed constant.
fn parallel_int_literal(e: &Expr) -> Option<i64> {
    let ty = integer_type_of(e).unwrap_or(ElementType::I32);
    let value = fold_in_type(e, &ty)?;
    i64::try_from(value).ok()
}

/// The integer type `e` is computed at. `None` when it is not an integer expression. An
/// untyped number is the language's default, `i32`; the checker fills the rest in.
fn integer_type_of(e: &Expr) -> Option<ElementType> {
    match e {
        Expr::Number(n) => Some(n.ty.clone().unwrap_or(ElementType::I32)),
        Expr::AsCast(c) => match &c.target_ty {
            crate::syntax::Type::Scalar(e) => Some(e.clone()),
            _ => None,
        },
        Expr::UnaryOp(u) => integer_type_of(&u.expr),
        Expr::BinaryOp(b) => b
            .operand_ty
            .clone()
            .or_else(|| integer_type_of(&b.lhs))
            .or_else(|| integer_type_of(&b.rhs)),
        _ => None,
    }
}

/// The values `ty` can hold.
fn int_range(ty: &ElementType) -> Option<(i128, i128)> {
    let bits = ty.int_bits()?;
    if ty.is_signed_int() {
        if bits >= 128 {
            return Some((i128::MIN, i128::MAX));
        }
        let max = (1i128 << (bits - 1)) - 1;
        Some((-max - 1, max))
    } else if ty.is_unsigned_int() {
        if bits >= 128 {
            return Some((0, i128::MAX));
        }
        // `usize` holds 0 to `i64::MAX`, so its top bit is always clear.
        let max = if *ty == ElementType::USize {
            i64::MAX as i128
        } else {
            (1i128 << bits) - 1
        };
        Some((0, max))
    } else {
        None
    }
}

/// Whether `value` fits `ty`; `None` when it does not.
fn fits(value: i128, ty: &ElementType) -> Option<i128> {
    let (lo, hi) = int_range(ty)?;
    (lo <= value && value <= hi).then_some(value)
}

/// Fold `e` as arithmetic of type `ty`. Every step must stay inside `ty`, or the answer is
/// `None`: the emitted arithmetic wraps, so a step that leaves the type is not one this can
/// report as a compile-time value.
fn fold_in_type(e: &Expr, ty: &ElementType) -> Option<i128> {
    let value = match e {
        Expr::Number(n) => n.value.parse::<i128>().ok()?,
        Expr::UnaryOp(u) if u.op == UnaryOp::Neg => fold_in_type(&u.expr, ty)?.checked_neg()?,
        Expr::AsCast(c) => {
            let target = match &c.target_ty {
                crate::syntax::Type::Scalar(e) => e,
                _ => return None,
            };
            let inner_ty = integer_type_of(&c.expr).unwrap_or(ElementType::I32);
            return fits(fold_in_type(&c.expr, &inner_ty)?, target);
        }
        Expr::BinaryOp(b) => {
            let (l, r) = (fold_in_type(&b.lhs, ty)?, fold_in_type(&b.rhs, ty)?);
            match b.op {
                BinaryOp::Add => l.checked_add(r)?,
                BinaryOp::Sub => l.checked_sub(r)?,
                BinaryOp::Mul => l.checked_mul(r)?,
                BinaryOp::Div if r != 0 => l.checked_div(r)?,
                BinaryOp::Rem if r != 0 => l.checked_rem(r)?,
                BinaryOp::Div | BinaryOp::Rem => return None,
                BinaryOp::BitAnd => l & r,
                BinaryOp::BitOr => l | r,
                BinaryOp::BitXor => l ^ r,
                // The program takes an amount modulo the width. This fold leaves an amount
                // outside the width unknown, which is safe for a bound.
                BinaryOp::Shl => {
                    let s = u32::try_from(r).ok()?;
                    if s >= ty.int_bits()? {
                        return None;
                    }
                    l.checked_shl(s)?
                }
                BinaryOp::Shr => {
                    let s = u32::try_from(r).ok()?;
                    if s >= ty.int_bits()? {
                        return None;
                    }
                    l.checked_shr(s)?
                }
                BinaryOp::MatMul => return None,
            }
        }
        _ => return None,
    };
    fits(value, ty)
}

/// `t.$extent[i]`, the read that the checker makes of `t.len()` and `t.extent(i)`: the tensor
/// `t` and the axis `i`.
pub(crate) fn extent_read(e: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::IndexAccess(ix) = e else {
        return None;
    };
    let Expr::MemberAccess(m) = &*ix.base else {
        return None;
    };
    (m.member.as_ref() == "$extent").then_some((&*m.base, &*ix.index))
}

/// Known scalar intrinsics return the same value for identical, lane-uniform arguments.
/// Resolved methods use `f32$exp` names. Calls written with a type path keep `f32::exp`.
/// A no-write contract alone does not establish this result property.
pub(crate) fn parallel_pure_call(name: &str) -> bool {
    super::call_effects::intrinsic_effects(name).uniform_for_uniform_args
}

/// An index expression written out without spans, with the operands of `+` and `*` in a fixed
/// order, so `lo + i` and `i + lo` are one key, and the loop's own variable written `$iv`, so two
/// loops of one kernel over the same rows agree. `None` for anything else, which `owns_row` never
/// accepts as a row.
fn index_key(e: &Expr, iv: &str) -> Option<String> {
    match e {
        Expr::Identifier(id) if *id.name == *iv => Some("$iv".to_string()),
        Expr::Identifier(id) => Some(id.name.to_string()),
        Expr::Number(n) => Some(n.value.to_string()),
        Expr::BinaryOp(b) => {
            let (l, r) = (index_key(&b.lhs, iv)?, index_key(&b.rhs, iv)?);
            let op = match b.op {
                BinaryOp::Add => "+",
                BinaryOp::Sub => "-",
                BinaryOp::Mul => "*",
                BinaryOp::Div => "/",
                _ => return None,
            };
            let ordered = matches!(op, "-" | "/");
            let (l, r) = if !ordered && r < l { (r, l) } else { (l, r) };
            Some(format!("({l}{op}{r})"))
        }
        _ => None,
    }
}

/// The disjointness walk behind `outer_for`: what each iteration writes, and what it reads
/// of what is written. `declared` and `used_captured` grow in program order; every `false` means
/// "reject the region", never an error.
struct ParallelScan<'p> {
    iv: String,
    declared: HashSet<String>,
    used_captured: HashSet<String>,
    /// For each name that the region gives a value to, the names from outside the region whose
    /// memory that value may be (see `outside_memory`). A write through such a local is not the
    /// pass's own.
    outside: HashMap<String, HashSet<String>>,
    /// The locals that are a row of a tensor from outside the region (see `OutsideMemory::rows`).
    rows: HashMap<String, (String, Vec<Expr>)>,
    /// Set while scanning a THREAD loop of a two-level region (Vx#379): `(block_iv, K)` where `K`
    /// is the thread loop's trip. Widens the captured-write rule to accept the affine first index
    /// `block_iv * K + iv` -- the (block, thread-iteration) pair's own row.
    affine: Option<(String, i64)>,
    /// Region-locals that are BLOCK-SHARED rather than thread-private (Vx#379 stage B): declared
    /// `Tensor<T, [..], Memory::X>::uninit()`. Any space is treated as shared -- stricter than
    /// necessary for a non-sm space, never looser. Shared changes the write rule: only a thread
    /// loop may write one, at its own IV's row.
    smem: HashSet<String>,
    /// Per-thread-loop race ledgers, reset by `TwoLevelWalk::for_item`: shared tensors this loop
    /// wrote, and shared tensors it read at a row other than its own. A tensor in both sets is a
    /// read-write race between two iterations of the same loop; a written tensor also demands a
    /// barrier as the next statement.
    smem_written: HashSet<String>,
    smem_nonown_read: HashSet<String>,
    /// Tensors from outside the region that it writes, and those it reads at a row the reading
    /// iteration may not own. A tensor in both is a race: one iteration reads a row another may
    /// be writing. The exception is in `columns_apart`.
    captured_written: HashSet<String>,
    /// For each such read, and for each write, the indices after the first (see `columns`).
    captured_nonown_read: HashMap<String, Vec<Vec<Option<i64>>>>,
    captured_write_columns: HashMap<String, Vec<Vec<Option<i64>>>>,
    /// For each tensor from outside the region, the first index of every access that reads or
    /// writes a row its pass owns, written out without spans. A written tensor reached through
    /// two different first indices, such as `o[i]` and `o[lo + i]`, is a race: one pass's
    /// `lo + i` is another pass's `i`.
    row_keys: HashMap<String, HashSet<String>>,
    /// Set while scanning a COOPERATIVE thread loop (Vx#379 stage C): admits `barrier()` as a
    /// statement (under the divergence guards below) and arms the seam checks.
    coop: bool,
    /// Whether a barrier statement is currently in a uniform position: false inside an
    /// if-expression's blocks, where threads may disagree about arriving at all.
    barrier_ok: bool,
    /// One frame per loop the scan is inside: does that loop contain a barrier? A `break` or
    /// `continue` whose innermost loop synchronizes would let one thread leave while the
    /// others wait at the bar forever.
    loop_barrier_stack: Vec<bool>,
    /// How many loops inside the region's loop the statement being walked is: 0 in its body.
    /// An `if` in that statement is at the same depth.
    depth: u32,
    /// Set by the checker, which asks why a loop stays serial: the walk goes on past a
    /// refusal, so it can see whether any write reaches memory another pass writes.
    explain: bool,
    /// The `c` of each `if iv % c == 0` the walk is inside, with `c` a number. Only every `c`th
    /// pass runs such a block, so row `iv / c` is that pass's own.
    multiple_of: Vec<i64>,
    /// The first thing other than a write that stopped the split.
    blocker: Option<Blocker>,
    /// The first thing of any kind that stopped the split. The warning for a block-and-thread
    /// kernel names it.
    refusal: Option<Blocker>,
    /// Whether a pass writes memory that another pass may write too.
    shared_write: bool,
    /// For each tensor from outside the region, where a pass first reaches a row another pass
    /// may own: a read of another row, or a second first index (see `row_keys`).
    other_row_at: HashMap<String, Span>,
    /// Whether a call to this function writes only the callee's own frame. The checker froze
    /// this fact before any body was checked; see `crate::hir::purity`.
    pure: &'p dyn Fn(&str) -> bool,
    /// The names of the region that the loop split across threads sees from before it. A thread
    /// runs many passes of that loop with one copy of each such name.
    before_split: HashSet<String>,
    /// The names of `before_split` that each pass sets first, with `v = e` at the top of the loop.
    set_each_pass: HashSet<String>,
    /// The names that a loop split across threads set. After that loop, each thread has the value
    /// of its own last pass, not the value of the last pass of the loop.
    per_thread: HashSet<String>,
    /// The names of `before_split` that a pass writes but does not set first: a tensor that a pass
    /// writes an element of, or a value it adds to. A pass may read only the elements of such a
    /// tensor that it wrote itself.
    carried: HashSet<String>,
    /// One for the split loop's body and one for each loop inside it that the walk is in.
    turns: Vec<Turn>,
    /// The element that the statement being walked writes, with the turn it belongs to. It counts
    /// as written when the statement ends, after its own reads.
    pending_element: Option<(usize, String)>,
    /// How many `if` blocks the walk is inside. A write in one may not happen.
    branch_depth: u32,
}

/// One turn of a loop in the body of a loop split across threads, or one pass of that body.
struct Turn {
    /// The loop depth and the `if` depth of a statement at the top of the loop's body.
    depth: u32,
    branch_depth: u32,
    /// The names that the loop's body gives a value to. An index with one of them may point at
    /// another element when the turn reads it than when it wrote it.
    set_in_body: HashSet<String>,
    /// The elements of `carried` tensors that this turn wrote at the top of the body, as
    /// `name[index]..` written out by `element_key`.
    written: HashSet<String>,
}

impl<'p> ParallelScan<'p> {
    fn fresh(iv: String, pure: &'p dyn Fn(&str) -> bool) -> Self {
        ParallelScan {
            iv,
            declared: HashSet::new(),
            used_captured: HashSet::new(),
            outside: HashMap::new(),
            rows: HashMap::new(),
            affine: None,
            smem: HashSet::new(),
            smem_written: HashSet::new(),
            smem_nonown_read: HashSet::new(),
            captured_written: HashSet::new(),
            captured_nonown_read: HashMap::new(),
            captured_write_columns: HashMap::new(),
            row_keys: HashMap::new(),
            coop: false,
            barrier_ok: false,
            loop_barrier_stack: Vec::new(),
            depth: 0,
            explain: false,
            multiple_of: Vec::new(),
            blocker: None,
            refusal: None,
            shared_write: false,
            other_row_at: HashMap::new(),
            before_split: HashSet::new(),
            set_each_pass: HashSet::new(),
            per_thread: HashSet::new(),
            carried: HashSet::new(),
            turns: Vec::new(),
            pending_element: None,
            branch_depth: 0,
            pure,
        }
    }

    /// Walk the body of a loop whose passes are split across threads.
    fn split_body(&mut self, body: &[Statement]) -> bool {
        let mut before = self.declared.clone();
        before.remove(&self.iv);
        let set: HashSet<String> = before
            .iter()
            .filter(|v| sets_first(body, v))
            .cloned()
            .collect();
        let mut set_in_body = HashSet::new();
        names_set(body, &mut set_in_body);
        let carried = before
            .iter()
            .filter(|v| !set.contains(*v) && !self.smem.contains(*v) && set_in_body.contains(*v))
            .cloned()
            .collect();
        let saved_before = std::mem::replace(&mut self.before_split, before);
        let saved_set = std::mem::replace(&mut self.set_each_pass, set);
        let saved_carried = std::mem::replace(&mut self.carried, carried);
        let saved_turns = std::mem::take(&mut self.turns);
        let ok = self.turn(body, 0, set_in_body);
        self.turns = saved_turns;
        let set = std::mem::replace(&mut self.set_each_pass, saved_set);
        let carried = std::mem::replace(&mut self.carried, saved_carried);
        self.per_thread.extend(set);
        self.per_thread.extend(carried);
        self.before_split = saved_before;
        ok
    }

    /// Walk one turn of a loop body at `depth`, whose statements give a value to `set_in_body`.
    fn turn(&mut self, body: &[Statement], depth: u32, set_in_body: HashSet<String>) -> bool {
        self.turns.push(Turn {
            depth,
            branch_depth: self.branch_depth,
            set_in_body,
            written: HashSet::new(),
        });
        let ok = self.stmts(body, depth);
        self.turns.pop();
        ok
    }

    /// Walk one turn of a loop inside the split loop's body.
    fn loop_turn(&mut self, body: &[Statement], depth: u32) -> bool {
        if self.turns.is_empty() {
            return self.stmts(body, depth);
        }
        let mut set_in_body = HashSet::new();
        names_set(body, &mut set_in_body);
        self.turn(body, depth, set_in_body)
    }

    /// An element of `name` at `indices` (outermost last), written out the same way at each
    /// access in one turn of `turn`. `None` when an index uses a name the turn may change.
    fn element_key(&self, name: &str, indices: &[&Expr], turn: &Turn) -> Option<String> {
        let mut key = name.to_string();
        for e in indices.iter().rev() {
            if turn
                .set_in_body
                .iter()
                .any(|n| crate::hir::check::raw::expr_mentions(e, n))
            {
                return None;
            }
            key.push_str(&format!("[{}]", index_key(e, &self.iv)?));
        }
        Some(key)
    }

    /// Whether a value of `name` may differ between threads at this point: a pass carries it to
    /// the next, or a loop that the threads share set it before.
    fn per_thread_here(&self, name: &str) -> bool {
        self.carried.contains(name)
            || (self.per_thread.contains(name) && !self.set_each_pass.contains(name))
    }

    /// A read of the element of `name` at `indices` (outermost last).
    fn element_read_ok(&mut self, name: &str, indices: &[&Expr], span: Span) -> bool {
        !self.per_thread_here(name)
            || self.turns.iter().any(|t| {
                self.element_key(name, indices, t)
                    .is_some_and(|k| t.written.contains(&k))
            })
            || self.refuse_write(
                &format!(
                    "a pass reads an element of `{name}` that it did not write first, and each \
                     thread has its own `{name}`"
                ),
                span,
            )
    }

    /// The element that the statement just walked wrote now belongs to its turn.
    fn commit_element(&mut self) {
        if let Some((i, key)) = self.pending_element.take() {
            self.turns[i].written.insert(key);
        }
    }

    /// A read of `name`. After a loop split across threads set it, each thread has its own value.
    fn read_ok(&mut self, name: &str, span: Span) -> bool {
        !self.per_thread_here(name)
            || self.refuse_write(
                &format!("it reads `{name}`, and each thread has a value of its own for `{name}`"),
                span,
            )
    }

    /// Stop the split because of `why`, at `span`. Answers whether the walk goes on: only when
    /// explaining, so the lowering still stops at the first refusal.
    fn refuse(&mut self, why: &str, span: Span) -> bool {
        if self.blocker.is_none() {
            self.blocker = Some(Blocker {
                why: why.to_string(),
                span,
            });
        }
        self.fail(why, span);
        self.explain
    }

    /// Stop the split because a write may reach memory another pass writes. A loop without
    /// `barrier()` that does this is not one meant to run in parallel, so W1033 says nothing.
    fn refuse_write(&mut self, why: &str, span: Span) -> bool {
        self.shared_write = true;
        self.fail(why, span);
        self.explain
    }

    /// Note `why` as the reason the split stopped, unless an earlier reason is noted. Always
    /// answers false, so `return self.fail(..)` stops the walk.
    fn fail(&mut self, why: &str, span: Span) -> bool {
        if self.refusal.is_none() {
            self.refusal = Some(Blocker {
                why: why.to_string(),
                span,
            });
        }
        false
    }

    /// A `let` in a two-level region (prologue or block scope). Two shapes pass: a plain
    /// expression that cannot write (the ordinary rule), and a fresh `Tensor` -- thread-private
    /// scratch when unplaced, and BLOCK-SHARED storage when its type names a space, which joins
    /// the shared-write discipline via `smem` (Vx#379 stage B).
    fn let_decl_two_level(&mut self, d: &crate::syntax::stmt::LetDeclStmt) -> bool {
        let mut is_smem = false;
        let init_ok = match crate::syntax::bare_unsafe_value(&d.expr) {
            Expr::FunctionCall(fc)
                if is_tensor_alloc_call(fc) && fc.args.iter().all(|a| self.expr(a)) =>
            {
                is_smem = tensor_alloc_placement(fc).is_some();
                true
            }
            _ => self.expr(&d.expr),
        };
        if !init_ok || !self.declare(&d.name, d.span) {
            return false;
        }
        if is_smem {
            self.smem.insert(d.name.to_string());
        }
        true
    }

    /// Record a read of `name`. Reads of captured state are always fine — but they pin the name as
    /// captured, so a later `let` of the same name rejects the region (see `declare`).
    fn note(&mut self, name: &str) {
        if !self.declared.contains(name) {
            self.used_captured.insert(name.to_string());
        }
    }

    /// The tensor from outside the region and the indices, outermost first, that the local
    /// `name` is a row of.
    fn row_of(&self, name: &str) -> Option<(String, Vec<Expr>)> {
        if !self.declared.contains(name) {
            return None;
        }
        self.rows.get(name).cloned()
    }

    /// A name from outside the region whose memory the local `name` may be, if there is one.
    fn outside_of(&self, name: &str) -> Option<&str> {
        if !self.declared.contains(name) {
            return None;
        }
        self.outside.get(name)?.iter().min().map(String::as_str)
    }

    /// A `let` (or loop IV) introduces a local — unless the name was already read as captured, or
    /// shadows the outer IV, either of which would let one spelling mean two memories.
    fn declare(&mut self, name: &str, span: Span) -> bool {
        if self.used_captured.contains(name) {
            return self.refuse(
                &format!("`{name}` is used from outside the region before a `let` of that name"),
                span,
            );
        }
        if !self.declared.is_empty() && name == self.iv && self.declared.contains(name) {
            return self.refuse(
                &format!("a `let` reuses the loop's own name, `{name}`"),
                span,
            );
        }
        self.declared.insert(name.to_string());
        true
    }

    /// A block's statements. A name its `let`s declare is region-local only until the block
    /// ends; after it, the name is whatever it was before, often a captured variable.
    fn stmts(&mut self, stmts: &[Statement], depth: u32) -> bool {
        let outer = self.declared.clone();
        let ok = stmts.iter().all(|s| self.stmt(s, depth));
        self.declared = outer;
        ok
    }

    fn stmt(&mut self, s: &Statement, depth: u32) -> bool {
        use crate::syntax::stmt::Statement as S;
        self.depth = depth;
        match s {
            S::LetDecl(d) => self.expr(&d.expr) && self.declare(&d.name, d.span),
            S::Assign(a) => {
                let ok = self.target(&a.lhs) && self.expr(&a.rhs);
                self.commit_element();
                ok
            }
            // `x op= e` both reads and writes x; `target` covers the write, `expr` the read.
            S::CompoundAssign(a) => {
                let ok = self.target(&a.lhs) && self.expr(&a.lhs) && self.expr(&a.rhs);
                self.commit_element();
                ok
            }
            S::ForLoop(inner) => {
                let Expr::Range(r) = &*inner.iterable else {
                    return self.refuse(
                        "an inner `for` loops over something other than a range",
                        inner.iterable.span(),
                    );
                };
                // Shadowing the strided IV would defeat the first-index rule.
                if *inner.iter == *self.iv
                    && !self.refuse("an inner loop reuses the loop's own name", inner.span)
                {
                    return false;
                }
                // The loop variable, like a `let` in the body, ends with the loop.
                let outer = self.declared.clone();
                if !(self.expr(&r.start)
                    && self.expr(&r.end)
                    && self.declare(&inner.iter, inner.span))
                {
                    return false;
                }
                let synchronizes = self.coop && contains_barrier(&inner.body);
                // A barrier's arrival count must not depend on the thread: a loop holding one
                // needs literal bounds, or its trip -- and with it how many times each thread
                // meets the bar -- could vary per thread and hang the block.
                if synchronizes
                    && (parallel_int_literal(&r.start).is_none()
                        || parallel_int_literal(&r.end).is_none())
                {
                    return self.fail(
                        "a loop that holds a `barrier()` has bounds that are not numbers known \
                         when compiling",
                        inner.iterable.span(),
                    );
                }
                self.loop_barrier_stack.push(synchronizes);
                // A synchronizing loop wraps: its end meets its own beginning on the next
                // iteration, and the ledgers a mid-body barrier cleared hide that seam from a
                // single pass -- so walk the body twice.
                let ok = self.loop_turn(&inner.body, depth + 1)
                    && (!synchronizes || self.loop_turn(&inner.body, depth + 1));
                self.loop_barrier_stack.pop();
                self.declared = outer;
                ok
            }
            S::Loop(l) => {
                // An infinite loop's trip is break-decided, i.e. potentially per-thread:
                // there is no uniform position for a barrier in one.
                if self.coop && contains_barrier(&l.body) {
                    return self.fail("a `loop` holds a `barrier()`", l.span);
                }
                self.loop_barrier_stack.push(false);
                let ok = self.stmts(&l.body, depth + 1);
                self.loop_barrier_stack.pop();
                ok
            }
            // Leaving or short-circuiting a synchronizing loop early desynchronizes its
            // barriers: one thread stops arriving while the rest wait.
            S::Break(_) | S::Continue(_) if *self.loop_barrier_stack.last().unwrap_or(&false) => {
                self.fail(
                    "a `break` or `continue` leaves a loop that holds a `barrier()`, so the \
                     other threads would wait at it forever",
                    s.span(),
                )
            }
            // A `break` of the outer loop stops every later iteration when serial but only the
            // current thread's stripe when strided — two different programs.
            S::Break(b) => {
                depth > 0
                    || self.refuse(
                        "a `break` would stop only one thread's share of the passes",
                        b.span,
                    )
            }
            S::Continue(_) => true,
            S::ExprStmt(e) => {
                if self.coop {
                    if let Expr::FunctionCall(fc) = &e.expr {
                        if &*fc.name == "barrier" && fc.args.is_empty() {
                            // A statement-position barrier: legal only where every thread
                            // arrives, and it retires the dirt on both ledgers.
                            if !self.barrier_ok {
                                return self.fail(
                                    "a `barrier()` is inside an `if`, so some threads may not \
                                     reach it",
                                    fc.span,
                                );
                            }
                            self.smem_written.clear();
                            self.smem_nonown_read.clear();
                            return true;
                        }
                    }
                }
                self.expr(&e.expr)
            }
            // Return, macro calls, parse errors: none of these have stridable semantics.
            // Frees nothing yet; a drop in a parallel region is decided with phase 5.
            S::Drop(_) => true,
            S::Return(r) => self.refuse("it can `return`", r.span),
            // Each pass checks its own assert. A failed one stops the program on every target,
            // also when several threads fail at once: the host aborts, an NVIDIA kernel traps, and
            // a SPIR-V or Metal kernel sets a flag that the runtime reads after the launch.
            S::Assert(a) => self.expr(&a.expr),
            S::MacroCall(_) | S::Error(_) => false,
        }
    }

    /// The left of an assignment: where does the write land?
    fn target(&mut self, lhs: &Expr) -> bool {
        match lhs {
            // A bare name: fine only if it is region-local AND thread-private. A captured scalar
            // written by every thread is the definition of a race; so is a whole-tensor write to
            // block-shared storage.
            Expr::Identifier(id) => {
                if !self.declared.contains(&*id.name) {
                    return self.refuse_write(
                        &format!(
                            "every pass writes `{}`, a name from outside the region",
                            id.name
                        ),
                        id.span,
                    );
                }
                !self.smem.contains(&*id.name)
                    || self.fail(
                        &format!(
                            "it gives the whole block-shared tensor `{}` a new value",
                            id.name
                        ),
                        id.span,
                    )
            }
            // An index chain `a[e0][e1]..`: peel to the base. A local base is thread-private
            // regardless of indices, unless it may be memory from outside the region. A captured
            // base must be indexed first by the IV, giving each iteration its own row.
            Expr::IndexAccess(_) => {
                let mut indices = Vec::new();
                let mut cur = lhs;
                while let Expr::IndexAccess(ix) = cur {
                    indices.push(&*ix.index);
                    cur = &ix.base;
                }
                let Expr::Identifier(id) = cur else {
                    return self.refuse_write(
                        "it writes an element of something that is not a named tensor",
                        lhs.span(),
                    );
                };
                // `indices` is outermost-last: `a[i][d]` pushed d then i.
                let first = match indices.last() {
                    Some(e) => *e,
                    None => return false,
                };
                if !indices.iter().all(|e| self.expr(e)) {
                    return false;
                }
                // `t` in `let t = out[i];` is a row of `out`, so a write through it writes `out`.
                if let Some((base, prefix)) = self.row_of(&id.name) {
                    let mut all = indices.clone();
                    all.extend(prefix.iter().rev());
                    return self.captured_write(&base, &all, lhs.span());
                }
                if let Some(from) = self.outside_of(&id.name) {
                    return self.refuse_write(
                        &format!(
                            "a pass writes through `{}`, which may be `{from}` from outside the \
                             region",
                            id.name
                        ),
                        lhs.span(),
                    );
                }
                if self.declared.contains(&*id.name) {
                    if !self.smem.contains(&*id.name) {
                        // Thread-private: any indexing is this thread's own. A write at the top of
                        // a loop's body gives the rest of that turn the element.
                        if let Some(t) = self.turns.last() {
                            if self.before_split.contains(&*id.name)
                                && self.depth == t.depth
                                && self.branch_depth == t.branch_depth
                            {
                                self.pending_element = self
                                    .element_key(&id.name, &indices, t)
                                    .map(|k| (self.turns.len() - 1, k));
                            }
                        }
                        return true;
                    }
                    // Block-shared (Vx#379 stage B): writable only from a thread loop
                    // (`affine` is Some exactly there), one row per iteration, the row being
                    // the loop's own IV. The ledger feeds the barrier-after-write rule at the
                    // items level and the seam checks here.
                    if self.affine.is_none() {
                        return self.fail(
                            &format!(
                                "it writes the block-shared tensor `{}` outside a loop that \
                                 the threads share",
                                id.name
                            ),
                            lhs.span(),
                        );
                    }
                    // The write-after-read seam: rows a neighbour read since the last barrier
                    // (the next tile's fill racing this tile's consume). Only a barrier
                    // between the two orders them.
                    if self.smem_nonown_read.contains(&*id.name) {
                        return self.fail(
                            &format!(
                                "it writes `{}` after a pass read another pass's row of it, \
                                 with no `barrier()` between",
                                id.name
                            ),
                            lhs.span(),
                        );
                    }
                    self.smem_written.insert(id.name.to_string());
                    return matches!(first, Expr::Identifier(fid) if *fid.name == *self.iv)
                        || self.fail(
                            &format!(
                                "a pass writes a row of the block-shared tensor `{}` that is \
                                 not the row its loop variable `{}` picks",
                                id.name, self.iv
                            ),
                            lhs.span(),
                        );
                }
                self.captured_write(&id.name, &indices, lhs.span())
            }
            // A write through a pointer, a field or anything else may reach any memory.
            _ => self.refuse_write("it writes through a pointer or a field", lhs.span()),
        }
    }

    /// A write to the element `indices` (outermost last) of `name`, a tensor from outside the
    /// region.
    fn captured_write(&mut self, name: &str, indices: &[&Expr], at: Span) -> bool {
        self.note(name);
        self.captured_written.insert(name.to_string());
        if !self.owns_row(indices) {
            let iv = &self.iv;
            let why = match (&self.affine, indices.last()) {
                (Some((bq, k)), Some(first)) if self.pass_row(first) => format!(
                    "each block runs the loop over `{iv}`, so all blocks write the same rows of \
                     `{name}`. A row such as `{bq} * {k} + {iv}` is different in each block"
                ),
                _ => format!(
                    "the compiler cannot show that each pass of the loop over `{iv}` writes a \
                     different element of `{name}`"
                ),
            };
            return self.refuse_write(&why, at);
        }
        self.record_row(name, indices, at);
        self.captured_write_columns
            .entry(name.to_string())
            .or_default()
            .push(columns(indices));
        true
    }

    /// Note which row of `name` an access the current pass owns goes to; see `row_keys`.
    fn record_row(&mut self, name: &str, indices: &[&Expr], at: Span) {
        let Some(first) = indices.last() else {
            return;
        };
        if let Some(mut key) = index_key(first, &self.iv) {
            // `c[j][i][2]` and `c[j][3][i]` keep the blocks apart in different places. Block 3
            // and block 2 both reach `c[j][3][2]`, so the two accesses get different keys.
            if !self.affine_first(first) && !self.block_row_write(indices) {
                if let Some(pos) = self.block_column(indices) {
                    key = format!("{key}@{pos}");
                }
            }
            let keys = self.row_keys.entry(name.to_string()).or_default();
            keys.insert(key);
            if keys.len() > 1 {
                self.other_row_at.entry(name.to_string()).or_insert(at);
            }
        }
    }

    /// `iv + e`, `e + iv`, `iv - e` or `e - iv`, where `e` does not change during the loop: it
    /// is made of numbers and names from outside the region, which the region cannot write
    /// (`target` refuses a write to one). Each pass then reaches a different row.
    fn offset_first(&self, e: &Expr) -> bool {
        let Expr::BinaryOp(b) = e else {
            return false;
        };
        if !matches!(b.op, BinaryOp::Add | BinaryOp::Sub) {
            return false;
        }
        let is_iv = |x: &Expr| matches!(x, Expr::Identifier(id) if *id.name == *self.iv);
        (is_iv(&b.lhs) && self.loop_invariant(&b.rhs))
            || (is_iv(&b.rhs) && self.loop_invariant(&b.lhs))
    }

    /// `iv / c` inside an `if iv % c == 0`: the passes that run the block are `c` apart, so each
    /// reaches a different row.
    fn group_first(&self, e: &Expr) -> bool {
        let Expr::BinaryOp(b) = e else {
            return false;
        };
        b.op == BinaryOp::Div
            && matches!(&*b.lhs, Expr::Identifier(id) if *id.name == *self.iv)
            && parallel_int_literal(&b.rhs).is_some_and(|c| self.multiple_of.contains(&c))
    }

    /// The `c` of `cond` when it is `iv % c == 0`, with `c` a positive number.
    fn multiple_required(&self, cond: &Expr) -> Option<i64> {
        let Expr::RelationalOp(r) = cond else {
            return None;
        };
        let Expr::BinaryOp(b) = &*r.lhs else {
            return None;
        };
        let iv_rem = b.op == BinaryOp::Rem
            && matches!(&*b.lhs, Expr::Identifier(id) if *id.name == *self.iv);
        (r.op == RelationalOp::Eq && iv_rem && parallel_int_literal(&r.rhs) == Some(0))
            .then(|| parallel_int_literal(&b.rhs))
            .flatten()
            .filter(|c| *c > 0)
    }

    /// Whether `e` has the same value on every pass: numbers, and names from outside the region.
    fn loop_invariant(&self, e: &Expr) -> bool {
        match e {
            Expr::Number(_) => true,
            Expr::Identifier(id) => *id.name != *self.iv && !self.declared.contains(&*id.name),
            Expr::BinaryOp(b) => {
                matches!(b.op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
                    && self.loop_invariant(&b.lhs)
                    && self.loop_invariant(&b.rhs)
            }
            _ => false,
        }
    }

    /// Whether the index chain `indices` (outermost-last, as `target` collects it) names a row
    /// the current iteration owns. In a loop of threads, the row must also depend on the block.
    fn owns_row(&self, indices: &[&Expr]) -> bool {
        let Some(first) = indices.last() else {
            return false;
        };
        if self.affine.is_some() {
            // Each block runs the loop of threads, so a row that only `iv` picks is a row of
            // every block. A later index that is the variable of the loop over blocks, as in
            // `c[j][i]`, keeps the blocks apart.
            return self.affine_first(first)
                || self.block_row_write(indices)
                || (self.pass_row(first) && self.block_column(indices).is_some());
        }
        self.pass_row(first)
    }

    /// In a loop of threads, the position (0 for the row) of the first index after the row that
    /// is the variable of the loop over blocks.
    fn block_column(&self, indices: &[&Expr]) -> Option<usize> {
        let (bq, _) = self.affine.as_ref()?;
        let row = indices.len().checked_sub(1)?;
        (0..row)
            .rev()
            .find(|&k| matches!(indices[k], Expr::Identifier(id) if *id.name == **bq))
            .map(|k| row - k)
    }

    /// Whether `first`, the first index, is a different row on each pass of the loop over `iv`.
    fn pass_row(&self, first: &Expr) -> bool {
        matches!(first, Expr::Identifier(fid) if *fid.name == *self.iv)
            || self.offset_first(first)
            || self.group_first(first)
    }

    /// A tensor from outside the region that the loop writes and that a pass reaches at a row
    /// another pass may own, with where it does: a pass reads a row it may not own, or reaches
    /// the tensor through two different first indices.
    fn shared_row(&self) -> Option<(String, Span)> {
        let mut names: Vec<&String> = self.captured_written.iter().collect();
        names.sort();
        names
            .into_iter()
            .find(|name| {
                self.reads_a_written_element(name)
                    || self.row_keys.get(*name).is_some_and(|keys| keys.len() > 1)
            })
            .map(|name| {
                let at = self.other_row_at.get(name).copied().unwrap_or_default();
                (name.clone(), at)
            })
    }

    /// Whether a read of a row that a pass may not own can reach an element that a pass of the
    /// loop writes. A read of `t[i][0]` cannot reach a write to `t[k][2]`.
    fn reads_a_written_element(&self, name: &str) -> bool {
        let Some(reads) = self.captured_nonown_read.get(name) else {
            return false;
        };
        let writes = self.captured_write_columns.get(name);
        reads
            .iter()
            .any(|r| writes.is_none_or(|ws| ws.iter().any(|w| !columns_apart(w, r))))
    }

    /// The third captured-write ownership form (Vx#379 R3): the BLOCK owns the row and the
    /// THREADS partition its columns by residue -- `s[bq][t + x * K]` with `bq` the block IV,
    /// `t` this thread loop's IV, and `K` exactly its trip. Distinct threads write distinct
    /// residues mod K; distinct blocks write distinct rows; and `x` may be ANY declared local
    /// (a serial loop IV, typically), because whatever it evaluates to, the residue -- the
    /// ownership class -- is still `t`. This is the shape a block-per-row reduction sweep
    /// writes: a coalesced softmax's exp pass, thread `t` touching columns t, t+K, t+2K...
    fn block_row_write(&self, indices: &[&Expr]) -> bool {
        let Some((bq, k)) = &self.affine else {
            return false;
        };
        // Exactly [second, first]: rank-2, row then column, nothing deeper.
        if indices.len() != 2 {
            return false;
        }
        let first = indices[1];
        let second = indices[0];
        if !matches!(first, Expr::Identifier(fid) if *fid.name == **bq) {
            return false;
        }
        let is_iv = |x: &Expr| matches!(x, Expr::Identifier(id) if *id.name == *self.iv);
        if is_iv(second) {
            return true; // bare `t`: one column per thread
        }
        let Expr::BinaryOp(b) = second else {
            return false;
        };
        if !matches!(b.op, BinaryOp::Add) {
            return false;
        }
        let is_scaled_local = |x: &Expr| -> bool {
            let Expr::BinaryOp(m) = x else {
                return false;
            };
            if !matches!(m.op, BinaryOp::Mul) {
                return false;
            }
            let stride_of = |e: &Expr| parallel_int_literal(e) == Some(*k);
            let local_of = |e: &Expr| {
                matches!(e, Expr::Identifier(id)
                    if *id.name != *self.iv && *id.name != **bq && self.declared.contains(&*id.name))
            };
            (local_of(&m.lhs) && stride_of(&m.rhs)) || (stride_of(&m.lhs) && local_of(&m.rhs))
        };
        (is_iv(&b.lhs) && is_scaled_local(&b.rhs)) || (is_scaled_local(&b.lhs) && is_iv(&b.rhs))
    }

    /// The two-level widening of the first-index rule (Vx#379): `block_iv * K + iv` in either
    /// operand order, with `K` exactly the thread loop's trip -- see `two_level` for why
    /// the multiplier must equal the trip.
    fn affine_first(&self, e: &Expr) -> bool {
        let Some((bq, k)) = &self.affine else {
            return false;
        };
        let Expr::BinaryOp(b) = e else {
            return false;
        };
        if !matches!(b.op, BinaryOp::Add) {
            return false;
        }
        let is_scaled_block = |x: &Expr| -> bool {
            let Expr::BinaryOp(m) = x else {
                return false;
            };
            matches!(m.op, BinaryOp::Mul)
                && ((matches!(&*m.lhs, Expr::Identifier(id) if *id.name == **bq)
                    && parallel_int_literal(&m.rhs) == Some(*k))
                    || (matches!(&*m.rhs, Expr::Identifier(id) if *id.name == **bq)
                        && parallel_int_literal(&m.lhs) == Some(*k)))
        };
        let is_iv = |x: &Expr| matches!(x, Expr::Identifier(id) if *id.name == *self.iv);
        (is_scaled_block(&b.lhs) && is_iv(&b.rhs)) || (is_iv(&b.lhs) && is_scaled_block(&b.rhs))
    }

    /// A read-position expression: allowed unless it could hide a write (a call, a print, a
    /// transfer) or is a construct this walk has no sound story for.
    fn expr(&mut self, e: &Expr) -> bool {
        // `t.len()` and `t.extent(i)` read the shape of `t`, and no pass writes a shape.
        if let Some((of, axis)) = extent_read(e) {
            let mut root = of;
            let mut indices = vec![axis];
            while let Expr::IndexAccess(step) = root {
                indices.push(&*step.index);
                root = &step.base;
            }
            let Expr::Identifier(id) = root else {
                return self.expr(of) && self.expr(axis);
            };
            self.note(&id.name);
            return self.read_ok(&id.name, id.span) && indices.iter().all(|i| self.expr(i));
        }
        match e {
            // A name read whole may read every row of it.
            Expr::Identifier(id) => {
                self.note(&id.name);
                if !self.read_ok(&id.name, id.span) {
                    return false;
                }
                if !self.declared.contains(&*id.name) {
                    self.captured_nonown_read
                        .entry(id.name.to_string())
                        .or_default()
                        .push(Vec::new());
                    self.other_row_at
                        .entry(id.name.to_string())
                        .or_insert(id.span);
                }
                true
            }
            Expr::Number(_) | Expr::StringLiteral(_) | Expr::SizeOf(_) => true,
            // A `match` arm can name the payload, so the payload is a read.
            Expr::EnumVariant(ev) => ev.payload.iter().flatten().all(|e| self.expr(e)),
            Expr::BinaryOp(b) => self.expr(&b.lhs) && self.expr(&b.rhs),
            Expr::RelationalOp(b) => self.expr(&b.lhs) && self.expr(&b.rhs),
            Expr::LogicalOp(b) => self.expr(&b.lhs) && self.expr(&b.rhs),
            Expr::UnaryOp(u) => self.expr(&u.expr),
            Expr::AsCast(c) => self.expr(&c.expr),
            Expr::IndexAccess(_) => {
                let mut root = e;
                let mut indices = Vec::new();
                while let Expr::IndexAccess(step) = root {
                    indices.push(&*step.index);
                    root = &step.base;
                }
                let Expr::Identifier(id) = root else {
                    return self.expr(root) && indices.iter().all(|i| self.expr(i));
                };
                // Ledger for the same-loop shared read/write race check (Vx#379 stage B): a
                // read of a block-shared tensor at a row other than the thread loop's own IV.
                // Reading a neighbour's row is exactly what a consume phase does to a tile the
                // FILL phase wrote -- legal across a barrier, a race within one loop.
                if self.affine.is_some() && self.smem.contains(&*id.name) {
                    let own = matches!(
                        indices.last(),
                        Some(Expr::Identifier(fid)) if *fid.name == *self.iv
                    );
                    if !own {
                        // The read-after-write seam: a neighbour's row of a tensor
                        // written since the last barrier -- the fill may not be
                        // visible yet. Legal only across a barrier.
                        if self.smem_written.contains(&*id.name) {
                            return self.fail(
                                &format!(
                                    "a pass reads another pass's row of `{}` after it was \
                                     written, with no `barrier()` between",
                                    id.name
                                ),
                                e.span(),
                            );
                        }
                        self.smem_nonown_read.insert(id.name.to_string());
                    }
                }
                // A row of a tensor from outside the region that this iteration may not own.
                if !self.declared.contains(&*id.name) {
                    if self.owns_row(&indices) {
                        self.record_row(&id.name, &indices, e.span());
                    } else {
                        self.captured_nonown_read
                            .entry(id.name.to_string())
                            .or_default()
                            .push(columns(&indices));
                        self.other_row_at
                            .entry(id.name.to_string())
                            .or_insert(e.span());
                    }
                }
                self.note(&id.name);
                self.element_read_ok(&id.name, &indices, id.span)
                    && indices.iter().all(|i| self.expr(i))
            }
            Expr::MemberAccess(m) => self.expr(&m.base),
            Expr::Array(a) => a.elements.iter().all(|el| self.expr(el)),
            Expr::Range(r) => self.expr(&r.start) && self.expr(&r.end),
            // The checker has already rewritten `.exp()` into `f32$exp(x)` by the time this walk
            // runs, so calls are the shape scalar math arrives in. Only the known-pure intrinsics
            // pass; any other call could write through an argument and rejects the region. A
            // `Borrow` shows up when such an intrinsic takes `&self` — harmless only immutably.
            Expr::FunctionCall(fc) => {
                let pure = (self.pure)(&fc.name) || self.refuse(&call_blocker(&fc.name), fc.span);
                pure && fc.args.iter().all(|a| self.expr(a))
            }
            // A `&mut` borrow may be written through, anywhere.
            Expr::Borrow(b) => {
                (!b.is_mut || self.refuse_write("it takes a `&mut` borrow", e.span()))
                    && self.expr(&b.expr)
            }
            // Belt for the pre-rewrite spelling, should this walk ever run on an unchecked AST: a
            // method rooted at a captured name, or at a local that may be one, is refused (`&mut
            // self` mutation is a write this walk cannot see). On any other local or a computed
            // scalar it is thread-private.
            Expr::MethodCall(mc) => {
                let mut root = &*mc.base;
                while let Expr::IndexAccess(ix) = root {
                    root = &ix.base;
                }
                if let Expr::Identifier(id) = root {
                    if (!self.declared.contains(&*id.name) || self.outside_of(&id.name).is_some())
                        && !self.refuse_write(
                            &format!("it calls a method on `{}`, which may change it", id.name),
                            mc.span,
                        )
                    {
                        return false;
                    }
                }
                self.expr(&mc.base) && mc.args.iter().all(|a| self.expr(a))
            }
            Expr::If(i) => {
                // An `if` is no loop, so its blocks are at the loop depth of the statement it is
                // in, and a `break` in them leaves that loop. Threads may disagree about entering
                // a branch, so no barrier position inside one is uniform.
                let depth = self.depth;
                let saved = self.barrier_ok;
                self.barrier_ok = false;
                // `iv % c == 0` holds only in the `then` block.
                let outer = self.multiple_of.len();
                let multiple = self.multiple_required(&i.cond);
                self.multiple_of.extend(multiple);
                self.branch_depth += 1;
                let then_ok = self.expr(&i.cond) && self.stmts(&i.then_block, depth);
                self.multiple_of.truncate(outer);
                let ok = then_ok && i.else_block.as_ref().is_none_or(|b| self.stmts(b, depth));
                self.branch_depth -= 1;
                self.barrier_ok = saved;
                ok
            }
            // Each arm is like a block of an `if`. A name in its pattern is a local of the arm,
            // like a `let`.
            Expr::Match(m) => {
                let depth = self.depth;
                let saved = self.barrier_ok;
                self.barrier_ok = false;
                self.branch_depth += 1;
                let ok = self.expr(&m.expr)
                    && m.arms.iter().all(|arm| {
                        let mut bound = Vec::new();
                        crate::hir::check::control::pattern_names(&arm.pattern, &mut bound);
                        let at = if arm.span == Span::default() {
                            m.span
                        } else {
                            arm.span
                        };
                        let outer = self.declared.clone();
                        let ok = bound.iter().all(|n| self.declare(n, at))
                            && self.stmts(&arm.body, depth);
                        self.declared = outer;
                        ok
                    });
                self.branch_depth -= 1;
                self.barrier_ok = saved;
                ok
            }
            // A struct or a tuple value is a local of the pass. Its fields are reads.
            Expr::StructInit(s) => s.fields.iter().all(|(_, e)| self.expr(e)),
            // Everything else — calls, prints, transfers, spawns, closures, borrows, raw pointers,
            // inline MLIR, autodiff — is either a possible write or a construct with no sound
            // striding story. Reject; the loop stays serial.
            other => self.refuse(&format!("it holds {}", construct(other)), other.span()),
        }
    }
}

/// Why a call stops the split. Only a call to a function known to write nothing can run on
/// every thread at once.
fn call_blocker(name: &str) -> String {
    // A method or a generic function's instance has a `$` in its name, which the program
    // never spelled; the warning's position shows which call it is.
    if name.contains('$') {
        "it calls a function that the compiler cannot show writes nothing".to_string()
    } else {
        format!("it calls `{name}`, which the compiler cannot show writes nothing")
    }
}

/// What an expression the walk does not split is, for a warning.
fn construct(e: &Expr) -> &'static str {
    match e {
        Expr::InlineMlir(_) => "inline MLIR, which the compiler cannot see into",
        Expr::Transfer(_) => "a `transfer`",
        Expr::SpawnOn(_) => "a `spawn` of its own",
        Expr::Closure(_) => "a closure",
        Expr::UnsafeBlock(_) => "an `unsafe` block",
        Expr::IndirectCall(_) => "a call through a function value",
        Expr::Dereference(_) => "a read through `*`",
        _ => "an expression that is not split across threads",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;
    use crate::parser::Parser;

    /// The split the checker records on the one `spawn` region of function `name`.
    fn split_of_function(input: &str, name: &str) -> SpawnSplit {
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        let mut program = parser.parse().expect("the test program parses");

        let program_arr = [program.clone()];
        let env = crate::hir::env::GlobalAstEnv::build(&program_arr);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = crate::hir::TypeChecker::new(&env, &mut worker);
        for f in &mut program.functions {
            checker.check_function(f);
        }

        let func = program
            .functions
            .iter()
            .find(|f| f.name.as_ref() == name)
            .unwrap_or_else(|| panic!("the test program declares `{name}`"));
        let mut found = None;
        crate::syntax::visit_exprs(&func.body, &mut |e| {
            if let Expr::SpawnOn(sp) = e {
                found = Some(sp.split.clone());
            }
        });
        found.unwrap_or_else(|| panic!("`{name}` holds a `spawn` region"))
    }

    /// A bound written as a `const` times a number folds to its value, so the loop gets a
    /// compile-time trip count and can be split. Before this folded, only a bare literal did,
    /// and this loop was `trip: 0`, as if the bound were known only at run time.
    #[test]
    fn a_constant_times_a_number_gives_the_split_its_trip() {
        let input = r#"
const D : i32 = 512;

fn product() -> f32 {
    let mut o = Tensor<f32, [8192, 1], Memory::GPU_HBM>::new();
    spawn on(Topology::GPU) {
        for r in 0..D * 16 {
            o[r][0] = 1.0;
        }
    }
    return o[0][0];
}
"#;
        assert_eq!(
            split_of_function(input, "product"),
            SpawnSplit::Flat {
                index: 0,
                trip: 8192
            },
            "`D * 16` is 8192 at compile time, so the loop is split into 8192 passes"
        );
    }

    /// A bound whose arithmetic does not fit the expression's type has no compile-time trip
    /// count. The emitted `i32` multiply wraps, so the loop's end is a negative number and it
    /// runs no passes; a trip of 3200000000 would size the launch for passes the loop never
    /// makes. The trip is worked out at run time instead.
    #[test]
    fn an_overflowing_bound_leaves_the_trip_to_run_time() {
        let input = r#"
const D : i32 = 200000000;

fn product() -> f32 {
    let mut o = Tensor<f32, [8192, 1], Memory::GPU_HBM>::new();
    spawn on(Topology::GPU) {
        for r in 0..D * 16 {
            o[r][0] = 1.0;
        }
    }
    return o[0][0];
}
"#;
        assert_eq!(
            split_of_function(input, "product"),
            SpawnSplit::Flat { index: 0, trip: 0 },
            "`D * 16` does not fit `i32`, so the trip is worked out at run time"
        );
    }

    /// A bound that is a function parameter is still a run-time value: it has no compile-time
    /// trip count, and the launch computes the trip instead.
    #[test]
    fn a_parameter_bound_leaves_the_trip_to_run_time() {
        let input = r#"
fn fill(n : i32) -> f32 {
    let mut o = Tensor<f32, [8192, 1], Memory::GPU_HBM>::new();
    spawn on(Topology::GPU) {
        for r in 0..n {
            o[r][0] = 1.0;
        }
    }
    return o[0][0];
}
"#;
        assert_eq!(
            split_of_function(input, "fill"),
            SpawnSplit::Flat { index: 0, trip: 0 },
            "`n` is known only at run time, so the trip is `RUN_TIME_TRIP`"
        );
    }
}
