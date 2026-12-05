//===- checker_snapshot.rs - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//! A copy of all the state of the checker, to check a piece of code and then put the state
//! back. The second check of a loop body uses it (`check_block_as` in `stmt.rs`).

use super::env::*;
use super::*;
use std::collections::HashMap;

/// All the state that a [`TypeChecker`] owns, and the state of its worker. The solver process is
/// not part of it: a proof leaves no state in the solver.
#[derive(Clone)]
pub(crate) struct CheckerSnapshot {
    worker: crate::session::LocalWorkerState,
    scopes: Vec<HashMap<crate::symbol::Symbol, (Type, Topology)>>,
    allow_cross_topology: bool,
    print_borrow_clauses: Option<crate::symbol::Symbol>,
    trusted: Option<std::collections::BTreeSet<crate::hir::check::audit::Trusted>>,
    borrow_clause_errors: std::collections::HashSet<(Span, String)>,
    errors: crate::diagnostic::DiagnosticsVec,
    in_unsafe_block: bool,
    tokens: Vec<(crate::symbol::Symbol, Span, usize)>,
    closure_body_next: bool,
    last_block_has_a_never_statement: bool,
    in_unsafe_fn: bool,
    in_written_unsafe_block: bool,
    unsafe_op_seen: bool,
    active_topology: Topology,
    active_device_declares_dtypes: bool,
    region_element_reports: std::collections::HashSet<(usize, usize, crate::syntax::ElementType)>,
    borrow: crate::hir::borrow_cx::BorrowCx,
    speculating: bool,
    kept_from_probe: Option<Vec<crate::diagnostic::Diagnostic>>,
    unroll_candidates: Vec<UnrollCandidate>,
    unreadable_reported: std::collections::HashSet<crate::syntax::Span>,
    device_spawn: Option<crate::syntax::Span>,
    indexed_name: Option<crate::symbol::Symbol>,
    value_unused: bool,
    cancel_loops: Vec<Option<Vec<String>>>,
    extent_homes: HashMap<crate::symbol::Symbol, (crate::symbol::Symbol, usize)>,
    in_drop: bool,
    in_wait_limit: bool,
    within_depth: usize,
    within_bodies: std::collections::HashSet<crate::syntax::Span>,
    closure_copies: Vec<crate::hir::check::closure_copies::ClosureCopy>,
    let_closure: Option<crate::syntax::Span>,
    checking_assign_lhs: bool,
    borrowed_name: Option<crate::syntax::Span>,
    whole_value_name: Option<crate::syntax::Span>,
    checking_field_base: bool,
    next_id: u32,
    current_return_type: Option<Type>,
    current_function: String,
    current_assignment_target: Option<String>,
    pending_lets: Vec<(String, usize)>,
    used_vars: std::collections::HashSet<crate::symbol::Symbol>,
    declared_vars: Vec<(crate::symbol::Symbol, crate::syntax::Span)>,
    declared_names: std::collections::HashSet<crate::symbol::Symbol>,
    proof_cache: Option<super::stmt::ProofCache>,
    declared_mut_vars: Vec<(crate::symbol::Symbol, crate::syntax::Span)>,
    literal_typed_lets: std::collections::HashMap<String, usize>,
    string_literal_lets: std::collections::HashMap<String, (usize, usize)>,
    changed_vars: std::collections::HashSet<String>,
    fact_change_frames: Vec<Vec<(String, bool)>>,
    old_values: crate::hir::check::old_values::OldValues,
    exit_values: Vec<ElementType>,
    end_values: Vec<ElementType>,
    pointer_facts: crate::hir::check::pointer_facts::PointerFacts,
    pointer_fact_ids: usize,
    method_call_written: Option<(crate::symbol::Symbol, crate::syntax::Span)>,
    pointer_loops: Vec<crate::hir::check::pointer_facts::LoopExit>,
    invariant_loops: Vec<crate::hir::stmt::InvariantLoop>,
    pointer_branches: Vec<String>,
    pointer_function: crate::hir::check::pointer_facts::PointerFunction,
    tasks: crate::hir::check::tasks::TaskCx,
    expected_type: Option<Type>,
    consteval: crate::hir::check_state::ConstEvalState,
    mono: crate::hir::check_state::MonoState,
    seam: crate::hir::check_state::SeamState,
    traffic: crate::hir::check_state::TrafficState,
    lane_reductions: HashMap<crate::syntax::Span, u64>,
    lane_copies_out: HashMap<crate::syntax::Span, Vec<u64>>,
    block_register_tiles: Vec<(String, crate::syntax::Span, crate::syntax::Type)>,
    across_register_indices: Vec<(String, String, crate::syntax::Span)>,
}

impl<'a> TypeChecker<'a> {
    /// A copy of the state now.
    pub(crate) fn snapshot(&self) -> CheckerSnapshot {
        // Every field is named here, with no `..`: a new field of the checker does not compile
        // until this function and `restore` handle it.
        let TypeChecker {
            worker,
            env: _,
            transfer_cost_graph: _,
            scopes,
            allow_cross_topology,
            print_borrow_clauses,
            trusted,
            borrow_clause_errors,
            errors,
            in_unsafe_block,
            tokens,
            closure_body_next,
            last_block_has_a_never_statement,
            in_unsafe_fn,
            in_written_unsafe_block,
            unsafe_op_seen,
            active_topology,
            active_device_declares_dtypes,
            region_element_reports,
            borrow,
            speculating,
            kept_from_probe,
            unroll_candidates,
            unreadable_reported,
            device_spawn,
            indexed_name,
            value_unused,
            cancel_loops,
            extent_homes,
            in_drop,
            in_wait_limit,
            within_depth,
            within_bodies,
            closure_copies,
            let_closure,
            checking_assign_lhs,
            borrowed_name,
            whole_value_name,
            checking_field_base,
            next_id,
            current_return_type,
            current_function,
            current_assignment_target,
            pending_lets,
            used_vars,
            declared_vars,
            declared_names,
            proof_cache,
            declared_mut_vars,
            literal_typed_lets,
            string_literal_lets,
            changed_vars,
            fact_change_frames,
            old_values,
            exit_values,
            end_values,
            pointer_facts,
            pointer_fact_ids,
            method_call_written,
            pointer_loops,
            invariant_loops,
            pointer_branches,
            pointer_function,
            tasks,
            expected_type,
            consteval,
            mono,
            seam,
            traffic,
            lane_reductions,
            lane_copies_out,
            block_register_tiles,
            across_register_indices,
        } = self;
        CheckerSnapshot {
            worker: (**worker).clone(),
            scopes: scopes.clone(),
            allow_cross_topology: *allow_cross_topology,
            print_borrow_clauses: print_borrow_clauses.clone(),
            trusted: trusted.clone(),
            borrow_clause_errors: borrow_clause_errors.clone(),
            errors: errors.clone(),
            in_unsafe_block: *in_unsafe_block,
            tokens: tokens.clone(),
            closure_body_next: *closure_body_next,
            last_block_has_a_never_statement: *last_block_has_a_never_statement,
            in_unsafe_fn: *in_unsafe_fn,
            in_written_unsafe_block: *in_written_unsafe_block,
            unsafe_op_seen: *unsafe_op_seen,
            active_topology: active_topology.clone(),
            active_device_declares_dtypes: *active_device_declares_dtypes,
            region_element_reports: region_element_reports.clone(),
            borrow: borrow.clone(),
            speculating: *speculating,
            kept_from_probe: kept_from_probe.clone(),
            unroll_candidates: unroll_candidates.clone(),
            unreadable_reported: unreadable_reported.clone(),
            device_spawn: *device_spawn,
            indexed_name: indexed_name.clone(),
            value_unused: *value_unused,
            cancel_loops: cancel_loops.clone(),
            extent_homes: extent_homes.clone(),
            in_drop: *in_drop,
            in_wait_limit: *in_wait_limit,
            within_depth: *within_depth,
            within_bodies: within_bodies.clone(),
            closure_copies: closure_copies.clone(),
            let_closure: *let_closure,
            checking_assign_lhs: *checking_assign_lhs,
            borrowed_name: *borrowed_name,
            whole_value_name: *whole_value_name,
            checking_field_base: *checking_field_base,
            next_id: *next_id,
            current_return_type: current_return_type.clone(),
            current_function: current_function.clone(),
            current_assignment_target: current_assignment_target.clone(),
            pending_lets: pending_lets.clone(),
            used_vars: used_vars.clone(),
            declared_vars: declared_vars.clone(),
            declared_names: declared_names.clone(),
            proof_cache: proof_cache.clone(),
            declared_mut_vars: declared_mut_vars.clone(),
            literal_typed_lets: literal_typed_lets.clone(),
            string_literal_lets: string_literal_lets.clone(),
            changed_vars: changed_vars.clone(),
            fact_change_frames: fact_change_frames.clone(),
            old_values: old_values.clone(),
            exit_values: exit_values.clone(),
            end_values: end_values.clone(),
            pointer_facts: pointer_facts.clone(),
            pointer_fact_ids: *pointer_fact_ids,
            method_call_written: method_call_written.clone(),
            pointer_loops: pointer_loops.clone(),
            invariant_loops: invariant_loops.clone(),
            pointer_branches: pointer_branches.clone(),
            pointer_function: pointer_function.clone(),
            tasks: tasks.clone(),
            expected_type: expected_type.clone(),
            consteval: consteval.clone(),
            mono: mono.clone(),
            seam: seam.clone(),
            traffic: traffic.clone(),
            lane_reductions: lane_reductions.clone(),
            lane_copies_out: lane_copies_out.clone(),
            block_register_tiles: block_register_tiles.clone(),
            across_register_indices: across_register_indices.clone(),
        }
    }

    /// Puts the state of `snapshot` back. The solver process stays as it is.
    pub(crate) fn restore(&mut self, snapshot: CheckerSnapshot) {
        let CheckerSnapshot {
            worker,
            scopes,
            allow_cross_topology,
            print_borrow_clauses,
            trusted,
            borrow_clause_errors,
            errors,
            in_unsafe_block,
            tokens,
            closure_body_next,
            last_block_has_a_never_statement,
            in_unsafe_fn,
            in_written_unsafe_block,
            unsafe_op_seen,
            active_topology,
            active_device_declares_dtypes,
            region_element_reports,
            borrow,
            speculating,
            kept_from_probe,
            unroll_candidates,
            unreadable_reported,
            device_spawn,
            indexed_name,
            value_unused,
            cancel_loops,
            extent_homes,
            in_drop,
            in_wait_limit,
            within_depth,
            within_bodies,
            closure_copies,
            let_closure,
            checking_assign_lhs,
            borrowed_name,
            whole_value_name,
            checking_field_base,
            next_id,
            current_return_type,
            current_function,
            current_assignment_target,
            pending_lets,
            used_vars,
            declared_vars,
            declared_names,
            proof_cache,
            declared_mut_vars,
            literal_typed_lets,
            string_literal_lets,
            changed_vars,
            fact_change_frames,
            old_values,
            exit_values,
            end_values,
            pointer_facts,
            pointer_fact_ids,
            method_call_written,
            pointer_loops,
            invariant_loops,
            pointer_branches,
            pointer_function,
            tasks,
            expected_type,
            consteval,
            mono,
            seam,
            traffic,
            lane_reductions,
            lane_copies_out,
            block_register_tiles,
            across_register_indices,
        } = snapshot;
        let solver = self.seam.solver.take();
        *self.worker = worker;
        self.scopes = scopes;
        self.allow_cross_topology = allow_cross_topology;
        self.print_borrow_clauses = print_borrow_clauses;
        self.trusted = trusted;
        self.borrow_clause_errors = borrow_clause_errors;
        self.errors = errors;
        self.in_unsafe_block = in_unsafe_block;
        self.tokens = tokens;
        self.closure_body_next = closure_body_next;
        self.last_block_has_a_never_statement = last_block_has_a_never_statement;
        self.in_unsafe_fn = in_unsafe_fn;
        self.in_written_unsafe_block = in_written_unsafe_block;
        self.unsafe_op_seen = unsafe_op_seen;
        self.active_topology = active_topology;
        self.active_device_declares_dtypes = active_device_declares_dtypes;
        self.region_element_reports = region_element_reports;
        self.borrow = borrow;
        self.speculating = speculating;
        self.kept_from_probe = kept_from_probe;
        self.unroll_candidates = unroll_candidates;
        self.unreadable_reported = unreadable_reported;
        self.device_spawn = device_spawn;
        self.indexed_name = indexed_name;
        self.value_unused = value_unused;
        self.cancel_loops = cancel_loops;
        self.extent_homes = extent_homes;
        self.in_drop = in_drop;
        self.in_wait_limit = in_wait_limit;
        self.within_depth = within_depth;
        self.within_bodies = within_bodies;
        self.closure_copies = closure_copies;
        self.let_closure = let_closure;
        self.checking_assign_lhs = checking_assign_lhs;
        self.borrowed_name = borrowed_name;
        self.whole_value_name = whole_value_name;
        self.checking_field_base = checking_field_base;
        self.next_id = next_id;
        self.current_return_type = current_return_type;
        self.current_function = current_function;
        self.current_assignment_target = current_assignment_target;
        self.pending_lets = pending_lets;
        self.used_vars = used_vars;
        self.declared_vars = declared_vars;
        self.declared_names = declared_names;
        self.proof_cache = proof_cache;
        self.declared_mut_vars = declared_mut_vars;
        self.literal_typed_lets = literal_typed_lets;
        self.string_literal_lets = string_literal_lets;
        self.changed_vars = changed_vars;
        self.fact_change_frames = fact_change_frames;
        self.old_values = old_values;
        self.exit_values = exit_values;
        self.end_values = end_values;
        self.pointer_facts = pointer_facts;
        self.pointer_fact_ids = pointer_fact_ids;
        self.method_call_written = method_call_written;
        self.pointer_loops = pointer_loops;
        self.invariant_loops = invariant_loops;
        self.pointer_branches = pointer_branches;
        self.pointer_function = pointer_function;
        self.tasks = tasks;
        self.expected_type = expected_type;
        self.consteval = consteval;
        self.mono = mono;
        self.seam = seam;
        self.traffic = traffic;
        self.lane_reductions = lane_reductions;
        self.lane_copies_out = lane_copies_out;
        self.block_register_tiles = block_register_tiles;
        self.across_register_indices = across_register_indices;
        self.seam.solver = solver;
    }
}
