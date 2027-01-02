//===- checker_snapshot.rs - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//! A copy of all the state of the checker, to check a piece of code and then put the state
//! back. The second check of a loop body uses it (`check_block_as` in `stmt.rs`).
//!
//! Lists and tables that grow with the size of the program (`MonoState`, `TrafficState`,
//! `old_values`, `exit_values`, `end_values`, `tensor_values`, the declared and used names) are
//! not copied in full when a snapshot starts. The tables of each scope and the borrow sets are
//! shared through `Rc`, so a copy costs one count per scope.
//! A snapshot before a loop keeps only their lengths; a snapshot after the first pass keeps
//! only the items added past that point.

use super::env::*;
use super::*;
use crate::hir::check_state::{
    CallSite, MemoryCopy, MonoState, Placement, TrackedMapSnapshot, TrackedSetSnapshot,
    TrafficState,
};
use crate::symbol::Symbol;
use crate::syntax::{Function, Span, StructDecl, Topology, Type};
use std::collections::{HashMap, HashSet};

/// The saved state of an append-only list.
///
/// Before a loop body, `added` is empty and restoring cuts the list back to `base`. After the
/// first pass, `added` holds the items that pass pushed past `base`, and restoring cuts back to
/// `base` and puts them back.
#[derive(Clone)]
struct ListSnapshot<T> {
    base: usize,
    added: Vec<T>,
}

impl<T> ListSnapshot<T> {
    fn capture(list: &[T], before: Option<&Self>) -> Self
    where
        T: Clone,
    {
        match before {
            None => Self {
                base: list.len(),
                added: Vec::new(),
            },
            Some(before) => {
                assert!(
                    before.added.is_empty(),
                    "a before-loop list snapshot must not hold added entries"
                );
                assert!(
                    list.len() >= before.base,
                    "an append-only list shrank from {} to {} during a loop check",
                    before.base,
                    list.len()
                );
                Self {
                    base: before.base,
                    added: list[before.base..].to_vec(),
                }
            }
        }
    }

    fn restore(self, list: &mut Vec<T>) {
        assert!(
            list.len() >= self.base,
            "an append-only list shrank from {} to {} before restore",
            self.base,
            list.len()
        );
        list.truncate(self.base);
        list.extend(self.added);
    }
}

/// Snapshot of [`MonoState`]. Every field is named so a new field does not compile until the
/// snapshot handles it.
#[derive(Clone)]
struct MonoSnapshot {
    method_display_names: TrackedMapSnapshot<Symbol, String>,
    functions: ListSnapshot<(Function, u64)>,
    generated_structs: ListSnapshot<StructDecl>,
    pending_topo_vars: HashSet<Symbol>,
    pending_topo_bindings: HashMap<Symbol, Topology>,
    pending_memory_vars: HashSet<Symbol>,
    closure_signatures: TrackedMapSnapshot<Symbol, (Vec<Type>, Type)>,
    closures_that_run_once: TrackedMapSnapshot<Symbol, Symbol>,
    closures_that_change_captures: TrackedMapSnapshot<Symbol, Symbol>,
    closure_depths: Vec<usize>,
    closure_captures_stack: Vec<HashMap<crate::syntax::LocalId, (Symbol, Type)>>,
    closure_capture_uses: Vec<Vec<(Symbol, Span)>>,
    closure_literal_borrows: HashMap<Symbol, Vec<(crate::hir::borrow_cx::BorrowedVar, bool)>>,
    instantiation_depth: u32,
    being_checked: HashSet<Symbol>,
    instance_type_args: Vec<Vec<String>>,
    static_method_instances: TrackedSetSnapshot<Symbol>,
    warnings_given: HashMap<String, HashSet<crate::diagnostic::WarningKey>>,
    return_provenances: TrackedMapSnapshot<Symbol, crate::hir::provenance::ReturnProvenance>,
    not_kept: TrackedMapSnapshot<Symbol, u32>,
    not_freed: TrackedMapSnapshot<Symbol, u32>,
}

impl MonoSnapshot {
    fn capture(mono: &MonoState, before: Option<&Self>) -> Self {
        let MonoState {
            method_display_names,
            functions,
            generated_structs,
            pending_topo_vars,
            pending_topo_bindings,
            pending_memory_vars,
            closure_signatures,
            closures_that_run_once,
            closures_that_change_captures,
            closure_depths,
            closure_captures_stack,
            closure_capture_uses,
            closure_literal_borrows,
            instantiation_depth,
            being_checked,
            instance_type_args,
            static_method_instances,
            warnings_given,
            return_provenances,
            not_kept,
            not_freed,
        } = mono;
        Self {
            method_display_names: method_display_names
                .snapshot(before.map(|b| &b.method_display_names)),
            functions: ListSnapshot::capture(functions, before.map(|b| &b.functions)),
            generated_structs: ListSnapshot::capture(
                generated_structs,
                before.map(|b| &b.generated_structs),
            ),
            pending_topo_vars: pending_topo_vars.clone(),
            pending_topo_bindings: pending_topo_bindings.clone(),
            pending_memory_vars: pending_memory_vars.clone(),
            closure_signatures: closure_signatures.snapshot(before.map(|b| &b.closure_signatures)),
            closures_that_run_once: closures_that_run_once
                .snapshot(before.map(|b| &b.closures_that_run_once)),
            closures_that_change_captures: closures_that_change_captures
                .snapshot(before.map(|b| &b.closures_that_change_captures)),
            closure_depths: closure_depths.clone(),
            closure_captures_stack: closure_captures_stack.clone(),
            closure_capture_uses: closure_capture_uses.clone(),
            // Entries are removed when consumed, so this stays a full copy.
            closure_literal_borrows: closure_literal_borrows.clone(),
            instantiation_depth: *instantiation_depth,
            being_checked: being_checked.clone(),
            instance_type_args: instance_type_args.clone(),
            static_method_instances: static_method_instances
                .snapshot(before.map(|b| &b.static_method_instances)),
            warnings_given: warnings_given.clone(),
            return_provenances: return_provenances.snapshot(before.map(|b| &b.return_provenances)),
            not_kept: not_kept.snapshot(before.map(|b| &b.not_kept)),
            not_freed: not_freed.snapshot(before.map(|b| &b.not_freed)),
        }
    }

    fn restore(self, mono: &mut MonoState) {
        let Self {
            method_display_names,
            functions,
            generated_structs,
            pending_topo_vars,
            pending_topo_bindings,
            pending_memory_vars,
            closure_signatures,
            closures_that_run_once,
            closures_that_change_captures,
            closure_depths,
            closure_captures_stack,
            closure_capture_uses,
            closure_literal_borrows,
            instantiation_depth,
            being_checked,
            instance_type_args,
            static_method_instances,
            warnings_given,
            return_provenances,
            not_kept,
            not_freed,
        } = self;
        mono.method_display_names.restore(method_display_names);
        functions.restore(&mut mono.functions);
        generated_structs.restore(&mut mono.generated_structs);
        mono.pending_topo_vars = pending_topo_vars;
        mono.pending_topo_bindings = pending_topo_bindings;
        mono.pending_memory_vars = pending_memory_vars;
        mono.closure_signatures.restore(closure_signatures);
        mono.closures_that_run_once.restore(closures_that_run_once);
        mono.closures_that_change_captures
            .restore(closures_that_change_captures);
        mono.closure_depths = closure_depths;
        mono.closure_captures_stack = closure_captures_stack;
        mono.closure_capture_uses = closure_capture_uses;
        mono.closure_literal_borrows = closure_literal_borrows;
        mono.instantiation_depth = instantiation_depth;
        mono.being_checked = being_checked;
        mono.instance_type_args = instance_type_args;
        mono.static_method_instances
            .restore(static_method_instances);
        mono.warnings_given = warnings_given;
        mono.return_provenances.restore(return_provenances);
        mono.not_kept.restore(not_kept);
        mono.not_freed.restore(not_freed);
    }
}

/// Snapshot of [`TrafficState`]. Every field is named so a new field does not compile until the
/// snapshot handles it.
#[derive(Clone)]
struct TrafficSnapshot {
    staging_routes: ListSnapshot<crate::report::StagingRoute>,
    resident_sets: ListSnapshot<crate::report::ResidentSet>,
    spawn_regions: ListSnapshot<crate::report::SpawnRegionTraffic>,
    memory_placements: HashMap<MemoryCopy, HashMap<String, Placement>>,
    placement_site: usize,
    scope_chain: Vec<u32>,
    scope_releases: Vec<bool>,
    next_scope_id: u32,
    placement_order: usize,
    consumed_by_transfer: bool,
    closure_depth: u32,
    call_sites: HashMap<String, CallSite>,
    channel_rooms: Vec<Span>,
    tile_holder: Option<crate::syntax::LocalId>,
    moved_out: Vec<(
        crate::syntax::LocalId,
        Vec<u32>,
        Vec<crate::hir::check::tasks::TaskLevel>,
    )>,
    capacity_summaries: ListSnapshot<crate::hir::check::capacity_fold::FnCapacitySummary>,
    build_program_graphs: bool,
    program_graphs: ListSnapshot<crate::report::FnProgramGraph>,
    route_functions: ListSnapshot<String>,
    placed_locals: HashMap<crate::syntax::LocalId, crate::hir::check::program_graph::PlacedLocal>,
}

impl TrafficSnapshot {
    fn capture(traffic: &TrafficState, before: Option<&Self>) -> Self {
        let TrafficState {
            staging_routes,
            resident_sets,
            spawn_regions,
            memory_placements,
            placement_site,
            scope_chain,
            scope_releases,
            next_scope_id,
            placement_order,
            consumed_by_transfer,
            closure_depth,
            call_sites,
            channel_rooms,
            tile_holder,
            moved_out,
            capacity_summaries,
            build_program_graphs,
            program_graphs,
            route_functions,
            placed_locals,
        } = traffic;
        Self {
            staging_routes: ListSnapshot::capture(
                staging_routes,
                before.map(|b| &b.staging_routes),
            ),
            resident_sets: ListSnapshot::capture(resident_sets, before.map(|b| &b.resident_sets)),
            spawn_regions: ListSnapshot::capture(spawn_regions, before.map(|b| &b.spawn_regions)),
            memory_placements: memory_placements.clone(),
            placement_site: *placement_site,
            scope_chain: scope_chain.clone(),
            scope_releases: scope_releases.clone(),
            next_scope_id: *next_scope_id,
            placement_order: *placement_order,
            consumed_by_transfer: *consumed_by_transfer,
            closure_depth: *closure_depth,
            call_sites: call_sites.clone(),
            channel_rooms: channel_rooms.clone(),
            tile_holder: *tile_holder,
            moved_out: moved_out.clone(),
            capacity_summaries: ListSnapshot::capture(
                capacity_summaries,
                before.map(|b| &b.capacity_summaries),
            ),
            build_program_graphs: *build_program_graphs,
            program_graphs: ListSnapshot::capture(
                program_graphs,
                before.map(|b| &b.program_graphs),
            ),
            route_functions: ListSnapshot::capture(
                route_functions,
                before.map(|b| &b.route_functions),
            ),
            placed_locals: placed_locals.clone(),
        }
    }

    fn restore(self, traffic: &mut TrafficState) {
        let Self {
            staging_routes,
            resident_sets,
            spawn_regions,
            memory_placements,
            placement_site,
            scope_chain,
            scope_releases,
            next_scope_id,
            placement_order,
            consumed_by_transfer,
            closure_depth,
            call_sites,
            channel_rooms,
            tile_holder,
            moved_out,
            capacity_summaries,
            build_program_graphs,
            program_graphs,
            route_functions,
            placed_locals,
        } = self;
        staging_routes.restore(&mut traffic.staging_routes);
        resident_sets.restore(&mut traffic.resident_sets);
        spawn_regions.restore(&mut traffic.spawn_regions);
        traffic.memory_placements = memory_placements;
        traffic.placement_site = placement_site;
        traffic.scope_chain = scope_chain;
        traffic.scope_releases = scope_releases;
        traffic.next_scope_id = next_scope_id;
        traffic.placement_order = placement_order;
        traffic.consumed_by_transfer = consumed_by_transfer;
        traffic.closure_depth = closure_depth;
        traffic.call_sites = call_sites;
        traffic.channel_rooms = channel_rooms;
        traffic.tile_holder = tile_holder;
        traffic.moved_out = moved_out;
        capacity_summaries.restore(&mut traffic.capacity_summaries);
        traffic.build_program_graphs = build_program_graphs;
        program_graphs.restore(&mut traffic.program_graphs);
        route_functions.restore(&mut traffic.route_functions);
        traffic.placed_locals = placed_locals;
    }
}

/// All the state that a [`TypeChecker`] owns, and the state of its worker. The solver process is
/// not part of it: a proof leaves no state in the solver.
#[derive(Clone)]
pub(crate) struct CheckerSnapshot {
    worker: crate::session::LocalWorkerState,
    scopes: Vec<std::rc::Rc<HashMap<crate::symbol::Symbol, crate::hir::env::ScopeVar>>>,
    allow_cross_topology: bool,
    print_borrow_clauses: Option<crate::symbol::Symbol>,
    trusted: Option<std::collections::BTreeSet<crate::hir::check::audit::Trusted>>,
    borrow_clause_errors: std::collections::HashSet<(Span, String)>,
    errors: crate::diagnostic::DiagnosticsVec,
    in_unsafe_block: bool,
    tokens: Vec<(crate::syntax::IdentifierExpr, usize)>,
    closure_body_next: bool,
    last_statement_type_next: bool,
    last_statement_type: Option<Type>,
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
    receiver_of: Option<crate::symbol::Symbol>,
    cancel_loops: Vec<Option<Vec<String>>>,
    extent_homes: HashMap<crate::symbol::Symbol, crate::hir::check::extent_names::ExtentHome>,
    in_drop: bool,
    in_wait_limit: bool,
    within_depth: usize,
    within_bodies: std::collections::HashSet<crate::syntax::Span>,
    closure_copies: Vec<crate::hir::check::closure_copies::ClosureCopy>,
    let_closure: Option<crate::syntax::Span>,
    checking_assign_lhs: bool,
    last_deref_is_borrow: bool,
    borrowed_name: Option<crate::syntax::Span>,
    whole_value_name: Option<crate::syntax::Span>,
    checking_field_base: bool,
    next_id: u32,
    current_return_type: Option<Type>,
    current_function: String,
    without_invariant: bool,
    current_package: Option<crate::symbol::Symbol>,
    current_assignment_target: crate::hir::env::AssignmentTarget,
    used_vars: TrackedSetSnapshot<crate::syntax::LocalId>,
    declared_vars: ListSnapshot<(
        crate::symbol::Symbol,
        crate::syntax::Span,
        crate::syntax::LocalId,
    )>,
    proof_cache: Option<super::stmt::ProofCache>,
    declared_mut_vars: ListSnapshot<(
        crate::symbol::Symbol,
        crate::syntax::Span,
        crate::syntax::LocalId,
    )>,
    literal_typed_lets: Vec<std::rc::Rc<HashSet<crate::syntax::LocalId>>>,
    string_literal_lets: Vec<std::rc::Rc<HashMap<crate::syntax::LocalId, usize>>>,
    changed_vars: std::collections::HashSet<crate::syntax::LocalId>,
    fact_change_frames: Vec<Vec<(crate::hir::prover::Var, bool)>>,
    references_from_raw_pointers: std::collections::HashSet<crate::syntax::LocalId>,
    places_behind_references: crate::hir::check::reference_places::ReferencePlaces,
    old_values: crate::hir::check::old_values::OldValuesSnapshot,
    invariant_goals: Vec<crate::hir::check::invariant_proofs::InvariantGoal>,
    invariants_a_loop_keeps: Vec<crate::hir::prover::Var>,
    exit_values: ListSnapshot<ElementType>,
    end_values: ListSnapshot<ElementType>,
    tensor_values: ListSnapshot<ElementType>,
    pointer_facts: crate::hir::check::pointer_facts::PointerFacts,
    pointer_fact_ids: usize,
    method_call_written: Option<(crate::symbol::Symbol, crate::syntax::Span)>,
    pointer_loops: Vec<crate::hir::check::pointer_facts::LoopExit>,
    invariant_loops: Vec<crate::hir::stmt::InvariantLoop>,
    pointer_branches: Vec<String>,
    pointer_function: std::rc::Rc<crate::hir::check::pointer_facts::PointerFunction>,
    tasks: crate::hir::check::tasks::TaskCx,
    expected_type: Option<Type>,
    consteval: crate::hir::check_state::ConstEvalState,
    mono: MonoSnapshot,
    seam: crate::hir::check_state::SeamState,
    traffic: TrafficSnapshot,
    lane_reductions: HashMap<crate::syntax::Span, u64>,
    lane_copies_out: HashMap<crate::syntax::Span, Vec<u64>>,
    block_register_tiles: Vec<(String, crate::syntax::Span, crate::syntax::Type)>,
    across_register_indices: Vec<(String, String, crate::syntax::Span)>,
}

impl<'a> TypeChecker<'a> {
    /// A snapshot of the state before a loop body. Append-only lists and tracked maps keep only
    /// their lengths here.
    pub(crate) fn snapshot(&self) -> CheckerSnapshot {
        self.snapshot_with_base(None)
    }

    /// A snapshot of the state after the first check of a loop body, relative to `before` (the
    /// snapshot from [`Self::snapshot`]). It keeps the items that the first check added, so
    /// [`Self::restore`] can put them back after later checks roll back to `before`.
    pub(crate) fn snapshot_since(&self, before: &CheckerSnapshot) -> CheckerSnapshot {
        self.snapshot_with_base(Some(before))
    }

    fn snapshot_with_base(&self, before: Option<&CheckerSnapshot>) -> CheckerSnapshot {
        // Every field is named here, with no `..`: a new field of the checker does not compile
        // until this function and `restore` handle it.
        let TypeChecker {
            worker,
            env: _,
            transfer_cost_graph: _,
            // A second check of the code adds the same places again, so the set needs no copy.
            secret_reads: _,
            scopes,
            // An ID that a probe gave stays taken, so that no two variables get one ID.
            locals: _,
            // Each `let` puts it back as it found it, so a probe changes it only for a while.
            current_let_local: _,
            // So a copy that a probe made keeps its entry, and the entry names no other variable.
            task_copies: _,
            // A probe gives a variable the type of its binder, by an ID that no other variable
            // has, so an entry that a probe made is still right.
            local_types: _,
            allow_cross_topology,
            print_borrow_clauses,
            trusted,
            borrow_clause_errors,
            errors,
            in_unsafe_block,
            tokens,
            closure_body_next,
            last_statement_type_next,
            last_statement_type,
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
            receiver_of,
            cancel_loops,
            extent_homes,
            in_drop,
            in_wait_limit,
            within_depth,
            within_bodies,
            closure_copies,
            let_closure,
            checking_assign_lhs,
            last_deref_is_borrow,
            // One check sets and clears it, so a snapshot needs no copy.
            range_can_be_here: _,
            borrowed_name,
            whole_value_name,
            checking_field_base,
            next_id,
            current_return_type,
            current_function,
            without_invariant,
            current_package,
            current_assignment_target,
            used_vars,
            declared_vars,
            proof_cache,
            declared_mut_vars,
            literal_typed_lets,
            string_literal_lets,
            changed_vars,
            fact_change_frames,
            references_from_raw_pointers,
            places_behind_references,
            old_values,
            // The names of a call that a check rolled back name old values that are gone.
            // `restore` drops them.
            old_values_at_the_last_call: _,
            invariant_goals,
            // Whether a solver can start does not change, and the types whose invariants were not
            // proved stay for the one warning of the compile.
            solver_found: _,
            invariants_not_proved: _,
            prove_library_invariants: _,
            invariants_a_loop_keeps,
            exit_values,
            end_values,
            tensor_values,
            body_values,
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
        // The names `$body_N` live only in the proof of the invariants for the next pass, which
        // takes no snapshot.
        assert!(
            body_values.is_empty(),
            "a snapshot during the proof of the invariants for the next pass"
        );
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
            last_statement_type_next: *last_statement_type_next,
            last_statement_type: last_statement_type.clone(),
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
            receiver_of: receiver_of.clone(),
            cancel_loops: cancel_loops.clone(),
            extent_homes: extent_homes.clone(),
            in_drop: *in_drop,
            in_wait_limit: *in_wait_limit,
            within_depth: *within_depth,
            within_bodies: within_bodies.clone(),
            closure_copies: closure_copies.clone(),
            let_closure: *let_closure,
            checking_assign_lhs: *checking_assign_lhs,
            last_deref_is_borrow: *last_deref_is_borrow,
            borrowed_name: *borrowed_name,
            whole_value_name: *whole_value_name,
            checking_field_base: *checking_field_base,
            next_id: *next_id,
            current_return_type: current_return_type.clone(),
            current_function: current_function.clone(),
            without_invariant: *without_invariant,
            current_package: current_package.clone(),
            current_assignment_target: current_assignment_target.clone(),
            used_vars: used_vars.snapshot(before.map(|b| &b.used_vars)),
            declared_vars: ListSnapshot::capture(declared_vars, before.map(|b| &b.declared_vars)),
            proof_cache: proof_cache.clone(),
            declared_mut_vars: ListSnapshot::capture(
                declared_mut_vars,
                before.map(|b| &b.declared_mut_vars),
            ),
            literal_typed_lets: literal_typed_lets.clone(),
            string_literal_lets: string_literal_lets.clone(),
            changed_vars: changed_vars.clone(),
            fact_change_frames: fact_change_frames.clone(),
            references_from_raw_pointers: references_from_raw_pointers.clone(),
            places_behind_references: places_behind_references.clone(),
            old_values: old_values.snapshot(before.map(|b| &b.old_values)),
            invariant_goals: invariant_goals.clone(),
            invariants_a_loop_keeps: invariants_a_loop_keeps.clone(),
            exit_values: ListSnapshot::capture(exit_values, before.map(|b| &b.exit_values)),
            end_values: ListSnapshot::capture(end_values, before.map(|b| &b.end_values)),
            tensor_values: ListSnapshot::capture(tensor_values, before.map(|b| &b.tensor_values)),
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
            mono: MonoSnapshot::capture(mono, before.map(|b| &b.mono)),
            seam: seam.clone(),
            traffic: TrafficSnapshot::capture(traffic, before.map(|b| &b.traffic)),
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
            last_statement_type_next,
            last_statement_type,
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
            receiver_of,
            cancel_loops,
            extent_homes,
            in_drop,
            in_wait_limit,
            within_depth,
            within_bodies,
            closure_copies,
            let_closure,
            checking_assign_lhs,
            last_deref_is_borrow,
            borrowed_name,
            whole_value_name,
            checking_field_base,
            next_id,
            current_return_type,
            current_function,
            without_invariant,
            current_package,
            current_assignment_target,
            used_vars,
            declared_vars,
            proof_cache,
            declared_mut_vars,
            literal_typed_lets,
            string_literal_lets,
            changed_vars,
            fact_change_frames,
            references_from_raw_pointers,
            places_behind_references,
            old_values,
            invariant_goals,
            invariants_a_loop_keeps,
            exit_values,
            end_values,
            tensor_values,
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
        self.last_statement_type_next = last_statement_type_next;
        self.last_statement_type = last_statement_type;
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
        self.receiver_of = receiver_of;
        self.cancel_loops = cancel_loops;
        self.extent_homes = extent_homes;
        self.in_drop = in_drop;
        self.in_wait_limit = in_wait_limit;
        self.within_depth = within_depth;
        self.within_bodies = within_bodies;
        self.closure_copies = closure_copies;
        self.let_closure = let_closure;
        self.checking_assign_lhs = checking_assign_lhs;
        self.last_deref_is_borrow = last_deref_is_borrow;
        self.borrowed_name = borrowed_name;
        self.whole_value_name = whole_value_name;
        self.checking_field_base = checking_field_base;
        self.next_id = next_id;
        self.current_return_type = current_return_type;
        self.current_function = current_function;
        self.without_invariant = without_invariant;
        self.current_package = current_package;
        self.current_assignment_target = current_assignment_target;
        self.used_vars.restore(used_vars);
        declared_vars.restore(&mut self.declared_vars);
        self.proof_cache = proof_cache;
        declared_mut_vars.restore(&mut self.declared_mut_vars);
        self.literal_typed_lets = literal_typed_lets;
        self.string_literal_lets = string_literal_lets;
        self.changed_vars = changed_vars;
        self.fact_change_frames = fact_change_frames;
        self.references_from_raw_pointers = references_from_raw_pointers;
        self.places_behind_references = places_behind_references;
        self.old_values.restore(old_values);
        self.old_values_at_the_last_call = None;
        self.invariant_goals = invariant_goals;
        self.invariants_a_loop_keeps = invariants_a_loop_keeps;
        exit_values.restore(&mut self.exit_values);
        end_values.restore(&mut self.end_values);
        tensor_values.restore(&mut self.tensor_values);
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
        mono.restore(&mut self.mono);
        self.seam = seam;
        traffic.restore(&mut self.traffic);
        self.lane_reductions = lane_reductions;
        self.lane_copies_out = lane_copies_out;
        self.block_register_tiles = block_register_tiles;
        self.across_register_indices = across_register_indices;
        self.seam.solver = solver;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::check_state::{TrackedMap, TrackedSet};

    #[test]
    fn list_snapshot_restores_before_and_after_first_pass() {
        let mut items = vec![1, 2];
        let before = ListSnapshot::capture(&items, None);
        assert!(before.added.is_empty());

        // First pass pushes 3 and 4.
        items.push(3);
        items.push(4);
        let after_first = ListSnapshot::capture(&items, Some(&before));

        // Restore before for pass 2, which pushes a different item.
        before.clone().restore(&mut items);
        assert_eq!(items, vec![1, 2]);
        items.push(99);

        // Put back the state after the first pass directly, dropping pass 2's item.
        after_first.restore(&mut items);
        assert_eq!(items, vec![1, 2, 3, 4]);
    }

    #[test]
    #[should_panic(expected = "an append-only list shrank")]
    fn list_snapshot_panics_when_list_shrank() {
        let mut items = vec![1, 2, 3];
        let before = ListSnapshot::capture(&items, None);
        items.pop();
        before.restore(&mut items);
    }

    #[test]
    fn tracked_map_restores_inserts_overwrites_and_nested_snapshots() {
        let mut map: TrackedMap<Symbol, i32> = TrackedMap::default();
        map.insert("a".into(), 1);

        let outer_before = map.snapshot(None);
        map.insert("a".into(), 2);
        map.insert("b".into(), 10);

        // Nested inner loop snapshot overwrites "b" and adds "c".
        let inner_before = map.snapshot(None);
        map.insert("b".into(), 20);
        map.insert("c".into(), 30);
        let inner_after = map.snapshot(Some(&inner_before));

        // Inner pass 2 writes different values.
        map.restore(inner_before);
        assert_eq!(map.get("a"), Some(&2));
        assert_eq!(map.get("b"), Some(&10));
        assert_eq!(map.get("c"), None);
        map.insert("b".into(), 99);
        map.insert("d".into(), 40);

        // Inner restores its state after pass 1.
        map.restore(inner_after);
        assert_eq!(map.get("a"), Some(&2));
        assert_eq!(map.get("b"), Some(&20));
        assert_eq!(map.get("c"), Some(&30));
        assert_eq!(map.get("d"), None);

        // Outer saves its state after pass 1, then rolls back to before outer pass 1.
        let outer_after = map.snapshot(Some(&outer_before));
        map.restore(outer_before);
        assert_eq!(map.get("a"), Some(&1));
        assert_eq!(map.get("b"), None);
        assert_eq!(map.get("c"), None);

        // Outer pass 2 writes different values, then outer restores its state after pass 1.
        map.insert("e".into(), 50);
        map.restore(outer_after);
        assert_eq!(map.get("a"), Some(&2));
        assert_eq!(map.get("b"), Some(&20));
        assert_eq!(map.get("c"), Some(&30));
        assert_eq!(map.get("e"), None);
    }

    #[test]
    fn tracked_set_restores_before_and_after_first_pass() {
        let mut set: TrackedSet<Symbol> = TrackedSet::default();
        set.insert("a".into());

        let before = set.snapshot(None);
        // Re-inserting an existing key is a no-op and must not drop it on restore.
        assert!(!set.insert("a".into()));
        assert!(set.insert("b".into()));
        let after_first = set.snapshot(Some(&before));

        set.restore(before);
        assert!(set.contains("a"));
        assert!(!set.contains("b"));

        set.insert("c".into());
        set.restore(after_first);
        assert!(set.contains("a"));
        assert!(set.contains("b"));
        assert!(!set.contains("c"));
    }

    #[test]
    fn old_values_snapshot_restores_before_and_after_first_pass() {
        use crate::hir::check::old_values::OldValues;
        use crate::syntax::{ElementType, Expr, IdentifierExpr, Span};

        let ident = |name: &str| {
            Expr::Identifier(IdentifierExpr {
                local: None,
                name: name.into(),
                span: Span::default(),
            })
        };

        let mut old = OldValues::default();
        old.new_name(&ElementType::I32, &ident("a"));
        assert_eq!(old.len(), 1);

        let before = old.snapshot(None);
        old.new_name(&ElementType::I64, &ident("b"));
        old.new_name(&ElementType::U32, &ident("c"));
        let after_first = old.snapshot(Some(&before));

        // Roll back before pass 2 and record a different entry during pass 2.
        old.restore(before);
        assert_eq!(old.len(), 1);
        assert_eq!(old.type_of("$old_0"), Some(&ElementType::I32));
        old.new_name(&ElementType::Bool, &ident("d"));
        assert_eq!(old.len(), 2);
        assert_eq!(old.type_of("$old_1"), Some(&ElementType::Bool));

        // Restoring after_first drops pass 2's entry and puts back pass 1's entries.
        old.restore(after_first);
        assert_eq!(old.len(), 3);
        assert_eq!(old.type_of("$old_0"), Some(&ElementType::I32));
        assert_eq!(old.type_of("$old_1"), Some(&ElementType::I64));
        assert_eq!(old.type_of("$old_2"), Some(&ElementType::U32));
    }

    /// A snapshot before a loop body shares the tables of each scope and the borrow sets. The
    /// first pass changes only the inner scope. Restoring the snapshot before the loop takes
    /// back what the first pass declared and used, and restoring the snapshot after the first
    /// pass puts it back and drops what the second pass did.
    #[test]
    fn checker_snapshot_shares_the_scopes_and_restores_both_passes() {
        use crate::hir::borrow_cx::{insert_shared, LoopExits};
        use crate::hir::env::GlobalAstEnv;
        use crate::syntax::{ElementType, Expr, IdentifierExpr};
        use std::rc::Rc;

        let name = |n: &str, local| {
            Expr::Identifier(IdentifierExpr {
                local,
                name: n.into(),
                span: Span::default(),
            })
        };
        let i32_ty = Type::Scalar(ElementType::I32);
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut c = TypeChecker::new(&env, &mut worker);

        let insert = |c: &mut TypeChecker<'_>, n: &str, ty: Type| {
            let id = c.new_local(n, crate::syntax::LocalKind::Let);
            c.insert_local(n.into(), ty, id);
            id
        };

        // The scope outside the loop: `outer`, and `s` that holds a text of 2 letters.
        c.push_scope();
        let outer = c.scopes.len() - 1;
        let outer_id = insert(&mut c, "outer", i32_ty.clone());
        let outer_s = insert(&mut c, "s", i32_ty.clone());
        c.declared_vars
            .push(("outer".into(), Span::default(), outer_id));
        c.used_vars.insert(outer_id);
        Rc::make_mut(&mut c.literal_typed_lets[outer]).insert(outer_id);
        Rc::make_mut(&mut c.string_literal_lets[outer]).insert(outer_s, 2);
        Rc::make_mut(&mut c.borrow.mutable_vars).insert(outer_id);
        Rc::make_mut(&mut c.borrow.bound_behind_ref).insert(outer_id);
        c.borrow.loop_exits.push(LoopExits {
            changed_before: Rc::new([outer_id].into_iter().collect()),
            ..Default::default()
        });
        // The scope of the loop body.
        c.push_scope();
        let inner = c.scopes.len() - 1;

        let before = c.snapshot();
        assert!(Rc::ptr_eq(&before.scopes[outer], &c.scopes[outer]));
        assert!(Rc::ptr_eq(&before.scopes[inner], &c.scopes[inner]));
        assert!(Rc::ptr_eq(&before.pointer_function, &c.pointer_function));
        fn shared<T>(a: &[Rc<T>], b: &[Rc<T>]) -> bool {
            a.iter().zip(b).all(|(a, b)| Rc::ptr_eq(a, b))
        }
        assert!(Rc::ptr_eq(&before.borrow.moved_vars, &c.borrow.moved_vars));
        assert!(Rc::ptr_eq(
            &before.borrow.mutable_vars,
            &c.borrow.mutable_vars
        ));
        assert!(Rc::ptr_eq(
            &before.borrow.bound_behind_ref,
            &c.borrow.bound_behind_ref
        ));
        assert!(shared(&before.literal_typed_lets, &c.literal_typed_lets));
        assert!(Rc::ptr_eq(
            &before.borrow.loop_exits[0].changed_before,
            &c.borrow.loop_exits[0].changed_before
        ));

        // The first pass: `first` and a new `s`, with a text of 5 letters, in the body.
        let first_id = insert(&mut c, "first", i32_ty.clone());
        let first_s = insert(&mut c, "s", i32_ty.clone());
        c.declared_vars
            .push(("first".into(), Span::default(), first_id));
        c.declared_mut_vars
            .push(("first".into(), Span::default(), first_id));
        c.used_vars.insert(first_id);
        Rc::make_mut(&mut c.literal_typed_lets[inner]).insert(first_id);
        Rc::make_mut(&mut c.string_literal_lets[inner]).insert(first_s, 5);
        insert_shared(&mut c.borrow.moved_vars, (first_id, "first".to_string()));
        assert_eq!(
            c.text_len(&name("s", Some(first_s))),
            Some(5),
            "the inner `s` hides the outer one"
        );
        assert!(Rc::ptr_eq(&before.scopes[outer], &c.scopes[outer]));
        assert!(!Rc::ptr_eq(&before.scopes[inner], &c.scopes[inner]));
        assert!(before.scopes[inner].is_empty());
        assert!(before.borrow.moved_vars.is_empty());
        assert!(before.literal_typed_lets[inner].is_empty());
        assert!(before.string_literal_lets[inner].is_empty());
        let after_first = c.snapshot_since(&before);

        // The second pass starts from the state before the loop.
        c.restore(before.clone());
        assert!(!c.scopes[inner].contains_key("first"));
        assert_eq!(c.declared_vars.len(), 1);
        assert!(c.declared_mut_vars.is_empty());
        assert!(!c.used_vars.contains(&first_id));
        assert!(c.used_vars.contains(&outer_id));
        assert!(c.literal_typed_lets[inner].is_empty());
        assert!(c.string_literal_lets[inner].is_empty());
        let i64_ty = Type::Scalar(ElementType::I64);
        assert!(c
            .literal_default_note(&name("first", None), &i32_ty, &i64_ty)
            .is_none());
        assert_eq!(
            c.text_len(&name("s", Some(outer_s))),
            Some(2),
            "the outer `s` again"
        );
        // It changes a set of the outer scope, which the snapshots keep as it was.
        let second = c.new_local("second", crate::syntax::LocalKind::Let);
        Rc::make_mut(&mut c.borrow.mutable_vars).insert(second);
        Rc::make_mut(&mut c.borrow.loop_exits[0].changed_before).insert(second);
        Rc::make_mut(&mut c.scopes[outer]).insert(
            "second".into(),
            crate::hir::env::ScopeVar {
                ty: (i32_ty.clone(), Topology::CPU),
                local: second,
                hides: Vec::new(),
            },
        );
        let second_s = insert(&mut c, "s", i32_ty.clone());
        Rc::make_mut(&mut c.string_literal_lets[inner]).insert(second_s, 9);
        assert!(!before.borrow.mutable_vars.contains(&second));
        assert!(!before.borrow.loop_exits[0].changed_before.contains(&second));
        assert!(!before.scopes[outer].contains_key("second"));

        // Back to the state after the first pass.
        c.restore(after_first);
        assert!(c.scopes[inner].contains_key("first"));
        assert!(!c.scopes[outer].contains_key("second"));
        assert!(c.borrow.mutable_vars.contains(&outer_id));
        assert!(!c.borrow.mutable_vars.contains(&second));
        assert!(!c.borrow.loop_exits[0].changed_before.contains(&second));
        assert!(c
            .borrow
            .moved_vars
            .contains(&(first_id, "first".to_string())));
        assert_eq!(
            c.declared_vars
                .iter()
                .map(|(n, ..)| n.as_ref())
                .collect::<Vec<_>>(),
            ["outer", "first"]
        );
        assert_eq!(c.declared_mut_vars.len(), 1);
        assert!(c.used_vars.contains(&first_id));
        assert!(c.literal_typed_lets[inner].contains(&first_id));
        assert!(c
            .literal_default_note(&name("first", Some(first_id)), &i32_ty, &i64_ty)
            .is_some());
        assert_eq!(c.text_len(&name("s", Some(first_s))), Some(5));

        // The end of the inner scope shows the outer `s` and its text again.
        c.pop_scope();
        assert_eq!(c.literal_typed_lets.len(), c.scopes.len());
        assert_eq!(c.string_literal_lets.len(), c.scopes.len());
        assert_eq!(c.text_len(&name("s", Some(outer_s))), Some(2));
        assert!(c.literal_typed_lets[outer].contains(&outer_id));
    }
}
