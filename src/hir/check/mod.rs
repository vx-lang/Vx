//===- check/mod.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Expression type-checking, split out of the former 5000-line `hir/expr.rs` along the
// `check_expr_type_flag` dispatch seam. Each submodule
// holds the checks for one family of expressions as additional `impl TypeChecker` blocks; the dispatch and
// the shared type helpers (`is_assignable`, `lower_to_type_id`) stay in `hir/expr.rs`. Moves only — zero
// logic change.
//
//===----------------------------------------------------------------------===//

pub mod access;
pub mod across;
pub mod across_lanes;
pub mod across_proof;
pub mod atomic_contracts;
pub mod audit;
pub mod autodiff;
pub mod borrow_clauses;
pub mod call_effects;
pub mod calls;
pub mod cancel_loops;
pub mod capacity_fold;
pub mod closure_copies;
pub mod constant_time;
pub mod control;
pub mod drop_waits;
pub mod drops;
pub mod element_writes;
pub mod else_if_uses;
pub mod escape;
pub mod extent_names;
pub mod field_levels;
pub mod host_waits;
pub mod imported_errors;
pub mod invariant_proofs;
pub mod lanes;
pub mod literals;
pub mod loop_borrows;
pub mod mlir_dialects;
pub mod old_in_ensures;
pub mod old_values;
pub mod operators;
pub mod parallel;
pub mod pointer_clauses;
pub mod pointer_facts;
pub mod program_graph;
pub mod projection;
pub mod range_facts;
pub mod range_quantifiers;
pub mod raw;
pub mod raw_pointer_reads;
pub mod reference_places;
pub mod region_traffic;
pub mod repeated_transfers;
pub mod safe_mlir;
pub mod subgroup_registers;
pub mod tasks;
pub mod thread_safety;
pub mod transfer;
pub mod type_invariants;
pub mod unused_functions;
pub mod vec_elements;
pub mod vector_lanes;
pub mod views;
