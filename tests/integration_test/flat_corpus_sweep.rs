//===- flat_corpus_sweep.rs - Vx Compiler ----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Sweeps every `pass` family through the shipping compiler and records which codegen path
// each program took (Vx#383). Declining to the AST path is correct; coverage moving without
// anyone noticing is not, so the declining set is compared exactly, in both directions.
// Programs with a `// REQUIRES:` line are skipped -- their path choice differs by host --
// as are the few that cannot compile as a bare `vxc file.vx` (each names why, in-line).
//===----------------------------------------------------------------------===//
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

/// Programs the flat path declines today, relative to `tests/backend/pass/`.
/// A worklist, not an exemption list: shrinking it is Vx#383.
const KNOWN_DECLINES: &[&str] = &[
    // Empty: the flat path takes every program in the corpus. The tests of the fallback set
    // VX_FLAT_DECLINE in their RUN lines to make it decline a function.
];

/// Every `.vx` file under `dir`, recursively, sorted for a stable report.
fn corpus_programs(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    collect(dir, &mut found);
    found.sort();
    found
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read corpus directory {}: {e}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, out);
        } else if path.extension().is_some_and(|e| e == "vx") {
            out.push(path);
        }
    }
}

/// Programs where the flat path declines AND the AST fallback then fails to compile --
/// invalid MLIR or a panic on the default `--action emit-mlir` (Vx#398). Each is a real
/// compiler defect; the list exists so the set can only shrink, never silently grow.
const KNOWN_BROKEN: &[&str] = &[];

/// Which codegen path the compiler took for one program, and -- when it fell back -- the reasons
/// the flat path gave.
#[derive(PartialEq)]
enum CodegenPath {
    Flat,
    Ast(Vec<String>),
    /// The flat path declined and the AST fallback then FAILED to compile (nonzero exit):
    /// the program does not build on the default path at all. Tracked in KNOWN_BROKEN (Vx#398)
    /// so the set can only shrink.
    AstBroken(Vec<String>),
}

/// The bracketed grouping key the driver prints after each decline: `... [unsupported-expr(Grad)]`.
fn decline_keys(log: &str) -> Vec<String> {
    log.lines()
        .filter(|l| {
            l.starts_with("[flat-codegen] declined")
                || l.starts_with("[flat-codegen] emit declined")
        })
        .filter_map(|l| {
            let start = l.rfind('[')?;
            Some(l[start + 1..].trim_end().trim_end_matches(']').to_string())
        })
        .collect()
}

/// `--package tests=<repository>/tests`: some fixtures import other test files from `tests`.
fn tests_package() -> [String; 2] {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    [
        "--package".to_string(),
        format!("tests={}", tests.display()),
    ]
}

/// Compile one program and report the path it took. `--action emit-mlir` stops at
/// MLIR, so no accelerator or JIT is needed and the answer is the same everywhere.
///
/// The line that says the flat path ran is printed only when `VX_FLAT_DBG` is set,
/// so this sets it. A normal compile stays quiet.
fn path_taken(program: &Path) -> Result<CodegenPath, String> {
    let output = super::time_limit::vxc()
        .arg(program)
        .args(tests_package())
        .args(["--action", "emit-mlir"])
        .env("VX_FLAT_DBG", "1")
        .output()
        .map_err(|e| format!("could not run vxc: {e}"))?;

    let log = String::from_utf8_lossy(&output.stderr);
    if log.contains("emitted module via the flat path") {
        Ok(CodegenPath::Flat)
    } else if log.contains("program outside the flat subset") {
        // Falling back is not the same as the fallback working: the AST path can emit
        // invalid MLIR or panic after the decline, and an exit-blind classification counted
        // that as success for months (Vx#398).
        if output.status.success() {
            Ok(CodegenPath::Ast(decline_keys(&log)))
        } else {
            Ok(CodegenPath::AstBroken(decline_keys(&log)))
        }
    } else {
        // Neither marker: the program never reached codegen. Two ways that happens,
        // and both are worth failing on. Either the program stopped compiling, or a
        // debug assertion fired -- `driver.rs` deliberately panics in debug and test
        // builds when the flat emitter returns MLIR that will not parse, so this test
        // sees a panic where a release build would have fallen back and said nothing.
        let tail: Vec<&str> = log.lines().rev().take(12).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        Err(format!(
            "compiled through neither path (exit {:?}). In a debug build this is often \
             the flat emitter producing unparseable MLIR rather than a missing feature. \
             stderr tail:\n{}",
            output.status.code(),
            tail.join("\n")
        ))
    }
}

#[test]
fn flat_path_coverage_of_the_backend_corpus_holds() {
    // Every `pass` family, not just the backend's: the flat path compiles most of the tree
    // now, and gating only backend/pass is how two programs (llama2_math.vx, closures.vx)
    // panicked at HEAD with nothing noticing. `fail` directories stay out -- their programs
    // must not compile -- as do multi-file module roots.
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let families = [
        "backend/pass",
        "frontend/pass",
        "middle_end/pass",
        "optimizations/pass",
        "warnings/pass",
    ];
    let expected: BTreeSet<String> = KNOWN_DECLINES.iter().map(|s| s.to_string()).collect();

    let mut declined = BTreeSet::new();
    let mut fallback_broken = BTreeSet::new();
    let mut flat_count = 0usize;
    let mut broken = Vec::new();
    let mut by_reason: std::collections::BTreeMap<String, usize> = Default::default();
    let mut unexplained: Vec<String> = Vec::new();

    let mut corpus: Vec<(String, PathBuf)> = Vec::new();
    for family in families {
        for program in corpus_programs(&tests.join(family)) {
            let rel = program
                .strip_prefix(&tests)
                .unwrap_or(&program)
                .to_string_lossy()
                .to_string();
            corpus.push((rel, program));
        }
    }
    // Programs that cannot compile as a bare `vxc file.vx` for reasons that are not the
    // flat path's business. Each names why; shrinking this list is separate work.
    const NOT_STANDALONE: &[&str] = &[
        "optimizations/pass/array_literal_nested.vx", // expects failure by design (RUN: not vxc)
        "optimizations/pass/host_flag_scope.vx",           // needs --host
        "optimizations/pass/device_transfer_plugin.vx",    // needs --machine and a plugin
        "optimizations/pass/numa_peer_node_is_priced.vx",  // needs --host and --machine
        // needs --host and --machine
        "optimizations/pass/dtcm_tiles_in_sibling_blocks_fit_a_cortex_m7.vx",
        "optimizations/pass/gpu_kernel_in_main_on_the_ast_code_generator.vx", // needs --machine
        "optimizations/pass/gpu_register_tensor_stays_in_registers.vx",       // needs --machine
        "optimizations/pass/register_tensor_loops_are_unrolled.vx",           // needs --machine
        "optimizations/pass/for_loop_range_bound_shadowed_by_loop_variable_unrolls.vx", // needs --machine
        "optimizations/pass/gpu_kernel_stack_slots_keep_their_order.vx",      // needs --machine
        "optimizations/pass/across_loops_run_in_order_on_the_cpu.vx",         // needs --machine
        "optimizations/pass/a_tile_of_shared_memory_gets_a_new_value.vx",     // needs --machine
        "optimizations/pass/block_matmul.vx",                                 // needs --machine
        "optimizations/pass/a_gpu_kernel_negates_an_i16_without_neg_s16.vx", // needs --machine
        "optimizations/pass/a_multiple_of_fact_on_a_dimension_writes_the_values_it_states.vx", // needs --machine
        "optimizations/pass/both_code_generators_assume_the_multiple_of_fact_of_a_kernel.vx", // needs --machine
        "optimizations/pass/atomic_adds_in_across_loops.vx",                  // needs --machine
        "optimizations/pass/functions_generic_over_memory.vx",                // needs --machine
        "optimizations/pass/whole_tensor_assignments_write_into_the_destination.vx", // needs --machine
        "optimizations/pass/a_tensor_from_gpu_memory_is_passed_by_value_and_freed_once.vx", // needs --machine
        "optimizations/pass/a_gpu_kernel_expands_vector_lookups.vx", // needs --machine
        "optimizations/pass/functions_that_run_where_they_are_called.vx",     // needs --machine
        "optimizations/pass/element_atomics_in_across_loops.vx",              // needs --machine
        "optimizations/pass/float_atomics_in_across_loops.vx",                // needs --machine
        "optimizations/pass/scoped_fences_in_across_loops.vx",                // needs --machine
        "optimizations/pass/reads_only_calls_in_across_loops.vx",             // needs --machine
        "optimizations/pass/lane_own_tensors_borrowed_as_mut_in_across_loops.vx", // needs --machine
        "optimizations/pass/code_after_the_blocks_runs_in_the_last_pass.vx",  // needs --machine
        "optimizations/pass/gpu_image_keeps_only_the_kernels.vx",             // needs --machine
        "optimizations/pass/across_kernels_that_pass_the_checks.vx",          // needs --machine
        "optimizations/pass/across_kernels_from_llm_c.vx",                    // needs --machine
        "optimizations/pass/across_kernels_from_polybench_and_rodinia.vx",    // needs --machine
        "optimizations/pass/lane_reductions_on_the_cpu.vx",                   // needs --machine
        "optimizations/pass/lane_reductions_on_the_gpu.vx",                   // needs --machine
        "optimizations/pass/lane_values_stay_in_registers_on_the_gpu.vx",     // needs --machine
        "optimizations/pass/lane_values_stay_in_registers_between_lane_loops.vx", // needs --machine
        "optimizations/pass/across_loops_run_in_parallel_on_both_code_generators.vx", // needs --machine
        "optimizations/pass/lane_routines_run_in_parallel_on_both_code_generators.vx", // needs --machine
        "optimizations/pass/a_let_that_hides_a_loop_index_keeps_the_lane_attributes.vx", // needs --machine
        "optimizations/pass/lane_sorts_on_the_cpu.vx",                        // needs --machine
        "optimizations/pass/lane_prefetch_into_the_l2_cache.vx",              // needs --machine
        "optimizations/pass/lane_sorts_on_the_gpu.vx",                        // needs --machine
        "optimizations/pass/values_at_the_start_of_block_code_reach_every_lane.vx", // needs --machine
        "optimizations/pass/across_loop_calls_the_math_methods_of_f16_and_bf16.vx", // needs --machine
        "optimizations/pass/float_classification_in_across_loops.vx", // needs --machine
        "optimizations/pass/float_classification_in_parallel_kernels.vx", // needs --machine
        "optimizations/pass/lane_matmuls_on_the_cpu.vx",                      // needs --machine
        "optimizations/pass/lane_matmuls_on_the_gpu.vx",                      // needs --machine
        "optimizations/pass/matmul_tiles_in_shared_memory_avoid_bank_conflicts.vx", // needs --machine
        "optimizations/pass/lane_matmuls_on_tensor_cores.vx",                 // needs --machine
        "optimizations/pass/lane_matmuls_of_fp8_tiles_give_the_sums_of_a_loop.vx", // needs --machine
        "optimizations/pass/lane_matmuls_of_fp8_tiles_on_tensor_cores.vx",  // needs --machine
        "optimizations/pass/lane_copies_on_the_cpu.vx",                       // needs --machine
        "optimizations/pass/lane_copies_on_the_gpu.vx",                       // needs --machine
        "optimizations/pass/lane_copy_into_and_out_of_a_tile.vx",             // needs --machine
        "optimizations/pass/lane_copy_on_the_gpu.vx",                         // needs --machine
        "optimizations/pass/lane_fill_of_a_tile.vx",                          // needs --machine
        "optimizations/pass/lane_fill_on_the_gpu.vx",                         // needs --machine
        "optimizations/pass/lane_scale_rows_keeps_the_sums_in_registers.vx",  // needs --machine
        "optimizations/pass/lane_matmul_scaled_on_the_cpu.vx",                // needs --machine
        "optimizations/pass/lane_matmul_scaled_on_the_gpu.vx",                // needs --machine
        "optimizations/pass/lane_matmul_scaled_mxfp4_on_the_cpu.vx",          // needs --machine
        "optimizations/pass/lane_matmul_scaled_on_tensor_cores.vx",           // needs --machine
        "optimizations/pass/lane_matmul_scaled_on_tcgen05.vx",                // needs --machine
        "optimizations/pass/lane_matmul_scaled_in_block_code_on_the_cpu.vx",  // needs --machine
        "optimizations/pass/lane_matmul_scaled_mxfp4_in_block_code_on_the_cpu.vx", // needs --machine
        "optimizations/pass/a_gpu_kernel_reads_a_borrowed_host_tensor_with_no_copy.vx", // needs --machine
        "optimizations/pass/weights_in_a_struct_reach_the_gpu_with_no_copy.vx", // needs --machine
        "optimizations/pass/lane_copies_check_the_whole_tile_once.vx", // needs --machine
        "optimizations/pass/lane_matmul_sums_in_registers_take_no_shared_memory.vx", // needs --machine
        "optimizations/pass/lane_matmul_sums_in_simdgroup_matrices_take_no_threadgroup_memory.vx", // needs --machine
        "optimizations/pass/block_matmul_that_accumulates_gives_each_sum_once.vx", // needs --machine
        "optimizations/pass/a_tile_copied_into_a_row_of_a_tensor_parameter.vx", // needs --machine
        "optimizations/pass/lane_stores_of_neighbouring_bf16_join_into_one.vx", // needs --machine
        "optimizations/pass/lane_matmul_result_goes_from_registers_to_the_tensor.vx", // needs --machine
        "optimizations/pass/lane_copies_with_tma.vx",                         // needs --machine
        "optimizations/pass/a_gpu_kernel_has_no_bounds_checks.vx",            // needs --machine
        "optimizations/pass/lane_argmax_on_the_cpu.vx",                       // needs --machine
        "optimizations/pass/if_values_that_read_a_tensor.vx",                 // needs --machine
        "optimizations/pass/code_after_the_blocks_runs_on_the_lanes_of_one_block.vx", // needs --machine
        "optimizations/pass/code_of_a_group_runs_in_its_last_pass.vx", // needs --machine
        "optimizations/pass/code_of_a_group_in_a_kernel_launched_again.vx", // needs --machine
        "optimizations/pass/a_library_tells_the_backend_its_gpus.vx",  // needs --machine
        "optimizations/pass/splits_read_from_gpu_memory.vx",           // needs --machine
        "optimizations/pass/a_kernel_tells_ptxas_its_block_size.vx",   // needs --machine
        "optimizations/pass/book_gpu_exact_and_fast_tanh.vx",          // needs --machine
        "optimizations/pass/fast_tanh_is_one_instruction_on_sm_75_and_newer.vx", // needs --machine
        "optimizations/pass/a_lane_loop_as_wide_as_its_block_runs_once.vx", // needs --machine
        "optimizations/pass/atomic_orders_and_fence_scopes_in_ptx.vx", // needs --machine
        "optimizations/pass/a_tensor_that_atomics_change_is_not_readonly.vx", // needs --machine
        "optimizations/pass/writes_at_slots_from_an_atomic_counter.vx", // needs --machine
        "optimizations/pass/atomics_on_a_mut_tensor.vx",               // needs --machine
        "optimizations/pass/code_after_the_blocks_in_a_kernel_for_emit_ptx.vx", // needs --machine
        "optimizations/pass/a_shared_tile_in_the_code_after_the_blocks.vx", // needs --machine
        "optimizations/pass/a_tensor_in_gpu_memory_in_a_struct_or_enum_is_freed_by_its_plugin.vx", // split-file
        // needs --machine
        "optimizations/pass/apple_gpu_short_loops_of_constant_bounds_are_unrolled.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_shared_memory_offsets_go_in_the_address.vx",
        // needs --machine and the path of a file
        "optimizations/pass/apple_gpu_reads_a_mapped_file_with_no_copy.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_sums_vectors_across_a_simd_group.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_kernels_for_n_positions_match_one_position.vx",
        // needs --machine
        "optimizations/pass/nvidia_gpu_short_loops_of_constant_bounds_are_unrolled.vx",
        // split-file
        "optimizations/pass/gpu_only_code_on_the_cpu_with_the_programs_own_write.vx",
        "optimizations/pass/gpu_region_that_ends_in_a_value_runs_on_the_gpu.vx", // needs --machine
        "optimizations/pass/lane_copies_of_rows_by_id.vx", // needs --machine
        "optimizations/pass/lane_copies_of_rows_on_the_gpu.vx", // needs --machine
        // needs --machine
        "optimizations/pass/a_gpu_kernel_converts_f32_to_bf16_with_one_instruction.vx",
        // needs --machine
        "optimizations/pass/a_transfer_async_to_a_gpu_copies_in_the_background.vx",
        "optimizations/pass/across_loops_with_auto_schedule_levels_carry_their_level.vx", // needs -f
        "frontend/pass/no_trusted_code_allows_declassify_in_a_package.vx", // needs --package
        "frontend/pass/packages/import_from_a_package.vx", // needs --package
        "frontend/pass/packages/vx_crypto_aead.vx",        // needs --package
        "frontend/pass/packages/vx_crypto_aead_wipes_the_poly1305_key.vx", // needs --package
        "frontend/pass/packages/vx_crypto_aes.vx",         // needs --package
        "frontend/pass/packages/vx_crypto_aes_declassify_count.vx", // needs --package
        "frontend/pass/packages/vx_crypto_aes_gcm_secrets_are_wiped.vx", // needs --package
        "frontend/pass/packages/vx_crypto_bech32.vx",      // needs --package
        "frontend/pass/packages/vx_crypto_bech32_declassify_count.vx", // needs --package
        "frontend/pass/packages/vx_crypto_bech32_secret_buffers_never_grow_and_are_wiped.vx", // needs --package
        "frontend/pass/packages/vx_crypto_blake2.vx",      // needs --package
        "frontend/pass/packages/vx_crypto_blake2_wipes_its_state.vx", // needs --package
        "frontend/pass/packages/vx_crypto_blake2s_past_4_gib.vx", // needs --package
        "frontend/pass/packages/vx_crypto_chacha20.vx",    // needs --package
        "frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx", // needs --package
        "frontend/pass/packages/vx_crypto_curve25519_parts_stop_on_bad_input.vx", // needs --package
        "frontend/pass/packages/vx_crypto_ed25519.vx",     // needs --package
        "frontend/pass/packages/vx_crypto_ed25519_declassify_count.vx", // needs --package
        "frontend/pass/packages/vx_crypto_ed25519_wipes_its_state.vx", // needs --package
        "frontend/pass/packages/vx_crypto_edwards25519.vx", // needs --package
        "frontend/pass/packages/vx_crypto_edwards25519_stays_constant_time.vx", // needs --package
        "frontend/pass/packages/vx_crypto_field25519.vx",  // needs --package
        "frontend/pass/packages/vx_crypto_gcm.vx",         // needs --package
        "frontend/pass/packages/vx_crypto_gcm_declassify_count.vx", // needs --package
        "frontend/pass/packages/vx_crypto_gcm_with_512_mib_of_associated_data.vx", // needs --package
        "frontend/pass/packages/vx_crypto_hkdf.vx",        // needs --package
        "frontend/pass/packages/vx_crypto_hmac.vx",        // needs --package
        "frontend/pass/packages/vx_crypto_hmac_wipes_its_key_block_and_hash_states.vx", // needs --package
        "frontend/pass/packages/vx_crypto_poly1305.vx",    // needs --package
        "frontend/pass/packages/vx_crypto_poly1305_wipes_its_state.vx", // needs --package
        "frontend/pass/packages/vx_crypto_scalar25519.vx", // needs --package
        "frontend/pass/packages/vx_crypto_scalar25519_wipes_its_state.vx", // needs --package
        "frontend/pass/packages/vx_crypto_scrypt.vx",      // needs --package
        "frontend/pass/packages/vx_crypto_scrypt_at_its_memory_limit.vx", // needs --package
        "frontend/pass/packages/vx_pqc_field.vx",          // needs --package
        "frontend/pass/packages/vx_pqc_fn_dsa_check.vx",   // needs --package
        "frontend/pass/packages/vx_pqc_hybrid.vx",         // needs --package
        "frontend/pass/packages/vx_pqc_ml_kem.vx",         // needs --package
        "frontend/pass/packages/vx_pqc_ml_kem_cctv.vx",    // needs --package
        "frontend/pass/packages/vx_pqc_ml_kem_decaps_wipes_its_copy_of_the_key.vx", // needs --package
        "frontend/pass/packages/vx_pqc_ml_kem_wipes_its_secret_tensors_and_sponge_states.vx", // needs --package
        "frontend/pass/packages/vx_pqc_ml_kem_with_random_keys.vx", // needs --package
        "frontend/pass/packages/vx_pqc_ntt_dsa.vx",        // needs --package
        "frontend/pass/packages/vx_pqc_ntt_kem.vx",        // needs --package
        "frontend/pass/packages/vx_pqc_pack.vx",           // needs --package
        "frontend/pass/packages/vx_pqc_poly.vx",           // needs --package
        "frontend/pass/packages/vx_pqc_sha2.vx",           // needs --package
        "frontend/pass/packages/vx_pqc_sha2_a_clone_goes_on_alone.vx", // needs --package
        "frontend/pass/packages/vx_pqc_sha2_wipes_its_state_block_and_schedule.vx", // needs --package
        "frontend/pass/packages/vx_pqc_sha3.vx",           // needs --package
        "frontend/pass/packages/vx_pqc_shake_x4.vx",       // needs --package
        "frontend/pass/packages/vx_pqc_slh_dsa.vx",        // needs --package
        "frontend/pass/packages/vx_pqc_slh_dsa_wipes_its_copies_of_the_secret_key.vx", // needs --package
        "frontend/pass/packages/vx_pqc_x25519.vx",         // needs --package
        "frontend/pass/packages/vx_pqc_x25519_wipes_the_limbs_of_each_number.vx", // needs --package
        // needs --package traits=..
        "frontend/pass/packages/a_package_that_gets_a_default_method_with_unsafe_has_no_trusted_code.vx",
        "frontend/pass/jobs_keeps_an_imported_library_flaw_quiet.vx", // needs --std-path
        // needs --std-path
        "frontend/pass/unused_functions_with_type_errors_in_the_standard_library.vx",
        // needs --machine
        "optimizations/pass/across_loops_get_a_launch_check_only_when_an_index_may_wrap.vx",
        // needs --machine
        "optimizations/pass/across_loops_with_two_tensors_or_two_block_loops_get_launch_checks.vx",
        // needs --machine
        "optimizations/pass/an_across_loop_whose_index_wraps_stops_at_the_launch.vx",
        // needs --machine
        "optimizations/pass/two_tensors_in_a_gpu_kernel_share_local_memory.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_kernels_in_metal_shading_language.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_element_atomics_in_metal_shading_language.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_counted_loops_are_for_loops_in_metal_shading_language.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_i16_multiplication_in_metal_shading_language.vx",
        // needs --machine
        "optimizations/pass/lanes_schedule_barrier_on_apple_gpu.vx",
        // needs --machine
        "optimizations/pass/subgroup_register_tiles_in_barrier_loops_on_apple_gpu.vx",
        // needs --machine
        "optimizations/pass/subgroup_register_tile_copies_to_shared_memory_on_nvidia.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_unordered_lane_reductions_use_simd_ops.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_strided_shared_offsets_fold_into_address.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_dead_subgroup_barriers_are_elided.vx",
        // needs --machine
        "optimizations/pass/subgroup_reduction_rows_keep_shared_memory.vx",
        // needs --machine
        "optimizations/pass/across_loops_with_match_arms_that_write_apart.vx",
        // needs --machine
        "optimizations/pass/across_loops_with_enum_match_arms_that_write_apart.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_barriers_before_a_tile_is_written_again_stay.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_block_matmul_of_a_tile_in_gpu_memory.vx",
        // needs --machine
        "optimizations/pass/subgroup_matmuls_of_f32_tensors_in_gpu_memory_on_apple_gpu.vx",
        // needs --machine
        "optimizations/pass/subgroup_register_tiles_of_a_function_that_calls_a_generic_function.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_kernel_that_makes_a_struct_or_a_tuple.vx",
        // needs --machine
        "optimizations/pass/apple_gpu_negative_stride_shared_view_is_not_split.vx",
        // needs --machine and split-file
        "optimizations/pass/apple_gpu_usize_multiplication_in_metal_shading_language.vx",
        "optimizations/pass/lane_matmuls_in_metal_shading_language.vx",
        // needs --machine
        "optimizations/pass/lane_matmul_sums_stay_in_simdgroup_matrices.vx",
        // needs --machine
        "optimizations/pass/lane_matmul_sums_in_simdgroup_matrices_on_the_apple_gpu.vx",
        // needs --machine
        "optimizations/pass/a_bulk_hash_table_search_wraps_around_the_end_of_the_table.vx",
        // needs --machine
        "optimizations/pass/the_cpu_workers_share_the_blocks_of_an_across_loop.vx",
        // needs --machine
        "optimizations/pass/vx_host_order_sets_the_order_of_the_blocks.vx",
        // needs --machine
        "optimizations/pass/the_cpu_copy_of_an_apple_gpu_kernel_flushes_subnormals.vx",
        // needs --machine
        "optimizations/pass/a_library_for_the_apple_gpu_waits_before_it_returns.vx",
        // needs --machine
        "optimizations/pass/extern_fns_in_a_program_for_the_apple_gpu_return_without_a_wait.vx",
        // needs --machine
        "optimizations/pass/a_borrowed_variable_of_an_unrolled_loop_in_a_gpu_kernel.vx",
        "optimizations/pass/book_gpu_blocks_and_lanes.vx", // needs --machine
        "optimizations/pass/book_gpu_histogram_with_atomics.vx", // needs --machine
        "optimizations/pass/book_gpu_row_sums_in_shared_memory.vx", // needs --machine
        "optimizations/pass/book_gpu_rows_from_a_distinct_tensor.vx", // needs --machine
        "optimizations/pass/std_nn_kernels_match_loops_on_the_cpu.vx", // needs --machine
        "optimizations/pass/std_nn_fp8_kernels_match_loops_on_the_cpu.vx", // needs --machine
        "optimizations/pass/std_nn_moe_kernels_match_loops_on_the_cpu.vx", // needs --machine
        "optimizations/pass/std_nn_q4_kernels_match_loops_on_the_cpu.vx", // needs --machine
        "optimizations/pass/std_nn_top_k_long_matches_a_loop_on_the_cpu.vx", // needs --machine
        // needs --machine
        "optimizations/pass/a_lane_loop_in_a_loop_of_the_block_can_change_its_own_variable.vx",
        // needs --machine
        "optimizations/pass/methods_that_return_a_reference_to_a_tensor_field.vx",
        // needs --machine
        "optimizations/pass/names_of_borrowed_host_variables_in_an_apple_gpu_kernel.vx",
        // needs --machine
        "optimizations/pass/a_tensor_that_a_called_function_writes_is_not_const_on_the_apple_gpu.vx",
        // needs --machine
        "optimizations/pass/blocks_write_at_rows_from_a_distinct_tensor.vx",
        // needs --machine
        "optimizations/pass/distinct_check_makes_rows_for_a_kernel.vx",
        // needs --machine
        "optimizations/pass/std_nn_moe_group_sorts_pairs_by_expert.vx",
        // needs --machine
        "optimizations/pass/emit_ptx_names_the_kernels_of_a_generic_function.vx",
        // needs --machine
        "optimizations/pass/a_lane_variable_with_the_name_of_a_parameter_for_emit_ptx.vx",
        // needs --machine
        "optimizations/pass/a_kernel_reads_a_parameter_that_the_host_borrows_for_emit_ptx.vx",
        // needs --machine
        "optimizations/pass/blocks_write_the_rows_of_disjoint_ranges.vx",
        // needs --machine
        "optimizations/pass/disjoint_ranges_check_makes_ranges_for_a_kernel.vx",
        // needs --machine
        "optimizations/pass/lanes_write_rows_from_nested_parts_of_the_lane_index.vx",
        // needs --machine
        "optimizations/pass/lanes_write_rows_in_two_loops_one_after_another.vx",
        // needs --machine
        "optimizations/pass/across_loops_over_usize_and_i64_ranges.vx",
        // needs --machine
        "optimizations/pass/lane_matmuls_of_a_tile_in_hbm_give_the_sums.vx",
        // needs --machine
        "optimizations/pass/lane_matmuls_load_16_bytes_of_a_row_at_once.vx",
        // needs --machine
        "optimizations/pass/lane_matmul_sums_in_memory_reg_stay_in_registers.vx",
        // needs --machine
        "optimizations/pass/lane_matmul_sums_that_stay_in_shared_memory.vx",
        // needs --machine
        "optimizations/pass/a_gpu_kernel_the_cpu_cannot_run_names_its_function_and_line.vx",
        // needs --machine
        "optimizations/pass/a_parallel_loop_that_reads_the_extent_of_a_tensor_that_it_writes_runs_in_parallel.vx",
        // needs --machine
        "optimizations/pass/a_tensor_parameter_names_its_run_time_extents.vx",
        // needs --machine
        "optimizations/pass/matmul_in_memory_the_host_cannot_read.vx",
        // needs --machine
        "optimizations/pass/gpu_neg_and_abs_keep_the_sign_of_a_nan_in_ptx.vx",
    ];
    // Each program is its own run of vxc, so the programs run in parallel. `collect` keeps the
    // order of the corpus, so the messages below do not change from run to run.
    super::parallel::init_rayon();
    let results: Vec<_> = corpus
        .par_iter()
        .filter_map(|(name, program)| {
            if NOT_STANDALONE.contains(&name.as_str()) {
                return None;
            }
            let source = std::fs::read_to_string(program).unwrap_or_default();
            if source.contains("// REQUIRES:") {
                return None;
            }
            // `// XFAIL: *` marks a RUN line that cannot pass yet. Some of those programs still
            // compile (the RUN line fails on what the IR says), and those are swept like any other;
            // one written ahead of the compiler reaches neither path, and that is the state it
            // claims, so it is skipped until the marker comes off.
            let xfail = source.contains("// XFAIL: *");
            Some((name.clone(), xfail, path_taken(program)))
        })
        .collect();
    for (name, xfail, taken) in results {
        match taken {
            Ok(CodegenPath::Flat) => flat_count += 1,
            Ok(CodegenPath::Ast(reasons)) => {
                if reasons.is_empty() {
                    unexplained.push(name.clone());
                }
                // One program declines for one reason -- the first construct the flat path could
                // not carry. Counting them all would weight a program by how many later
                // constructs it happens to contain.
                if let Some(first) = reasons.first() {
                    *by_reason.entry(first.clone()).or_insert(0) += 1;
                }
                declined.insert(name);
            }
            Ok(CodegenPath::AstBroken(reasons)) => {
                if let Some(first) = reasons.first() {
                    *by_reason.entry(first.clone()).or_insert(0) += 1;
                }
                declined.insert(name.clone());
                fallback_broken.insert(name);
            }
            Err(_) if xfail => continue,
            Err(why) => broken.push(format!("{name}: {why}")),
        }
    }

    assert!(
        broken.is_empty(),
        "these corpus programs no longer compile at all:\n{}",
        broken.join("\n")
    );

    let newly_declining: Vec<_> = declined.difference(&expected).cloned().collect();
    let newly_covered: Vec<_> = expected.difference(&declined).cloned().collect();

    assert!(
        newly_declining.is_empty(),
        "flat-path coverage regressed. These programs used to compile through the \
         flat path and now fall back to the AST path:\n  {}\n\
         Run `VX_FLAT_DBG=1 cargo run --bin vxc -- tests/backend/pass/<program> \
         --action emit-mlir` to see which construct declined.",
        newly_declining.join("\n  ")
    );

    assert!(
        newly_covered.is_empty(),
        "flat-path coverage improved -- please record it. These programs now compile \
         through the flat path, so delete them from KNOWN_DECLINES in this file:\n  {}\n\
         (coverage is now {} of {} portable corpus programs)",
        newly_covered.join("\n  "),
        flat_count,
        flat_count + declined.len()
    );

    let broken_expected: BTreeSet<String> = KNOWN_BROKEN.iter().map(|s| s.to_string()).collect();
    let newly_broken: Vec<_> = fallback_broken
        .difference(&broken_expected)
        .cloned()
        .collect();
    let newly_fixed: Vec<_> = broken_expected
        .difference(&fallback_broken)
        .cloned()
        .collect();
    assert!(
        newly_broken.is_empty(),
        "these programs decline the flat path and the AST fallback then fails to compile: \
         the default path is broken for them (Vx#398 class):\n  {}",
        newly_broken.join(
            "
  "
        )
    );
    assert!(
        newly_fixed.is_empty(),
        "the AST fallback now compiles these -- please delete them from KNOWN_BROKEN:
  {}",
        newly_fixed.join(
            "
  "
        )
    );

    // A floor as well as an exact set: if the corpus itself shrinks, the exact-set
    // check above still passes while real coverage quietly drops.
    assert!(
        flat_count >= KNOWN_DECLINES.len(),
        "the corpus should exercise the flat path far more than it declines; \
         flat {flat_count}, declined {}",
        declined.len()
    );

    // Every decline says why. A silent one is a bail-out that was added without a reason, which is
    // the state this whole mechanism exists to prevent -- it would shrink the histogram below
    // without shrinking the gap.
    assert!(
        unexplained.is_empty(),
        "these programs fall back to the AST path without saying why:\n  {}",
        unexplained.join("\n  ")
    );

    println!(
        "flat path: {} of {} portable corpus programs ({} declined, tracked in Vx#383)",
        flat_count,
        flat_count + declined.len(),
        declined.len()
    );
    // What is missing, rather than which files are missing it. This is a report, not a gate: the
    // exact-set assertions above are what catch a regression, and duplicating them as expected
    // counts would be a second table to maintain that catches strictly less (a program starting to
    // decline and another stopping, for the same reason, leaves every count unchanged).
    let mut ranked: Vec<_> = by_reason.iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (reason, count) in ranked {
        println!("flat decline: {count:3} {reason}");
    }
}

/// Run the backend corpus through the FLAT path and check the answers (Vx#566).
///
/// `flat_codegen_differential` already executes the flat path against the AST oracle, but
/// reaches only 5 corpus programs by name. `test_backend` checks all 84 `// EXPECT:` lines
/// and builds them with `MeliorGenerator`, the legacy path. The sweep above compiles the
/// corpus on the flat path but records only which path each program took. So most of the
/// corpus had its answers checked on one code generator and its path choice on the other.
///
/// This runs the same expectations on the flat path -- 68 programs, no new assertions.
#[test]
fn flat_path_answers_match_the_backend_expectations() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let declines: BTreeSet<&str> = KNOWN_DECLINES.iter().copied().collect();

    // The freshly built vxc leads; the rest of PATH carries the MLIR tools the JIT shells
    // out to (mlir-translate, llc, the linker).
    let bin_dir = Path::new(env!("CARGO_BIN_EXE_vxc")).parent().unwrap();
    let path_var = format!(
        "{}:{}",
        bin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    let mut checked = 0usize;
    let mut failures: Vec<String> = Vec::new();

    // `read_dir` rather than the recursive `corpus_programs` above, because this must be the
    // SAME corpus `run_expect_lines_on_the_ast_code_generator` runs, and that walks the
    // directory without descending. Subdirectories like backend/pass/autodiff/ are reached by
    // their own RUN lines instead, and their `// EXPECT:` lines assert on emitted IR rather
    // than on what the program printed -- recursing would quietly test a different thing
    // against assertions that were never about program output.
    let backend_dir = tests.join("backend/pass");
    let mut programs: Vec<PathBuf> = std::fs::read_dir(&backend_dir)
        .expect("tests/backend/pass is missing")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("vx"))
        .collect();
    programs.sort();

    // Each program is its own run of vxc, so the programs run in parallel. Each gives `None`
    // when it is skipped, and else whether it ran through the flat path and its failures.
    // `collect` keeps the order of the corpus.
    super::parallel::init_rayon();
    let results: Vec<(bool, Vec<String>)> = programs
        .par_iter()
        .filter_map(|program| {
            let rel = program
                .strip_prefix(&tests)
                .unwrap_or(program)
                .to_string_lossy()
                .to_string();
            if declines.contains(rel.as_str()) {
                return None;
            }
            let source = std::fs::read_to_string(program).unwrap_or_default();

            // The same gates `run_expect_lines_on_the_ast_code_generator` applies, so the two
            // harnesses agree on what a fixture has opted out of -- all but
            // `// REQUIRES: flat-codegen`, which says the legacy path gets the answers wrong and is
            // therefore a reason to run a file here, not to skip it. Every other `// REQUIRES:` is
            // about which codegen path a program takes, which is this file's other test, not a
            // reason to skip running one. `NO_EXEC` was the gate this loop first left out: a
            // fixture that has never been run can carry EXPECT lines nothing has ever compared,
            // and `matmul_bf16.vx` did.
            if source.contains("// NO_EXEC") {
                return None;
            }
            if source.contains("// REQUIRES: macos") && !cfg!(target_os = "macos") {
                return None;
            }
            if source.contains("// REQUIRES: ane") {
                return None;
            }

            let expects: Vec<String> = source
                .lines()
                .filter(|l| l.trim().starts_with("// EXPECT:"))
                .map(|l| l.split_once("EXPECT:").unwrap().1.trim().to_string())
                .collect();
            if expects.is_empty() {
                return None;
            }

            let output = match super::time_limit::vxc()
                .arg(program)
                .args(tests_package())
                .env("PATH", &path_var)
                .env("VX_FLAT_DBG", "1")
                .output()
            {
                Ok(o) => o,
                Err(e) => return Some((false, vec![format!("{rel}: could not run vxc: {e}")])),
            };
            let log = String::from_utf8_lossy(&output.stderr);

            // Refuse to pass on a program that quietly took the AST path. Without this the test
            // decays into `test_backend` the moment the flat path declines something new -- which
            // is precisely the failure this test exists because of, so it is checked rather than
            // assumed. The line is printed only with VX_FLAT_DBG, which this command sets.
            if !log.contains("emitted module via the flat path") {
                return Some((
                    false,
                    vec![format!(
                        "{rel}: states EXPECT lines but did not compile through the flat path, so \
                     this test asserted nothing about it. Either the flat path started declining \
                     it -- add it to KNOWN_DECLINES with a reason -- or it failed to compile."
                    )],
                ));
            }

            // Both streams, because a fixture's expected output is not always on stdout --
            // ffi_stdio.vx writes deliberately to stderr, and an unwind message goes there too.
            // `run_expect_lines_on_the_ast_code_generator` sees one combined string from the
            // in-process JIT, so checking only stdout here would fail programs the legacy path
            // passes for no real reason.
            let out = format!("{}{}", String::from_utf8_lossy(&output.stdout), log);
            let mut failures = Vec::new();
            for expect in &expects {
                if !crate::integration_test::compile_test::expect_matches(&out, expect) {
                    failures.push(format!(
                        "{rel}: flat path did not produce the expected answer.\n  \
                         expected to find: {expect}\n  actual stdout:\n{out}"
                    ));
                }
            }
            Some((true, failures))
        })
        .collect();
    for (ran, fails) in results {
        checked += ran as usize;
        failures.extend(fails);
    }

    // A corpus that silently emptied would make every assertion above vacuous. The count is
    // a floor, not the exact number, so adding fixtures does not edit this line.
    assert!(
        checked >= 60,
        "only {checked} backend fixtures ran through the flat path; the corpus or the \
         skip rules above have changed enough that this test covers far less than it did"
    );
    assert!(
        failures.is_empty(),
        "{} of {} flat-path executions disagreed with the backend expectations:\n\n{}",
        failures.len(),
        checked,
        failures.join("\n\n")
    );
}
