mod integration_test {
    // The whole module is macOS-only: it drives CoreML through a Python
    // interpreter that only exists there. Gating the test alone leaves its
    // helpers behind as dead code everywhere else.
    #[cfg(target_os = "macos")]
    mod ane_device_test;
    // It runs kernels on the Apple GPU through Metal.
    #[cfg(target_os = "macos")]
    mod apple_gpu_functions_called_from_two_c_threads;
    #[cfg(target_os = "macos")]
    mod apple_gpu_kernels_called_from_c;
    // Linux only: it reads an ELF symbol table, and the Apple library is a
    // Mach-O one.
    #[cfg(target_os = "linux")]
    mod abi_of_the_dispatch_library;
    mod architecture_test;
    mod arrival_counts_test;
    mod assert_codegen_test;
    mod basic_integration;
    mod benchmarks_report_metrics;
    mod borrow_check_vs_rust;
    mod borrow_test;
    mod build_commit_in_the_version;
    mod codegen_determinism;
    mod collective_test;
    mod compile_test;
    mod compile_time_of_copies_in_a_loop;
    mod compile_time_of_ifs_in_a_row;
    mod compile_time_of_loops_with_generics;
    mod compile_time_of_nested_ifs;
    mod compile_time_of_string_literals;
    mod compile_time_of_vec_calls;
    mod comptime_twins;
    mod cross_call_capacity_test;
    mod cuda_dispatch_cache_test;
    #[cfg(target_os = "linux")]
    mod cuda_plugin_runs_with_cuda_12_or_13;
    mod deep_programs_compile;
    mod device_image_test;
    mod device_pool_test;
    mod differential_pairs_hold;
    mod editor_modes_have_lexer_keywords;
    mod emit_exe_writes_a_program;
    mod emit_mlir_writes_to_stdout;
    mod emit_obj_produces_objects;
    mod entry_block_allocas_test;
    mod flat_codegen_differential;
    mod flat_corpus_sweep;
    mod fleet_dtype_test;
    mod fuzz;
    mod gemm_plan_test;
    mod graph_workload_test;
    mod host_fallback_test;
    mod host_order_test;
    mod host_worker_count_test;
    mod kernel_launch_test;
    mod label_of_a_matmul_region;
    mod library_model_check;
    mod lint_test;
    mod loopback_test;
    mod manifest_test;
    mod memory_algebra_axioms;
    mod memory_algebra_fleet;
    mod metadata_test;
    mod missing_solver_test;
    mod mlir_diagnostic_test;
    mod module_api_test;
    mod narrow_numbers_pass_to_c_functions;
    // It builds the Mac dispatcher, which needs CoreML.
    #[cfg(target_os = "macos")]
    mod npu_affine_views_test;
    #[cfg(target_os = "macos")]
    mod objects_need_the_macos_of_the_host;
    mod output_does_not_depend_on_the_current_directory;
    mod parallel;
    mod payload_test;
    mod pipeline_scale_test;
    mod prover_uses_the_vx_solver;
    // It makes a pseudo-terminal the terminal of a program, with Linux's TIOCSCTTY.
    #[cfg(target_os = "linux")]
    mod read_passphrase_on_a_pseudo_terminal;
    mod registry_test;
    mod remote_client_test;
    mod remote_kernel_output_test;
    mod remote_region_test;
    mod resolution_test;
    mod runtime_test_build;
    mod sat_proofs_pass_the_lrat_checker;
    mod seam_uses_the_vx_solver;
    mod shipped_programs_compile;
    mod smt_answers_pass_the_checker;
    mod smt_integer_queries_agree_with_z3;
    mod solver_answers_are_cached;
    // Linux only: it reads the dynamic section of an ELF library.
    #[cfg(target_os = "linux")]
    mod solver_library_needs_libvx_std_core_by_name;
    // Only Linux x86-64 builds the library for a CPU that is not this machine.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod solver_library_uses_no_avx_512;
    mod solver_policy_test;
    mod solver_questions_of_raw_pointer_writes;
    mod solvers_agree_on_random_queries;
    // It patches ELF libraries with patchelf, and pocl runs on Linux.
    #[cfg(target_os = "linux")]
    mod spirv_images_on_pocl;
    mod tensors_with_gaps_from_c;
    mod time_limit;
    mod traffic_test;
    mod transport_test;
    // It links with `cc -shared` and loads `.so` files.
    #[cfg(target_os = "linux")]
    mod two_kernel_libraries_in_one_process;
    mod view_copy_test;
    mod vx_api_diff;
    mod vxc_uses_mimalloc;
    mod wire_test;
    mod working_set_peak_test;
}
