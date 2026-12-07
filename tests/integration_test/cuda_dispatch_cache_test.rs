//===- cuda_dispatch_cache_test.rs - Vx Compiler ----------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! Builds `tests/runtime/cuda_dispatch_cache_test.cpp` against the dispatch
//! library, and runs each of its checks. The CUDA dispatch library keeps what it
//! read from a payload and the kernel it loaded. These checks make sure that a
//! kept kernel is never one that another payload asked for.
//!
//! The checks that run a kernel need the CUDA dispatch library and an NVIDIA
//! GPU. Without them, they pass with no checks.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::integration_test::runtime_test_build;

/// The test program, built once.
fn program() -> &'static Path {
    static PROGRAM: OnceLock<PathBuf> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = root.join("tests/runtime/cuda_dispatch_cache_test.cpp");
        let binary = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cuda_dispatch_cache_test");
        let library = Path::new(env!("NPU_SHARED_LIB_PATH"));
        let cxx = runtime_test_build::cxx();
        let build = runtime_test_build::command(&cxx, "c++17")
            .arg(&source)
            .arg(format!("-I{}", root.join("include").display()))
            .arg(format!("-I{}", root.join("runtime").display()))
            .arg(library)
            .arg(format!(
                "-Wl,-rpath,{}",
                library.parent().unwrap().display()
            ))
            .args(["-ldl", "-lpthread"])
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {cxx}: {e}"));
        assert!(
            build.status.success(),
            "compiling {} failed:\n{}",
            source.display(),
            String::from_utf8_lossy(&build.stderr)
        );
        binary
    })
}

/// Compiles the test source with `-DKERNEL_LIBRARY=<name>` into the kernel
/// library `name`, and returns its path.
fn kernel_library(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = root.join("tests/runtime/cuda_dispatch_cache_test.cpp");
    let library =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cuda_dispatch_cache_{name}.so"));
    let cxx = runtime_test_build::cxx();
    let build = runtime_test_build::command(&cxx, "c++17")
        .args(["-shared", "-fPIC"])
        .arg(format!("-DKERNEL_LIBRARY={name}"))
        .arg(&source)
        .arg("-o")
        .arg(&library)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {cxx}: {e}"));
    assert!(
        build.status.success(),
        "compiling the kernel library {name} failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    library
}

/// Whether the dispatch library is the CUDA one, and a program can see an NVIDIA GPU.
fn has_cuda_gpu() -> bool {
    let cuda_library = env!("NPU_SHARED_LIB_PATH").contains("vx_cuda_dispatch");
    let hidden = std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|v| v.trim().is_empty());
    cuda_library && !hidden && Path::new("/dev/nvidia0").exists()
}

/// Runs the check `name` of the test program with no fleet manifest, and
/// returns what it wrote to stderr. `VX_MAXRREG` makes the library write one
/// line for each PTX module that the driver compiles.
fn run_check(name: &str) -> String {
    run_check_with(name, &[])
}

/// Runs the check `name` like `run_check`, and gives it `args` after its name.
fn run_check_with(name: &str, args: &[PathBuf]) -> String {
    let run = Command::new(program())
        .arg(name)
        .args(args)
        .env_remove("VX_FLEET_MANIFEST")
        .env("VX_DISPATCH_VERBOSE", "1")
        .env("VX_MAXRREG", "255")
        .output()
        .expect("failed to run the compiled dispatch cache test");
    let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(
        run.status.success(),
        "the check {name} failed:\n{}{stderr}",
        String::from_utf8_lossy(&run.stdout)
    );
    stderr
}

#[test]
fn with_no_manifest_routing_does_not_read_the_payload() {
    run_check("routing");
}

#[test]
fn a_payload_buffer_with_a_new_kernel_runs_the_new_kernel() {
    if !has_cuda_gpu() {
        eprintln!("skipped: no CUDA dispatch library or no NVIDIA GPU");
        return;
    }
    run_check("rewritten-buffer");
}

/// The driver compiles the PTX once, and each payload still runs its own kernel.
#[test]
fn two_payloads_with_the_same_ptx_compile_it_once_and_run_their_own_kernels() {
    if !has_cuda_gpu() {
        eprintln!("skipped: no CUDA dispatch library or no NVIDIA GPU");
        return;
    }
    let stderr = run_check("shared-ptx");
    let compiles = stderr.matches("JIT register cap").count();
    assert_eq!(
        compiles, 1,
        "the driver compiled the PTX that both payloads carry {compiles} times, not once:\n{stderr}"
    );
}

/// The program unloads a library, and a second library loads at the same
/// address with a payload of the same size. The kernel of the second library
/// runs.
#[test]
fn a_library_that_loads_where_an_unloaded_library_was_runs_its_own_kernel() {
    if !has_cuda_gpu() {
        eprintln!("skipped: no CUDA dispatch library or no NVIDIA GPU");
        return;
    }
    run_check_with(
        "reload-other-name",
        &[kernel_library("kernel_a"), kernel_library("kernel_b")],
    );
    run_check_with(
        "reload-same-name",
        &[
            kernel_library("same_name_one"),
            kernel_library("same_name_two"),
        ],
    );
}

/// The same as above, but a new thread runs the kernel of the second library.
/// Its payload has the entries in another order.
#[test]
fn a_new_thread_runs_the_kernel_of_a_library_that_loads_where_an_unloaded_library_was() {
    if !has_cuda_gpu() {
        eprintln!("skipped: no CUDA dispatch library or no NVIDIA GPU");
        return;
    }
    run_check_with(
        "reload-on-new-thread",
        &[kernel_library("grid_first"), kernel_library("grid_last")],
    );
}

/// Two libraries carry the same kernel, with 64 KiB and with 50000 bytes of
/// dynamic shared memory. After the kernel with 50000 bytes runs, the kernel
/// with 64 KiB still runs.
#[test]
fn a_kernel_with_less_shared_memory_does_not_lower_the_limit_of_another_library() {
    if !has_cuda_gpu() {
        eprintln!("skipped: no CUDA dispatch library or no NVIDIA GPU");
        return;
    }
    run_check_with(
        "shared-memory-limit",
        &[kernel_library("shared_64k"), kernel_library("shared_50k")],
    );
}

/// A buffer gets a kernel with 1 KiB of dynamic shared memory, and then the
/// same kernel with 64 KiB. The second kernel runs.
#[test]
fn a_kernel_that_asks_for_more_shared_memory_later_gets_it() {
    if !has_cuda_gpu() {
        eprintln!("skipped: no CUDA dispatch library or no NVIDIA GPU");
        return;
    }
    run_check("shared-memory-raise");
}

/// A kernel with 16 KiB of static shared memory asks for 40000 bytes of dynamic
/// shared memory. That is below 48 KiB, but above the 32 KiB that the static
/// shared memory leaves. The kernel runs.
#[test]
fn a_kernel_with_static_shared_memory_gets_the_dynamic_shared_memory_it_asks_for() {
    if !has_cuda_gpu() {
        eprintln!("skipped: no CUDA dispatch library or no NVIDIA GPU");
        return;
    }
    run_check("shared-memory-with-static");
}
