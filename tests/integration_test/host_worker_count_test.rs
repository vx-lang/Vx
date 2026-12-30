//===- host_worker_count_test.rs - Vx Compiler ------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! Builds and runs `tests/runtime/host_worker_count_test.cpp`, which checks how
//! many CPU workers run a kernel.

use std::path::PathBuf;
use std::process::Command;

use crate::integration_test::runtime_test_build;

#[test]
fn only_a_kernel_with_a_split_loop_gets_more_than_one_cpu_worker() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = root.join("tests/runtime/host_worker_count_test.cpp");
    let binary = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("host_worker_count_test");
    let cxx = runtime_test_build::cxx();

    let build = runtime_test_build::command(&cxx, "c++17")
        .arg(&source)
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

    let run = Command::new(&binary)
        .env("VX_HOST_THREADS", "8")
        .output()
        .expect("failed to run the compiled worker count test");

    assert!(
        run.status.success(),
        "worker count checks failed:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}
