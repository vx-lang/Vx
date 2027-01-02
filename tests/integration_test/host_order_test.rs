//===- host_order_test.rs - Vx Compiler -------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! Builds and runs `tests/runtime/host_order_test.cpp`, which checks the orders
//! that `VX_HOST_ORDER` gives to the slices of a kernel on the CPU.

use std::path::PathBuf;
use std::process::Command;

use crate::integration_test::runtime_test_build;

#[test]
fn each_host_order_runs_each_slice_of_a_kernel_once() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = root.join("tests/runtime/host_order_test.cpp");
    let binary = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("host_order_test");
    let cxx = runtime_test_build::cxx();

    let build = runtime_test_build::command(&cxx, "c++17")
        .arg(&source)
        .arg("-lffi")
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
        .env_remove("VX_HOST_ORDER")
        .env_remove("VX_HOST_THREADS")
        .output()
        .expect("failed to run the compiled host order test");

    assert!(
        run.status.success(),
        "host order checks failed:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}
