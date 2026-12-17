//===- vxc_uses_mimalloc.rs - Vx Compiler ----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// vxc and other binaries that link the vxc library get their memory from mimalloc,
// not from the system allocator. With `MIMALLOC_SHOW_STATS=1`, mimalloc prints its
// statistics on stderr when the program exits. The system allocator prints nothing.
//
//===----------------------------------------------------------------------===//

use std::process::Command;

fn assert_uses_mimalloc(mut cmd: Command, label: &str) {
    let out = cmd
        .env("MIMALLOC_SHOW_STATS", "1")
        .output()
        .unwrap_or_else(|e| panic!("run {label}: {e}"));
    assert!(out.status.success(), "{label} failed: {out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    // mimalloc prints this only when it gave memory to the program.
    assert!(
        stderr.contains("peak commit:"),
        "{label} did not print the statistics of mimalloc, so it does not use mimalloc. \
         stderr:\n{stderr}"
    );
}

#[test]
fn vxc_gets_its_memory_from_mimalloc() {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vxc"));
    cmd.arg("--version");
    assert_uses_mimalloc(cmd, "vxc --version");
}

#[test]
fn binaries_linking_vxc_get_memory_from_mimalloc() {
    // This test binary links the `vxc` library crate, not `src/main.rs`, just like `intern_bench`.
    let exe = std::env::current_exe().expect("current test binary path");
    let mut cmd = Command::new(exe);
    cmd.arg("--list");
    assert_uses_mimalloc(cmd, "integration_test --list");
}
