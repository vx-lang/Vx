//===- run_with.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// `VX_RUN_WITH` runs a compiled program through a command instead of directly
// (`qemu-riscv64 -L /usr/riscv64-linux-gnu` under an emulator, or any wrapper).
// These tests exercise the path with wrappers that need no emulator, so they run
// on any machine: `env` executes the program unchanged, and `false` fails before
// the program starts, which is the wrapper's failure, not the program's.
//
// RUN: cargo test --test run_with

use std::path::Path;
use std::process::Command;

fn run(cmd: &mut Command, what: &str) -> Result<String, String> {
    let out = cmd.output().map_err(|e| format!("{what}: {e}"))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if out.status.success() {
        Ok(text)
    } else {
        Err(text)
    }
}

/// A program with one output, built and run with vxc, under `VX_RUN_WITH`.
fn run_with(vx_run_with: Option<&str>) -> Result<String, String> {
    let vxc = Path::new(env!("CARGO_BIN_EXE_vxc"));
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let program = dir.path().join("hello.vx");
    std::fs::write(
        &program,
        "fn main() -> i32 {\n  print(42);\n  return 0;\n}\n",
    )
    .map_err(|e| format!("write the program: {e}"))?;
    let mut cmd = Command::new(vxc);
    cmd.current_dir(env!("CARGO_MANIFEST_DIR"));
    cmd.arg(&program).arg("--action").arg("run-jit");
    match vx_run_with {
        Some(with) => {
            cmd.env("VX_RUN_WITH", with);
        }
        None => {
            cmd.env_remove("VX_RUN_WITH");
        }
    }
    run(&mut cmd, "vxc --run")
}

/// `env` runs its argument with the environment it was given, so the program's
/// output is what it would have been without the prefix. The run announces the
/// command it went through.
#[test]
fn the_program_runs_through_the_wrapper_and_prints_what_it_prints() {
    let without = run_with(None).expect("the program runs without a prefix");
    assert!(without.contains("42"), "{without}");

    let with = run_with(Some("env")).expect("env changes nothing about the run");
    assert!(with.contains("42"), "{with}");
    assert!(
        with.contains("Executing native binary through 'env'"),
        "{with}"
    );
}

/// The wrapper's failure is the run's failure: `false` exits 1 without running the
/// program, and vxc reports the exit code of what it ran.
#[test]
fn a_failing_wrapper_fails_the_run() {
    let err = run_with(Some("false")).expect_err("false exits 1");
    assert!(err.contains("exited with code: 1"), "{err}");
}

/// A declared host the machine cannot run is still a refusal, with a prefix or
/// without one: the prefix runs the program, and the program cannot be *linked*
/// for another machine until #4309 lands.
#[test]
fn a_cross_target_refuses_even_with_a_prefix() {
    let vxc = Path::new(env!("CARGO_BIN_EXE_vxc"));
    let dir = tempfile::tempdir()
        .map_err(|e| format!("tempdir: {e}"))
        .unwrap();
    let host = dir.path().join("host_riscv64.vx");
    std::fs::write(&host, "Topology Host {\n  arch: riscv64,\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}\n")
        .map_err(|e| format!("write the host: {e}"))
        .unwrap();
    let program = dir.path().join("hello.vx");
    std::fs::write(
        &program,
        "fn main() -> i32 {\n  print(42);\n  return 0;\n}\n",
    )
    .map_err(|e| format!("write the program: {e}"))
    .unwrap();
    let err = run(
        Command::new(vxc)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .arg(&program)
            .arg("--host")
            .arg(&host)
            .arg("--action")
            .arg("run-jit")
            .env("VX_RUN_WITH", "env"),
        "vxc --run",
    )
    .expect_err("the machine cannot link for riscv64");
    assert!(
        err.contains("cannot build a program for another machine"),
        "{err}"
    );
}
