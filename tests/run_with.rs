//===- run_with.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// `VX_RUN_WITH` runs a compiled program through a wrapper instead of directly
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

fn output_has_the_answer(run: &str, what: &str) -> Result<(), String> {
    if !run.lines().any(|line| line == "42") {
        return Err(format!("{what} did not print 42:\n{run}"));
    }
    Ok(())
}

/// `env` runs its argument with the environment it was given, so the program's
/// output is what it would have been without the wrapper. The run announces the
/// wrapper it went through.
#[test]
fn the_program_runs_through_the_wrapper_and_prints_what_it_prints() -> Result<(), String> {
    let without = run_with(None).map_err(|e| format!("the direct run failed: {e}"))?;
    output_has_the_answer(&without, "the direct run")?;

    let with = run_with(Some("env")).map_err(|e| format!("the wrapper run failed: {e}"))?;
    output_has_the_answer(&with, "the wrapped run")?;

    if !with.contains("Executing native binary through 'env'") {
        return Err(format!("the run does not name its wrapper:\n{with}"));
    }
    Ok(())
}

/// The wrapper's failure is the run's failure: `false` exits 1 without running the
/// program, and vxc reports the exit code of what it ran.
#[test]
fn a_failing_wrapper_fails_the_run() -> Result<(), String> {
    match run_with(Some("false")) {
        Ok(out) => Err(format!("the wrapper ran the program and succeeded:\n{out}")),
        Err(err) => {
            if !err.contains("exited with code: 1") {
                return Err(format!(
                    "the run does not report the wrapper's exit code:\n{err}"
                ));
            }
            Ok(())
        }
    }
}

/// A foreign target is cross-linked now, so a run without `VX_RUN_WITH` names the missing
/// emulator instead of refusing the target. The cross-link settings must be present, because a
/// cross link cannot start without them; the run stops before it compiles anything.
#[test]
fn a_cross_target_without_a_wrapper_names_the_missing_emulator() -> Result<(), String> {
    let vxc = Path::new(env!("CARGO_BIN_EXE_vxc"));
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let host = dir.path().join("host_riscv64.vx");
    std::fs::write(
        &host,
        "Topology Host {\n  arch: riscv64,\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}\n",
    )
    .map_err(|e| format!("write the host: {e}"))?;
    let program = dir.path().join("hello.vx");
    std::fs::write(
        &program,
        "fn main() -> i32 {\n  print(42);\n  return 0;\n}\n",
    )
    .map_err(|e| format!("write the program: {e}"))?;
    let sysroot = dir.path().join("sysroot");
    let gcc_toolchain = dir.path().join("gcc");
    let runtime_dir = dir.path().join("runtime");
    for path in [&sysroot, &gcc_toolchain, &runtime_dir] {
        std::fs::create_dir(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    }
    std::fs::write(runtime_dir.join("libvx_std_core.so"), "")
        .map_err(|e| format!("write the runtime: {e}"))?;
    let err = run(
        Command::new(vxc)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .arg(&program)
            .arg("--host")
            .arg(&host)
            .arg("--action")
            .arg("run-jit")
            .env_remove("VX_RUN_WITH")
            .env("VX_SYSROOT", &sysroot)
            .env("VX_GCC_TOOLCHAIN", &gcc_toolchain)
            .env("VX_RUNTIME_LIB_DIR", &runtime_dir),
        "vxc --run",
    )
    .map(|out| format!("the cross-target run succeeded:\n{out}"));
    let err = match err {
        Err(text) => text,
        Ok(failure) => return Err(failure),
    };
    if !err.contains("VX_RUN_WITH is not set") {
        return Err(format!(
            "the error does not name the emulator variable:\n{err}"
        ));
    }
    Ok(())
}
