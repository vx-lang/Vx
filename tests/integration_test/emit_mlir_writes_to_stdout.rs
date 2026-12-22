//===- emit_mlir_writes_to_stdout.rs - Vx Compiler -------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `vxc --action emit-mlir` and `--action emit-llvm` write the whole MLIR module to stdout, in a
// normal compile and in a parallel compile (`-j 2`). When vxc cannot write, for example because
// the reader closed the pipe, it reports an error and does not panic.
//
//===----------------------------------------------------------------------===//

use std::path::PathBuf;
use std::process::{Command, Stdio};

const PROGRAM: &str = "fn add_one(x: i32) -> i32 {
  return x + 1;
}

fn main() -> i32 {
  return add_one(41);
}
";

/// Each case is the arguments of vxc after the file.
const CASES: [&[&str]; 4] = [
    &["--action", "emit-mlir"],
    &["--action", "emit-llvm"],
    &["--action", "emit-mlir", "-j", "2"],
    &["--action", "emit-llvm", "-j", "2"],
];

/// A file that holds `PROGRAM`, in a new directory for one test.
fn program_file(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("add_one.vx");
    std::fs::write(&file, PROGRAM).unwrap();
    file
}

/// A parallel compile can give the program back to a normal compile. Check that it did not.
fn check_parallel_compile_ran(args: &[&str], stderr: &str) {
    if args.contains(&"-j") {
        assert!(
            stderr.contains("[parallel-frontend] emitted module with -j 2"),
            "{args:?}: the parallel compile did not make the module. stderr:\n{stderr}"
        );
    }
}

#[test]
fn emit_mlir_writes_the_whole_module() {
    let file = program_file("emit_mlir_writes_the_whole_module");
    for args in CASES {
        let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
            .arg(&file)
            .args(args)
            .output()
            .expect("run vxc");
        assert!(out.status.success(), "{args:?}: vxc failed: {out:?}");
        check_parallel_compile_ran(args, &String::from_utf8_lossy(&out.stderr));
        let mlir = String::from_utf8(out.stdout).expect("the MLIR is UTF-8");
        assert!(
            mlir.starts_with("module"),
            "{args:?}: stdout does not start with the module:\n{mlir}"
        );
        assert!(
            mlir.contains("@add_one"),
            "{args:?}: stdout has no function add_one:\n{mlir}"
        );
        // The last line closes the module, so stdout got all of it. It has no indent: the `}` of
        // a function has one.
        assert_eq!(
            mlir.trim_end().lines().last(),
            Some("}"),
            "{args:?}: stdout does not end with the end of the module:\n{mlir}"
        );
    }
}

#[test]
fn emit_mlir_to_a_closed_pipe_reports_an_error() {
    let file = program_file("emit_mlir_to_a_closed_pipe_reports_an_error");
    for args in CASES {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vxc"))
            .arg(&file)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start vxc");
        // Close the read end of the pipe now. vxc compiles the program before it writes, so its
        // first write finds no reader.
        drop(child.stdout.take());
        let out = child.wait_with_output().expect("wait for vxc");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "{args:?}: vxc succeeded with no reader of its stdout"
        );
        check_parallel_compile_ran(args, &stderr);
        assert!(
            stderr.contains("vxc could not write the module to stdout"),
            "{args:?}: vxc did not report the failed write. stderr:\n{stderr}"
        );
        assert!(
            !stderr.contains("panicked"),
            "{args:?}: vxc panicked. stderr:\n{stderr}"
        );
    }
}
