//===- emit_exe_writes_a_program.rs - Vx Compiler ---------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `vxc --action emit-exe` writes a program that runs on its own. Before it, a user could only
// run a program with `vxc` (run-jit), or write an object file and find the libraries to link
// by hand.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

/// A program that writes to both streams and returns 3.
const PROGRAM: &str = "fn main() -> i32 {
  println!(\"{}\", 42);
  eprintln!(\"to stderr\");
  return 3;
}
";

/// A new, empty directory for one test.
fn empty_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run `vxc --action emit-exe` on `source` with `args`, in `dir`.
fn emit_exe(dir: &Path, source: &str, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(dir)
        .args(["--action", "emit-exe", source])
        .args(args)
        .output()
        .expect("failed to run vxc")
}

/// The program runs without vxc. Its streams and its exit code are its own: run-jit adds
/// `[JIT]` lines to stdout and exits with 1 for any code that is not 0.
#[test]
fn the_program_keeps_its_output_and_its_exit_code() {
    let dir = empty_dir("emit_exe_output_and_exit_code");
    std::fs::write(dir.join("exit_three.vx"), PROGRAM).unwrap();
    let built = emit_exe(&dir, "exit_three.vx", &["-o", "exit_three_program"]);
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );

    // Run it from another directory, so it does not depend on where it was built.
    let ran = Command::new(dir.join("exit_three_program"))
        .current_dir(std::env::temp_dir())
        .output()
        .expect("the program did not start");
    assert_eq!(String::from_utf8_lossy(&ran.stdout), "42\n");
    assert_eq!(String::from_utf8_lossy(&ran.stderr), "to stderr\n");
    assert_eq!(ran.status.code(), Some(3));
}

/// Without `-o`, the program gets the name of its source without the extension.
#[test]
fn without_minus_o_the_program_is_named_after_its_source() {
    let dir = empty_dir("emit_exe_default_name");
    std::fs::write(dir.join("hello.vx"), PROGRAM).unwrap();
    let built = emit_exe(&dir, "hello.vx", &[]);
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = Command::new(dir.join("hello"))
        .output()
        .expect("vxc did not write 'hello'");
    assert_eq!(ran.status.code(), Some(3));
}

/// A source with no extension would give its own name to the program, and the program would
/// replace the source. vxc refuses, and the source stays as it was.
#[test]
fn a_source_with_no_extension_needs_minus_o() {
    let dir = empty_dir("emit_exe_source_with_no_extension");
    std::fs::write(dir.join("prog"), PROGRAM).unwrap();
    let built = emit_exe(&dir, "prog", &[]);
    assert!(
        !built.status.success(),
        "vxc accepted a source with no extension"
    );
    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(
        stderr.contains("has no extension") && stderr.contains("-o"),
        "the error does not say to use -o: {stderr}"
    );
    assert_eq!(std::fs::read_to_string(dir.join("prog")).unwrap(), PROGRAM);
}
