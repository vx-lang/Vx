//===- narrow_numbers_pass_to_c_functions.rs - Vx Compiler -------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// On x86-64, the caller of a C function widens a `u8`, `u16`, `i8` or `i16` argument to 32
// bits. A C function that clang builds reads all 32 bits. Each Vx function below makes a narrow
// number from the low bits of a wider one and passes it to a C function. Without the widening,
// the C function reads the wider number. A C program calls the Vx functions, and clang builds
// the C code with -O2.
//
//===----------------------------------------------------------------------===//

use std::process::Command;

const LIBRARY: &str = r#"
extern "C" {
  fn widen_u8(c : u8) -> u32;
  fn widen_u16(c : u16) -> u32;
  fn widen_i8(c : i8) -> i32;
  fn widen_i16(c : i16) -> i32;
}

extern fn u8_to_c(v : u32) -> u32 {
  return unsafe { widen_u8(v as u8) };
}

extern fn u16_to_c(v : u32) -> u32 {
  return unsafe { widen_u16(v as u16) };
}

extern fn i8_to_c(v : i32) -> i32 {
  return unsafe { widen_i8(v as i8) };
}

extern fn i16_to_c(v : i32) -> i32 {
  return unsafe { widen_i16(v as i16) };
}
"#;

const PROGRAM: &str = r#"
#include <stdint.h>
#include <stdio.h>
uint32_t widen_u8(uint8_t c) { return c; }
uint32_t widen_u16(uint16_t c) { return c; }
int32_t widen_i8(int8_t c) { return c; }
int32_t widen_i16(int16_t c) { return c; }
uint32_t u8_to_c(uint32_t v);
uint32_t u16_to_c(uint32_t v);
int32_t i8_to_c(int32_t v);
int32_t i16_to_c(int32_t v);
int main(int argc, char **argv) {
  (void)argv;
  // With no arguments, u is 0x12346 and s is 0x1F0F1. Neither is a constant, so all 32 bits
  // of each reach Vx in a register.
  uint32_t u = 0x12345u + (uint32_t)argc;
  int32_t s = 0x1F0F0 + argc;
  printf("u8: %u\n", u8_to_c(u));
  printf("u16: %u\n", u16_to_c(u));
  printf("i8: %d\n", i8_to_c(s));
  printf("i16: %d\n", i16_to_c(s));
  return 0;
}
"#;

// The low 8 and 16 bits of 0x12346 are 70 and 9030. Those of 0x1F0F1 are -15 and -3855.
const EXPECTED: &[&str] = &["u8: 70", "u16: 9030", "i8: -15", "i16: -3855"];

fn run(command: &mut Command) -> String {
    let out = command.output().expect("the command did not start");
    assert!(
        out.status.success(),
        "{command:?} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn check(vxc_flags: &[&str]) {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("library.vx");
    let object = dir.path().join("library.o");
    let main = dir.path().join("main.c");
    let binary = dir.path().join("main");
    std::fs::write(&source, LIBRARY).unwrap();
    std::fs::write(&main, PROGRAM).unwrap();
    run(Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg(&source)
        .args(["--action", "emit-obj", "-o"])
        .arg(&object)
        .args(vxc_flags));
    let clang = std::env::var("CLANG_PATH").unwrap_or_else(|_| "clang".to_string());
    run(Command::new(clang)
        .arg("-O2")
        .arg(&main)
        .arg(&object)
        .arg("-o")
        .arg(&binary));
    let output = run(&mut Command::new(&binary));
    let missing: Vec<&str> = EXPECTED
        .iter()
        .copied()
        .filter(|line| !output.lines().any(|l| l == *line))
        .collect();
    assert!(
        missing.is_empty(),
        "with vxc {vxc_flags:?}, these lines are missing: {missing:?}\nThe program printed:\n{output}"
    );
}

#[test]
fn narrow_numbers_pass_to_c_functions_widened() {
    check(&[]);
}

#[test]
fn narrow_numbers_pass_to_c_functions_widened_with_the_legacy_generator() {
    check(&["--legacy-codegen"]);
}
