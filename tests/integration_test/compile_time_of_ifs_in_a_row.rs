//===- compile_time_of_ifs_in_a_row.rs - Vx Compiler -------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn assert_type_checks_in_seconds(src: &str, what: &str) {
    let limit = Duration::from_secs(5);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prog.vx");
    std::fs::write(&path, src).unwrap();
    let errors = dir.path().join("errors.txt");

    let start = Instant::now();
    // These tests measure the facts that the type checker gives the prover. The solver written in
    // Vx does not prove these contracts within its step limit yet: each `t + 1` of an i64 is a wrap
    // by 2^64, and only an integer search shows that it does not wrap. So the tests use z3.
    let mut vxc = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("VX_SOLVER", "z3")
        .arg(&path)
        .args(["-j", "1", "--action", "print-ast"])
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&errors).unwrap())
        .spawn()
        .expect("failed to run vxc");
    let status = loop {
        if let Some(status) = vxc.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > limit {
            vxc.kill().unwrap();
            vxc.wait().unwrap();
            panic!("{what} took more than {limit:?} to type-check");
        }
        std::thread::sleep(Duration::from_millis(10));
    };

    assert!(
        status.success(),
        "vxc failed on {what}:\n{}",
        std::fs::read_to_string(&errors).unwrap()
    );
}

#[test]
fn thirty_if_else_statements_in_a_row_type_check_in_seconds() {
    let mut body = String::from("  let mut t : i64 = x;\n");
    for _ in 0..30 {
        body.push_str("  if t < 400i64 { t = t + 1i64; } else { t = t + 2i64; }\n");
    }
    let src = format!(
        "fn step(x : i64) -> i64\n\
         requires x >= 0i64 && x <= 100i64\n\
         ensures return >= x + 30i64 && return <= x + 60i64\n\
         {{\n{body}  return t;\n}}\n\
         fn main() -> i32 {{ return 0; }}\n"
    );
    assert_type_checks_in_seconds(&src, "30 if/else statements in a row");
}

#[test]
fn thirty_one_sided_ifs_in_a_row_type_check_in_seconds() {
    let mut body = String::from("  let mut t : i64 = x;\n");
    for _ in 0..30 {
        body.push_str("  if t < 400i64 { t = t + 1i64; }\n");
    }
    let src = format!(
        "fn step(x : i64) -> i64\n\
         requires x >= 0i64 && x <= 100i64\n\
         ensures return >= x && return <= x + 30i64\n\
         {{\n{body}  return t;\n}}\n\
         fn main() -> i32 {{ return 0; }}\n"
    );
    assert_type_checks_in_seconds(&src, "30 one-sided if statements in a row");
}

#[test]
fn three_40_link_else_if_chains_in_a_row_type_check_in_seconds() {
    let mut body = String::from("  let mut t : i64 = x;\n");
    for _ in 0..3 {
        body.push_str("  ");
        for k in 0..40 {
            let kw = if k == 0 { "if" } else { "else if" };
            body.push_str(&format!("{kw} t < {}i64 {{ t = t + 1i64; }} ", 400 + k));
        }
        body.push_str("else { t = t + 2i64; }\n");
    }
    let src = format!(
        "fn step(x : i64) -> i64 {{\n{body}  return t;\n}}\n\
         fn main() -> i32 {{ return 0; }}\n"
    );
    assert_type_checks_in_seconds(&src, "3 sequential 40-link else if chains");
}

#[test]
fn twelve_four_arm_matches_in_a_row_type_check_in_seconds() {
    let mut body = String::from("  let mut t : i64 = x;\n");
    for _ in 0..12 {
        body.push_str(
            "  match k {\n\
             0i64 => { t = t + 1i64; }\n\
             1i64 => { t = t + 2i64; }\n\
             2i64 => { t = t + 3i64; }\n\
             _ => { t = t + 4i64; }\n\
             }\n",
        );
    }
    let src = format!(
        "fn step(x : i64, k : i64) -> i64\n\
         requires x >= 0i64 && x <= 100i64\n\
         ensures return >= x + 12i64 && return <= x + 48i64\n\
         {{\n{body}  return t;\n}}\n\
         fn main() -> i32 {{ return 0; }}\n"
    );
    assert_type_checks_in_seconds(&src, "12 four-arm match statements in a row");
}

#[test]
fn thirty_field_if_else_statements_in_a_row_type_check_in_seconds() {
    let mut body = String::from("  let mut c = Counter { n: x };\n");
    for _ in 0..30 {
        body.push_str("  if c.n < 400i64 { c.n = c.n + 1i64; } else { c.n = c.n + 2i64; }\n");
    }
    let src = format!(
        "struct Counter {{ n : i64 }}\n\
         fn step(x : i64) -> i64\n\
         requires x >= 0i64 && x <= 100i64\n\
         ensures return >= x + 30i64 && return <= x + 60i64\n\
         {{\n{body}  return c.n;\n}}\n\
         fn main() -> i32 {{ return 0; }}\n"
    );
    assert_type_checks_in_seconds(&src, "30 field if/else statements in a row");
}
