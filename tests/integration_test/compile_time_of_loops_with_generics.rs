//===- compile_time_of_loops_with_generics.rs - Vx Compiler -----*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// A program with many generic instances and short loops type-checks a few times as slow as the
// same program with no loops. Before each loop body, the checker must not copy every generic
// instance made earlier in the program, or the cost of each loop grows with program size.
//===----------------------------------------------------------------------===//

use std::process::Command;
use std::time::{Duration, Instant};

/// A program with `count` functions, each with its own struct and its own instance of `work<T>`.
/// With `with_loops`, each function runs `loops_per_fn` short loops that leave no borrow. Without
/// `with_loops`, each function runs the same additions outside any loop.
fn program(count: usize, body_stmts: usize, loops_per_fn: usize, with_loops: bool) -> String {
    let mut src = String::from("fn work<T>(_x : &T, n : i32) -> i32 {\n  let a0 = n + 1;\n");
    for k in 1..body_stmts {
        src.push_str(&format!("  let a{k} = a{} + {k};\n", k - 1));
    }
    src.push_str(&format!("  return a{};\n}}\n\n", body_stmts - 1));

    for i in 0..count {
        src.push_str(&format!(
            "struct S{i} {{\n  v : i32,\n}}\n\n\
             fn f{i}() -> i32 {{\n  \
               let s = S{i} {{ v : {i} }};\n  \
               let mut total = work(&s, s.v);\n"
        ));
        for _ in 0..loops_per_fn {
            if with_loops {
                src.push_str("  for k in 0..2 { total = total + k; }\n");
            } else {
                src.push_str("  total = total + 1;\n");
            }
        }
        src.push_str("  return total;\n}\n\n");
    }

    src.push_str("fn main() -> i32 {\n  let mut sum = 0;\n");
    for i in 0..count {
        src.push_str(&format!("  sum = sum + f{i}();\n"));
    }
    src.push_str("  println!(\"{}\", sum);\n  return 0;\n}\n");
    src
}

/// The faster of two timed runs of `vxc` on `src`, after one warm-up run so the first process
/// start does not inflate the baseline.
fn type_check_time(src: &str, file_name: &str) -> Duration {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(file_name);
    std::fs::write(&path, src).unwrap();

    let run = || {
        let start = Instant::now();
        let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .arg(&path)
            .args(["-j", "1", "--action", "print-ast"])
            .output()
            .expect("failed to run vxc");
        let took = start.elapsed();

        assert!(
            out.status.success(),
            "vxc failed on {file_name}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        took
    };

    let _ = run();
    run().min(run())
}

#[test]
fn loops_with_many_generic_instances_type_check_a_few_times_as_slow_as_with_no_loop() {
    let count = 400;
    let body_stmts = 50;
    let loops_per_fn = 8;
    let no_loop = type_check_time(
        &program(count, body_stmts, loops_per_fn, false),
        "generics_with_no_loop.vx",
    );
    let with_loops = type_check_time(
        &program(count, body_stmts, loops_per_fn, true),
        "generics_with_loops.vx",
    );
    // Without copying earlier generic instances, the loops add about 1-2x the no-loop time.
    // Four times, plus a second for a busy machine, is far below cloning all instances per loop.
    let limit = no_loop * 4 + Duration::from_secs(1);
    assert!(
        with_loops < limit,
        "{count} generic instances with {loops_per_fn} loops each took {with_loops:?} to \
         type-check, and {no_loop:?} with no loops (limit {limit:?})"
    );
}
