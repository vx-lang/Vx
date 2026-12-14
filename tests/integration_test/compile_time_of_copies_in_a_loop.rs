//===- compile_time_of_copies_in_a_loop.rs - Vx Compiler --------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// A loop body with a long chain of copies of a reference (`a2 = a1; a1 = a0; a0 = &x;`)
// type-checks a few times as slow as the same statements with no loop around them, and not
// hundreds of times as slow. Each pass of the loop moves the borrow of `x` one step along the
// chain. The compiler must not check the body one more time for each step: 800 copies then
// took 160 s in the loop, and 0.2 s with no loop.
//===----------------------------------------------------------------------===//

use std::process::Command;
use std::time::{Duration, Instant};

/// A function with `links` copies of a reference, each from the variable before it. With
/// `in_a_loop`, the copies are the body of a `for` loop. With `with_inner_loop`, an unrelated
/// inner loop runs at the top of the body.
fn program(links: usize, in_a_loop: bool, with_inner_loop: bool) -> String {
    let mut src = String::from("fn chain() -> i64 {\n  let x = 0i64;\n  let zero = 0i64;\n");
    for i in 0..=links {
        src.push_str(&format!("  let mut a{i} = &zero;\n"));
    }
    if in_a_loop {
        src.push_str("  for i in 0..3 {\n");
    }
    if with_inner_loop {
        src.push_str("  for j in 0..1 {\n    println!(\"{}\", j);\n  }\n");
    }
    for i in (1..=links).rev() {
        src.push_str(&format!("  a{i} = a{};\n", i - 1));
    }
    src.push_str("  a0 = &x;\n");
    if in_a_loop {
        src.push_str("  }\n");
    }
    src.push_str(&format!(
        "  return *a{links} + *a0;\n}}\n\
         fn main() -> i32 {{\n  println!(\"{{}}\", chain());\n  return 0;\n}}\n"
    ));
    src
}

/// The faster of two timed runs of `vxc` on `src`, after one warm-up run.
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
fn a_chain_of_copies_in_a_loop_type_checks_a_few_times_as_slow_as_with_no_loop() {
    let links = 1200;
    let no_loop = type_check_time(&program(links, false, false), "copies_with_no_loop.vx");
    let in_a_loop = type_check_time(&program(links, true, false), "copies_in_a_loop.vx");
    // The compiler checks the body of the loop two times, so the loop takes about 3 times as
    // long. Ten times, and a second for a busy machine, is far below one check for each copy.
    let limit = no_loop * 10 + Duration::from_secs(1);
    assert!(
        in_a_loop < limit,
        "{links} copies took {in_a_loop:?} to type-check in a loop, and {no_loop:?} with no loop"
    );
}

#[test]
fn a_chain_of_copies_after_an_inner_loop_type_checks_a_few_times_as_slow_as_with_no_loop() {
    let links = 200;
    let no_loop = type_check_time(
        &program(links, false, true),
        "copies_after_inner_loop_no_outer.vx",
    );
    let in_a_loop = type_check_time(
        &program(links, true, true),
        "copies_after_inner_loop_in_outer.vx",
    );
    // An unrelated inner loop must not turn off the copy walk: 200 copies after an inner loop
    // took ~48 s in a debug build when the inner loop cleared active borrows, versus ~0.6 s.
    let limit = no_loop * 10 + Duration::from_secs(1);
    assert!(
        in_a_loop < limit,
        "{links} copies after an inner loop took {in_a_loop:?} in an outer loop, and {no_loop:?} \
         with no outer loop (limit {limit:?})"
    );
}
