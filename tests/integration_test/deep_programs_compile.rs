//===- deep_programs_compile.rs - Vx Compiler -------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Programs with deep syntax trees compile, with and without `-j 2`. Without `-j`, each program
// overflows an 8 MB stack. With `-j 2`, it overflows the 2 MB stack of a default rayon worker.
// With a stack of `COMPILER_STACK_SIZE`, each one compiles and uses less than 700 MB of memory.
//===----------------------------------------------------------------------===//

use std::process::Command;

/// Checks that vxc compiles `src` to LLVM IR, with `-j 2` when `parallel` is true.
fn assert_compiles(src: &str, parallel: bool, what: &str) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deep.vx");
    std::fs::write(&path, src).unwrap();

    let mut vxc = Command::new(env!("CARGO_BIN_EXE_vxc"));
    vxc.arg(&path)
        .args(["--action", "emit-llvm", "-o"])
        .arg(dir.path().join("deep.ll"))
        // With RUST_MIN_STACK, a `-j` worker gets that stack even when vxc sets none.
        .env_remove("RUST_MIN_STACK");
    if parallel {
        vxc.args(["-j", "2"]);
    }
    let out = vxc.output().expect("failed to run vxc");
    assert!(
        out.status.success(),
        "vxc failed on {what} (parallel: {parallel}) with {}:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn main_with(body: &str) -> String {
    format!("fn main() -> i32 {{\n{body}\n    return 0;\n}}\n")
}

/// `let _x = 1 + (1 + (1 + ...));`, 1000 levels deep.
fn parentheses_1000_deep() -> String {
    let mut expr = String::from("1");
    for _ in 0..1000 {
        expr = format!("1 + ({expr})");
    }
    main_with(&format!("    let _x = {expr};"))
}

/// `let _x: i64 = 1 + 1 + ... + 1;` with 1000 terms. The parser makes a tree as deep as the sum
/// has terms.
fn sum_of_1000_terms() -> String {
    main_with(&format!(
        "    let _x: i64 = {};",
        vec!["1"; 1000].join(" + ")
    ))
}

/// `if x == 0 { .. } else if x == 1 { .. } ...` with 500 links.
fn else_if_chain_of_500_links() -> String {
    let mut chain = String::from(
        "    let x = 7;\n    let mut _y = 0;\n    if x == 0 {\n        _y = 0;\n    }",
    );
    for i in 1..500 {
        chain.push_str(&format!(" else if x == {i} {{\n        _y = {i};\n    }}"));
    }
    chain.push_str(" else {\n        _y = -1;\n    }");
    main_with(&chain)
}

#[test]
fn parentheses_nested_1000_deep_compile() {
    assert_compiles(&parentheses_1000_deep(), false, "1000 nested parentheses");
}

#[test]
fn parentheses_nested_1000_deep_compile_with_two_jobs() {
    assert_compiles(&parentheses_1000_deep(), true, "1000 nested parentheses");
}

#[test]
fn a_sum_of_1000_terms_compiles() {
    assert_compiles(&sum_of_1000_terms(), false, "a sum of 1000 terms");
}

#[test]
fn a_sum_of_1000_terms_compiles_with_two_jobs() {
    assert_compiles(&sum_of_1000_terms(), true, "a sum of 1000 terms");
}

#[test]
fn an_else_if_chain_of_500_links_compiles() {
    assert_compiles(
        &else_if_chain_of_500_links(),
        false,
        "an else-if chain of 500 links",
    );
}

#[test]
fn an_else_if_chain_of_500_links_compiles_with_two_jobs() {
    assert_compiles(
        &else_if_chain_of_500_links(),
        true,
        "an else-if chain of 500 links",
    );
}
