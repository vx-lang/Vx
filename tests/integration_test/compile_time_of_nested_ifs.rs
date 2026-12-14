//===- compile_time_of_nested_ifs.rs - Vx Compiler --------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Kernels with deeply nested `if`s in a `blocks` loop type-check in seconds. The check of
// `across` loops walked the blocks of each `if` again for each `if` around it. In a release
// build, 160 nested `if` statements then took 22 s, and 22 nested `if`s in `let` values took
// about 110 s.
//===----------------------------------------------------------------------===//

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// A kernel whose `blocks` loop holds `body`. A lane loop replaces the line `LANES` in `body`.
fn kernel(body: &str) -> String {
    let lanes = "for l in 0..256 across lanes { part[l] = 1.0; }\n";
    format!(
        "pub fn fill(y : &mut Tensor<f32, [?], Memory::HBM>, rows : i32) -> void {{\n\
         spawn on(Topology::Device) {{\n\
         for r in 0..rows across blocks {{\n\
         let mut part = unsafe {{ Tensor<f32, [256], Memory::SMEM>::uninit() }};\n\
         let mut t : i32 = 0;\n\
         {}\
         y[r] = part[0] + (t as f32);\n\
         }}\n}}\nreturn;\n}}\nfn main() -> i32 {{ return 0; }}\n",
        body.replace("LANES\n", lanes)
    )
}

/// Checks that vxc type-checks `src` without errors in less than 5 s, and names it `what` in a
/// failure. The program takes less than 0.2 s, so the limit leaves room for a slow, busy machine.
/// The test stops vxc at the limit, so a slow compiler fails the test in 5 s.
fn assert_type_checks_in_seconds(src: &str, what: &str) {
    let limit = Duration::from_secs(5);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kernel.vx");
    std::fs::write(&path, src).unwrap();
    let errors = dir.path().join("errors.txt");

    let start = Instant::now();
    let mut vxc = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .arg(&path)
        .args(["--host", "default", "--machine", "fleet/h100-sxm.vx"])
        .args(["--action", "print-ast"])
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

/// `if r < rows { t = t + 1; if r < rows { .. } }`, 160 levels deep.
#[test]
fn if_statements_nested_160_deep_in_a_blocks_loop_type_check_in_seconds() {
    let depth = 160;
    let mut body = "if r < rows {\nt = t + 1;\n".repeat(depth);
    body.push_str("LANES\n");
    body.push_str(&"}\n".repeat(depth));
    assert_type_checks_in_seconds(&kernel(&body), "160 nested if statements");
}

/// `let x0 : i32 = 1 + if r < rows { let x1 : i32 = 1 + if .. { .. } else { 0 }; x1 } else { 0 };`,
/// 22 levels deep.
#[test]
fn ifs_in_let_values_nested_22_deep_in_a_blocks_loop_type_check_in_seconds() {
    let depth = 22;
    let mut body = String::new();
    for i in 0..depth {
        body.push_str(&format!("let x{i} : i32 = 1 + if r < rows {{\n"));
    }
    body.push_str("LANES\n1\n");
    for i in (0..depth).rev() {
        body.push_str("} else { 0 };\n");
        body.push_str(&if i > 0 {
            format!("x{i}\n")
        } else {
            "t = x0;\n".into()
        });
    }
    assert_type_checks_in_seconds(&kernel(&body), "22 nested ifs in let values");
}
