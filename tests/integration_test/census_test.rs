//===- census_test.rs - Vx Compiler -----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! Runs the census of scripts/campaigns/census on the CPU copy: the f32 operations on a few
//! chunks of inputs, and the tile matmuls. The CPU copy of each kernel must give the same bits
//! as host code. Also checks that a run for a chip stops when its kernels ran on the CPU copy.

use std::path::{Path, PathBuf};
use std::process::Command;

const OPS: usize = 16;
/// The pairs of tile types times the families of inputs of census_matmul.
const MATMULS: usize = 30;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn out_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn run_census(chip: &str, out: &Path, args: &[&str]) -> std::process::Output {
    Command::new(root().join("scripts/campaigns/census/run_census.sh"))
        .arg(chip)
        .arg(out)
        .args(args)
        .env("VXC", env!("CARGO_BIN_EXE_vxc"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .expect("failed to run run_census.sh")
}

/// Checks that `text` has a `total` line for each operation, over `chunks` chunks, with no
/// differing bits.
fn assert_no_difference(text: &str, chunks: usize, what: &str) {
    let totals: Vec<&str> = text.lines().filter(|l| l.starts_with("total ")).collect();
    let chunk_lines = text.lines().filter(|l| l.starts_with("chunk ")).count();
    assert_eq!(
        totals.len(),
        OPS,
        "{what}: not one total line for each operation:\n{text}"
    );
    assert_eq!(
        chunk_lines,
        OPS * chunks,
        "{what}: wrong number of chunk lines:\n{text}"
    );
    for line in totals {
        assert!(
            line.ends_with(" differ 0 nan_payload 0 ulp 0"),
            "{what}: the CPU copy and host code gave different bits: {line}"
        );
    }
}

#[test]
fn the_cpu_copy_of_the_census_gives_the_bits_of_host_code() {
    let out = out_dir("census_cpu");
    // Chunks 1016 and 1017 hold the f32 values from 1.0 to just below 1.0078125.
    let run = run_census("cpu", &out, &["all", "1016", "2"]);
    assert!(
        run.status.success(),
        "run_census.sh cpu failed:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let text = std::fs::read_to_string(out.join("census_f32.txt")).unwrap();
    assert_no_difference(&text, 2, "chunks 1016 and 1017");
    let matmul = std::fs::read_to_string(out.join("census_matmul.txt")).unwrap();
    let lines: Vec<&str> = matmul
        .lines()
        .filter(|l| l.starts_with("matmul "))
        .collect();
    assert_eq!(
        lines.len(),
        MATMULS,
        "not one line for each matmul:\n{matmul}"
    );
    for line in lines {
        assert!(
            line.ends_with(" differ 0 nan_payload 0 ulp 0"),
            "the CPU copy of a matmul and host code gave different bits: {line}"
        );
    }
    let about = std::fs::read_to_string(out.join("about.txt")).unwrap();
    assert!(about.starts_with("chip: cpu\n"), "about.txt:\n{about}");

    // Chunk 0 holds +0 and the positive subnormals, 2040 +infinity and the first NaNs, 2047 the
    // last NaNs with the sign bit 0, 2048 -0, and 3064 -1.0.
    for chunk in ["0", "2040", "2047", "2048", "3064"] {
        let run = Command::new(out.join("census_f32"))
            .args(["all", chunk, "1"])
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()
            .expect("failed to run census_f32");
        assert!(run.status.success(), "census_f32 all {chunk} 1 failed");
        assert_no_difference(
            &String::from_utf8_lossy(&run.stdout),
            1,
            &format!("chunk {chunk}"),
        );
    }
}

#[test]
fn a_census_of_a_chip_stops_when_its_kernels_ran_on_the_cpu_copy() {
    let out = out_dir("census_sm_80");
    let run = run_census("sm_80", &out, &["0", "1016", "1"]);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(!run.status.success(), "the run did not stop:\n{stderr}");
    assert!(
        stderr.contains("error: 0 of 31 kernels ran on the GPU"),
        "the run stopped for another reason:\n{stderr}"
    );
}
