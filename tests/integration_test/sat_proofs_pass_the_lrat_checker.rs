//===- sat_proofs_pass_the_lrat_checker.rs - Vx Compiler -------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The solver of std::algo::sat writes an LRAT proof for each `unsat` answer, and the checker
// `vx-lrat-check` accepts it. The same proof with one hint taken out is not valid.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

/// A formula in the DIMACS CNF format.
fn dimacs(vars: i32, clauses: &[Vec<i32>]) -> String {
    let mut text = format!("p cnf {vars} {}\n", clauses.len());
    for clause in clauses {
        for lit in clause {
            text += &format!("{lit} ");
        }
        text += "0\n";
    }
    text
}

/// Each pigeon sits in a hole, and no hole has two pigeons. With more pigeons than holes, this
/// has no solution, and the solver needs many conflicts to find that out.
fn pigeons(pigeons: i32, holes: i32) -> String {
    let var = |p: i32, h: i32| p * holes + h + 1;
    let mut clauses: Vec<Vec<i32>> = (0..pigeons)
        .map(|p| (0..holes).map(|h| var(p, h)).collect())
        .collect();
    for h in 0..holes {
        for p in 0..pigeons {
            for q in p + 1..pigeons {
                clauses.push(vec![-var(p, h), -var(q, h)]);
            }
        }
    }
    dimacs(pigeons * holes, &clauses)
}

/// Runs benchmarks/sat_solver/solve.vx on the formula `cnf`, with its proof written to `lrat`,
/// and returns what the program printed.
fn solve(cnf: &Path, lrat: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
        .arg("benchmarks/sat_solver/solve.vx")
        .env("VX_SAT_CNF", cnf)
        .env("VX_SAT_LRAT", lrat)
        .output()
        .expect("failed to run vxc");
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// Whether `vx-lrat-check` accepts the proof `lrat` of `cnf`, and what it printed.
fn check(cnf: &Path, lrat: &Path) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_vx-lrat-check"))
        .arg(cnf)
        .arg(lrat)
        .output()
        .expect("failed to run vx-lrat-check");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn the_proofs_of_the_solver_pass_the_checker() {
    let dir = tempfile::tempdir().expect("failed to make a folder for the files");
    // x1, x1 gives x2, x2 gives x3, and (not x3 or not x1). The solver finds the conflict
    // before its first decision.
    let units = "p cnf 3 4\n1 0\n-1 2 0\n-2 3 0\n-3 -1 0\n".to_string();
    for (name, text) in [("pigeons", pigeons(6, 5)), ("units", units)] {
        let cnf = dir.path().join(format!("{name}.cnf"));
        let lrat = dir.path().join(format!("{name}.lrat"));
        std::fs::write(&cnf, text).expect("failed to write the formula");
        let printed = solve(&cnf, &lrat);
        assert!(printed.contains("answer=unsat"), "{name}: {printed}");
        let (valid, said) = check(&cnf, &lrat);
        assert!(valid && said.trim() == "valid", "{name}: {said}");

        // Without the last hint of the last step, the hints of that step force no conflict.
        let proof = std::fs::read_to_string(&lrat).expect("failed to read the proof");
        let mut lines: Vec<String> = proof.lines().map(str::to_string).collect();
        let last = lines.pop().expect("the proof has no steps");
        let mut words: Vec<&str> = last.split_whitespace().collect();
        assert_eq!(words.pop(), Some("0"), "{name}: {last}");
        words.pop().expect("the last step has no hints");
        words.push("0");
        lines.push(words.join(" "));
        let damaged = dir.path().join(format!("{name}_damaged.lrat"));
        std::fs::write(&damaged, lines.join("\n")).expect("failed to write the proof");
        let (valid, said) = check(&cnf, &damaged);
        assert!(!valid && said.contains("not valid"), "{name}: {said}");
    }
}
