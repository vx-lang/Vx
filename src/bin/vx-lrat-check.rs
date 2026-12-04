//===- vx-lrat-check.rs - Vx Compiler ------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks an LRAT proof that a formula in the DIMACS CNF format has no solution:
// `vx-lrat-check <formula.cnf> <proof.lrat>`. It prints `valid` and exits with 0, or prints why
// the proof is not valid and exits with 1.
//
//===----------------------------------------------------------------------===//

use std::process::exit;
use vxc::hir::lrat;

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2)
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: vx-lrat-check <formula.cnf> <proof.lrat>");
        exit(2);
    }
    let formula = lrat::parse_dimacs(&read(&args[1])).unwrap_or_else(|e| {
        eprintln!("{}:{}: {}", args[1], e.line, e.reason);
        exit(1)
    });
    let steps = lrat::parse_lrat(&read(&args[2])).unwrap_or_else(|e| {
        eprintln!("{}:{}: {}", args[2], e.line, e.reason);
        exit(1)
    });
    match lrat::check(&formula, &steps) {
        Ok(()) => println!("valid"),
        Err(e) => {
            println!("not valid: {e:?}");
            exit(1);
        }
    }
}
