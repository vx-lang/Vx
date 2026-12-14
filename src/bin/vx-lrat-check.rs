//===- vx-lrat-check.rs - Vx Compiler ------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks an LRAT proof that a formula in the DIMACS CNF format has no solution:
// `vx-lrat-check [-j <threads>] <formula.cnf> <proof.lrat>`. It prints `valid` and exits with 0,
// or prints why the proof is not valid and exits with 1. `-j` sets the number of threads that
// parse and check the steps. The default is the number of CPU cores.
//
//===----------------------------------------------------------------------===//

use std::process::exit;
use vxc::hir::lrat;

const USAGE: &str = "usage: vx-lrat-check [-j <threads>] <formula.cnf> <proof.lrat>";

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2)
    })
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    if args.len() == 4 && args[0] == "-j" {
        threads = match args[1].parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => {
                eprintln!("-j needs a number of threads above 0\n{USAGE}");
                exit(2)
            }
        };
        args.drain(0..2);
    }
    if args.len() != 2 {
        eprintln!("{USAGE}");
        exit(2);
    }
    let formula = lrat::parse_dimacs(&read(&args[0])).unwrap_or_else(|e| {
        eprintln!("{}:{}: {}", args[0], e.line, e.reason);
        exit(1)
    });
    let steps = lrat::parse_lrat_on_threads(&read(&args[1]), threads).unwrap_or_else(|e| {
        eprintln!("{}:{}: {}", args[1], e.line, e.reason);
        exit(1)
    });
    match lrat::check_on_threads(&formula, &steps, threads) {
        Ok(()) => println!("valid"),
        Err(e) => {
            println!("not valid: {e:?}");
            exit(1);
        }
    }
}
