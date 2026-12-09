//===- solvers_agree_on_random_queries.rs - Vx Compiler --------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// z3 and the solver written in Vx answer small random queries: linear integer queries (QF_LIA),
// nonlinear ones (QF_NIA) and bit-vector ones (QF_BV). vxc checks each answer of the solver written
// in Vx, and no answer may be `sat` from one solver and `unsat` from the other. The solver written in
// Vx must answer each QF_LIA and QF_BV query, and each QF_NIA query of the fixed seed. A second test
// asks QF_BV queries of shifts and masks, in widths of 4, 6 and 8 bits.
//
// The queries come from a fixed seed, so each run asks the same ones. For a longer search, set
// VX_FUZZ_SEED and VX_FUZZ_COUNT, for example VX_FUZZ_SEED=7 VX_FUZZ_COUNT=5000. Nonlinear integer
// arithmetic has no method that always answers, so such a run prints each QF_NIA query that gets
// `unknown`.
//
//===----------------------------------------------------------------------===//

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use vxc::hir::vx_solver::{disagreement, Answer, Session};

/// The library beside the vxc of this build.
fn library() -> PathBuf {
    let vxc = PathBuf::from(env!("CARGO_BIN_EXE_vxc"));
    let name = format!(
        "{}vx_solver{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let path = vxc.parent().unwrap().join(name);
    assert!(
        path.exists(),
        "{} is missing. Build it with: scripts/build_solver_library.sh {}",
        path.display(),
        vxc.display()
    );
    path
}

/// A small generator of random numbers (xorshift64*). It gives the same numbers on each machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A number from `lo` to `hi`, both included.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.range(0, items.len() as i64 - 1) as usize]
    }
}

/// An Int constant in SMT-LIB: `5` or `(- 5)`.
fn int(v: i64) -> String {
    if v < 0 {
        format!("(- {})", -v)
    } else {
        v.to_string()
    }
}

/// A random Int term over `names`. With `nonlinear`, it can multiply or divide two names.
fn int_term(r: &mut Random, names: &[String], nonlinear: bool, depth: u32) -> String {
    let name = |r: &mut Random| names[r.range(0, names.len() as i64 - 1) as usize].clone();
    if depth == 0 {
        return if r.range(0, 3) == 0 {
            int(r.range(-10, 10))
        } else {
            name(r)
        };
    }
    let a = int_term(r, names, nonlinear, depth - 1);
    match r.range(0, if nonlinear { 8 } else { 5 }) {
        0 => format!("(+ {a} {})", int_term(r, names, nonlinear, depth - 1)),
        1 => format!("(- {a} {})", int_term(r, names, nonlinear, depth - 1)),
        2 => format!("(* {} {a})", int(r.range(-3, 3))),
        3 => {
            // SMT-LIB gives a division by 0 no value, and vxc does not accept values that need one.
            let k = r.range(1, 4) * if r.range(0, 1) == 0 { 1 } else { -1 };
            format!("({} {a} {})", r.pick(&["mod", "div"]), int(k))
        }
        4 => format!(
            "(ite {} {a} {})",
            int_atom(r, names, nonlinear, 0),
            int_term(r, names, nonlinear, depth - 1)
        ),
        5 => a,
        6 => format!("(* {} {})", name(r), name(r)),
        // Each name is from -20 to 20, so this divisor is not 0.
        7 => format!("({} {a} (+ {} 21))", r.pick(&["mod", "div"]), name(r)),
        _ => format!("(* {a} {})", name(r)),
    }
}

/// A random comparison of two Int terms.
fn int_atom(r: &mut Random, names: &[String], nonlinear: bool, depth: u32) -> String {
    let op = r.pick(&["<=", "<", ">=", ">", "=", "distinct"]);
    format!(
        "({op} {} {})",
        int_term(r, names, nonlinear, depth),
        int_term(r, names, nonlinear, depth)
    )
}

/// A random bit-vector term of width 4 over `names`.
fn bv_term(r: &mut Random, names: &[String], depth: u32) -> String {
    if depth == 0 {
        return if r.range(0, 3) == 0 {
            format!("#x{:x}", r.range(0, 15))
        } else {
            names[r.range(0, names.len() as i64 - 1) as usize].clone()
        };
    }
    let a = bv_term(r, names, depth - 1);
    match r.range(0, 3) {
        0 => {
            let op = r.pick(&["bvadd", "bvsub", "bvmul", "bvand", "bvor", "bvxor"]);
            format!("({op} {a} {})", bv_term(r, names, depth - 1))
        }
        1 => format!("({} {a})", r.pick(&["bvnot", "bvneg"])),
        _ => a,
    }
}

/// A random bit-vector constant of width `w`.
fn bv_constant(r: &mut Random, w: u32) -> String {
    format!("(_ bv{} {w})", r.range(0, (1 << w) - 1))
}

/// A random term of width `w` over `names`, of shifts and masks. The count of a shift is a
/// constant up to `w + 2`, so that some shifts move every bit out, or a term.
fn shift_term(r: &mut Random, names: &[String], w: u32, depth: u32) -> String {
    if depth == 0 {
        return if r.range(0, 3) == 0 {
            bv_constant(r, w)
        } else {
            names[r.range(0, names.len() as i64 - 1) as usize].clone()
        };
    }
    let a = shift_term(r, names, w, depth - 1);
    match r.range(0, 5) {
        0 | 1 => {
            let op = r.pick(&["bvshl", "bvlshr", "bvashr"]);
            let count = if r.range(0, 1) == 0 {
                format!("(_ bv{} {w})", r.range(0, w as i64 + 2))
            } else {
                shift_term(r, names, w, depth - 1)
            };
            format!("({op} {a} {count})")
        }
        2 => format!(
            "({} {a} {})",
            r.pick(&["bvand", "bvor", "bvxor"]),
            bv_constant(r, w)
        ),
        3 => {
            let op = r.pick(&["bvadd", "bvsub", "bvand", "bvor", "bvxor"]);
            format!("({op} {a} {})", shift_term(r, names, w, depth - 1))
        }
        4 => format!("(bvnot {a})"),
        _ => a,
    }
}

/// One random query of shifts and masks: the declarations and the assertions, with no `check-sat`.
fn shift_query(r: &mut Random) -> String {
    let w = [4, 6, 8][r.range(0, 2) as usize];
    let names: Vec<String> = (0..r.range(2, 3)).map(|i| format!("b{i}")).collect();
    let mut text = String::new();
    for name in &names {
        text += &format!("(declare-const {name} (_ BitVec {w}))\n");
    }
    for _ in 0..r.range(1, 3) {
        let op = r.pick(&["=", "distinct", "bvult", "bvule", "bvslt", "bvsge"]);
        let (a, b) = (shift_term(r, &names, w, 2), shift_term(r, &names, w, 2));
        text += &format!("(assert ({op} {a} {b}))\n");
    }
    text
}

/// One random query of `kind`: the declarations and the assertions, with no `check-sat`.
fn query(r: &mut Random, kind: usize) -> String {
    let mut text = String::new();
    let n = r.range(2, 3);
    if kind == 2 {
        let names: Vec<String> = (0..n).map(|i| format!("b{i}")).collect();
        for name in &names {
            text += &format!("(declare-const {name} (_ BitVec 4))\n");
        }
        for _ in 0..r.range(1, 4) {
            let op = r.pick(&["=", "distinct", "bvult", "bvule", "bvslt", "bvsge"]);
            let (a, b) = (bv_term(r, &names, 2), bv_term(r, &names, 2));
            text += &format!("(assert ({op} {a} {b}))\n");
        }
        return text;
    }
    let nonlinear = kind == 1;
    let names: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
    for name in &names {
        // A range keeps each query small, as the range facts of the prover do.
        text += &format!("(declare-const {name} Int)\n(assert (<= (- 20) {name} 20))\n");
    }
    for _ in 0..r.range(1, 4) {
        let atom = int_atom(r, &names, nonlinear, 2);
        text += &if r.range(0, 3) == 0 {
            format!("(assert (not {atom}))\n")
        } else {
            format!("(assert {atom})\n")
        };
    }
    text
}

/// The answer of z3 to `commands` in a new scope of its session: `Some(true)` for `sat`,
/// `Some(false)` for `unsat`, `None` for `unknown`.
fn ask_z3(
    stdin: &mut std::process::ChildStdin,
    out: &mut impl BufRead,
    commands: &str,
) -> Option<bool> {
    write!(stdin, "(push 1)\n{commands}(check-sat)\n(pop 1)\n").expect("failed to write to z3");
    stdin.flush().expect("failed to write to z3");
    let mut line = String::new();
    out.read_line(&mut line).expect("failed to read from z3");
    match line.trim() {
        "sat" => Some(true),
        "unsat" => Some(false),
        "unknown" => None,
        other => panic!("z3 answered {other} to\n{commands}"),
    }
}

#[test]
fn z3_and_the_vx_solver_agree_on_random_queries() {
    let seed: u64 = std::env::var("VX_FUZZ_SEED")
        .map(|s| s.parse().expect("VX_FUZZ_SEED is a number"))
        .unwrap_or(1);
    let count: usize = std::env::var("VX_FUZZ_COUNT")
        .map(|s| s.parse().expect("VX_FUZZ_COUNT is a number"))
        .unwrap_or(300);
    let fixed_seed = std::env::var("VX_FUZZ_SEED").is_err();
    let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);

    let mut z3 = Command::new("z3")
        .arg("-in")
        .arg("-smt2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("this test needs z3 on the PATH");
    let mut z3_in = z3.stdin.take().unwrap();
    let mut z3_out = BufReader::new(z3.stdout.take().unwrap());
    let mut vx = Session::open_at(&library()).expect("failed to open the library");
    let preamble = "(set-option :produce-proofs true)\n(set-option :rlimit 100000)\n";
    assert_eq!(vx.run(preamble), "");

    let mut answers = [0usize; 3];
    let mut unknown = Vec::new();
    let mut nonlinear_unknown = Vec::new();
    for i in 0..count {
        let commands = query(&mut r, i % 3);
        let from_z3 = ask_z3(&mut z3_in, &mut z3_out, &commands);
        let from_vx = vx.check(preamble, &commands);
        if let Some(report) = disagreement("the fuzzer", from_z3, &from_vx) {
            panic!("query {i} of seed {seed}: {report}\n{commands}");
        }
        match from_vx {
            Ok(Answer::Sat(_)) => answers[0] += 1,
            Ok(Answer::Unsat) => answers[1] += 1,
            _ => {
                answers[2] += 1;
                let text = format!("query {i}, z3 {from_z3:?}:\n{commands}");
                // `query` makes a QF_NIA query when `i % 3` is 1.
                if i % 3 == 1 {
                    nonlinear_unknown.push(text);
                } else {
                    unknown.push(text);
                }
            }
        }
    }
    let _ = writeln!(z3_in, "(exit)");
    let _ = z3.wait();
    if !nonlinear_unknown.is_empty() {
        let report = format!(
            "the solver written in Vx answered unknown to {} QF_NIA queries:\n{}",
            nonlinear_unknown.len(),
            nonlinear_unknown.join("\n")
        );
        assert!(!fixed_seed, "{report}");
        eprintln!("{report}");
    }
    // Each QF_LIA and QF_BV query is small, so each has an answer. Both answers occur, so vxc checks
    // values and proofs.
    assert!(
        unknown.is_empty(),
        "the solver written in Vx gave no answer to {} queries:\n{}",
        unknown.len(),
        unknown.join("\n")
    );
    assert!(
        answers[0] >= count / 10 && answers[1] >= count / 10,
        "sat {}, unsat {}",
        answers[0],
        answers[1]
    );
}

#[test]
fn z3_and_the_vx_solver_agree_on_random_shifts_and_masks() {
    let seed: u64 = std::env::var("VX_FUZZ_SEED")
        .map(|s| s.parse().expect("VX_FUZZ_SEED is a number"))
        .unwrap_or(1);
    let count: usize = std::env::var("VX_FUZZ_COUNT")
        .map(|s| s.parse().expect("VX_FUZZ_COUNT is a number"))
        .unwrap_or(500);
    let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut z3 = Command::new("z3")
        .arg("-in")
        .arg("-smt2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("this test needs z3 on the PATH");
    let mut z3_in = z3.stdin.take().unwrap();
    let mut z3_out = BufReader::new(z3.stdout.take().unwrap());
    let mut vx = Session::open_at(&library()).expect("failed to open the library");
    let preamble = "(set-option :produce-proofs true)\n(set-option :rlimit 100000)\n";
    assert_eq!(vx.run(preamble), "");

    let (mut sat, mut unsat) = (0, 0);
    for i in 0..count {
        let commands = shift_query(&mut r);
        let from_z3 = ask_z3(&mut z3_in, &mut z3_out, &commands);
        let from_vx = vx.check(preamble, &commands);
        if let Some(report) = disagreement("the fuzzer", from_z3, &from_vx) {
            panic!("query {i} of seed {seed}: {report}\n{commands}");
        }
        match from_vx {
            Ok(Answer::Sat(_)) => sat += 1,
            Ok(Answer::Unsat) => unsat += 1,
            other => panic!("query {i} of seed {seed}: the solver written in Vx answered {other:?}, and z3 {from_z3:?}\n{commands}"),
        }
    }
    let _ = writeln!(z3_in, "(exit)");
    let _ = z3.wait();
    // Both answers occur, so vxc checks values and proofs of shifts.
    assert!(
        sat >= count / 10 && unsat >= count / 10,
        "sat {sat}, unsat {unsat}"
    );
}
