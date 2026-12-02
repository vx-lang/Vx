//===- smt_answers_pass_the_checker.rs - Vx Compiler -----------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The bit-vector solver of std::algo::smt answers a list of queries, each in its own scope. The
// checker of vxc (src/hir/smt_check.rs) accepts each answer: the values of each `sat`, and the
// LRAT proof of each `unsat` against the checker's own clauses. A model with one bit changed, and
// a proof with one hint taken out, are not accepted.
//
//===----------------------------------------------------------------------===//

use std::path::PathBuf;
use std::process::Command;

use vxc::hir::smt_check::{check_sat, check_unsat, Query, Rejected};

/// The commands before the queries, as src/hir/seam.rs sends them.
const PREAMBLE: &str = "(set-option :produce-models true)\n\
(set-option :produce-proofs true)\n\
(set-logic QF_BV)\n\
(define-fun BOT () (_ BitVec 2) #b00)\n\
(define-fun CONST () (_ BitVec 2) #b01)\n\
(define-fun TOP () (_ BitVec 2) #b11)\n";

/// Each query and its answer.
const QUERIES: &[(&str, &str)] = &[
    // The three goals of seam.rs. A synchronizing transfer keeps `data == 42` when `flag == 1`.
    (
        "(declare-const tag_flag (_ BitVec 2))\n(declare-const val_flag (_ BitVec 64))\n\
         (assert (= tag_flag CONST))\n(assert (= val_flag #x0000000000000001))\n\
         (declare-const tag_data (_ BitVec 2))\n(declare-const val_data (_ BitVec 64))\n\
         (assert (= tag_data CONST))\n(assert (= val_data #x000000000000002a))\n\
         (assert (and (= tag_flag CONST) (= val_flag #x0000000000000001)))\n\
         (assert (not (and (= tag_data CONST) (= val_data #x000000000000002a))))\n",
        "unsat",
    ),
    // A relaxed transfer makes `data` stale: TOP, with any value.
    (
        "(declare-const tag_flag (_ BitVec 2))\n(declare-const val_flag (_ BitVec 64))\n\
         (assert (= tag_flag CONST))\n(assert (= val_flag #x0000000000000001))\n\
         (declare-const tag_data (_ BitVec 2))\n(declare-const val_data (_ BitVec 64))\n\
         (assert (= tag_data TOP))\n\
         (assert (and (= tag_flag CONST) (= val_flag #x0000000000000001)))\n\
         (assert (not (and (= tag_data CONST) (= val_data #x000000000000002a))))\n",
        "sat",
    ),
    (
        "(declare-const tag_buf (_ BitVec 2))\n(declare-const val_buf (_ BitVec 64))\n\
         (assert (= tag_buf CONST))\n(assert (= val_buf #x0000000000000007))\n\
         (assert (or (= tag_buf TOP)))\n",
        "unsat",
    ),
    (
        "(declare-const tag_buf (_ BitVec 2))\n(declare-const val_buf (_ BitVec 64))\n\
         (assert (= tag_buf TOP))\n(assert (not (= val_buf #x0000000000000007)))\n",
        "sat",
    ),
    // Arithmetic, with one answer or none.
    (
        "(declare-const x (_ BitVec 16))\n(assert (= (bvmul x #x0003) #x0001))\n",
        "sat",
    ),
    (
        "(declare-const x (_ BitVec 16))\n(declare-const y (_ BitVec 16))\n\
         (assert (= (bvmul x y) #x0abc))\n(assert (bvugt x #x0002))\n(assert (bvult x y))\n",
        "sat",
    ),
    (
        "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n\
         (declare-const z (_ BitVec 8))\n\
         (assert (bvult x y))\n(assert (bvult y z))\n(assert (bvult z x))\n",
        "unsat",
    ),
    (
        "(declare-const x (_ BitVec 6))\n(declare-const y (_ BitVec 6))\n\
         (declare-const z (_ BitVec 6))\n\
         (assert (distinct (bvmul x (bvadd y z)) (bvadd (bvmul x y) (bvmul x z))))\n",
        "unsat",
    ),
    (
        "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n\
         (assert (distinct (bvsub x y) (bvadd x (bvneg y))))\n",
        "unsat",
    ),
    // Signed and unsigned order.
    (
        "(declare-const x (_ BitVec 8))\n\
         (assert (distinct (bvslt x #x00) (bvuge x #x80)))\n",
        "unsat",
    ),
    (
        "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n\
         (assert (distinct (bvsle x y) (bvsle ((_ sign_extend 8) x) ((_ sign_extend 8) y))))\n",
        "unsat",
    ),
    (
        "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n\
         (assert (bvslt x y))\n(assert (bvugt x y))\n(assert (bvsgt y #x00))\n",
        "sat",
    ),
    // The operators that only move bits.
    (
        "(declare-const x (_ BitVec 8))\n\
         (assert (or (distinct x (concat ((_ extract 7 4) x) ((_ extract 3 0) x)))\n\
         (distinct x ((_ rotate_left 3) ((_ rotate_right 11) x)))\n\
         (distinct ((_ repeat 2) x) (concat x x))\n\
         (distinct ((_ zero_extend 4) x) (concat #x0 x))))\n",
        "unsat",
    ),
    (
        "(declare-const x (_ BitVec 8))\n(declare-const y (_ BitVec 8))\n\
         (assert (or (distinct (bvxnor x y) (bvnot (bvxor x y)))\n\
         (distinct (bvnand x y) (bvor (bvnot x) (bvnot y)))\n\
         (distinct (bvnor x y) (bvand (bvnot x) (bvnot y)))\n\
         (= (bvcomp x y) (ite (= x y) #b0 #b1))))\n",
        "unsat",
    ),
    // `(not p)` and `(= #x3 x)` fix `p` and `x`, so the last assertion folds to false.
    (
        "(declare-const p Bool)\n(declare-const x (_ BitVec 4))\n(assert (not p))\n\
         (assert (= #x3 x))\n(assert (or p (bvult x #x2)))\n",
        "unsat",
    ),
    // `or`, `(not (and ...))`, `=>` and `(not (= x y))` at the top of an assertion are each one
    // clause.
    (
        "(declare-const x (_ BitVec 4))\n(declare-const y (_ BitVec 4))\n\
         (assert (or (bvult x y) (bvult y x)))\n\
         (assert (not (and (bvult y x) (= x y))))\n(assert (bvult x y))\n\
         (assert (=> (bvult x y) (bvult y x)))\n(assert (not (= x y)))\n",
        "unsat",
    ),
    // Bools, `let` and the derived operators.
    (
        "(declare-const p Bool)\n(declare-const q Bool)\n(declare-const x (_ BitVec 4))\n\
         (assert (=> p q (= x #x5)))\n(assert (xor p q true))\n(assert p)\n\
         (assert (let ((y (bvadd x #x1)) (p false)) (and (not p) (= y #x6))))\n",
        "sat",
    ),
    (
        "(declare-const p Bool)\n(declare-const q Bool)\n(declare-const r Bool)\n\
         (assert (distinct p q r))\n",
        "unsat",
    ),
    (
        "(declare-const a (_ BitVec 1))\n(declare-const b (_ BitVec 1))\n\
         (declare-const c (_ BitVec 1))\n(assert (distinct a b))\n(assert (distinct b c))\n\
         (assert (= a (_ bv3 1)))\n",
        "sat",
    ),
];

/// One answer of the solver: `sat` or `unsat`, then what `get-value` and `get-proof` printed.
struct Reply {
    answer: String,
    values: String,
    proof: String,
}

/// The lines of one reply to `get-value` or `get-proof`: one line for an error, else up to the
/// line where the parentheses close.
fn next_block<'a>(lines: &mut impl Iterator<Item = &'a str>) -> String {
    let mut block = String::new();
    let mut depth = 0i32;
    for line in lines.by_ref() {
        block += line;
        block += "\n";
        depth += line.matches('(').count() as i32 - line.matches(')').count() as i32;
        if depth <= 0 {
            break;
        }
    }
    block
}

/// Runs `script` in one session of std::algo::smt, and splits what it printed into the replies
/// of each query.
fn solve(script: &str, queries: usize) -> Vec<Reply> {
    let dir = tempfile::tempdir().expect("failed to make a folder for the program");
    // The script is a string of the program. It has no quote and no backslash to escape.
    assert!(!script.contains('"') && !script.contains('\\'));
    let program = format!(
        "import std::algo::smt;\nimport std::string;\nimport std::vec;\n\n\
         fn main() -> i32 {{\n\
         let text : *const i8 = \"{script}\";\n\
         let mut bytes = Vec<u8>::new();\n\
         let mut i = 0;\n\
         loop {{\n\
         let b = unsafe {{ text[i] }};\n\
         if b == 0i8 {{\n\
         break;\n\
         }}\n\
         bytes.push(b as u8);\n\
         i += 1;\n\
         }}\n\
         let mut s = Session::new();\n\
         let mut out = String::new();\n\
         s.run(&bytes, &mut out);\n\
         print!(\"{{}}\", &out);\n\
         return 0;\n\
         }}\n"
    );
    let path = dir.path().join("queries.vx");
    std::fs::write(&path, program).expect("failed to write the program");
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
        .arg(&path)
        .output()
        .expect("failed to run vxc");
    let printed = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{printed}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut lines = printed.lines().filter(|l| !l.starts_with("[JIT]"));
    let mut replies = Vec::new();
    for _ in 0..queries {
        let answer = lines.next().expect("an answer is missing").to_string();
        let values = next_block(&mut lines);
        let proof = next_block(&mut lines);
        replies.push(Reply {
            answer,
            values,
            proof,
        });
    }
    replies
}

/// The LRAT steps of a reply to `get-proof`, without `(proof` and `)`.
fn steps(proof: &str) -> String {
    let inner = proof
        .strip_prefix("(proof\n")
        .and_then(|p| p.strip_suffix(")\n"))
        .unwrap_or_else(|| panic!("not a proof: {proof}"));
    inner.to_string()
}

#[test]
fn the_answers_of_the_bit_vector_solver_pass_the_checker() {
    // Each query in its own scope. The checker reads every command before the `check-sat`,
    // with the scopes of the earlier queries.
    let mut script = PREAMBLE.to_string();
    let mut before = Vec::new();
    for (query, _) in QUERIES {
        script += "(push 1)\n";
        script += query;
        before.push(script.clone());
        let names: Vec<String> = Query::parse(&script)
            .expect("the checker does not read the query")
            .names()
            .map(str::to_string)
            .collect();
        script += &format!(
            "(check-sat)\n(get-value ({}))\n(get-proof)\n(pop 1)\n",
            names.join(" ")
        );
    }
    let replies = solve(&script, QUERIES.len());
    let mut damaged_model = false;
    let mut damaged_proof = false;
    for (i, ((query, expected), reply)) in QUERIES.iter().zip(&replies).enumerate() {
        assert_eq!(reply.answer, *expected, "query {i}:\n{query}");
        if reply.answer == "sat" {
            assert_eq!(check_sat(&before[i], &reply.values), Ok(()), "query {i}");
            // The first value with a bit that the query fixes: flip its lowest bit.
            if !damaged_model && i == 1 {
                let flipped = reply
                    .values
                    .replacen("(tag_flag #b01)", "(tag_flag #b00)", 1);
                assert_ne!(flipped, reply.values, "{}", reply.values);
                assert_eq!(
                    check_sat(&before[i], &flipped),
                    Err(Rejected::False),
                    "query {i}"
                );
                damaged_model = true;
            }
        } else {
            let proof = steps(&reply.proof);
            assert_eq!(check_unsat(&before[i], &proof), Ok(()), "query {i}");
            // Without the last hint of the last step, the hints of that step force no conflict.
            if !damaged_proof && proof.lines().count() > 3 {
                let mut lines: Vec<String> = proof.lines().map(str::to_string).collect();
                let last = lines.pop().unwrap();
                let mut words: Vec<&str> = last.split_whitespace().collect();
                assert_eq!(words.pop(), Some("0"));
                words.pop();
                words.push("0");
                lines.push(words.join(" "));
                let damaged = lines.join("\n") + "\n";
                assert!(
                    matches!(check_unsat(&before[i], &damaged), Err(Rejected::Proof(_))),
                    "query {i}"
                );
                damaged_proof = true;
            }
        }
    }
    assert!(damaged_model && damaged_proof);
}
