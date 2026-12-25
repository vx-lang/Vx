//===- smt_integer_queries_agree_with_z3.rs - Vx Compiler ------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// std::algo::smt answers each integer query in tests/solver/queries/ and its folders slow/,
// nonlinear/ and functions/. The prover (src/hir/prover.rs) sent the queries outside functions/ to
// z3 in a run of the test suite. The queries of functions/ have functions with Int parameters.
// Each answer must be the answer of z3 in the first line of the file. For each `sat` answer, the
// checker of vxc (src/hir/smt_check.rs) and z3 must accept the values of `get-value`. For each
// `unsat` answer, the checker must accept the proof of `get-proof`.
//
//===----------------------------------------------------------------------===//

use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use vxc::hir::smt_check::{check_sat, check_unsat};

/// One query of the sample: its file name, the answer of z3, its text, and the terms that a `sat`
/// answer needs a value for.
struct Query {
    name: String,
    expected: String,
    text: String,
    names: Vec<String>,
}

/// The queries of `folder`, by file name.
fn smt2_files(folder: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(folder)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", folder.display()))
        .map(|e| e.expect("failed to read a file name").path())
        .filter(|p| p.extension().is_some_and(|e| e == "smt2"))
        .collect();
    paths.sort();
    paths
}

/// The queries of tests/solver/queries/, and then those of its folders slow/, nonlinear/ and
/// functions/.
fn read_queries() -> Vec<Query> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/solver/queries");
    let mut paths = smt2_files(&dir);
    paths.extend(smt2_files(&dir.join("slow")));
    paths.extend(smt2_files(&dir.join("nonlinear")));
    paths.extend(smt2_files(&dir.join("functions")));
    paths
        .iter()
        .map(|p| {
            let file = std::fs::read_to_string(p).expect("failed to read a query");
            let (first, text) = file.split_once('\n').expect("a query has no lines");
            let expected = first
                .strip_prefix("(set-info :status ")
                .and_then(|s| s.strip_suffix(')'))
                .unwrap_or_else(|| panic!("{}: no status line", p.display()))
                .to_string();
            let names = vxc::hir::smt_check::Query::parse(text)
                .unwrap_or_else(|e| panic!("{}: vxc cannot read the query: {e}", p.display()))
                .value_terms();
            Query {
                name: p.file_name().unwrap().to_string_lossy().into_owned(),
                expected,
                text: text.to_string(),
                names,
            }
        })
        .collect()
}

/// The lines of one reply to `get-value`: one line for an error, else up to the line where the
/// parentheses close.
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

/// What the solver printed for one query.
struct Reply {
    answer: String,
    /// The reply to `get-value`, or nothing when the query has no names.
    values: String,
    /// The reply to `get-proof`.
    proof: String,
}

/// Runs each query in its own scope of one session of std::algo::smt, with proofs on.
fn solve(queries: &[Query]) -> Vec<Reply> {
    let mut script = String::from("(set-option :produce-proofs true)\n");
    for q in queries {
        script += "(push 1)\n";
        script += &q.text;
        if !q.names.is_empty() {
            script += &format!("(get-value ({}))\n", q.names.join(" "));
        }
        script += "(get-proof)\n(pop 1)\n";
    }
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
    let dir = tempfile::tempdir().expect("failed to make a folder for the program");
    let path = dir.path().join("queries.vx");
    std::fs::write(&path, program).expect("failed to write the program");
    // vxc writes to files, so that a full pipe cannot stop it while the test waits. It runs in a
    // process group of its own, so that a kill also stops the program that vxc runs.
    let out_path = dir.path().join("out.txt");
    let err_path = dir.path().join("err.txt");
    let file = |p: &Path| std::fs::File::create(p).expect("failed to make an output file");
    let mut vxc = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
        .arg(&path)
        .stdout(file(&out_path))
        .stderr(file(&err_path))
        .process_group(0)
        .spawn()
        .expect("failed to run vxc");
    // A slow search can take hours, because its numbers grow with each step. So the test stops it.
    let limit = Duration::from_secs(600);
    let start = Instant::now();
    let status = loop {
        if let Some(status) = vxc.try_wait().expect("failed to wait for vxc") {
            break status;
        }
        if start.elapsed() > limit {
            let _ = Command::new("kill")
                .args(["-KILL", "--", &format!("-{}", vxc.id())])
                .status();
            vxc.wait().expect("failed to wait for vxc");
            panic!(
                "std::algo::smt did not answer the queries in {} s",
                limit.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let printed = std::fs::read_to_string(&out_path).expect("failed to read the output of vxc");
    assert!(
        status.success(),
        "{printed}{}",
        std::fs::read_to_string(&err_path).unwrap_or_default()
    );
    let mut lines = printed.lines().filter(|l| !l.starts_with("[JIT]"));
    queries
        .iter()
        .map(|q| {
            let answer = lines.next().expect("an answer is missing").to_string();
            let values = if q.names.is_empty() {
                String::new()
            } else {
                next_block(&mut lines)
            };
            let proof = next_block(&mut lines);
            Reply {
                answer,
                values,
                proof,
            }
        })
        .collect()
}

/// The pairs `(term value)` of a reply to `get-value`, such as `((x 1)\n (y (- 2)))` or
/// `(((|h| |x|) 3))`.
fn values(reply: &str) -> Vec<(String, String)> {
    let inner = reply
        .trim()
        .strip_prefix('(')
        .and_then(|r| r.strip_suffix(')'))
        .unwrap_or_else(|| panic!("not a reply to get-value: {reply}"));
    let mut pairs = Vec::new();
    for line in inner.lines() {
        let pair = line.trim();
        let pair = pair
            .strip_prefix('(')
            .and_then(|p| p.strip_suffix(')'))
            .unwrap();
        let (name, value) = if pair.starts_with('(') {
            // An application: the term ends where its parentheses close.
            let mut depth = 0;
            let end = pair
                .char_indices()
                .find(|&(_, c)| {
                    depth += match c {
                        '(' => 1,
                        ')' => -1,
                        _ => 0,
                    };
                    depth == 0
                })
                .expect("an application ends")
                .0;
            (pair[..=end].to_string(), pair[end + 1..].trim())
        } else if let Some(rest) = pair.strip_prefix('|') {
            let (name, value) = rest.split_once('|').unwrap();
            (format!("|{name}|"), value.trim())
        } else {
            let (name, value) = pair.split_once(' ').unwrap();
            (format!("|{name}|"), value.trim())
        };
        pairs.push((name, value.to_string()));
    }
    pairs
}

/// Whether z3 finds the assertions of `query` true with the values of `reply`.
fn z3_accepts(query: &str, reply: &str) -> bool {
    // The step limit of a query is for the solver written in Vx. z3 counts its work in other
    // units, and it answers `unknown` at a limit as low as 1098. So z3 gets no limit.
    let mut script: String = query[..query.find("(check-sat)").expect("no check-sat")]
        .lines()
        .filter(|l| !l.starts_with("(set-option :rlimit"))
        .map(|l| format!("{l}\n"))
        .collect();
    for (name, value) in values(reply) {
        script += &format!("(assert (= {name} {value}))\n");
    }
    script += "(check-sat)\n";
    let dir = tempfile::tempdir().expect("failed to make a folder for z3");
    let path = dir.path().join("model.smt2");
    std::fs::write(&path, script).expect("failed to write the query for z3");
    let out = Command::new("z3")
        .arg(&path)
        .output()
        .expect("this test needs z3 on the PATH");
    String::from_utf8_lossy(&out.stdout).trim() == "sat"
}

#[test]
fn the_integer_solver_gives_the_answers_of_z3_on_the_queries_of_the_prover() {
    let queries = read_queries();
    assert!(
        queries.len() >= 40,
        "tests/solver/queries/ has only {} queries",
        queries.len()
    );
    let replies = solve(&queries);
    let mut sat = 0;
    let mut with_products = 0;
    let mut with_equalities = 0;
    let mut with_congruences = 0;
    for (q, reply) in queries.iter().zip(&replies) {
        assert_eq!(reply.answer, q.expected, "{}:\n{}", q.name, q.text);
        let commands = &q.text[..q.text.find("(check-sat)").expect("no check-sat")];
        if reply.answer == "sat" {
            sat += 1;
            assert_eq!(
                check_sat(commands, &reply.values),
                Ok(()),
                "{}: vxc does not accept the values\n{}",
                q.name,
                reply.values
            );
            if !q.names.is_empty() {
                assert!(
                    z3_accepts(&q.text, &reply.values),
                    "{}: z3 does not accept the values\n{}",
                    q.name,
                    reply.values
                );
            }
        } else {
            let steps = reply
                .proof
                .strip_prefix("(proof\n")
                .and_then(|p| p.strip_suffix(")\n"))
                .unwrap_or_else(|| panic!("{}: no proof\n{}", q.name, reply.proof));
            if steps.contains("(product ") {
                with_products += 1;
            }
            if steps.contains("(equal ") {
                with_equalities += 1;
            }
            if steps.contains("(congruence ") {
                with_congruences += 1;
            }
            assert_eq!(
                check_unsat(commands, steps),
                Ok(()),
                "{}: vxc does not accept the proof\n{}",
                q.name,
                reply.proof
            );
        }
    }
    // The sample has 20 queries of each answer, and its 5 largest. Two proofs of nonlinear/ have
    // product lemmas. The proof of `8c96da79172343a1` in slow/, `(x / d) * d + x % d == x` for an
    // unknown `d`, has equality lemmas of two products.
    assert!(sat >= 20 && queries.len() - sat >= 20);
    assert!(
        with_products >= 2,
        "{with_products} proofs have product lemmas"
    );
    assert!(
        with_equalities >= 1,
        "{with_equalities} proofs have equality lemmas"
    );
    // Each `unsat` query of functions/ needs a congruence lemma.
    assert!(
        with_congruences >= 4,
        "{with_congruences} proofs have congruence lemmas"
    );
}
