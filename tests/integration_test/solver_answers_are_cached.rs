//===- solver_answers_are_cached.rs - Vx Compiler -------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A worker of vxc keeps each answer of the solver written in Vx, and gives it again for the same
// query and the same library. With VX_SOLVER_CACHE, the answers go to a folder too. vxc checks an
// answer from the folder again, so a changed file cannot make vxc accept a false fact.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

use vxc::hir::vx_solver::{Answer, Session};

fn library_name() -> String {
    format!(
        "{}vx_solver{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

/// The library beside the vxc of this build.
fn library() -> PathBuf {
    let vxc = PathBuf::from(env!("CARGO_BIN_EXE_vxc"));
    let path = vxc.parent().unwrap().join(library_name());
    assert!(
        path.exists(),
        "{} is missing. Build it with: scripts/build_solver_library.sh {}",
        path.display(),
        vxc.display()
    );
    path
}

/// A library named `name` with the functions of runtime/vx_solver.vx. It answers `sat` with
/// `x = first` to its first `check-sat`, and `sat` with `x = later` to each one after it.
fn library_that_answers(dir: &Path, name: &str, first: u32, later: u32) -> PathBuf {
    let source = dir.join(format!("{name}.c"));
    let text = r#"#include <stdlib.h>
#include <string.h>
static int checks = 0;
struct session { const char *out; };
void *vx_solver_new(void) { return calloc(1, sizeof(struct session)); }
long long vx_solver_run(void *p, const char *text, long long len) {
  struct session *s = p;
  char *copy = strndup(text, (size_t)len);
  if (strstr(copy, "(check-sat)")) {
    s->out = checks++ == 0 ? "sat\n(:steps 1)\n((x FIRST))\n(error \"no proof\")\n"
                           : "sat\n(:steps 1)\n((x LATER))\n(error \"no proof\")\n";
  } else {
    s->out = "";
  }
  free(copy);
  return (long long)strlen(s->out);
}
const char *vx_solver_output(void *p) { return ((struct session *)p)->out; }
void vx_solver_free(void *p) { free(p); }
"#;
    let text = text
        .replace("FIRST", &first.to_string())
        .replace("LATER", &later.to_string());
    std::fs::write(&source, text).expect("failed to write the C source");
    let path = dir.join(format!("{name}_{}", library_name()));
    let status = Command::new("clang")
        .arg("-shared")
        .arg("-fPIC")
        .arg(&source)
        .arg("-o")
        .arg(&path)
        .status()
        .expect("failed to run clang");
    assert!(status.success(), "clang could not build {}", path.display());
    path
}

#[test]
fn a_worker_gives_a_kept_answer_again() {
    let dir = tempfile::tempdir().expect("failed to make a folder");
    let lib = library_that_answers(dir.path(), "changes", 1, 2);
    // The library stays loaded while this session lives, so it counts each check-sat of the test.
    let _loaded = Session::open_at(&lib).unwrap();
    let preamble = "(set-option :produce-proofs true)\n";
    let query = "(declare-const x Int)\n(assert (= x 1))\n";
    let first = Session::open_at(&lib)
        .unwrap()
        .check(preamble, query)
        .unwrap();
    assert_eq!(first, Answer::Sat("((x 1))\n".into()));
    // The library now answers x = 2, which is false for this query. A new session of the same
    // library gets the answer that this worker kept.
    let again = Session::open_at(&lib)
        .unwrap()
        .check(preamble, query)
        .unwrap();
    assert_eq!(again, first);
    // Another query goes to the library, so the false values reach the check of vxc.
    let other = "(declare-const x Int)\n(assert (<= x 1))\n";
    let e = Session::open_at(&lib)
        .unwrap()
        .check(preamble, other)
        .expect_err("the values x = 2 do not fit x <= 1");
    assert!(e.contains("values do not pass"), "{e}");
}

/// `add_one` keeps its contract, and `same` breaks it.
const PROGRAM: &str = "fn add_one(x : i32) -> i32
  requires x < 100
  ensures return > x
{
  return x + 1;
}

fn same(x : i32) -> i32
  ensures return > x
{
  return x;
}

fn main() -> i32 {
  print!(\"{}\\n\", add_one(1) + same(1));
  return 0;
}
";

/// The errors that vxc prints for `PROGRAM` with the solver written in Vx, and the cache in
/// `cache`.
fn errors(dir: &Path, cache: &Path) -> Vec<String> {
    let program = dir.join("contracts.vx");
    std::fs::write(&program, PROGRAM).expect("failed to write the program");
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
        .arg(&program)
        .arg("--action")
        .arg("emit-mlir")
        .env("VX_SOLVER", "vx")
        .env("VX_SOLVER_LIB", library())
        .env("VX_SOLVER_CACHE", cache)
        .output()
        .expect("failed to run vxc");
    let printed =
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
    printed
        .lines()
        .filter(|l| l.starts_with("Error["))
        .map(str::to_string)
        .collect()
}

/// Writes `answer` and `certificate` in place of the answer of each file in the folder `cache`,
/// with the key of the file.
fn change_each_answer(cache: &Path, answer: &str, certificate: &str) -> usize {
    let mut changed = 0;
    for entry in std::fs::read_dir(cache).expect("failed to read the cache") {
        let path = entry.expect("failed to read a file name").path();
        let text = std::fs::read_to_string(&path).expect("failed to read a file of the cache");
        let mut parts = text.splitn(4, '\n');
        let (header, _answer, len, rest) = (
            parts.next().unwrap(),
            parts.next().unwrap(),
            parts.next().unwrap(),
            parts.next().unwrap(),
        );
        let key = &rest[..len.parse::<usize>().expect("the length of the key")];
        std::fs::write(
            &path,
            format!("{header}\n{answer}\n{len}\n{key}{certificate}"),
        )
        .expect("failed to write a file of the cache");
        changed += 1;
    }
    changed
}

#[test]
fn an_answer_from_the_folder_is_checked_again() {
    let dir = tempfile::tempdir().expect("failed to make a folder");
    let cache = dir.path().join("cache");
    let first = errors(dir.path(), &cache);
    assert!(
        first.iter().any(|e| e.contains("'same'"))
            && !first.iter().any(|e| e.contains("'add_one'")),
        "{first:#?}"
    );

    // Each file now claims unsat, with a proof that proves nothing. vxc does not take it, so
    // `same` still breaks its contract.
    assert!(change_each_answer(&cache, "unsat", "1000000 0 1 0\n") >= 2);
    assert_eq!(errors(dir.path(), &cache), first);

    // Each file now says unknown, which has no certificate to check. vxc uses it, so it proves
    // nothing, also for `add_one`. This shows that vxc reads the folder.
    assert!(change_each_answer(&cache, "unknown", "") >= 2);
    let unknown = errors(dir.path(), &cache);
    assert!(
        unknown.iter().any(|e| e.contains("'add_one'")),
        "{unknown:#?}"
    );
}

#[test]
fn a_kept_answer_is_for_its_own_library_only() {
    // Both answers fit the query. Each library has its own version, so each session gets the
    // answer of its own library, and not the one that the worker kept for the other.
    let dir = tempfile::tempdir().expect("failed to make a folder");
    let one = library_that_answers(dir.path(), "one", 1, 1);
    let zero = library_that_answers(dir.path(), "zero", 0, 0);
    let preamble = "(set-option :produce-proofs true)\n";
    let query = "(declare-const x Int)\n(assert (<= x 1))\n";
    let from_one = Session::open_at(&one).unwrap().check(preamble, query);
    let from_zero = Session::open_at(&zero).unwrap().check(preamble, query);
    assert_eq!(from_one, Ok(Answer::Sat("((x 1))\n".into())));
    assert_eq!(from_zero, Ok(Answer::Sat("((x 0))\n".into())));
}
