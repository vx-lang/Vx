//===- prover_uses_the_vx_solver.rs - Vx Compiler --------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// With VX_SOLVER=vx, the prover sends each linear integer query (QF_LIA) of a contract to the
// solver written in Vx, and vxc checks each answer. A nonlinear query (QF_NIA) still goes to z3.
// The errors are the errors that z3 gives. A library that gives a false answer proves nothing.
//
// The library comes from scripts/build_solver_library.sh, which CI and the commit hook run after
// cargo build.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

/// `add_one` keeps its contract. `same` breaks it. The contract of `product` multiplies two
/// unknown values, so its query is nonlinear, and it breaks the contract for x = y = 10.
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

fn product(x : i32, y : i32) -> i32
  requires 0 <= x && x <= 10 && 0 <= y && y <= 10
  ensures return < 50
{
  return x * y;
}

fn main() -> i32 {
  print!(\"{}\\n\", add_one(1) + same(1) + product(2, 3));
  return 0;
}
";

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

/// Checks `PROGRAM` with the solver `solver` and the library `lib`, and writes each query of the
/// prover to `queries`. Returns the errors and warnings that vxc printed.
fn check(dir: &Path, solver: &str, lib: &Path, queries: &Path) -> Vec<String> {
    let program = dir.join("contracts.vx");
    std::fs::write(&program, PROGRAM).expect("failed to write the program");
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
        .arg(&program)
        .arg("--action")
        .arg("emit-mlir")
        .env("VX_SOLVER", solver)
        .env("VX_SOLVER_LIB", lib)
        .env("VX_SOLVER_QUERIES", queries)
        .output()
        .expect("failed to run vxc");
    let printed =
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
    printed
        .lines()
        .filter(|l| l.starts_with("Error[") || l.starts_with("Warning"))
        .map(str::to_string)
        .collect()
}

/// The `set-option` and `set-logic` lines of each query in `folder`.
fn headers(folder: &Path) -> Vec<String> {
    let mut found: Vec<String> = std::fs::read_dir(folder)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", folder.display()))
        .map(|e| e.expect("failed to read a file name").path())
        .filter(|p| p.extension().is_some_and(|e| e == "smt2"))
        .map(|p| {
            let text = std::fs::read_to_string(&p).expect("failed to read a query");
            text.lines()
                .skip(1)
                .take_while(|l| l.starts_with("(set-"))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    found.sort();
    found
}

#[test]
fn the_vx_solver_gives_the_errors_of_z3() {
    let dir = tempfile::tempdir().expect("failed to make a folder");
    let lib = library();
    let from_z3 = check(dir.path(), "z3", &lib, &dir.path().join("z3"));
    let from_vx = check(dir.path(), "vx", &lib, &dir.path().join("vx"));
    let names = |errors: &[String], name: &str| {
        errors
            .iter()
            .any(|e| e.contains("E8001") && e.contains(&format!("'{name}'")))
    };
    assert!(
        !names(&from_z3, "add_one") && names(&from_z3, "same") && names(&from_z3, "product"),
        "{from_z3:#?}"
    );
    assert_eq!(from_vx, from_z3);

    // Each linear query went to the solver written in Vx, with a proof for each `unsat`. The
    // nonlinear query went to z3.
    let vx = "(set-option :produce-proofs true) (set-option :rlimit 10000) (set-logic QF_LIA)";
    let z3 = "(set-option :rlimit 1000000) (set-logic QF_NIA)";
    let sent = headers(&dir.path().join("vx"));
    assert!(sent.iter().any(|h| h == z3), "{sent:#?}");
    assert!(sent.iter().all(|h| h == vx || h == z3), "{sent:#?}");
    assert!(sent.iter().filter(|h| *h == vx).count() >= 2, "{sent:#?}");
}

/// A library with the functions of runtime/vx_solver.vx that gives `answer` to each `check-sat`,
/// with a proof that proves nothing or values for a name that the query does not have. The prover
/// sends `check-sat`, `get-value`, `get-proof` and `pop` in one call, so the reply has an error for
/// the one of `get-value` and `get-proof` that does not fit the answer.
fn false_library(dir: &Path, answer: &str) -> PathBuf {
    let source = dir.join(format!("{answer}.c"));
    let reply = if answer == "sat" {
        "sat\\n((nothing 0))\\n(error \\\"no proof\\\")\\n"
    } else {
        "unsat\\n(error \\\"no values\\\")\\n(proof\\n1000000 0 1 0\\n)\\n"
    };
    std::fs::write(
        &source,
        format!(
            r#"#include <stdlib.h>
#include <string.h>
struct session {{ const char *out; }};
void *vx_solver_new(void) {{ return calloc(1, sizeof(struct session)); }}
long long vx_solver_run(void *p, const char *text, long long len) {{
  struct session *s = p;
  char *copy = strndup(text, (size_t)len);
  s->out = strstr(copy, "(check-sat)") ? "{reply}" : "";
  free(copy);
  return (long long)strlen(s->out);
}}
const char *vx_solver_output(void *p) {{ return ((struct session *)p)->out; }}
void vx_solver_free(void *p) {{ free(p); }}
"#
        ),
    )
    .expect("failed to write the C source");
    let path = dir.join(format!("{answer}_{}", library_name()));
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
fn a_false_answer_of_the_library_proves_nothing() {
    let dir = tempfile::tempdir().expect("failed to make a folder");
    // This library answers unsat to each query, so it claims that each contract holds. Its proof
    // does not pass the check, so no contract is proved, also `add_one`, which holds.
    let unsat = false_library(dir.path(), "unsat");
    let errors = check(dir.path(), "vx", &unsat, &dir.path().join("unsat"));
    for name in ["add_one", "same"] {
        assert!(
            errors
                .iter()
                .any(|e| e.contains("E8001") && e.contains(&format!("'{name}'"))),
            "{name}: {errors:#?}"
        );
    }
    assert!(
        errors.iter().any(|e| e.contains("proof does not pass")),
        "{errors:#?}"
    );

    // This library answers sat to each query, with a value for a name that the query does not
    // have. vxc does not take the answer, so it reports why.
    let sat = false_library(dir.path(), "sat");
    let errors = check(dir.path(), "vx", &sat, &dir.path().join("sat"));
    assert!(
        errors.iter().any(|e| e.contains("values do not pass")),
        "{errors:#?}"
    );
}
