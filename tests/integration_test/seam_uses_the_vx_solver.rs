//===- seam_uses_the_vx_solver.rs - Vx Compiler ----------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The obligations of seam.rs go to the solver written in Vx, the default, and vxc checks
// each answer. On each obligation, the verdict is the verdict of z3. A library that gives a false
// answer does not make an obligation pass: vxc reports that the obligation was not verified.
//
// The library comes from scripts/build_solver_library.sh, which CI and the commit hook run after
// cargo build.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

use vxc::hir::seam::{AbsState, Cell, Contract, Solver, Transfer, Verdict};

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

fn state(cells: &[(&str, Cell)]) -> AbsState {
    AbsState {
        cells: cells
            .iter()
            .map(|(n, c)| (n.to_string(), c.clone()))
            .collect(),
    }
}

fn relaxed(names: &[&str]) -> Transfer {
    Transfer::Relaxed {
        published: names.iter().map(|n| n.to_string()).collect(),
    }
}

/// The obligations of the unit tests of seam.rs, as one function of a solver each.
type Obligation = Box<dyn Fn(&mut Solver) -> Result<Verdict, String>>;

fn obligations() -> Vec<(&'static str, Obligation)> {
    // The message-passing state: data = 42, published under flag = 1.
    let mp = || state(&[("data", Cell::constant(42)), ("flag", Cell::constant(1))]);
    let contract = || Contract {
        premise: ("flag".into(), 1),
        conclusion: ("data".into(), 42),
    };
    let buffer = || state(&[("buf", Cell::constant(7))]);
    let consumed = || vec!["buf".to_string()];
    vec![
        (
            "a synchronizing transfer keeps data == 42 when flag == 1",
            Box::new(move |s: &mut Solver| s.check_seam(&mp(), &Transfer::Sync, &contract())),
        ),
        (
            "a relaxed transfer of data can break data == 42",
            Box::new(move |s: &mut Solver| s.check_seam(&mp(), &relaxed(&["data"]), &contract())),
        ),
        (
            "a synchronizing transfer keeps a buffer visible",
            Box::new(move |s: &mut Solver| {
                s.check_seam_buffers(&buffer(), &Transfer::Sync, &consumed())
            }),
        ),
        (
            "a relaxed transfer can make a buffer stale",
            Box::new(move |s: &mut Solver| {
                s.check_seam_buffers(&buffer(), &relaxed(&["buf"]), &consumed())
            }),
        ),
        (
            "a synchronizing transfer keeps a value above 2^16",
            Box::new(move |s: &mut Solver| {
                let st = state(&[("x", Cell::constant(70_000))]);
                s.check_seam_value(&st, &Transfer::Sync, "x", 70_000)
            }),
        ),
        (
            "a relaxed transfer can change a value above 2^16",
            Box::new(move |s: &mut Solver| {
                let st = state(&[("x", Cell::constant(70_000))]);
                s.check_seam_value(&st, &relaxed(&["x"]), "x", 70_000)
            }),
        ),
        (
            "a synchronizing transfer keeps the largest u64",
            Box::new(move |s: &mut Solver| {
                let st = state(&[("x", Cell::constant(u64::MAX))]);
                s.check_seam_value(&st, &Transfer::Sync, "x", u64::MAX)
            }),
        ),
    ]
}

#[test]
fn the_vx_solver_gives_the_verdicts_of_z3() {
    // One session for every obligation, as a compile uses it: each one runs in its own scope.
    let mut vx = Solver::vx_at(&library());
    let mut z3 = Solver::z3();
    for (what, obligation) in obligations() {
        let from_vx = obligation(&mut vx).unwrap_or_else(|e| panic!("{what}: {e}"));
        let from_z3 = obligation(&mut z3).unwrap_or_else(|e| panic!("{what}: {e}"));
        match (&from_vx, &from_z3) {
            (Verdict::Accept, Verdict::Accept) => {}
            (Verdict::Reject { counterexample }, Verdict::Reject { .. }) => {
                // The values name the buffer that a consumer can read stale.
                let stale = if what.contains("data") {
                    "val_data"
                } else if what.contains("buffer") {
                    "tag_buf"
                } else {
                    "val_x"
                };
                assert!(counterexample.contains(stale), "{what}: {counterexample}");
            }
            _ => panic!("{what}: the solver written in Vx gave {from_vx:?}, z3 gave {from_z3:?}"),
        }
    }
}

/// A library with the functions of runtime/vx_solver.vx that gives `answer` to each `check-sat`,
/// with a proof that proves nothing or values that break the query. seam.rs sends `check-sat`,
/// `get-info :steps`, `get-value`, `get-proof` and `pop` in one call, so the reply has an error
/// for the one of `get-value` and `get-proof` that does not fit the answer.
fn false_library(dir: &Path, answer: &str) -> PathBuf {
    let source = dir.join(format!("{answer}.c"));
    let values = "((tag_buf #b01)\\n (val_buf #x0000000000000007))\\n";
    let proof = "(proof\\n1000000 0 1 0\\n)\\n";
    let reply = if answer == "sat" {
        format!("sat\\n(:steps 1)\\n{values}(error \\\"no proof\\\")\\n")
    } else {
        format!("unsat\\n(:steps 1)\\n(error \\\"no values\\\")\\n{proof}")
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
  if (strstr(copy, "(check-sat)")) s->out = "{reply}";
  else if (strstr(copy, "(get-proof)")) s->out = "(proof\n1000000 0 1 0\n)\n";
  else if (strstr(copy, "(get-value")) s->out = "((tag_buf #b01)\n (val_buf #x0000000000000007))\n";
  else s->out = "";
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
fn a_false_answer_of_the_library_is_not_accepted() {
    let dir = tempfile::tempdir().expect("failed to make a folder");
    let buffer = state(&[("buf", Cell::constant(7))]);
    let consumed = ["buf".to_string()];

    // A relaxed transfer can make the buffer stale, but this library answers unsat. Its proof does
    // not pass the check, so the obligation is not verified, and the seam is not accepted.
    let unsat = false_library(dir.path(), "unsat");
    let verdict = Solver::vx_at(&unsat).check_seam_buffers(&buffer, &relaxed(&["buf"]), &consumed);
    let e = verdict.expect_err("a false unsat was accepted");
    assert!(e.contains("proof does not pass"), "{e}");

    // A synchronizing transfer keeps the buffer visible, but this library answers sat, with the
    // tag CONST where the query asks for TOP.
    let sat = false_library(dir.path(), "sat");
    let verdict = Solver::vx_at(&sat).check_seam_buffers(&buffer, &Transfer::Sync, &consumed);
    let e = verdict.expect_err("a false sat was accepted");
    assert!(e.contains("values do not pass"), "{e}");

    // The same through vxc: with the true library, the relaxed transfer of the fixture gets its
    // warning, as with z3. With the library that answers unsat, the transfer is not verified.
    let fixture = "tests/warnings/pass/w1027_relaxed_transfer_loses_visibility.vx";
    let run = |lib: &Path| {
        let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
            .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
            .arg(fixture)
            .arg("--action")
            .arg("emit-mlir")
            .env("VX_SOLVER", "vx")
            .env("VX_SOLVER_LIB", lib)
            .output()
            .expect("failed to run vxc");
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout)
    };
    let printed = run(&library());
    assert!(
        printed.contains("Warning[W1027]") && printed.contains("does not preserve visibility"),
        "{printed}"
    );
    let printed = run(&unsat);
    assert!(
        printed.contains("Error[E6024]") && printed.contains("was NOT verified"),
        "{printed}"
    );
}

#[test]
fn both_solvers_give_the_verdicts_of_z3_and_report_a_false_answer() {
    // With the true library, each verdict is the one of z3, and the two solvers agree.
    let mut both = Solver::both_at(&library());
    let mut z3 = Solver::z3();
    for (what, obligation) in obligations() {
        let from_both = obligation(&mut both).unwrap_or_else(|e| panic!("{what}: {e}"));
        let from_z3 = obligation(&mut z3).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(
            matches!(from_both, Verdict::Accept),
            matches!(from_z3, Verdict::Accept),
            "{what}"
        );
    }
    assert_eq!(both.disagreements(), &[] as &[String]);

    // This library answers unsat, so its proof does not pass the check. The verdict is still the
    // one of z3: a relaxed transfer can make the buffer stale. The report names the check.
    let dir = tempfile::tempdir().expect("failed to make a folder");
    let unsat = false_library(dir.path(), "unsat");
    let mut both = Solver::both_at(&unsat);
    let buffer = state(&[("buf", Cell::constant(7))]);
    let verdict = both
        .check_seam_buffers(&buffer, &relaxed(&["buf"]), &["buf".to_string()])
        .expect("z3 answers");
    assert!(matches!(verdict, Verdict::Reject { .. }), "{verdict:?}");
    assert_eq!(both.disagreements().len(), 1, "{:?}", both.disagreements());
    assert!(
        both.disagreements()[0].contains("seam.rs did not pass the check of vxc"),
        "{:?}",
        both.disagreements()
    );
}

#[test]
fn the_vx_solver_is_the_default_for_seams() {
    // With no VX_SOLVER, the seam goes to the library in VX_SOLVER_LIB. This one answers unsat with
    // a proof that does not pass, so the relaxed transfer of the fixture is not verified. z3 would
    // give the transfer its warning instead.
    let dir = tempfile::tempdir().expect("failed to make a folder");
    let unsat = false_library(dir.path(), "unsat");
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
        .arg("tests/warnings/pass/w1027_relaxed_transfer_loses_visibility.vx")
        .arg("--action")
        .arg("emit-mlir")
        .env_remove("VX_SOLVER")
        .env("VX_SOLVER_LIB", &unsat)
        .output()
        .expect("failed to run vxc");
    let printed =
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
    assert!(
        printed.contains("Error[E6024]") && printed.contains("was NOT verified"),
        "{printed}"
    );
}
