//===- solver_policy_test.rs - Vx Compiler ---------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A missing SMT solver must never look like a discharged obligation (Vx#374).
//
// This is a regression test for a silence, which is the hard kind to keep. The compiler used to
// answer "z3 could not be started" with the verdict that means *proved*, so a machine without the
// solver compiled programs whose seam contracts were never checked and said nothing about it. Unit
// tests cannot catch that -- the whole failure is that nothing is emitted -- so the check has to
// run the real binary with the solver genuinely unreachable.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

/// A PATH containing the tools the compiler needs to link, and deliberately not `z3`.
///
/// Built by symlinking the toolchain into a scratch directory rather than by emptying PATH: the
/// point is to isolate the *solver*, and a compiler that failed because it could not find `clang`
/// would pass this test for the wrong reason.
fn path_without_z3(dir: &Path) -> String {
    std::fs::create_dir_all(dir).expect("scratch dir");
    for tool in [
        "clang",
        "clang++",
        "cc",
        "ld",
        "mlir-translate",
        "llvm-config",
    ] {
        if let Ok(p) = which(tool) {
            let link = dir.join(tool);
            let _ = std::fs::remove_file(&link);
            let _ = std::os::unix::fs::symlink(&p, &link);
        }
    }
    assert!(
        which_in(dir, "z3").is_none(),
        "the stripped PATH must not contain z3, or this test proves nothing"
    );
    dir.display().to_string()
}

fn which(tool: &str) -> Result<PathBuf, ()> {
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("command -v {tool}"))
        .output()
        .map_err(|_| ())?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        Err(())
    } else {
        Ok(PathBuf::from(s))
    }
}

fn which_in(dir: &Path, tool: &str) -> Option<PathBuf> {
    let p = dir.join(tool);
    p.exists().then_some(p)
}

/// A topology whose `relaxed` edge has a visibility obligation. Whether it is coherent is exactly
/// what the solver decides, so with no solver the answer is unknown -- not "fine".
const RELAXED: &str = r#"Topology RelaxedTPU {
  memory: Memory::Local_SRAM
  transfer Memory::CPU_DRAM -> Memory::Local_SRAM : 5 relaxed
}

fn main() -> i32 {
  spawn on(Topology::RelaxedTPU) {
    let x = 1;
  }
  return 0;
}
"#;

fn write_program(tmp: &Path) -> PathBuf {
    std::fs::create_dir_all(tmp).expect("tmp");
    let prog = tmp.join("relaxed.vx");
    std::fs::write(&prog, RELAXED).expect("write program");
    prog
}

fn run(prog: &Path, path: &str, allow_unverified: bool) -> (bool, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vxc"));
    // These tests are about z3. The solver written in Vx is the default, and it needs no z3, so
    // the tests choose z3.
    cmd.arg(prog)
        .args(["--action", "emit-mlir"])
        .env("PATH", path)
        .env("VX_SOLVER", "z3");
    if allow_unverified {
        cmd.env("VX_ALLOW_UNVERIFIED", "1");
    } else {
        cmd.env_remove("VX_ALLOW_UNVERIFIED");
    }
    let out = cmd.output().expect("run vxc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

/// With the solver present the obligation is actually decided, and this edge is incoherent, so
/// W1027 fires. Establishes that the fixture exercises the solver at all -- without this, the
/// two cases below could both pass on a program that never had an obligation.
#[test]
fn with_a_solver_the_obligation_is_decided() {
    if which("z3").is_err() {
        eprintln!("skipping: no z3 on this machine");
        return;
    }
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("vx-solver-policy-present");
    let prog = write_program(&tmp);
    let path = std::env::var("PATH").unwrap_or_default();
    let (ok, text) = run(&prog, &path, false);
    assert!(ok, "compilation should succeed with a solver:\n{text}");
    assert!(
        text.contains("W1027"),
        "the solver should have found this edge incoherent:\n{text}"
    );
}

/// The regression this file exists for. No solver, no opt-out: the build must FAIL, and say why.
/// Before Vx#374 this compiled cleanly and emitted nothing at all.
#[test]
fn without_a_solver_the_build_fails_rather_than_claiming_success() {
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("vx-solver-policy-missing");
    let path = path_without_z3(&tmp.join("bin"));
    let prog = write_program(&tmp);
    let (ok, text) = run(&prog, &path, false);

    assert!(
        !ok,
        "an undischarged obligation must not compile successfully:\n{text}"
    );
    assert!(
        text.contains("E6024"),
        "the failure must be the undischarged-obligation error:\n{text}"
    );
    assert!(
        text.contains("z3"),
        "the diagnostic must name the missing tool:\n{text}"
    );
    assert!(
        text.contains("VX_ALLOW_UNVERIFIED"),
        "the diagnostic must name the escape hatch:\n{text}"
    );
    assert!(
        !text.contains("W1027"),
        "W1027 means the solver ran and found a violation; it cannot fire with no solver:\n{text}"
    );
}

/// Opting out compiles, but never silently: the obligation is reported as unverified every time.
/// The distinction from the case above is the whole point -- "I accepted this" must not look like
/// "this was proved".
#[test]
fn opting_out_compiles_but_says_so_every_time() {
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("vx-solver-policy-optout");
    let path = path_without_z3(&tmp.join("bin"));
    let prog = write_program(&tmp);
    let (ok, text) = run(&prog, &path, true);

    assert!(ok, "the opt-out should permit compilation:\n{text}");
    assert!(
        text.contains("W1031"),
        "the opt-out must still report the obligation as unverified:\n{text}"
    );
    assert!(
        text.contains("NOT verified"),
        "the wording must not be mistakable for a proof:\n{text}"
    );
    assert!(
        !text.contains("E6024"),
        "the opt-out downgrades the error, it does not keep it:\n{text}"
    );
}

/// A function that breaks the invariant of its type: `n` can pass `cap`. `Token` has only
/// `invariant true`, as a capability type has, which needs no proof and no warning.
const BROKEN_INVARIANT: &str = r#"struct Counter {
  n : i32,
  cap : i32,

  invariant 0i32 <= n && n <= cap,
}

struct Token {
  uses : i32,

  invariant true,
}

fn bad_bump(c : &mut Counter) -> i32 {
  c.n = c.n + 1i32;
  return c.n;
}

fn spend(t : &mut Token) -> i32 {
  t.uses = t.uses + 1i32;
  return t.uses;
}

fn main() -> i32 {
  let mut c = Counter { n : 0i32, cap : 1i32 };
  let mut t = Token { uses : 0i32 };
  return bad_bump(&mut c) + spend(&mut t) - 2i32;
}
"#;

/// Runs vxc on `BROKEN_INVARIANT` with `PATH`, the extra `args`, and z3 as the solver when
/// `z3` is true. Without it, vxc uses the solver written in Vx.
fn run_broken_invariant(tmp: &Path, path: &str, z3: bool, args: &[&str]) -> (bool, String) {
    std::fs::create_dir_all(tmp).expect("tmp");
    let prog = tmp.join("broken_invariant.vx");
    std::fs::write(&prog, BROKEN_INVARIANT).expect("write program");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vxc"));
    cmd.args(args)
        .arg(&prog)
        .args(["--action", "emit-mlir"])
        .env("PATH", path);
    if z3 {
        cmd.env("VX_SOLVER", "z3");
    }
    let out = cmd.output().expect("run vxc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

/// With the solver written in Vx, the default, the compiler proves the invariant and refuses
/// `bad_bump`, also with no z3 on `PATH`. This shows that the program needs a proof, so the test
/// without a solver below tests something.
#[test]
fn with_a_solver_a_broken_invariant_is_an_error() {
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vx-invariant-with-a-solver");
    let path = path_without_z3(&tmp.join("bin"));
    let (ok, text) = run_broken_invariant(&tmp, &path, false, &[]);
    assert!(!ok, "a broken invariant must not compile:\n{text}");
    assert!(text.contains("E8018"), "the error must be E8018:\n{text}");
}

/// A program that uses `Vec` and has no type with an invariant of its own.
const USES_VEC: &str = r#"import std::vec;

fn main() -> i32 {
  let mut v = Vec<i32>::new();
  v.push(4i32);
  return v.len() - 1i32;
}
"#;

/// The compiler proves the invariant of `Vec`, a type of `std`, only with
/// `--prove-library-invariants`. With no solver, the warning shows whether it tried: it names
/// `Vec` only with the flag. A parallel compile (`-j`) does not take the flag yet.
#[test]
fn the_invariants_of_std_are_proved_only_with_prove_library_invariants() {
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vx-library-invariants");
    std::fs::create_dir_all(&tmp).expect("tmp");
    let prog = tmp.join("uses_vec.vx");
    std::fs::write(&prog, USES_VEC).expect("write program");
    let path = path_without_z3(&tmp.join("bin"));
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
            .args(args)
            .arg(&prog)
            .args(["--action", "emit-mlir"])
            .env("PATH", &path)
            .env("VX_SOLVER", "z3")
            .output()
            .expect("run vxc");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        (out.status.success(), text)
    };
    let not_proved = "the compiler did not prove the invariants of 1 type: `Vec`";
    let (ok, text) = run(&[]);
    assert!(ok, "without the flag the program compiles:\n{text}");
    assert!(
        !text.contains("did not prove the invariants"),
        "without the flag the compiler does not try to prove the invariant of `Vec`:\n{text}"
    );
    let (ok, text) = run(&["--prove-library-invariants"]);
    assert!(
        ok,
        "with the flag and no solver the program compiles:\n{text}"
    );
    assert!(
        text.contains(not_proved),
        "with the flag the compiler tries to prove the invariant of `Vec`:\n{text}"
    );
    let (ok, text) = run(&["-j", "4", "--prove-library-invariants"]);
    assert!(
        !ok && text.contains("-j does not support --prove-library-invariants"),
        "-j refuses the flag:\n{text}"
    );
}

/// When no solver can start, here z3 with no z3 on `PATH`, the compiler does not prove
/// invariants. It compiles the program and gives one warning for the compile, which names the
/// type. A normal compile and a parallel compile (`-j`) give the same warning.
#[test]
fn without_a_solver_one_warning_names_the_types_whose_invariants_were_not_proved() {
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vx-invariant-without-a-solver");
    let path = path_without_z3(&tmp.join("bin"));
    for args in [&[][..], &["-j", "4"][..]] {
        let (ok, text) = run_broken_invariant(&tmp, &path, true, args);
        assert!(
            ok,
            "without a solver the program compiles ({args:?}):\n{text}"
        );
        assert!(!text.contains("E8018"), "no proof ran ({args:?}):\n{text}");
        let warning = "no solver could start, so the compiler did not prove the invariants of 1 \
                       type: `Counter`";
        assert_eq!(
            text.matches(warning).count(),
            1,
            "one warning for the compile ({args:?}):\n{text}"
        );
    }
}
