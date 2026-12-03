//===- vx_solver.rs - Vx Compiler ----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The solver written in Vx, as a library that vxc loads. runtime/vx_solver.vx is its source, and
// scripts/build_solver_library.sh builds it beside vxc. A `Session` runs SMT-LIB commands in one
// session of std::algo::smt. vxc checks each answer with src/hir/smt_check.rs, so it never trusts
// the library.
//
// Each `Session` opens the library itself. The system loader loads it once and counts the opens,
// so vxc keeps no handle in a global (docs/parallel_compiler_architecture.md 2.7).
//
//===----------------------------------------------------------------------===//

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;

use crate::hir::smt_check;

/// The environment variable that chooses the solver. `vx` chooses the solver written in Vx, and
/// `both` chooses z3 and the solver written in Vx together. Any other value, or none, chooses z3.
pub const SOLVER: &str = "VX_SOLVER";

/// The environment variable that names the library file, for a layout where vxc cannot find it.
pub const SOLVER_LIB: &str = "VX_SOLVER_LIB";

/// The environment variable that names a folder for the queries of the prover, and for the
/// disagreements of `VX_SOLVER=both`.
pub const QUERIES_FOLDER: &str = "VX_SOLVER_QUERIES";

/// The solvers that answer the queries of vxc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// z3, when `VX_SOLVER` is not `vx` or `both`.
    Z3,
    /// The solver written in Vx, for `VX_SOLVER=vx`.
    Vx,
    /// Both, for `VX_SOLVER=both`. Each query goes to z3 and to the solver written in Vx, and vxc
    /// uses the answer of z3. vxc prints a warning for each query where the answers disagree, as
    /// [`disagreement`] says.
    Both,
}

/// The solvers that `VX_SOLVER` chooses.
pub fn choice() -> Choice {
    match std::env::var(SOLVER).as_deref() {
        Ok("vx") => Choice::Vx,
        Ok("both") => Choice::Both,
        _ => Choice::Z3,
    }
}

/// Whether the user chose the solver written in Vx alone.
pub fn chosen() -> bool {
    choice() == Choice::Vx
}

/// For `VX_SOLVER=both`: prints `report` and `query` as a warning. With `VX_SOLVER_QUERIES`, also
/// appends them to `disagreements.txt` in that folder, so that a run of the test suite keeps them
/// when a test keeps the output of vxc to itself.
pub fn report_disagreement(report: &str, query: &str) {
    use std::io::Write;
    let text = format!("Warning: {report}. The query:\n{query}");
    eprintln!("{text}");
    if let Some(folder) = std::env::var_os(QUERIES_FOLDER) {
        let folder = std::path::Path::new(&folder);
        // One write to a file opened to append, so the reports of two workers do not mix.
        let written = std::fs::create_dir_all(folder).and_then(|()| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(folder.join("disagreements.txt"))?
                .write_all(format!("{text}\n").as_bytes())
        });
        if let Err(e) = written {
            panic!(
                "{QUERIES_FOLDER}: cannot write to {}: {e}",
                folder.display()
            );
        }
    }
}

/// For `VX_SOLVER=both`: what is wrong with the two answers to one query of `source`, or `None`.
/// `z3` is the answer of z3: `Some(true)` for `sat`, `Some(false)` for `unsat`, and `None` when z3
/// gave no answer. `vx` is the answer of the solver written in Vx after vxc checked it.
///
/// The answers disagree when one is `sat` and the other is `unsat`, or when the answer of the
/// solver written in Vx does not pass the check of vxc. An `unknown` disagrees with nothing.
pub fn disagreement(source: &str, z3: Option<bool>, vx: &Result<Answer, String>) -> Option<String> {
    let word = |sat: bool| if sat { "sat" } else { "unsat" };
    match (z3, vx) {
        (_, Err(e)) => Some(format!(
            "an answer of the solver written in Vx to a query of {source} did not pass the check of \
             vxc: {e}"
        )),
        (Some(z3), Ok(Answer::Sat(_))) if !z3 => Some(format!(
            "z3 answered {} to a query of {source}, and the solver written in Vx answered {}",
            word(z3),
            word(true)
        )),
        (Some(z3), Ok(Answer::Unsat)) if z3 => Some(format!(
            "z3 answered {} to a query of {source}, and the solver written in Vx answered {}",
            word(z3),
            word(false)
        )),
        _ => None,
    }
}

extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlerror() -> *const c_char;
}

/// `RTLD_NOW` on Linux and macOS: resolve every symbol when the library loads.
const RTLD_NOW: i32 = 2;

/// The file name of the library on this system.
fn file_name() -> String {
    format!(
        "{}vx_solver{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

/// Where the library is: the file in `VX_SOLVER_LIB`, else beside the compiler, in `../lib` as an
/// installed toolchain has it or in the folder of vxc as a cargo build has it. Last, the cargo
/// target folder of a source checkout, from the working folder, as for the runtime library. A test
/// that checks a program in its own process needs that one.
pub fn library_path() -> Result<PathBuf, String> {
    if let Ok(path) = std::env::var(SOLVER_LIB) {
        let path = PathBuf::from(path);
        if path.exists() {
            return Ok(path);
        }
        return Err(format!(
            "{SOLVER_LIB} names {}, which does not exist",
            path.display()
        ));
    }
    let mut tried = Vec::new();
    if let Some(bin_dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|p| p.to_path_buf()))
    {
        for relative in ["../lib", "."] {
            let path = bin_dir.join(relative).join(file_name());
            if path.exists() {
                return Ok(path);
            }
            tried.push(path);
        }
    }
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    if let Ok(dir) = std::env::current_dir() {
        let path = dir.join("target").join(profile).join(file_name());
        if path.exists() {
            return Ok(path);
        }
        tried.push(path);
    }
    let looked = tried
        .iter()
        .map(|p| format!("  {}", p.display()))
        .collect::<Vec<_>>()
        .join("\n");
    Err(format!(
        "the library of the Vx solver is missing. Looked in:\n{looked}\nIn a source checkout, \
         build it with `scripts/build_solver_library.sh target/<profile>/vxc`. Or point \
         {SOLVER_LIB} at the file."
    ))
}

/// The text of the last error of the system loader.
fn loader_error() -> String {
    let e = unsafe { dlerror() };
    if e.is_null() {
        return "no reason given".into();
    }
    unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
}

type NewFn = unsafe extern "C" fn() -> *mut c_void;
type RunFn = unsafe extern "C" fn(*mut c_void, *const u8, i64) -> i64;
type OutputFn = unsafe extern "C" fn(*mut c_void) -> *const u8;
type FreeFn = unsafe extern "C" fn(*mut c_void);

/// An answer of the solver written in Vx, after vxc checked it.
#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    /// `sat`, with the answer of `get-value`: the value of each name in scope.
    Sat(String),
    Unsat,
    /// `unknown`: the solver stopped at its step limit.
    Unknown,
}

/// One session of the solver written in Vx.
pub struct Session {
    library: *mut c_void,
    session: *mut c_void,
    run: RunFn,
    output: OutputFn,
    free: FreeFn,
}

// The session belongs to one `Session` value, and the library keeps no state between sessions. So
// a worker thread can own a `Session`, and two threads can use two of them at the same time.
unsafe impl Send for Session {}

impl Session {
    /// Loads the library that `library_path` finds, and starts a session with no names and no
    /// assertions.
    pub fn open() -> Result<Session, String> {
        Self::open_at(&library_path()?)
    }

    /// Loads the library at `path`, and starts a session with no names and no assertions.
    pub fn open_at(path: &std::path::Path) -> Result<Session, String> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "the path of the library has a NUL byte".to_string())?;
        let library = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if library.is_null() {
            return Err(format!(
                "could not load {}: {}",
                path.display(),
                loader_error()
            ));
        }
        let symbol = |name: &str| -> Result<*mut c_void, String> {
            let c_name = CString::new(name).unwrap();
            let f = unsafe { dlsym(library, c_name.as_ptr()) };
            if f.is_null() {
                return Err(format!("{} has no function {name}", path.display()));
            }
            Ok(f)
        };
        let found = (|| {
            Ok::<_, String>((
                symbol("vx_solver_new")?,
                symbol("vx_solver_run")?,
                symbol("vx_solver_output")?,
                symbol("vx_solver_free")?,
            ))
        })();
        let (new, run, output, free) = match found {
            Ok(f) => f,
            Err(e) => {
                unsafe { dlclose(library) };
                return Err(e);
            }
        };
        // Each symbol is a function of runtime/vx_solver.vx with the type it has there.
        let new: NewFn = unsafe { std::mem::transmute::<*mut c_void, NewFn>(new) };
        let session = unsafe { new() };
        assert!(!session.is_null(), "vx_solver_new gave no session");
        Ok(Session {
            library,
            session,
            run: unsafe { std::mem::transmute::<*mut c_void, RunFn>(run) },
            output: unsafe { std::mem::transmute::<*mut c_void, OutputFn>(output) },
            free: unsafe { std::mem::transmute::<*mut c_void, FreeFn>(free) },
        })
    }

    /// Runs `commands` in the session, and returns what the solver answered.
    pub fn run(&mut self, commands: &str) -> String {
        let len = unsafe { (self.run)(self.session, commands.as_ptr(), commands.len() as i64) };
        assert!(len >= 0, "vx_solver_run gave a negative length");
        if len == 0 {
            return String::new();
        }
        let bytes =
            unsafe { std::slice::from_raw_parts((self.output)(self.session), len as usize) };
        String::from_utf8_lossy(bytes).into_owned()
    }

    /// Runs `commands` and `check-sat` in a new scope of the session, and checks the answer.
    /// `earlier` holds the commands that the session ran before, so that vxc reads the assertions
    /// that the solver has. For `sat`, the values of the names must make each assertion true. For
    /// `unsat`, the proof must pass src/hir/smt_check.rs. An answer that fails its check is an
    /// error.
    ///
    /// One call sends `push`, the commands, `check-sat`, `get-value` of every name, `get-proof`
    /// and `pop`. One of `get-value` and `get-proof` gives an error, because it does not fit the
    /// answer.
    pub fn check(&mut self, earlier: &str, commands: &str) -> Result<Answer, String> {
        let query = smt_check::Query::parse(&format!("{earlier}(push 1)\n{commands}"))
            .map_err(|e| format!("vxc could not read its own query: {e}"))?;
        let names: Vec<String> = query.names().map(|n| format!("|{n}|")).collect();
        // A query with no names asks for no values.
        let get_value = if names.is_empty() {
            String::new()
        } else {
            format!("(get-value ({}))\n", names.join(" "))
        };
        let reply = self.run(&format!(
            "(push 1)\n{commands}(check-sat)\n{get_value}(get-proof)\n(pop 1)\n"
        ));
        let blocks = reply_blocks(&reply);
        let (answer, values, proof) = match (names.is_empty(), blocks.as_slice()) {
            (false, [answer, values, proof]) => (*answer, *values, *proof),
            (true, [answer, proof]) => (*answer, "", *proof),
            _ => {
                return Err(format!(
                    "the solver written in Vx gave an unexpected reply: {reply}"
                ))
            }
        };
        match answer {
            "sat\n" => query
                .check_values(values)
                .map(|()| Answer::Sat(values.to_string()))
                .map_err(|e| {
                    format!(
                        "the solver written in Vx answered sat, and its values do not pass the \
                         check of vxc: {e:?}"
                    )
                }),
            "unsat\n" => {
                let steps = proof
                    .strip_prefix("(proof\n")
                    .and_then(|p| p.strip_suffix(")\n"))
                    .ok_or_else(|| {
                        format!("the solver written in Vx answered unsat, with no proof: {proof}")
                    })?;
                query
                    .check_proof(steps)
                    .map(|()| Answer::Unsat)
                    .map_err(|e| {
                        format!(
                            "the solver written in Vx answered unsat, and its proof does not pass \
                         the check of vxc: {e:?}"
                        )
                    })
            }
            "unknown\n" => Ok(Answer::Unknown),
            other => Err(format!(
                "the solver written in Vx answered {}",
                other.trim()
            )),
        }
    }
}

/// The replies in `text`, one for each command that gives one: `sat`, `unsat` or `unknown` on a
/// line, or the lines up to the one where the parentheses close. A parenthesis in a string, as in
/// the message of an error, does not count.
pub(crate) fn reply_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut start = 0;
    let mut depth = 0i32;
    let mut in_string = false;
    for (i, b) in text.bytes().enumerate() {
        match b {
            b'"' => in_string = !in_string,
            _ if in_string => {}
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'\n' if depth <= 0 => {
                if text[start..i].trim().is_empty() {
                    start = i + 1;
                } else {
                    blocks.push(&text[start..=i]);
                    start = i + 1;
                }
                depth = 0;
            }
            _ => {}
        }
    }
    if !text[start..].trim().is_empty() {
        blocks.push(&text[start..]);
    }
    blocks
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            (self.free)(self.session);
            dlclose(self.library);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_opposite_answers_and_failed_checks_are_disagreements() {
        let sat = Ok(Answer::Sat("((x 1))\n".into()));
        for (z3, vx, disagree) in [
            (Some(true), &sat, false),
            (Some(false), &Ok(Answer::Unsat), false),
            (None, &Ok(Answer::Unknown), false),
            (Some(true), &Ok(Answer::Unknown), false),
            (None, &sat, false),
            (Some(false), &sat, true),
            (Some(true), &Ok(Answer::Unsat), true),
        ] {
            assert_eq!(
                disagreement("the prover", z3, vx).is_some(),
                disagree,
                "{z3:?} {vx:?}"
            );
        }
        let failed = Err("its proof does not pass".to_string());
        let report = disagreement("the prover", Some(false), &failed).unwrap();
        assert!(report.contains("did not pass the check of vxc: its proof does not pass"));
        let report = disagreement("seam.rs", Some(true), &Ok(Answer::Unsat)).unwrap();
        assert_eq!(
            report,
            "z3 answered sat to a query of seam.rs, and the solver written in Vx answered unsat"
        );
    }

    #[test]
    fn a_reply_splits_into_one_block_for_each_command() {
        let reply = "sat\n((tag_x #b11)\n (val_x #x00))\n(error \"line 4: expected (\")\n";
        assert_eq!(
            reply_blocks(reply),
            vec![
                "sat\n",
                "((tag_x #b11)\n (val_x #x00))\n",
                "(error \"line 4: expected (\")\n"
            ]
        );
        let reply = "unsat\n(error \"line 3: get-value needs a check-sat that answered sat\")\n\
                     (proof\n3 0 1 2 0\n)\n";
        assert_eq!(reply_blocks(reply).len(), 3);
        assert_eq!(reply_blocks(reply)[2], "(proof\n3 0 1 2 0\n)\n");
    }
}
