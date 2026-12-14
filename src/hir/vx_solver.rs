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

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};

use crate::hir::smt_check;

/// The environment variable that chooses the solver. `z3` chooses z3, and `both` chooses z3 and the
/// solver written in Vx together. Any other value, or none, chooses the solver written in Vx.
pub const SOLVER: &str = "VX_SOLVER";

/// The environment variable that names the library file, for a layout where vxc cannot find it.
pub const SOLVER_LIB: &str = "VX_SOLVER_LIB";

/// The environment variable that names a folder for the queries of the prover, and for the
/// disagreements of `VX_SOLVER=both`.
pub const QUERIES_FOLDER: &str = "VX_SOLVER_QUERIES";

/// The environment variable that names a folder for the answers of the solver written in Vx, one
/// file for each query. Without it, each worker keeps its answers in memory only.
pub const CACHE_FOLDER: &str = "VX_SOLVER_CACHE";

/// The 64-bit FNV-1a hash. It is the same in every run and on every machine.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// An answer that the cache keeps: `sat`, `unsat` or `unknown`, and its certificate. The
/// certificate is the reply to `get-value` for `sat`, the steps of `get-proof` for `unsat`, and
/// nothing for `unknown`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Kept {
    answer: String,
    certificate: String,
}

impl Kept {
    fn to_answer(&self) -> Answer {
        match self.answer.as_str() {
            "sat" => Answer::Sat(self.certificate.clone()),
            "unsat" => Answer::Unsat,
            _ => Answer::Unknown,
        }
    }
}

/// A library file: its path, its length and the time of its last change.
type LibraryFile = (PathBuf, u64, Option<std::time::SystemTime>);

thread_local! {
    /// The answers of this worker, by the whole text of their key. Two queries never share an
    /// entry, so an answer from here needs no check again. Each worker has its own, so no worker
    /// waits for another.
    static KEPT: RefCell<HashMap<String, Kept>> = RefCell::new(HashMap::new());
    /// The version of each library file that this worker opened: a hash of its bytes.
    static VERSIONS: RefCell<HashMap<LibraryFile, String>> = RefCell::new(HashMap::new());
}

/// The version of the library at `path`: a hash of its bytes. A new build of the solver is a new
/// version, so the cache does not give the answers of an old build.
fn library_version(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let id: LibraryFile = (path.to_path_buf(), meta.len(), meta.modified().ok());
    if let Some(v) = VERSIONS.with(|v| v.borrow().get(&id).cloned()) {
        return Ok(v);
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let version = format!("{:016x}", fnv1a(&bytes));
    VERSIONS.with(|v| v.borrow_mut().insert(id, version.clone()));
    Ok(version)
}

/// The first line of a file of the cache on disk.
const CACHE_HEADER: &str = "vx-solver-answer 1";

/// The text of a file of the cache on disk for the key `key`: the header, the answer, the length
/// of the key in bytes, the key, and the certificate.
fn cache_file(key: &str, kept: &Kept) -> String {
    format!(
        "{CACHE_HEADER}\n{}\n{}\n{key}{}",
        kept.answer,
        key.len(),
        kept.certificate
    )
}

/// The answer in `text`, a file of the cache on disk, when the file is for the key `key`.
fn read_cache_file(text: &str, key: &str) -> Option<Kept> {
    let rest = text.strip_prefix(CACHE_HEADER)?.strip_prefix('\n')?;
    let (answer, rest) = rest.split_once('\n')?;
    if !matches!(answer, "sat" | "unsat" | "unknown") {
        return None;
    }
    let (len, rest) = rest.split_once('\n')?;
    let len: usize = len.parse().ok()?;
    let certificate = rest.strip_prefix(key).filter(|_| key.len() == len)?;
    Some(Kept {
        answer: answer.to_string(),
        certificate: certificate.to_string(),
    })
}

/// The answer to the query `commands` after `earlier`, with the key `key`, from the memory of
/// this worker, or from the folder of `VX_SOLVER_CACHE`. An answer from the folder can be old or
/// changed by hand, so vxc checks its certificate again, and does not use it when the check fails.
fn recall(key: &str, earlier: &str, commands: &str) -> Option<Answer> {
    if let Some(kept) = KEPT.with(|k| k.borrow().get(key).cloned()) {
        return Some(kept.to_answer());
    }
    let folder = std::env::var_os(CACHE_FOLDER)?;
    let path = Path::new(&folder).join(format!("{:016x}", fnv1a(key.as_bytes())));
    let kept = read_cache_file(&std::fs::read_to_string(path).ok()?, key)?;
    let query = smt_check::Query::parse(&format!("{earlier}(push 1)\n{commands}")).ok()?;
    let passes = match kept.answer.as_str() {
        "sat" => query.check_values(&kept.certificate).is_ok(),
        "unsat" => query.check_proof(&kept.certificate).is_ok(),
        _ => true,
    };
    if !passes {
        return None;
    }
    KEPT.with(|k| k.borrow_mut().insert(key.to_string(), kept.clone()));
    Some(kept.to_answer())
}

/// Keeps `kept`, the answer for the key `key`, in the memory of this worker, and in the folder of
/// `VX_SOLVER_CACHE`.
fn remember(key: &str, kept: Kept) {
    if let Some(folder) = std::env::var_os(CACHE_FOLDER) {
        let folder = Path::new(&folder);
        let fail = |e: std::io::Error| -> ! {
            panic!("{CACHE_FOLDER}: cannot write to {}: {e}", folder.display())
        };
        std::fs::create_dir_all(folder).unwrap_or_else(|e| fail(e));
        let name = format!("{:016x}", fnv1a(key.as_bytes()));
        // Two workers can write the same answer. Each writes a file of its own and renames it, so
        // no worker reads a part of the file of another.
        let thread = format!("{:?}", std::thread::current().id());
        let thread: String = thread.chars().filter(char::is_ascii_digit).collect();
        let part = folder.join(format!(".{name}.{}.{thread}", std::process::id()));
        std::fs::write(&part, cache_file(key, &kept)).unwrap_or_else(|e| fail(e));
        std::fs::rename(&part, folder.join(name)).unwrap_or_else(|e| fail(e));
    }
    KEPT.with(|k| k.borrow_mut().insert(key.to_string(), kept));
}

/// The solvers that answer the queries of vxc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// z3, for `VX_SOLVER=z3`.
    Z3,
    /// The solver written in Vx, when `VX_SOLVER` is not `z3` or `both`.
    Vx,
    /// Both, for `VX_SOLVER=both`. Each query goes to z3 and to the solver written in Vx, and vxc
    /// uses the answer of z3. vxc prints a warning for each query where the answers disagree, as
    /// [`disagreement`] says.
    Both,
}

/// The solvers that `VX_SOLVER` chooses.
pub fn choice() -> Choice {
    match std::env::var(SOLVER).as_deref() {
        Ok("z3") => Choice::Z3,
        Ok("both") => Choice::Both,
        _ => Choice::Vx,
    }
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
         {SOLVER_LIB} at the file, or set {SOLVER}=z3 to use z3."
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
    /// The version of the library, a part of each key of the cache.
    version: String,
    /// The steps that the solver took for the last `check`: 0 when the answer came from the
    /// cache.
    steps: u64,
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
        let version = library_version(path)?;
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
            version,
            steps: 0,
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
    ///
    /// A worker keeps each answer that passes, and gives it again for the same query, the same
    /// `earlier` and the same library, with no new search. With `VX_SOLVER_CACHE`, the answers go
    /// to that folder too, and vxc checks an answer from there again before it uses it.
    pub fn check(&mut self, earlier: &str, commands: &str) -> Result<Answer, String> {
        let key = format!("{}\n{earlier}(push 1)\n{commands}", self.version);
        self.steps = 0;
        if let Some(answer) = recall(&key, earlier, commands) {
            return Ok(answer);
        }
        let kept = self.check_now(earlier, commands)?;
        let answer = kept.to_answer();
        remember(&key, kept);
        Ok(answer)
    }

    /// `check` with no cache, so that each call searches. A benchmark of the prover times it.
    #[cfg(test)]
    pub(crate) fn check_uncached(
        &mut self,
        earlier: &str,
        commands: &str,
    ) -> Result<Answer, String> {
        self.steps = 0;
        Ok(self.check_now(earlier, commands)?.to_answer())
    }

    /// The steps that the solver took for the last `check`, as its step limit counts them: 0 when
    /// the answer came from the cache.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// `check` with no cache: the answer that passed the check, with its certificate. It keeps
    /// the steps of the search in `steps`.
    fn check_now(&mut self, earlier: &str, commands: &str) -> Result<Kept, String> {
        let kept = |answer: &str, certificate: &str| Kept {
            answer: answer.to_string(),
            certificate: certificate.to_string(),
        };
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
            "(push 1)\n{commands}(check-sat)\n(get-info :steps)\n{get_value}(get-proof)\n(pop 1)\n"
        ));
        let blocks = reply_blocks(&reply);
        let (answer, steps, values, proof) = match (names.is_empty(), blocks.as_slice()) {
            (false, [answer, steps, values, proof]) => (*answer, *steps, *values, *proof),
            (true, [answer, steps, proof]) => (*answer, *steps, "", *proof),
            _ => {
                return Err(format!(
                    "the solver written in Vx gave an unexpected reply: {reply}"
                ))
            }
        };
        self.steps = steps
            .strip_prefix("(:steps ")
            .and_then(|s| s.strip_suffix(")\n"))
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("the solver written in Vx gave no steps: {steps}"))?;
        match answer {
            "sat\n" => query
                .check_values(values)
                .map(|()| kept("sat", values))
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
                    .map(|()| kept("unsat", steps))
                    .map_err(|e| {
                        format!(
                            "the solver written in Vx answered unsat, and its proof does not pass \
                         the check of vxc: {e:?}"
                        )
                    })
            }
            "unknown\n" => Ok(kept("unknown", "")),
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
    fn a_file_of_the_cache_gives_its_answer_for_its_own_key_only() {
        let key = "0123abcd\n(set-option :produce-proofs true)\n(push 1)\n(assert (= x 1))\n";
        let kept = Kept {
            answer: "sat".into(),
            certificate: "((x 1))\n".into(),
        };
        let text = cache_file(key, &kept);
        assert!(text.starts_with("vx-solver-answer 1\nsat\n"));
        assert_eq!(read_cache_file(&text, key), Some(kept.clone()));
        // Another key, a wrong length, an answer that is not one, or no header give nothing.
        assert_eq!(read_cache_file(&text, &key.replace("x 1", "x 2")), None);
        let longer = text.replacen(
            &format!("\n{}\n", key.len()),
            &format!("\n{}\n", key.len() + 1),
            1,
        );
        assert_eq!(read_cache_file(&longer, key), None);
        assert_eq!(
            read_cache_file(&text.replacen("\nsat\n", "\nmaybe\n", 1), key),
            None
        );
        assert_eq!(
            read_cache_file(&text["vx-solver-answer 1\n".len()..], key),
            None
        );
        let unknown = Kept {
            answer: "unknown".into(),
            certificate: String::new(),
        };
        assert_eq!(
            read_cache_file(&cache_file(key, &unknown), key),
            Some(unknown)
        );
    }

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
