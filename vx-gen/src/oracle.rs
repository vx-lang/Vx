//! Runs `vxc` on a program and decides whether the result is a bug.
//!
//! The oracles of this version:
//! - valid: `vxc --action audit` must accept the program, because the generator makes only
//!   valid programs.
//! - crash: no command may panic, die from a signal or run out of time.
//! - codegen: `vxc --run` (the flat code generator) and `vxc --run --legacy-codegen` (the AST
//!   code generator) must print the same output and exit with the same code.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The result of one `vxc` command.
pub struct Run {
    /// None when a signal stopped `vxc`, or when it ran out of time.
    pub exit: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
}

/// A result that the oracles count as a bug.
#[derive(Clone, Debug)]
pub struct Finding {
    pub oracle: &'static str,
    /// Two findings with the same key most likely have the same cause.
    pub key: String,
    /// The command that showed the bug, with `p.vx` as the program.
    pub command: String,
    /// The output of that command.
    pub output: String,
    /// Every error code in that output. A shrunk program must not give a code that is not here,
    /// or the shrinking may have made the program invalid.
    pub codes: std::collections::BTreeSet<String>,
}

/// What the oracles found for one program.
pub struct Outcome {
    /// True when `vxc --action audit` accepted the program.
    pub valid: bool,
    /// When the flat code generator declined the program, the reason key that `vxc` printed.
    /// The codegen oracle then compared the AST code generator with itself.
    pub declined: Option<String>,
    pub finding: Option<Finding>,
}

#[derive(Clone)]
pub struct Oracles {
    pub vxc: PathBuf,
    /// Also run the codegen oracle. It costs about six times as much as the check alone.
    pub codegen: bool,
    pub timeout: Duration,
}

impl Oracles {
    /// Writes `src` to `dir/p.vx` and runs the oracles on it.
    pub fn check(&self, src: &str, dir: &Path) -> Outcome {
        std::fs::create_dir_all(dir).expect("cannot create the work folder");
        let file = dir.join("p.vx");
        std::fs::write(&file, src).expect("cannot write the program");

        let audit_args = ["--action", "audit"];
        let audit = self.run(&file, &audit_args);
        if let Some(f) = crash(&audit, &audit_args) {
            return Outcome::failed(f);
        }
        if audit.exit != Some(0) {
            let f = Finding::new(
                "valid",
                format!("valid {}", first_error(&audit)),
                command(&audit_args),
                audit.stdout + &audit.stderr,
            );
            return Outcome::failed(f);
        }
        if !self.codegen {
            return Outcome {
                valid: true,
                declined: None,
                finding: None,
            };
        }

        let flat_args = ["--run"];
        let ast_args = ["--run", "--legacy-codegen"];
        let flat = self.run(&file, &flat_args);
        let declined = decline_key(&flat.stderr);
        let finding = crash(&flat, &flat_args)
            .or_else(|| {
                let ast = self.run(&file, &ast_args);
                crash(&ast, &ast_args).or_else(|| compare(&flat, &ast))
            })
            .map(|mut f| {
                if f.oracle == "codegen" {
                    if let Some(d) = &declined {
                        f.key = format!("{} (flat declined: {d})", f.key);
                    }
                }
                f
            });
        Outcome {
            valid: true,
            declined,
            finding,
        }
    }

    fn run(&self, file: &Path, args: &[&str]) -> Run {
        let mut child = Command::new(&self.vxc)
            .arg(file.file_name().expect("the program has a file name"))
            .args(args)
            .current_dir(file.parent().expect("the program is in a folder"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("cannot start {}: {e}", self.vxc.display()));
        // Read both pipes in threads, so a full pipe never blocks vxc.
        let mut out_pipe = child.stdout.take().expect("stdout is piped");
        let mut err_pipe = child.stderr.take().expect("stderr is piped");
        let out_reader = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = out_pipe.read_to_string(&mut s);
            s
        });
        let err_reader = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = err_pipe.read_to_string(&mut s);
            s
        });
        let start = Instant::now();
        let mut timed_out = false;
        let status = loop {
            if let Some(status) = child.try_wait().expect("cannot wait for vxc") {
                break Some(status);
            }
            if start.elapsed() > self.timeout {
                let _ = child.kill();
                let _ = child.wait();
                timed_out = true;
                break None;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        Run {
            exit: status.and_then(|s| s.code()),
            timed_out,
            stdout: out_reader.join().unwrap_or_default(),
            stderr: err_reader.join().unwrap_or_default(),
        }
    }
}

impl Finding {
    pub fn new(oracle: &'static str, key: String, command: String, output: String) -> Self {
        let codes = output
            .lines()
            .filter_map(|l| l.strip_prefix("Error["))
            .filter_map(|r| r.split_once(']'))
            .map(|(c, _)| c.to_string())
            .collect();
        Finding {
            oracle,
            key,
            command,
            output,
            codes,
        }
    }

    /// Whether `other` is the same finding as this one, with no error code that this one did not
    /// have. The shrinker accepts a smaller program only then.
    pub fn same_as(&self, other: &Finding) -> bool {
        self.key == other.key && other.codes.is_subset(&self.codes)
    }
}

impl Outcome {
    pub fn failed(f: Finding) -> Self {
        Outcome {
            valid: false,
            declined: None,
            finding: Some(f),
        }
    }
}

fn command(args: &[&str]) -> String {
    format!("vxc p.vx {}", args.join(" "))
}

/// A panic, a signal or a timeout.
fn crash(run: &Run, args: &[&str]) -> Option<Finding> {
    let text = format!("{}{}", run.stdout, run.stderr);
    let key = if run.timed_out {
        "timeout".to_string()
    } else if let Some(line) = text.lines().find(|l| l.contains("panicked at ")) {
        let site = line
            .split("panicked at ")
            .nth(1)
            .unwrap_or("")
            .trim_end_matches(':');
        format!("crash panic at {site}")
    } else if run.exit.is_none() {
        "crash signal".to_string()
    } else {
        return None;
    };
    Some(Finding::new(
        "crash",
        format!("{key} ({})", args.join(" ")),
        command(args),
        text,
    ))
}

/// The flat and the AST code generators must print the same output and exit the same way.
fn compare(flat: &Run, ast: &Run) -> Option<Finding> {
    let flat_out = program_output(&flat.stdout);
    let ast_out = program_output(&ast.stdout);
    if flat.exit == ast.exit && flat_out == ast_out {
        if flat.exit == Some(0) {
            return None;
        }
        // Both failed in the same way, for example at link time.
        return Some(Finding::new(
            "run",
            format!("run {}", first_error_text(&flat.stderr)),
            command(&["--run"]),
            flat.stdout.clone() + &flat.stderr,
        ));
    }
    let key = if flat.exit != ast.exit {
        format!(
            "codegen exit codes differ (flat {:?}, AST {:?})",
            flat.exit, ast.exit
        )
    } else {
        "codegen outputs differ".to_string()
    };
    Some(Finding::new(
        "codegen",
        key,
        "vxc p.vx --run, and vxc p.vx --run --legacy-codegen".to_string(),
        format!(
            "flat code generator, exit {:?}:\n{}{}\nAST code generator, exit {:?}:\n{}{}",
            flat.exit, flat.stdout, flat.stderr, ast.exit, ast.stdout, ast.stderr
        ),
    ))
}

/// The output of the program itself, without the progress lines of `vxc`.
fn program_output(stdout: &str) -> String {
    stdout
        .lines()
        .filter(|l| !l.starts_with("[JIT]") && !l.starts_with("[flat-codegen]"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The reason key in `[flat-codegen] declined fn3: <reason> [<key>]`.
fn decline_key(stderr: &str) -> Option<String> {
    let line = stderr
        .lines()
        .find(|l| l.starts_with("[flat-codegen] declined"))?;
    let key = line.rsplit_once('[').map(|(_, k)| k.trim_end_matches(']'));
    Some(key.unwrap_or("unknown").to_string())
}

/// The error code and the message of the first error, with numbers and names made general:
/// `E4001 Use of moved or consumed linear variable: v#`.
pub fn first_error(run: &Run) -> String {
    let text = format!("{}{}", run.stdout, run.stderr);
    let Some(line) = text.lines().find(|l| l.starts_with("Error")) else {
        return format!("no error line: {}", first_error_text(&text));
    };
    let code = line
        .strip_prefix("Error[")
        .and_then(|r| r.split_once(']'))
        .map(|(c, _)| c.to_string())
        .unwrap_or_else(|| "no code".to_string());
    // The message follows "at p.vx:LINE:COL: ".
    let message = line.split_once(".vx:").map(|(_, r)| r).unwrap_or(line);
    let message = message.split_once(": ").map(|(_, m)| m).unwrap_or(message);
    format!("{code} {}", general(message))
}

/// The first line of `text` that is not a progress line, a warning or a warning's help.
fn first_error_text(text: &str) -> String {
    let line = text
        .lines()
        .find(|l| {
            !l.starts_with("[JIT]")
                && !l.starts_with("[flat-codegen]")
                && !l.starts_with("Warning")
                && !l.starts_with("  help:")
                && !l.trim().is_empty()
        })
        .unwrap_or("no output");
    general(line)
}

/// Replaces each run of digits with `#`, and the name `self` with `v#`, and keeps at most 120
/// characters.
fn general(s: &str) -> String {
    let s = &replace_word(s, "self", "v0");
    let mut out = String::new();
    let mut in_digits = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            if !in_digits {
                out.push('#');
            }
            in_digits = true;
        } else {
            out.push(ch);
            in_digits = false;
        }
    }
    // A method is named `S#::fn#` and a free function `fn#`: one cause, one key.
    let out = out.replace("S#::fn#", "fn#");
    out.chars().take(120).collect()
}

/// `s` with each whole word `word` replaced by `with`: not inside a longer name such as `itself`.
fn replace_word(s: &str, word: &str, with: &str) -> String {
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::new();
    let mut rest = s;
    while let Some(at) = rest.find(word) {
        let before = rest[..at].chars().next_back();
        let after = rest[at + word.len()..].chars().next();
        out.push_str(&rest[..at]);
        if before.is_some_and(is_name) || after.is_some_and(is_name) {
            out.push_str(word);
        } else {
            out.push_str(with);
        }
        rest = &rest[at + word.len()..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(exit: Option<i32>, stdout: &str, stderr: &str) -> Run {
        Run {
            exit,
            timed_out: false,
            stdout: stdout.to_string(),
            stderr: stderr.to_string(),
        }
    }

    #[test]
    fn first_error_keeps_the_code_and_makes_names_general() {
        let r = run(
            Some(1),
            "",
            "Error[E4001] at p.vx:21:19: Use of moved or consumed linear variable: v12\n",
        );
        assert_eq!(
            first_error(&r),
            "E4001 Use of moved or consumed linear variable: v#"
        );
    }

    #[test]
    fn first_error_without_a_code() {
        let r = run(Some(1), "", "Error at p.vx:19:4: `main` must return i32\n");
        assert_eq!(first_error(&r), "no code `main` must return i#");
    }

    #[test]
    fn a_panic_gives_its_site() {
        let r = run(
            Some(101),
            "",
            "thread 'main' panicked at src/hir/flatten.rs:120:9:\nboom\n",
        );
        let f = crash(&r, &["--run"]).unwrap();
        assert_eq!(f.key, "crash panic at src/hir/flatten.rs:120:9 (--run)");
    }

    #[test]
    fn a_run_failure_key_skips_warnings() {
        let text = "[JIT] Linking\nWarning[W1001] at p.vx:3:9: Unused variable 'v1'\n  help: prefix\nclang failed:\n";
        assert_eq!(first_error_text(text), "clang failed:");
    }

    #[test]
    fn self_is_written_as_a_variable_only_as_a_whole_word() {
        assert_eq!(general("moved variable: self"), "moved variable: v#");
        assert_eq!(general("it moves itself"), "it moves itself");
        assert_eq!(general("`S0::fn3` says"), "`fn#` says");
    }

    #[test]
    fn the_decline_key_is_the_last_bracket() {
        let s = "[flat-codegen] declined fn3: some reason [MethodCall]\n";
        assert_eq!(decline_key(s).as_deref(), Some("MethodCall"));
    }

    #[test]
    fn same_output_on_both_code_generators_is_not_a_finding() {
        let a = run(Some(0), "[JIT] Linking\n42", "");
        let b = run(
            Some(0),
            "42",
            "[flat-codegen] program outside the flat subset",
        );
        assert!(compare(&a, &b).is_none());
    }

    #[test]
    fn different_output_is_a_codegen_finding() {
        let a = run(Some(0), "42", "");
        let b = run(Some(0), "43", "");
        assert_eq!(compare(&a, &b).unwrap().oracle, "codegen");
    }
}
