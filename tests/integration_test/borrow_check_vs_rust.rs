//===- borrow_check_vs_rust.rs - Vx Compiler -------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each pair in tests/borrow_check_vs_rust/ is one program written in Rust and in Vx. The header
// of the `.vx` file records what rustc and vxc give for it. This test checks both compilers
// against that record. When the two results do not agree under the map of error codes, the
// header must say why in a `DIFFERS:` line. tests/borrow_check_vs_rust/README.md has the format.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

/// The Vx codes that mean the same rule as each borrow error of Rust.
const CODE_MAP: &[(&str, &[&str])] = &[
    ("E0382", &["E4001"]),
    ("E0503", &["E4002", "E4004"]),
    ("E0502", &["E4002", "E4003", "E4004"]),
    ("E0499", &["E4004"]),
    ("E0597", &["E4005"]),
    ("E0515", &["E4005"]),
    ("E0373", &["E4005"]),
    ("E0594", &["E4006"]),
    ("E0596", &["E4006", "E4010"]),
    ("E0505", &["E4007"]),
    ("E0507", &["E4008"]),
    ("E0506", &["E4002", "E4009"]),
    ("E0384", &["E4010"]),
];

/// What a compiler gave: `None` when it accepted the program, else the error codes it printed.
type Outcome = Option<Vec<String>>;

/// The codes `E` followed by four digits in `text`, after `prefix` (`error[` or `Error[`).
fn codes_after(text: &str, prefix: &str) -> Vec<String> {
    let mut found = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            let code: String = rest.chars().take(5).collect();
            if code.len() == 5
                && code.starts_with('E')
                && code[1..].chars().all(|c| c.is_ascii_digit())
            {
                found.push(code);
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

/// The codes that a header value such as `E0502, E0499` names.
fn header_codes(value: &str) -> Vec<String> {
    value
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn run_rustc(rs: &Path, out_dir: &Path) -> Result<Outcome, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let out = Command::new(&rustc)
        .args([
            "--edition",
            "2021",
            "--crate-type",
            "lib",
            "--emit=metadata",
            "-A",
            "warnings",
            "--out-dir",
        ])
        .arg(out_dir)
        .arg(rs)
        .output()
        .map_err(|e| format!("cannot run `{rustc}`: {e}"))?;
    let _ = std::fs::remove_dir_all(out_dir);
    if out.status.success() {
        return Ok(None);
    }
    let codes = codes_after(&String::from_utf8_lossy(&out.stderr), "error[");
    if codes.is_empty() {
        return Err(format!(
            "rustc refused it with no error code:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(Some(codes))
}

fn run_vxc(vx: &Path) -> Result<Outcome, String> {
    let out = super::time_limit::vxc()
        .arg(vx)
        .args(["--action", "print-ast"])
        .output()
        .map_err(|e| format!("cannot run vxc: {e}"))?;
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let codes = codes_after(&log, "Error[");
    if out.status.success() && codes.is_empty() {
        return Ok(None);
    }
    if codes.is_empty() {
        let first = log
            .lines()
            .find(|l| !l.starts_with('['))
            .unwrap_or("(no output)");
        return Err(format!("vxc refused it with no error code: {first}"));
    }
    Ok(Some(codes))
}

/// Whether `got` is what the header value `want` records.
fn matches(want: &str, got: &Outcome) -> bool {
    match got {
        None => want == "accepts",
        Some(codes) => {
            want != "accepts"
                && header_codes(want)
                    .iter()
                    .all(|c| codes.iter().any(|g| g == c))
        }
    }
}

/// Whether the two header values agree under `CODE_MAP`.
fn agree(rust: &str, vx: &str) -> bool {
    match (rust == "accepts", vx == "accepts") {
        (true, true) => true,
        (false, false) => {
            let vx_codes = header_codes(vx);
            header_codes(rust).iter().any(|r| {
                CODE_MAP
                    .iter()
                    .filter(|(rc, _)| rc == r)
                    .any(|(_, vcs)| vcs.iter().any(|v| vx_codes.iter().any(|c| c == v)))
            })
        }
        _ => false,
    }
}

fn header_field(vx_text: &str, key: &str) -> Option<String> {
    vx_text
        .lines()
        .take_while(|l| l.starts_with("//"))
        .find_map(|l| {
            l.trim_start_matches('/')
                .trim()
                .strip_prefix(key)
                .map(|v| v.trim().to_string())
        })
}

/// The problems of one pair, empty when it matches its header.
fn check_pair(dir: &Path, name: &str, scratch: &Path) -> Vec<String> {
    let vx = dir.join(format!("{name}.vx"));
    let rs = dir.join(format!("{name}.rs"));
    let mut problems = Vec::new();
    if !rs.exists() {
        return vec![format!("{name}.rs is missing")];
    }
    let text = std::fs::read_to_string(&vx).expect("read the .vx file");
    let (Some(want_rust), Some(want_vx)) =
        (header_field(&text, "RUST:"), header_field(&text, "VX:"))
    else {
        return vec!["the header needs a `// RUST:` line and a `// VX:` line".to_string()];
    };
    let differs = header_field(&text, "DIFFERS:").is_some();

    for (key, want, got) in [
        ("RUST", &want_rust, run_rustc(&rs, scratch)),
        ("VX", &want_vx, run_vxc(&vx)),
    ] {
        match got {
            Err(e) => problems.push(format!("{key}: {e}")),
            Ok(got) if !matches(want, &got) => problems.push(format!(
                "{key} says `{want}`, but the compiler gave {}",
                match &got {
                    None => "no error".to_string(),
                    Some(codes) => codes.join(", "),
                }
            )),
            Ok(_) => {}
        }
    }
    match (agree(&want_rust, &want_vx), differs) {
        (false, false) => problems.push(
            "the two results do not agree, and the header has no `// DIFFERS:` line".to_string(),
        ),
        (true, true) => {
            problems.push("the two results agree, so remove the `// DIFFERS:` line".to_string())
        }
        _ => {}
    }
    problems
}

/// The names, without the extension, of the files in `dir` that end in `.ext`, sorted.
fn file_stems(dir: &Path, ext: &str) -> Vec<String> {
    let mut stems: Vec<String> = std::fs::read_dir(dir)
        .expect("tests/borrow_check_vs_rust is missing")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == ext))
        .filter_map(|p| Some(p.file_stem()?.to_string_lossy().into_owned()))
        .collect();
    stems.sort();
    stems
}

#[test]
fn each_pair_gives_what_its_header_records() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("tests/borrow_check_vs_rust");
    let names = file_stems(&dir, "vx");
    assert!(
        names.len() >= 19,
        "expected the pairs, found {}",
        names.len()
    );

    let mut wrong: Vec<String> = file_stems(&dir, "rs")
        .into_iter()
        .filter(|stem| !names.contains(stem))
        .map(|stem| format!("  {stem}: {stem}.vx is missing"))
        .collect();

    // Leave two cores idle, as the rest of the suite does.
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2))
        .unwrap_or(1)
        .max(1);
    let scratch =
        std::env::temp_dir().join(format!("vx_borrow_check_vs_rust_{}", std::process::id()));
    let chunk = names.len().div_ceil(workers);
    let results: Vec<(String, Vec<String>)> = std::thread::scope(|s| {
        let handles: Vec<_> = names
            .chunks(chunk)
            .enumerate()
            .map(|(k, part)| {
                let dir = &dir;
                let scratch = scratch.join(k.to_string());
                s.spawn(move || {
                    part.iter()
                        .map(|name| (name.clone(), check_pair(dir, name, &scratch)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a checking thread panicked"))
            .collect()
    });
    let _ = std::fs::remove_dir_all(&scratch);

    for (name, problems) in results {
        for p in problems {
            wrong.push(format!("  {name}: {p}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "pairs in tests/borrow_check_vs_rust do not match their headers:\n{}",
        wrong.join("\n")
    );
}
