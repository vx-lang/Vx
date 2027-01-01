//===- solver_library_uses_no_avx_512.rs -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A release ships libvx_solver.so, and vxc runs it on the machine that installs the release. So
// scripts/build_solver_library.sh builds it for the CPU x86-64-v3, not for each instruction of the
// machine that builds it. A library with an AVX-512 instruction stops vxc with "Illegal
// instruction" on a CPU without AVX-512.
//
// Each AVX-512 instruction starts with the byte 0x62 after its prefixes, or uses a mask register
// from %k0 to %k7. On a machine without AVX-512, a library built for that machine passes too.
//
// Linux x86-64 only.
//
//===----------------------------------------------------------------------===//

use std::path::PathBuf;
use std::process::Command;

/// Whether the instruction with these bytes and this text is an AVX-512 instruction.
fn is_avx_512(bytes: &str, text: &str) -> bool {
    // The prefixes that can come before 0x62: a segment and the address size.
    const PREFIXES: [&str; 7] = ["26", "2e", "36", "3e", "64", "65", "67"];
    let first = bytes.split_whitespace().find(|b| !PREFIXES.contains(b));
    first == Some("62") || (0..8).any(|k| text.contains(&format!("%k{k}")))
}

#[test]
fn the_solver_library_uses_no_avx_512_instruction() -> Result<(), String> {
    let vxc = PathBuf::from(env!("CARGO_BIN_EXE_vxc"));
    let library = vxc.parent().unwrap().join("libvx_solver.so");
    if !library.exists() {
        return Err(format!(
            "{} is missing. Build it with: scripts/build_solver_library.sh {}",
            library.display(),
            vxc.display()
        ));
    }
    let output = Command::new("llvm-objdump")
        .arg("-d")
        .arg(&library)
        .output()
        .map_err(|e| {
            format!(
                "cannot run llvm-objdump ({e}), so {} was not checked",
                library.display()
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "llvm-objdump could not read {}: {}",
            library.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    // A function starts with a line such as `0000000000036300 <read$Handle>:`, and an instruction
    // line is `   36300: f3 4c 0f bc fd   \ttzcntq\t%r15, %rbp`.
    let text = String::from_utf8_lossy(&output.stdout);
    let mut function = "";
    let mut instructions = 0;
    let mut found = Vec::new();
    for line in text.lines() {
        if let Some(name) = line.strip_suffix(">:").and_then(|l| l.split_once(" <")) {
            function = name.1;
            continue;
        }
        let Some((_, rest)) = line.split_once(':') else {
            continue;
        };
        let Some((bytes, asm)) = rest.split_once('\t') else {
            continue;
        };
        // The line `libvx_solver.so:\tfile format elf64-x86-64` has no bytes.
        if bytes.trim().is_empty() {
            continue;
        }
        instructions += 1;
        if is_avx_512(bytes, asm) {
            found.push(format!("{function}: {}", asm.replace('\t', " ")));
        }
    }
    if instructions == 0 {
        return Err(format!(
            "llvm-objdump showed no instructions in {}",
            library.display()
        ));
    }
    if !found.is_empty() {
        return Err(format!(
            "{} has {} AVX-512 instructions, so vxc stops on a CPU without AVX-512. The first \
             ones:\n{}",
            library.display(),
            found.len(),
            found[..found.len().min(10)].join("\n")
        ));
    }
    Ok(())
}
