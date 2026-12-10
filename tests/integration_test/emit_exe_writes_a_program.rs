//===- emit_exe_writes_a_program.rs - Vx Compiler ---------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `vxc --action emit-exe` writes a program that runs without vxc. Before it, a user could only
// run a program with `vxc` (run-jit), or write an object file and find the libraries to link
// by hand.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

/// A program that writes to both streams and returns 3.
const PROGRAM: &str = "fn main() -> i32 {
  println!(\"{}\", 42);
  eprintln!(\"to stderr\");
  return 3;
}
";

/// A new, empty directory for one test.
fn empty_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run `vxc --action emit-exe` on `sources` with `args`, in `dir`.
fn emit_exe(dir: &Path, sources: &[&str], args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(dir)
        .args(["--action", "emit-exe"])
        .args(sources)
        .args(args)
        .output()
        .expect("failed to run vxc")
}

/// Check that vxc refused to build, said to use `-o`, and left each source as it was.
fn assert_refused_and_sources_kept(dir: &Path, built: &std::process::Output, sources: &[&str]) {
    assert!(!built.status.success(), "vxc wrote a program over a source");
    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(
        stderr.contains("would replace the input") && stderr.contains("-o"),
        "the error does not say to use -o: {stderr}"
    );
    for source in sources {
        assert_eq!(
            std::fs::read_to_string(dir.join(source)).unwrap(),
            PROGRAM,
            "vxc changed the source '{source}'"
        );
    }
}

/// The program runs without vxc. Its streams and its exit code are its own: run-jit adds
/// `[JIT]` lines to stdout and exits with 1 for any code that is not 0.
#[test]
fn the_program_keeps_its_output_and_its_exit_code() {
    let dir = empty_dir("emit_exe_output_and_exit_code");
    std::fs::write(dir.join("exit_three.vx"), PROGRAM).unwrap();
    let built = emit_exe(&dir, &["exit_three.vx"], &["-o", "exit_three_program"]);
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    // vxc runs nothing, so it prints no `[JIT]` progress lines.
    assert_eq!(String::from_utf8_lossy(&built.stdout), "");

    // Run it from another directory, so it does not depend on where it was built.
    let ran = Command::new(dir.join("exit_three_program"))
        .current_dir(std::env::temp_dir())
        .output()
        .expect("the program did not start");
    assert_eq!(String::from_utf8_lossy(&ran.stdout), "42\n");
    assert_eq!(String::from_utf8_lossy(&ran.stderr), "to stderr\n");
    assert_eq!(ran.status.code(), Some(3));
}

/// Cross-linking must name a sysroot instead of falling back to host link inputs.
#[test]
fn a_foreign_host_requires_cross_link_configuration() {
    let dir = empty_dir("emit_exe_foreign_host");
    std::fs::write(dir.join("hello.vx"), PROGRAM).unwrap();
    std::fs::write(
        dir.join("host_riscv64.vx"),
        "Topology Host {\n  arch: riscv64,\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}\n",
    )
    .unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(&dir)
        .args([
            "--action",
            "emit-exe",
            "hello.vx",
            "--host",
            "host_riscv64.vx",
            "-o",
            "hello",
        ])
        .env_remove("VX_SYSROOT")
        .output()
        .expect("failed to run vxc");
    assert!(
        !built.status.success(),
        "emit-exe cross-linked without a sysroot"
    );
    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(
        stderr.contains("VX_SYSROOT is not set"),
        "the cross-link error does not explain what's missing: {stderr}"
    );
    assert!(
        !dir.join("hello").exists(),
        "emit-exe left a program behind"
    );
}

/// A host file for this Linux machine keeps `emit-exe` on the native link path.
#[cfg(target_os = "linux")]
#[test]
fn a_host_file_for_this_machine_links_and_runs() {
    let dir = empty_dir("emit_exe_native_host_file");
    std::fs::write(dir.join("hello.vx"), PROGRAM).unwrap();
    std::fs::write(
        dir.join("host.vx"),
        format!(
            "Topology Host {{\n  arch: {},\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}}\n",
            std::env::consts::ARCH
        ),
    )
    .unwrap();

    let built = emit_exe(&dir, &["hello.vx"], &["--host", "host.vx", "-o", "hello"]);
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );

    let ran = Command::new(dir.join("hello"))
        .output()
        .expect("the program did not start");
    assert_eq!(ran.status.code(), Some(3));
}

/// A host file for this machine with a CPU that `llc` does not know is refused. The refusal
/// shows that `emit-exe` builds for the machine the host file declares.
#[cfg(target_os = "linux")]
#[test]
fn a_host_for_this_machine_with_an_unknown_cpu_is_refused() {
    let dir = empty_dir("emit_exe_unknown_cpu");
    std::fs::write(dir.join("hello.vx"), PROGRAM).unwrap();
    std::fs::write(
        dir.join("host.vx"),
        format!(
            "Topology Host {{\n  arch: {},\n  isa: not-a-cpu,\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}}\n",
            std::env::consts::ARCH
        ),
    )
    .unwrap();
    let built = emit_exe(&dir, &["hello.vx"], &["--host", "host.vx", "-o", "hello"]);
    assert!(!built.status.success(), "emit-exe ignored the declared CPU");
    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(
        stderr.contains("the host file names the CPU 'not-a-cpu'"),
        "the refusal does not name the CPU: {stderr}"
    );
}

/// Linux executables record the runtime SONAME, not its build path, in `DT_NEEDED`.
#[cfg(target_os = "linux")]
#[test]
fn the_program_needs_the_runtime_by_its_soname() {
    let dir = empty_dir("emit_exe_runtime_soname");
    std::fs::write(dir.join("hello.vx"), PROGRAM).unwrap();
    let built = emit_exe(&dir, &["hello.vx"], &["-o", "hello"]);
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );

    let readelf = Command::new("readelf")
        .args(["-d", "hello"])
        .current_dir(&dir)
        .output()
        .expect("readelf must be installed on Linux");
    assert!(
        readelf.status.success(),
        "readelf failed: {}",
        String::from_utf8_lossy(&readelf.stderr)
    );
    let dynamic = String::from_utf8_lossy(&readelf.stdout);
    assert!(
        dynamic
            .lines()
            .any(|line| line.contains("(NEEDED)") && line.contains("[libvx_std_core.so]")),
        "DT_NEEDED does not name the runtime SONAME:\n{dynamic}"
    );
}

/// Without `-o`, the program gets the name of its source without the extension.
#[test]
fn without_minus_o_the_program_is_named_after_its_source() {
    let dir = empty_dir("emit_exe_default_name");
    std::fs::write(dir.join("hello.vx"), PROGRAM).unwrap();
    let built = emit_exe(&dir, &["hello.vx"], &[]);
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = Command::new(dir.join("hello"))
        .output()
        .expect("vxc did not write 'hello'");
    assert_eq!(ran.status.code(), Some(3));
}

/// A source with no extension would give its own name to the program, and the program would
/// replace the source. vxc refuses, and the source stays as it was.
#[test]
fn a_source_with_no_extension_needs_minus_o() {
    let dir = empty_dir("emit_exe_source_with_no_extension");
    std::fs::write(dir.join("prog"), PROGRAM).unwrap();
    let built = emit_exe(&dir, &["prog"], &[]);
    assert_refused_and_sources_kept(&dir, &built, &["prog"]);
}

/// `-o ./prog` names the source `prog` by another path. vxc refuses.
#[test]
fn minus_o_that_names_the_source_is_refused() {
    let dir = empty_dir("emit_exe_minus_o_names_the_source");
    std::fs::write(dir.join("prog.vx"), PROGRAM).unwrap();
    let built = emit_exe(&dir, &["prog.vx"], &["-o", "./prog.vx"]);
    assert_refused_and_sources_kept(&dir, &built, &["prog.vx"]);
}

/// With two inputs and `-o .`, the program of `prog` would be `./prog`, the source itself. vxc
/// refuses before it builds either program.
#[test]
fn two_inputs_and_minus_o_dot_keep_a_source_with_no_extension() {
    let dir = empty_dir("emit_exe_two_inputs_and_minus_o_dot");
    std::fs::write(dir.join("prog"), PROGRAM).unwrap();
    std::fs::write(dir.join("other.vx"), PROGRAM).unwrap();
    let built = emit_exe(&dir, &["prog", "other.vx"], &["-o", "."]);
    assert_refused_and_sources_kept(&dir, &built, &["prog", "other.vx"]);
    assert!(!dir.join("other").exists(), "vxc built the other program");
}
