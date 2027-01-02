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

/// Write a program and a host file that selects RISC-V.
fn write_riscv_program(dir: &Path) {
    std::fs::write(dir.join("hello.vx"), PROGRAM).unwrap();
    std::fs::write(
        dir.join("host_riscv64.vx"),
        "Topology Host {\n  arch: riscv64,\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}\n",
    )
    .unwrap();
}

/// A fake clang that records the link arguments it receives.
#[cfg(all(unix, not(target_arch = "riscv64")))]
fn write_fake_clang(dir: &Path) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;

    let clang_log = dir.join("clang-arguments");
    let fake_clang = dir.join("fake-clang");
    std::fs::write(
        &fake_clang,
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CLANG_ARGS_LOG\"\n",
    )
    .unwrap();
    let mut permissions = std::fs::metadata(&fake_clang).unwrap().permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(&fake_clang, permissions).unwrap();
    (fake_clang, clang_log)
}

/// The files a cross link reads for RISC-V, except for the dispatch library.
#[cfg(all(unix, not(target_arch = "riscv64")))]
struct CrossLinkInputs {
    sysroot: PathBuf,
    gcc_toolchain: PathBuf,
    runtime_dir: PathBuf,
    runtime_library: PathBuf,
    target_mlir_dir: PathBuf,
}

#[cfg(all(unix, not(target_arch = "riscv64")))]
fn write_cross_link_inputs(dir: &Path) -> CrossLinkInputs {
    let inputs = CrossLinkInputs {
        sysroot: dir.join("sysroot"),
        gcc_toolchain: dir.join("gcc"),
        runtime_dir: dir.join("runtime"),
        runtime_library: dir.join("runtime").join("libvx_std_core.so"),
        target_mlir_dir: dir.join("target_mlir"),
    };
    for path in [
        &inputs.sysroot,
        &inputs.gcc_toolchain,
        &inputs.runtime_dir,
        &inputs.target_mlir_dir,
    ] {
        std::fs::create_dir(path).unwrap();
    }
    std::fs::write(&inputs.runtime_library, "").unwrap();
    for name in [
        "libmlir_c_runner_utils.so",
        "libmlir_runner_utils.so",
        "libmlir_float16_utils.so",
        "libvx_mlir_shims.so",
    ] {
        std::fs::write(inputs.target_mlir_dir.join(name), "").unwrap();
    }
    inputs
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
    write_riscv_program(&dir);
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

/// The compiler checks the cross GCC directory before it starts LLVM.
#[cfg(not(target_arch = "riscv64"))]
#[test]
fn a_missing_cross_gcc_toolchain_fails_before_compilation() {
    let dir = empty_dir("emit_exe_missing_cross_gcc");
    write_riscv_program(&dir);
    let sysroot = dir.join("sysroot");
    std::fs::create_dir(&sysroot).unwrap();
    let missing_translator = dir.join("missing-mlir-translate");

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
        .env("VX_SYSROOT", &sysroot)
        .env_remove("VX_GCC_TOOLCHAIN")
        .env("VX_RUNTIME_LIB_DIR", &dir)
        .env("MLIR_TRANSLATE_PATH", &missing_translator)
        .output()
        .expect("failed to run vxc");

    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(
        stderr.contains("VX_GCC_TOOLCHAIN"),
        "the error does not name the missing setting: {stderr}"
    );
    assert!(
        !stderr.contains("Failed to run"),
        "vxc started LLVM before it checked the GCC toolchain: {stderr}"
    );
    assert!(!built.status.success());
}

/// The compiler checks the target runtime directory before it starts LLVM.
#[cfg(not(target_arch = "riscv64"))]
#[test]
fn a_missing_cross_runtime_fails_before_compilation() {
    let dir = empty_dir("emit_exe_missing_cross_runtime");
    write_riscv_program(&dir);
    let sysroot = dir.join("sysroot");
    let gcc_toolchain = dir.join("gcc");
    std::fs::create_dir(&sysroot).unwrap();
    std::fs::create_dir(&gcc_toolchain).unwrap();
    let missing_translator = dir.join("missing-mlir-translate");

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
        .env("VX_SYSROOT", &sysroot)
        .env("VX_GCC_TOOLCHAIN", &gcc_toolchain)
        .env_remove("VX_RUNTIME_LIB_DIR")
        .env("MLIR_TRANSLATE_PATH", &missing_translator)
        .output()
        .expect("failed to run vxc");

    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(
        stderr.contains("VX_RUNTIME_LIB_DIR"),
        "the error does not name the missing setting: {stderr}"
    );
    assert!(
        !stderr.contains("Failed to run"),
        "vxc started LLVM before it checked the target runtime: {stderr}"
    );
    assert!(!built.status.success());
}

/// vxc passes RISC-V target options, including target dispatch and libffi, without host libraries.
#[cfg(all(unix, not(target_arch = "riscv64")))]
#[test]
fn a_riscv_link_passes_target_arguments_without_host_libraries() {
    let dir = empty_dir("emit_exe_riscv_cross_link");
    write_riscv_program(&dir);
    let inputs = write_cross_link_inputs(&dir);
    let target_dispatch = dir.join("libvx_target_dispatch.so");
    std::fs::write(&target_dispatch, "").unwrap();
    let (fake_clang, clang_log) = write_fake_clang(&dir);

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
        .env("CLANG_PATH", &fake_clang)
        .env("CLANG_ARGS_LOG", &clang_log)
        .env("VX_SYSROOT", &inputs.sysroot)
        .env("VX_GCC_TOOLCHAIN", &inputs.gcc_toolchain)
        .env("VX_RUNTIME_LIB_DIR", &inputs.runtime_dir)
        .env("VX_MLIR_RUNNER_LIB_DIR", &inputs.target_mlir_dir)
        .env("VX_DISPATCH_LIB", &target_dispatch)
        .output()
        .expect("failed to run vxc");
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );

    let args = std::fs::read_to_string(&clang_log)
        .expect("vxc did not call the fake clang")
        .lines()
        .map(str::to_string)
        .collect::<Vec<_>>();
    assert!(
        args.contains(&"--target=riscv64-unknown-linux-gnu".to_string()),
        "clang did not get the RISC-V target: {args:?}"
    );
    assert!(
        args.contains(&"-mabi=lp64d".to_string()),
        "clang did not get the target ABI: {args:?}"
    );
    assert!(
        args.contains(&"-fuse-ld=lld".to_string()),
        "clang did not select LLD: {args:?}"
    );
    assert!(
        args.windows(2).any(|pair| {
            pair[0] == "--sysroot" && pair[1] == inputs.sysroot.display().to_string()
        }),
        "clang did not get the sysroot: {args:?}"
    );
    assert!(
        args.contains(&format!(
            "--gcc-toolchain={}",
            inputs.gcc_toolchain.display()
        )),
        "clang did not get the GCC toolchain: {args:?}"
    );
    assert!(
        args.contains(&inputs.runtime_library.to_string_lossy().into_owned()),
        "clang did not get the target runtime: {args:?}"
    );
    for name in [
        "libmlir_c_runner_utils",
        "libmlir_runner_utils",
        "libvx_mlir_shims",
    ] {
        let target = inputs
            .target_mlir_dir
            .join(format!("{name}.so"))
            .to_string_lossy()
            .into_owned();
        let matching: Vec<_> = args.iter().filter(|arg| arg.contains(name)).collect();
        assert_eq!(
            matching,
            vec![&target],
            "clang did not get exactly the target MLIR input '{name}': {args:?}"
        );
    }
    let target_dispatch_arg = target_dispatch.to_string_lossy().into_owned();
    let matching: Vec<_> = args
        .iter()
        .filter(|arg| arg.contains("libvx_target_dispatch.so"))
        .collect();
    assert_eq!(
        matching,
        vec![&target_dispatch_arg],
        "clang did not get exactly the target dispatch library: {args:?}"
    );
    assert!(
        args.contains(&"-lffi".to_string()),
        "clang did not link target libffi for the dispatch backend: {args:?}"
    );
    assert!(
        args.contains(&"-Wl,--as-needed".to_string())
            && args.contains(&"-Wl,--no-as-needed".to_string()),
        "clang did not keep an unused target dispatch backend out of the link: {args:?}"
    );
    assert!(
        args.contains(&"-Wl,--export-dynamic-symbol=_vx_ciface_*".to_string()),
        "clang did not export the outlined kernels for the target Linux loader: {args:?}"
    );
    assert!(
        args.iter()
            .any(|arg| arg.starts_with("-Wl,--version-script=")),
        "clang did not get the kernel export version script: {args:?}"
    );
    assert!(
        !args.iter().any(|arg| arg.contains("libmlir_float16_utils")),
        "clang got the float16 library, which the target loader finds at run time: {args:?}"
    );
    assert!(
        !args.iter().any(|arg| arg.contains("-Wl,-rpath")),
        "clang got a host rpath: {args:?}"
    );
}

/// Without VX_DISPATCH_LIB, a RISC-V link must not fall back to the compiler's host dispatch
/// library or link host libffi.
#[cfg(all(unix, not(target_arch = "riscv64")))]
#[test]
fn a_riscv_link_without_a_dispatch_library_omits_dispatch_and_libffi() {
    let dir = empty_dir("emit_exe_riscv_cross_link_no_dispatch");
    write_riscv_program(&dir);
    let inputs = write_cross_link_inputs(&dir);
    let (fake_clang, clang_log) = write_fake_clang(&dir);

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
        .env("CLANG_PATH", &fake_clang)
        .env("CLANG_ARGS_LOG", &clang_log)
        .env("VX_SYSROOT", &inputs.sysroot)
        .env("VX_GCC_TOOLCHAIN", &inputs.gcc_toolchain)
        .env("VX_RUNTIME_LIB_DIR", &inputs.runtime_dir)
        .env("VX_MLIR_RUNNER_LIB_DIR", &inputs.target_mlir_dir)
        .env_remove("VX_DISPATCH_LIB")
        .output()
        .expect("failed to run vxc");
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );

    let args = std::fs::read_to_string(&clang_log)
        .expect("vxc did not call the fake clang")
        .lines()
        .map(str::to_string)
        .collect::<Vec<_>>();
    assert!(
        !args.iter().any(|arg| {
            Path::new(arg)
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains("dispatch"))
        }),
        "clang got a host dispatch library: {args:?}"
    );
    assert!(
        !args.iter().any(|arg| arg == "-lffi"),
        "clang linked libffi without a dispatch library: {args:?}"
    );
}

/// A VX_DISPATCH_LIB that names no file is an error, not a quiet fallback to the host library.
#[cfg(all(unix, not(target_arch = "riscv64")))]
#[test]
fn a_missing_target_dispatch_library_is_refused_before_clang() {
    let dir = empty_dir("emit_exe_riscv_missing_dispatch");
    write_riscv_program(&dir);
    let inputs = write_cross_link_inputs(&dir);
    let (fake_clang, clang_log) = write_fake_clang(&dir);
    let missing_dispatch = dir.join("missing-dispatch.so");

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
        .env("CLANG_PATH", &fake_clang)
        .env("CLANG_ARGS_LOG", &clang_log)
        .env("VX_SYSROOT", &inputs.sysroot)
        .env("VX_GCC_TOOLCHAIN", &inputs.gcc_toolchain)
        .env("VX_RUNTIME_LIB_DIR", &inputs.runtime_dir)
        .env("VX_MLIR_RUNNER_LIB_DIR", &inputs.target_mlir_dir)
        .env("VX_DISPATCH_LIB", &missing_dispatch)
        .output()
        .expect("failed to run vxc");
    assert!(
        !built.status.success(),
        "vxc linked with a missing target dispatch library"
    );
    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(
        stderr.contains("VX_DISPATCH_LIB") && stderr.contains("missing-dispatch.so"),
        "the error does not name the missing dispatch library: {stderr}"
    );
    assert!(
        !clang_log.exists(),
        "vxc called clang with a missing target dispatch library"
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
