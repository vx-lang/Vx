//===- jit.rs - Vx Compiler ------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the Just-In-Time (JIT) compilation and execution engine.
// It leverages the MLIR execution engine to compile lowered MLIR modules into
// machine code on the fly, enabling dynamic execution of Vx code without
// requiring a separate ahead-of-time compilation step.
//
//===----------------------------------------------------------------------===//
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::arch::TargetSpec;

/// The arch and the OS of a triple, as the comparison of a declared target with the
/// machine running vxc sees them.
///
/// `arm64` and `aarch64` name one machine, and an OS is what its spelling begins
/// with: `darwin` covers `darwin27` and `macosx`, `linux` covers `linux-gnu`.
fn triple_arch_and_os(triple: &str) -> (&str, &str) {
    let mut parts = triple.split('-');
    let arch = parts.next().unwrap_or("");
    let arch = if arch == "arm64" { "aarch64" } else { arch };
    // The OS is the third component, after the arch and the vendor.
    let os = parts.nth(1).unwrap_or("");
    let os = if os.starts_with("darwin") || os.starts_with("macosx") {
        "darwin"
    } else if os.starts_with("linux") {
        "linux"
    } else {
        os
    };
    (arch, os)
}

/// The command `VX_RUN_WITH` names, as words: its program, then its arguments.
///
/// `VX_RUN_WITH="qemu-riscv64 -L /usr/riscv64-linux-gnu"` runs a program through
/// QEMU's RISC-V user mode with the glibc sysroot of the cross toolchain. The
/// command runs the compiled program as its argument, so wrappers such as
/// `valgrind`, `env`, or a logger work the same way.
///
/// Split on whitespace, with no quoting and no shell words: a path with a space
/// names itself through a wrapper script. `None` when the variable is unset or
/// blank, which runs the program directly, as before.
fn parse_run_with(value: &str) -> Option<Vec<String>> {
    let words: Vec<String> = value.split_whitespace().map(str::to_string).collect();
    (!words.is_empty()).then_some(words)
}

fn run_with_command() -> Result<Option<Vec<String>>, String> {
    let Some(value) = std::env::var_os("VX_RUN_WITH") else {
        return Ok(None);
    };
    let value = value
        .into_string()
        .map_err(|value| format!("VX_RUN_WITH is not valid UTF-8: {value:?}"))?;
    Ok(parse_run_with(&value))
}

/// The target triple of the machine running the compiler, from `llvm-config --host-target`.
fn host_target_triple() -> Result<String, String> {
    let llvm_config_path =
        std::env::var("LLVM_CONFIG_PATH").unwrap_or_else(|_| "llvm-config".to_string());
    let out = Command::new(&llvm_config_path)
        .arg("--host-target")
        .output()
        .map_err(|e| format!("Failed to run {llvm_config_path}: {e}"))?;
    let triple = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !out.status.success() || triple.is_empty() {
        return Err(format!("{llvm_config_path} --host-target gave no triple"));
    }
    Ok(triple)
}

fn sysroot_for_target(target: Option<&TargetSpec>) -> Result<Option<std::path::PathBuf>, String> {
    let Some(spec) = target else {
        return Ok(None);
    };

    let native = host_target_triple()?;
    let target_machine = triple_arch_and_os(spec.triple);
    let native_machine = triple_arch_and_os(&native);

    if target_machine == native_machine {
        return Ok(None);
    }
    if target_machine.1 != "linux" {
        return Err(format!(
            "vxc can cross-link only for a Linux target, but the host file declares '{}'",
            spec.triple
        ));
    }

    let sysroot = std::env::var_os("VX_SYSROOT")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            format!(
                "the host file declares '{}', but VX_SYSROOT is not set",
                spec.triple
            )
        })?;

    if !sysroot.is_dir() {
        return Err(format!(
            "VX_SYSROOT '{}' is not a directory",
            sysroot.display()
        ));
    }

    Ok(Some(sysroot))
}

fn gcc_toolchain_for_target() -> Result<std::path::PathBuf, String> {
    let toolchain = std::env::var_os("VX_GCC_TOOLCHAIN")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            "cross-linking requires VX_GCC_TOOLCHAIN to point to the GCC cross-toolchain root"
                .to_string()
        })?;
    if !toolchain.is_dir() {
        return Err(format!(
            "VX_GCC_TOOLCHAIN '{}' is not a directory",
            toolchain.display()
        ));
    }
    Ok(toolchain)
}

struct CrossLinkConfig {
    sysroot: std::path::PathBuf,
    gcc_toolchain: std::path::PathBuf,
    runtime_library: std::path::PathBuf,
}

fn cross_link_config_for_target(
    target: Option<&TargetSpec>,
) -> Result<Option<CrossLinkConfig>, String> {
    let Some(sysroot) = sysroot_for_target(target)? else {
        return Ok(None);
    };

    let gcc_toolchain = gcc_toolchain_for_target()?;
    let runtime_library = std::path::PathBuf::from(target_runtime_library_path_for_link()?);
    Ok(Some(CrossLinkConfig {
        sysroot,
        gcc_toolchain,
        runtime_library,
    }))
}

/// The target and sysroot arguments for clang's link driver. The object already
/// carries its code-generation features; clang needs the triple and ABI to select
/// the target's startup files and libraries.
fn clang_target_link_args(
    target: Option<&TargetSpec>,
    sysroot: Option<&Path>,
    gcc_toolchain: Option<&Path>,
) -> Vec<std::ffi::OsString> {
    let mut args = Vec::new();
    if let Some(target) = target {
        args.push(format!("--target={}", target.triple).into());
        if let Some(abi) = target.abi {
            args.push(format!("-mabi={abi}").into());
        }
    }
    if let Some(sysroot) = sysroot {
        // The system linker may only support the compiler's native architecture.
        // LLD from the LLVM toolchain supports the target triple directly.
        args.push("-fuse-ld=lld".into());
        args.push("--sysroot".into());
        args.push(sysroot.as_os_str().to_os_string());
    }
    if let Some(gcc_toolchain) = gcc_toolchain {
        let mut arg = std::ffi::OsString::from("--gcc-toolchain=");
        arg.push(gcc_toolchain.as_os_str());
        args.push(arg);
    }
    args
}

/// The data layout that LLVM gives `triple`. `opt` prints it at the top of an empty module.
fn target_data_layout(opt_path: &str, triple: &str) -> Result<String, String> {
    let out = Command::new(opt_path)
        .arg(format!("-mtriple={triple}"))
        .args(["-passes=no-op-module", "-S"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("could not run '{opt_path}': {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "'{opt_path} -mtriple={triple}' failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|line| {
            line.strip_prefix("target datalayout = \"")?
                .strip_suffix('"')
        })
        .filter(|layout| !layout.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("'{opt_path} -mtriple={triple}' gave no data layout"))
}

/// The MLIR a compile starts from: text, or a module that the driver built already.
enum MlirInput<'a, 'c> {
    Text(&'a str),
    Module(&'c melior::Context, &'a mut melior::ir::Module<'c>),
}

/// The text of `input` with `llvm.target_triple` and `llvm.data_layout` set on its module.
/// A module is changed in place and printed once. Only text is parsed.
fn stamp_mlir_input(
    input: MlirInput<'_, '_>,
    triple: &str,
    data_layout: &str,
) -> Result<String, String> {
    match input {
        MlirInput::Text(mlir_src) => stamp_mlir_target(mlir_src, triple, data_layout),
        MlirInput::Module(context, module) => {
            set_module_target(context, module, triple, data_layout);
            module_text_with_locations(module)
        }
    }
}

/// `mlir_src` with `llvm.target_triple` and `llvm.data_layout` set on its module.
///
/// `mlir-translate` computes the size of a type from the module's data layout. Without one,
/// LLVM aligns an `i64` to 4 bytes, and `malloc` gets a size too small for x86-64.
fn stamp_mlir_target(mlir_src: &str, triple: &str, data_layout: &str) -> Result<String, String> {
    let registry = melior::dialect::DialectRegistry::new();
    melior::utility::register_all_dialects(&registry);
    let context = melior::Context::new();
    context.append_dialect_registry(&registry);
    context.load_all_available_dialects();
    crate::codegen::register_vx_dialect(&context);

    let errors = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = errors.clone();
    let handler = context.attach_diagnostic_handler(move |d| {
        seen.borrow_mut().push(format!("{}: {d}", d.location()));
        true
    });
    let parsed = melior::ir::Module::parse(&context, mlir_src);
    context.detach_diagnostic_handler(handler);
    let mut module = parsed.ok_or_else(|| {
        format!(
            "could not parse the MLIR module to set its target: {}",
            errors.borrow().join("\n")
        )
    })?;

    set_module_target(&context, &mut module, triple, data_layout);
    module_text_with_locations(&module)
}

/// Set `llvm.target_triple` and `llvm.data_layout` on `module`, in place of any it has.
fn set_module_target<'c>(
    context: &'c melior::Context,
    module: &mut melior::ir::Module<'c>,
    triple: &str,
    data_layout: &str,
) {
    use melior::ir::attribute::StringAttribute;
    use melior::ir::operation::OperationMutLike;

    let mut module_op = module.as_operation_mut();
    module_op.set_attribute(
        "llvm.target_triple",
        StringAttribute::new(context, triple).into(),
    );
    module_op.set_attribute(
        "llvm.data_layout",
        StringAttribute::new(context, data_layout).into(),
    );
}

/// The module as text with its source locations, so that `mlir-translate` can make DWARF.
fn module_text_with_locations(module: &melior::ir::Module) -> Result<String, String> {
    use melior::ir::operation::{OperationLike, OperationPrintingFlags};
    module
        .as_operation()
        .to_string_with_flags(OperationPrintingFlags::new().enable_debug_info(true, false))
        .map_err(|e| format!("could not print the MLIR module: {e}"))
}

/// Refuse to run a program for a machine this process cannot execute.
///
/// The arch and the OS both decide, as `triple_arch_and_os` reads them: an Apple
/// Silicon Mac and a declared aarch64 Linux host share an arch under two spellings,
/// but they name an OS the Mac does not run. `None` is the native path, which has
/// nothing to refuse.
fn refuse_foreign_execution(target: Option<&TargetSpec>) -> Result<(), String> {
    let Some(spec) = target else {
        return Ok(());
    };
    let native = host_target_triple()?;
    let (declared_arch, declared_os) = triple_arch_and_os(spec.triple);
    let (native_arch, native_os) = triple_arch_and_os(&native);
    if declared_arch == native_arch && declared_os == native_os {
        return Ok(());
    }
    Err(format!(
        "the host file declares a machine for '{}', but vxc runs on '{}'. Vx cannot \
         run a program for another machine yet: --run links an executable for the machine vxc \
         runs on. Use --action emit-exe to cross-link, then run the executable with the \
         target's loader or emulator. Name a host file that describes this machine, or omit --host.",
        spec.triple, native
    ))
}

/// Ask `llc` which CPUs it knows for `triple`, and refuse `cpu` if it is not one.
///
/// `llc` takes a CPU name as `-mcpu`, but a profile such as `rva23u64` is not a CPU.
/// Checking the list before the compile gives a clear error instead of `llc`'s
/// "not a recognized processor" warning and a later failure.
fn ensure_llc_knows_cpu(llc_path: &str, triple: &str, cpu: &str) -> Result<(), String> {
    let out = Command::new(llc_path)
        .arg(format!("-mtriple={triple}"))
        .arg("-mcpu=help")
        .output()
        .map_err(|e| format!("could not ask '{llc_path}' which CPUs it knows: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "'{llc_path} -mtriple={triple} -mcpu=help' failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut known: Vec<&str> = Vec::new();
    let mut in_cpu_section = false;
    for line in text.lines() {
        if line.starts_with("Available CPUs for this target:") {
            in_cpu_section = true;
            continue;
        }
        if line.starts_with("Available features for this target:") {
            break;
        }
        if !in_cpu_section {
            continue;
        }
        if let Some(name) = line.split_whitespace().next() {
            known.push(name);
        }
    }
    if known.contains(&cpu) {
        return Ok(());
    }
    let examples: Vec<String> = known
        .iter()
        .filter(|name| name.contains('-'))
        .take(3)
        .map(|name| format!("'{name}'"))
        .collect();
    let examples = if examples.is_empty() {
        String::new()
    } else {
        format!(" The CPUs it knows include {}.", examples.join(", "))
    };
    Err(format!(
        "the host file names the CPU '{cpu}', but llc does not know it for '{triple}'.{examples} \
         If '{cpu}' is a profile, write its extensions in `features:` instead."
    ))
}

/// The oldest macOS that an object needs, as `LC_BUILD_VERSION` writes it: the major version in
/// the high 16 bits, then the minor and the patch in 8 bits each. It is `MACOSX_DEPLOYMENT_TARGET`,
/// as for clang, or else the major and minor version of the running macOS, which clang links for.
fn macos_minimum_version() -> Option<u32> {
    let text = match std::env::var("MACOSX_DEPLOYMENT_TARGET") {
        Ok(v) if !v.is_empty() => v,
        _ => {
            let out = Command::new("sw_vers")
                .arg("-productVersion")
                .output()
                .ok()?;
            let full = String::from_utf8(out.stdout).ok()?;
            full.trim().split('.').take(2).collect::<Vec<_>>().join(".")
        }
    };
    let mut parts = text.split('.');
    let mut next = || -> Option<u32> { parts.next().map_or(Some(0), |p| p.parse().ok()) };
    let (major, minor, patch) = (next()?, next()?, next()?);
    (major <= 0xffff && minor <= 0xff && patch <= 0xff)
        .then_some((major << 16) | (minor << 8) | patch)
}

/// Sets the oldest macOS that the 64-bit Mach-O object in `bytes` needs, in each macOS
/// `LC_BUILD_VERSION`. Returns whether it found one.
fn set_build_version(bytes: &mut [u8], version: u32) -> bool {
    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const LC_BUILD_VERSION: u32 = 0x32;
    const PLATFORM_MACOS: u32 = 1;
    let word = |b: &[u8], at: usize| {
        b.get(at..at + 4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    if word(bytes, 0) != Some(MH_MAGIC_64) {
        return false;
    }
    let Some(count) = word(bytes, 16) else {
        return false;
    };
    let mut at = 32;
    let mut set = false;
    for _ in 0..count {
        let (Some(cmd), Some(size)) = (word(bytes, at), word(bytes, at + 4)) else {
            break;
        };
        if cmd == LC_BUILD_VERSION
            && word(bytes, at + 8) == Some(PLATFORM_MACOS)
            && bytes.len() >= at + 16
        {
            bytes[at + 12..at + 16].copy_from_slice(&version.to_le_bytes());
            set = true;
        }
        if size < 8 {
            break;
        }
        at += size as usize;
    }
    set
}

/// Sets the oldest macOS that the object at `path` needs. LLVM takes that version from the
/// kernel's, and on macOS 27 its `darwin27` gave macOS 28. Each link then warned that the object
/// was built for a newer macOS. Nothing changes on another host.
pub fn set_macos_minimum_version(path: &str) -> Result<(), String> {
    if !cfg!(target_os = "macos") {
        return Ok(());
    }
    let Some(version) = macos_minimum_version() else {
        return Ok(());
    };
    let mut bytes =
        std::fs::read(path).map_err(|e| format!("could not read the object '{path}': {e}"))?;
    if set_build_version(&mut bytes, version) {
        std::fs::write(path, bytes)
            .map_err(|e| format!("could not write the object '{path}': {e}"))?;
    }
    Ok(())
}

/// The `-mattr` that leaves off the x86 features with which LLVM converts to bf16 through
/// `vcvtneps2bf16`. That instruction reads a subnormal input as zero and flushes a subnormal
/// result to zero, and LLVM uses it even where a bf16 is only passed to a function. Without
/// them it rounds exactly, with integer operations. Nothing for another target.
pub(crate) fn no_bf16_convert(triple: &str) -> Option<String> {
    (triple.starts_with("x86_64") || triple.starts_with("i686"))
        .then(|| "-mattr=-avx512bf16,-avxneconvert".to_string())
}

/// The Enzyme plugin `opt` should load for this LLVM IR, given `ENZYME_LIB`. Only a program that
/// uses `grad`, `vjp` or `jvp` calls an `__enzyme_` function, so no other program loads the plugin.
fn enzyme_plugin_for(llvm_ir: &[u8], enzyme_lib: Option<String>) -> Result<Option<String>, String> {
    let needle = b"__enzyme_";
    if !llvm_ir.windows(needle.len()).any(|w| w == needle) {
        return Ok(None);
    }
    match enzyme_lib {
        Some(lib) if !lib.is_empty() => Ok(Some(lib)),
        _ => Err(
            "This program uses grad, vjp or jvp, which need the Enzyme plugin, and \
                  ENZYME_LIB is not set. Point ENZYME_LIB at an Enzyme built for LLVM 22, such \
                  as the one scripts/provision/build_enzyme.sh builds."
                .to_string(),
        ),
    }
}

/// The directory LLVM installs its runtime libraries in.
///
/// Resolved through PATH by default (config.local puts the intended LLVM first), matching how
/// build.rs locates the toolchain. Hardcoding a Homebrew prefix made this unusable on Linux.
pub fn llvm_libdir() -> Result<String, String> {
    let llvm_config_path =
        std::env::var("LLVM_CONFIG_PATH").unwrap_or_else(|_| "llvm-config".to_string());
    let out = Command::new(&llvm_config_path)
        .arg("--libdir")
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!(
                    "Compiler toolchain error: '{llvm_config_path}' was not found. Please ensure LLVM is installed and in your PATH, or set LLVM_CONFIG_PATH."
                )
            } else {
                format!("Failed to run {llvm_config_path}: {e}")
            }
        })?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The shared libraries a compiled program needs at load time: MLIR's two runner utils, the Vx
/// standard-library core, and the dispatch plugin.
///
/// One resolution shared by the JIT and by `--action emit-obj`. The object path used to build its
/// own list from BARE FILENAMES, which MLIR resolves against the process CWD, so it looked for
/// `libmlir_runner_utils` in the repo root and silently produced no object; and it looked for the
/// dispatch plugin under `target/jit/`, a directory the build never writes.
pub fn shared_library_paths() -> Result<Vec<String>, String> {
    let libdir = llvm_libdir()?;
    let mut libs = vec![
        format!(
            "{libdir}/libmlir_c_runner_utils{}",
            std::env::consts::DLL_SUFFIX
        ),
        format!(
            "{libdir}/libmlir_runner_utils{}",
            std::env::consts::DLL_SUFFIX
        ),
        runtime_library_path()?,
    ];
    let npu = dispatch_library_path();
    if !npu.is_empty() && std::path::Path::new(&npu).exists() {
        libs.push(npu);
    }
    // Supplies the plain `printMemrefBF16`/`printMemrefF16` MLIR exports only packed.
    let shims = mlir_shims_path();
    if !shims.is_empty() {
        libs.push(shims);
    }
    Ok(libs)
}

/// Where `libvx_mlir_shims` sits, most specific first: named outright, then an installed
/// toolchain's own copy next to the compiler, then the OUT_DIR of the build that produced this
/// binary.
///
/// That last one is an absolute path on the build machine. It is right in a source checkout and
/// meaningless anywhere else, so it used to be the only candidate an installed toolchain had:
/// the shims were never found, and half-precision memrefs printed nothing with no diagnostic
/// saying why.
///
/// An empty string means there are none. Not fatal -- only half-precision printing needs them.
pub fn mlir_shims_path() -> String {
    let file_name = format!(
        "{}vx_mlir_shims{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );

    if let Ok(named) = std::env::var("VX_MLIR_SHIMS") {
        if std::path::Path::new(&named).exists() {
            return named;
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            for relative in ["../lib", "."] {
                let path = bin_dir.join(relative).join(&file_name);
                if path.exists() {
                    return path.to_string_lossy().into_owned();
                }
            }
        }
    }

    let built = std::env!("VX_MLIR_SHIMS_PATH");
    if !built.is_empty() && std::path::Path::new(built).exists() {
        return built.to_string();
    }
    String::new()
}

/// The dispatch library that GPU programs link: `VX_DISPATCH_LIB`, else the toolchain's own copy
/// next to the compiler, else the one the build made in its OUT_DIR. The last one is a path on
/// the build machine, so a vxc copied to a GPU pod needs one of the first two. The path may not
/// exist, and the callers check that.
pub fn dispatch_library_path() -> String {
    dispatch_library_in(
        std::env::var("VX_DISPATCH_LIB").ok(),
        std::env::current_exe().ok().as_deref(),
        std::env!("NPU_SHARED_LIB_PATH"),
    )
}

fn dispatch_library_in(
    named: Option<String>,
    exe: Option<&std::path::Path>,
    built: &str,
) -> String {
    if let Some(named) = named {
        return named;
    }
    let file_name = std::path::Path::new(built).file_name();
    if let (Some(file_name), Some(bin_dir)) = (file_name, exe.and_then(|e| e.parent())) {
        for relative in ["../lib", "."] {
            let path = bin_dir.join(relative).join(file_name);
            if path.exists() {
                return path.to_string_lossy().into_owned();
            }
        }
    }
    built.to_string()
}

/// linker without it and clang reports a missing file with no hint of which build produces it.
pub fn runtime_library_path() -> Result<String, String> {
    let file_name = format!(
        "{}vx_std_core{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );

    // Three places, most specific first. The last one is the source checkout, which is where
    // this used to look and nowhere else -- a path relative to the process working directory,
    // so an installed compiler run from a user's own project could never find its own runtime.
    let mut tried = Vec::new();

    // 1. Named outright. The escape hatch for a layout neither of the others describes.
    if let Ok(dir) = std::env::var("VX_RUNTIME_LIB_DIR") {
        let path = std::path::PathBuf::from(dir).join(&file_name);
        if path.exists() {
            return Ok(path.to_string_lossy().into_owned());
        }
        tried.push(path);
    }

    // 2. Next to the compiler, as an installed toolchain lays it out: `bin/vxc` and
    // `lib/libvx_std_core.*` under one prefix. Found without any environment variable, so a
    // downloaded toolchain works on the first run.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            for relative in ["../lib", "."] {
                let path = bin_dir.join(relative).join(&file_name);
                if path.exists() {
                    return Ok(path.to_string_lossy().into_owned());
                }
                tried.push(path);
            }
        }
    }

    // 3. The cargo target directory of a source checkout, relative to the working directory.
    let profile_dir = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let current_dir = std::env::current_dir().map_err(|e| e.to_string())?;
    let path = current_dir
        .join("target")
        .join(profile_dir)
        .join(&file_name);
    if path.exists() {
        return Ok(path.to_string_lossy().into_owned());
    }
    tried.push(path);

    let looked = tried
        .iter()
        .map(|p| format!("  {}", p.display()))
        .collect::<Vec<_>>()
        .join("\n");
    Err(format!(
        "the Vx runtime library is missing. Looked in:\n{looked}\nIn a source checkout, build it \
         with `cargo build`, which now covers stdlib/rust_core. `cargo test` alone never produces \
         it. In an installed toolchain, the library belongs in `lib/` beside the compiler's \
         `bin/`, or point VX_RUNTIME_LIB_DIR at it."
    ))
}

/// A foreign executable must never fall back to the compiler host's Vx runtime.
/// Require callers to point at a runtime built for the selected target.
fn target_runtime_library_path_for_link() -> Result<String, String> {
    // Foreign links currently target Linux ELF even when vxc itself runs on a
    // host whose shared-library suffix differs.
    let file_name = "libvx_std_core.so";
    let dir = std::env::var_os("VX_RUNTIME_LIB_DIR")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            "cross-linking requires VX_RUNTIME_LIB_DIR to point to a directory containing a Vx runtime built for the target".to_string()
        })?;
    let path = dir.join(file_name);
    if !path.is_file() {
        return Err(format!(
            "target Vx runtime is missing: {} (build vx_std_core for the target and set VX_RUNTIME_LIB_DIR)",
            path.display()
        ));
    }
    Ok(path.to_string_lossy().into_owned())
}

/// The MLIR libraries for a foreign Linux executable come from the target toolchain,
/// not the compiler host. The Vx shim and MLIR shared libraries must use the same ABI.
fn foreign_mlir_link_inputs() -> Result<(Vec<String>, String), String> {
    let dir = std::env::var_os("VX_MLIR_RUNNER_LIB_DIR")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| {
            "cross-linking needs VX_MLIR_RUNNER_LIB_DIR with target MLIR libraries and libvx_mlir_shims.so".to_string()
        })?;
    foreign_mlir_link_inputs_from_dir(&dir)
}

fn foreign_mlir_link_inputs_from_dir(
    dir: &std::path::Path,
) -> Result<(Vec<String>, String), String> {
    if !dir.is_dir() {
        return Err(format!(
            "target MLIR runner library directory is missing: {}",
            dir.display()
        ));
    }

    let mut runner_paths = Vec::with_capacity(2);
    for name in ["libmlir_c_runner_utils.so", "libmlir_runner_utils.so"] {
        let path = dir.join(name);
        if !path.is_file() {
            return Err(format!(
                "target MLIR library is missing: {} (check VX_MLIR_RUNNER_LIB_DIR)",
                path.display()
            ));
        }
        runner_paths.push(path.to_string_lossy().into_owned());
    }

    // libmlir_runner_utils loads this library at runtime.
    let float16 = dir.join("libmlir_float16_utils.so");
    if !float16.is_file() {
        return Err(format!(
            "target MLIR library is missing: {} (check VX_MLIR_RUNNER_LIB_DIR)",
            float16.display()
        ));
    }

    let shims = dir.join("libvx_mlir_shims.so");
    if !shims.is_file() {
        return Err(format!(
            "target Vx MLIR shim is missing: {} (check VX_MLIR_RUNNER_LIB_DIR)",
            shims.display()
        ));
    }

    Ok((runner_paths, shims.to_string_lossy().into_owned()))
}

fn run_cmd(mut cmd: Command, desc: &str) -> Result<std::process::Output, String> {
    let output = cmd
        .output()
        .map_err(|e| format!("Failed to run {}: {}", desc, e))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{} failed:\n{}", desc, err));
    }
    Ok(output)
}

/// What the compiled program wrote, with its two streams kept apart.
///
/// They used to be concatenated into one string before anyone saw them, which is lossy in a way
/// that matters: `vxc --run` printed the whole thing to its own stdout, so a diagnostic the program
/// wrote to stderr landed *after* everything it wrote to stdout, and a caller taking the last line
/// of stdout got the diagnostic instead of the answer. That is what broke two `remote_client_test`
/// cases on a Linux box with the CUDA toolkit and no device: the dispatch backend's "no CUDA
/// device" notice trailed the real output.
///
/// The test harnesses do want both streams -- backend fixtures assert on `Hello Stderr!` and on
/// panic text -- so the streams are returned rather than one being dropped. `execute_mlir` keeps
/// the old concatenated form for those callers; the driver uses this and routes each stream to the
/// matching one of its own.
pub struct ProgramOutput {
    pub stdout: String,
    pub stderr: String,
}

/// Run a program and return its streams concatenated, stdout first.
///
/// Kept for callers that only want "what did it print" and do not care which stream it came from,
/// notably the fixture harnesses whose EXPECT lines match against either. The program reads its
/// standard input from `/dev/null`, so a test never waits for input.
pub fn execute_mlir(
    mlir_src: &str,
    program_args: Vec<std::ffi::OsString>,
    opt_level: u8,
    disable_llvm_optimizations: bool,
) -> Result<String, String> {
    let out = execute_mlir_streams(
        mlir_src,
        program_args,
        opt_level,
        disable_llvm_optimizations,
        false,
        None,
        Stdio::null(),
        None,
    )?;
    Ok(format!("{}{}", out.stdout, out.stderr))
}

/// The LLVM IR with each defined function marked `sanitize_thread`. The ThreadSanitizer pass
/// checks only the functions that carry the mark, and the code generators set no marks.
fn mark_for_thread_sanitizer(llvmir: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(llvmir);
    let mut out = String::with_capacity(text.len() + 1024);
    for line in text.lines() {
        match line.strip_suffix(" {") {
            Some(head) if line.starts_with("define ") => {
                // An attribute comes before the debug information of the function.
                let (attributes, debug) = head.split_at(head.find(" !dbg ").unwrap_or(head.len()));
                out.push_str(attributes);
                out.push_str(" sanitize_thread");
                out.push_str(debug);
                out.push_str(" {");
            }
            _ => out.push_str(line),
        }
        out.push('\n');
    }
    out.into_bytes()
}

/// Profile-guided optimization. `Generate` builds the program with counters. The program writes
/// them to `default_<n>.profraw` when it ends, and `LLVM_PROFILE_FILE` gives another name.
/// `llvm-profdata merge` makes one `.profdata` file of them, and `Use` optimizes with that file.
#[derive(Clone, Debug, PartialEq)]
pub enum Profile {
    Generate,
    Use(std::path::PathBuf),
}

impl Profile {
    /// The arguments of `opt` for this profile.
    fn opt_args(&self) -> Vec<String> {
        match self {
            // `%m` is a number for the program, as in the name that clang uses. So two programs
            // do not write their counters to one file.
            Profile::Generate => vec![
                "--pgo-kind=pgo-instr-gen-pipeline".to_string(),
                "--profile-file=default_%m.profraw".to_string(),
            ],
            Profile::Use(file) => vec![
                "--pgo-kind=pgo-instr-use-pipeline".to_string(),
                format!("--profile-file={}", file.display()),
            ],
        }
    }
}

/// The command that makes the file of `--profile-use` from the files of a program that
/// `--profile-generate` built.
pub fn merge_command(profdata: &std::path::Path) -> String {
    format!(
        "llvm-profdata merge -o {} default_*.profraw",
        profdata.display()
    )
}

/// Runs `opt`. With a profile to use, a failure names `llvm-profdata`, and a warning about a
/// profile of older code goes to standard error.
fn run_opt(opt_cmd: Command, profile: Option<&Profile>) -> Result<(), String> {
    let Some(Profile::Use(file)) = profile else {
        run_cmd(opt_cmd, "opt")?;
        return Ok(());
    };
    let out = run_cmd(opt_cmd, "opt").map_err(|e| {
        format!(
            "{e}--profile-use needs a profile that `llvm-profdata merge` made, such as \
             `{}`.",
            merge_command(file)
        )
    })?;
    // LLVM names a temporary file in each line about a function that changed. So vxc lists only
    // the names of those functions, and passes each other line on.
    let mut changed = Vec::new();
    for line in String::from_utf8_lossy(&out.stderr).lines() {
        match line.split_once("(hash mismatch) ") {
            Some((_, rest)) => changed.push(rest.split(' ').next().unwrap_or(rest).to_string()),
            None => eprintln!("{line}"),
        }
    }
    let profile = file.display();
    match changed.len() {
        0 => {}
        1 => eprintln!(
            "warning: a function changed after the profile '{profile}' was made, so it gets no \
             counts. A new profile gives it counts. The function: {}",
            changed[0]
        ),
        n => eprintln!(
            "warning: {n} functions changed after the profile '{profile}' was made, so they get \
             no counts. A new profile gives them counts. The functions: {}",
            changed.join(", ")
        ),
    }
    Ok(())
}

/// What a link must add to an object that `--profile-generate` built, from what clang adds for
/// `-fprofile-generate`: LLVM's profile runtime, and the symbol that makes the linker keep it.
pub fn profile_runtime_link_args(obj: &std::path::Path) -> Result<Vec<String>, String> {
    let clang_path = std::env::var("CLANG_PATH").unwrap_or_else(|_| "clang".to_string());
    let mut cmd = Command::new(&clang_path);
    cmd.arg("-fprofile-generate")
        .arg("-###")
        .arg(obj)
        .args(["-o", "/dev/null"]);
    let out = run_cmd(cmd, "clang")?;
    // `-###` prints each command with its words in double quotes.
    let text = String::from_utf8_lossy(&out.stderr);
    let words: Vec<&str> = text.split('"').skip(1).step_by(2).collect();
    let mut args = Vec::new();
    for (i, word) in words.iter().enumerate() {
        if word.contains("clang_rt.profile") {
            args.push(word.to_string());
        } else if word.contains("__llvm_profile_runtime") {
            let symbol = match word.strip_prefix("-u") {
                Some(rest) if !rest.is_empty() => rest,
                _ if i > 0 && words[i - 1] == "-u" => word,
                _ => continue,
            };
            args.push(format!("-Wl,-u,{symbol}"));
        }
    }
    if args.is_empty() {
        return Err(format!(
            "clang names no profile runtime for -fprofile-generate:\n{text}"
        ));
    }
    Ok(args)
}

/// Compile MLIR text to a native object file in `temp_dir`, the way `run-jit` builds a program:
/// `mlir-translate`, then `opt` (with the Enzyme plugin when the program calls `grad`, `vjp`
/// or `jvp`), then `llc`. Answers the object's path. With `thread_sanitizer`, `opt` also adds
/// the checks of ThreadSanitizer, and the program must be linked with `-fsanitize=thread`.
pub fn compile_mlir_to_object(
    mlir_src: &str,
    temp_dir: &std::path::Path,
    opt_level: u8,
    disable_llvm_optimizations: bool,
    thread_sanitizer: bool,
    target: Option<&TargetSpec>,
) -> Result<String, String> {
    compile_mlir_to_object_with_codegen_level(
        mlir_src,
        temp_dir,
        opt_level,
        None,
        disable_llvm_optimizations,
        thread_sanitizer,
        true,
        target,
    )
}

/// As `compile_mlir_to_object`, with `llc` at `codegen_level` when it is given, and at
/// `opt_level` when it is not. With `progress`, it prints a `[JIT]` line before each step.
///
/// `target` is the machine a host file declares. `None` is `--host default`: the
/// object is built for the machine running vxc, the way it always was, from
/// `llvm-config --host-target` and `-mcpu=native`. A declared target replaces both:
/// the triple, the CPU, the features and the ABI all come from the declaration, and
/// the machine running vxc is not consulted.
#[allow(clippy::too_many_arguments)]
pub fn compile_mlir_to_object_with_codegen_level(
    mlir_src: &str,
    temp_dir: &std::path::Path,
    opt_level: u8,
    codegen_level: Option<u8>,
    disable_llvm_optimizations: bool,
    thread_sanitizer: bool,
    progress: bool,
    target: Option<&TargetSpec>,
) -> Result<String, String> {
    compile_to_object(
        MlirInput::Text(mlir_src),
        temp_dir,
        opt_level,
        codegen_level,
        disable_llvm_optimizations,
        thread_sanitizer,
        None,
        progress,
        target,
    )
}

/// As `compile_mlir_to_object_with_codegen_level`, from a module that the driver built.
/// The target is set on `module` in place, so it is not printed and parsed again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_mlir_module_to_object_with_codegen_level<'c>(
    context: &'c melior::Context,
    module: &mut melior::ir::Module<'c>,
    temp_dir: &std::path::Path,
    opt_level: u8,
    codegen_level: Option<u8>,
    disable_llvm_optimizations: bool,
    thread_sanitizer: bool,
    profile: Option<&Profile>,
    progress: bool,
    target: Option<&crate::arch::TargetSpec>,
) -> Result<String, String> {
    compile_to_object(
        MlirInput::Module(context, module),
        temp_dir,
        opt_level,
        codegen_level,
        disable_llvm_optimizations,
        thread_sanitizer,
        profile,
        progress,
        target,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_to_object(
    input: MlirInput<'_, '_>,
    temp_dir: &std::path::Path,
    opt_level: u8,
    codegen_level: Option<u8>,
    disable_llvm_optimizations: bool,
    thread_sanitizer: bool,
    profile: Option<&Profile>,
    progress: bool,
    target: Option<&crate::arch::TargetSpec>,
) -> Result<String, String> {
    let temp_mlir = temp_dir.join("input.mlir").to_string_lossy().into_owned();
    let temp_ll = temp_dir.join("input.ll").to_string_lossy().into_owned();

    // The target comes first, because `mlir-translate` needs its data layout to compute sizes.
    // Without a target, `opt` also has no target machine, so its vectorizer sees no vector
    // registers and leaves every loop scalar.
    //
    // A declared target names the triple, and the CPU, features and ABI come from it;
    // `-mcpu=native` belongs to the native path alone. The bf16 rules ride along either
    // way: they are properties of the triple, not of who declared it.
    let llc_path = std::env::var("LLC_PATH").unwrap_or_else(|_| "llc".to_string());
    let opt_path = std::env::var("OPT_PATH").unwrap_or_else(|_| "opt".to_string());
    let (triple, data_layout, mcpu, mattr) = match target {
        Some(spec) => {
            if let Some(cpu) = spec.cpu.as_deref() {
                ensure_llc_knows_cpu(&llc_path, spec.triple, cpu)?;
            }
            let mut parts: Vec<String> = spec
                .features
                .iter()
                .flat_map(|f| f.split(',').map(str::to_string))
                .collect();
            if let Some(negative) = no_bf16_convert(spec.triple) {
                parts.extend(
                    negative
                        .trim_start_matches("-mattr=")
                        .split(',')
                        .map(str::to_string),
                );
            }
            (
                spec.triple.to_string(),
                spec.data_layout.to_string(),
                spec.cpu.as_ref().map(|c| format!("-mcpu={c}")),
                (!parts.is_empty()).then(|| format!("-mattr={}", parts.join(","))),
            )
        }
        None => {
            let triple = host_target_triple()?;
            let data_layout = target_data_layout(&opt_path, &triple)?;
            let mattr = no_bf16_convert(&triple);
            (triple, data_layout, Some("-mcpu=native".to_string()), mattr)
        }
    };

    // 1. Write MLIR to temp file
    let stamped = stamp_mlir_input(input, &triple, &data_layout)?;
    let mut mlir_file = File::create(&temp_mlir).map_err(|e| e.to_string())?;
    mlir_file
        .write_all(stamped.as_bytes())
        .map_err(|e| e.to_string())?;

    // Runtime functions are now loaded via libvx_std_core.dylib

    let mlir_translate_path =
        std::env::var("MLIR_TRANSLATE_PATH").unwrap_or_else(|_| "mlir-translate".to_string());
    if progress {
        println!("[JIT] Translating to LLVM IR...");
    }
    let mut mlir_translate_cmd = Command::new(&mlir_translate_path);
    mlir_translate_cmd.args(["--mlir-to-llvmir", &temp_mlir]);
    let mlir_translate_out = run_cmd(mlir_translate_cmd, "mlir-translate")?;

    let mut llvmir = mlir_translate_out.stdout;
    if thread_sanitizer {
        llvmir = mark_for_thread_sanitizer(&llvmir);
    }
    let mut llvmir_file = File::create(&temp_ll).map_err(|e| e.to_string())?;
    llvmir_file.write_all(&llvmir).map_err(|e| e.to_string())?;

    let temp_opt_ll = temp_dir.join("opt.ll").to_string_lossy().into_owned();
    let mut opt_args = vec![];
    let actual_opt_level = if disable_llvm_optimizations {
        0
    } else {
        opt_level
    };

    opt_args.push(format!("-mtriple={triple}"));
    opt_args.extend(mcpu.clone());
    opt_args.extend(mattr.clone());
    // LLVM 22's IndVarSimplify can move the exit test of an outer loop past an inner loop that
    // never ends, and the program then returns a value instead of hanging. The rewrite of
    // read-only loops that does it stays off until Vx moves to an LLVM release with the fix.
    opt_args.push("--indvars-predicate-loops=false".to_string());

    let mut passes = format!("default<O{}>", actual_opt_level);
    // LLVM's full unroll leaves branches on `true` and `false`, and the GVN of the pipeline runs
    // before later passes fold them. A loop that checks each index of a `Vec` then loads the
    // length and the data pointer again after each store. A second GVN at the end removes them.
    if actual_opt_level >= 2 {
        passes.push_str(",function(gvn)");
    }

    if let Some(enzyme_lib) = enzyme_plugin_for(&llvmir, std::env::var("ENZYME_LIB").ok())? {
        opt_args.push(format!("-load-pass-plugin={}", enzyme_lib));
        passes.push_str(",enzyme");
    }

    if thread_sanitizer {
        passes.push_str(",tsan-module,function(tsan)");
    }
    opt_args.push(format!("-passes={}", passes));
    opt_args.extend(profile.map(Profile::opt_args).unwrap_or_default());
    opt_args.push("-S".to_string());
    opt_args.push(temp_ll.clone());
    opt_args.push("-o".to_string());
    opt_args.push(temp_opt_ll.clone());

    if progress {
        println!("[JIT] Optimizing LLVM IR (-O{})...", actual_opt_level);
    }
    let mut opt_cmd = Command::new(&opt_path);
    opt_cmd.args(&opt_args);
    run_opt(opt_cmd, profile)?;

    let llc_level = match codegen_level {
        Some(level) if !disable_llvm_optimizations => level,
        _ => actual_opt_level,
    };
    if progress {
        println!("[JIT] Compiling to native object (-O{})...", llc_level);
    }
    let temp_obj = temp_dir.join("opt.o").to_string_lossy().into_owned();
    let mut llc_cmd = Command::new(&llc_path);
    llc_cmd.arg(format!("-O={}", llc_level));
    llc_cmd.arg(format!("-mtriple={triple}"));
    llc_cmd.args(mcpu);
    // The ABI is a property of the declared target's code generation: without
    // `-target-abi=lp64d`, a riscv64 object's calling convention can disagree with the
    // C library it links against. The native path names no ABI, as clang's default for
    // the running machine has always been the right one there.
    if let Some(spec) = target {
        if let Some(abi) = spec.abi {
            llc_cmd.arg(format!("-target-abi={abi}"));
        }
    }
    // AArch64 has no library call for a conversion between a float and an `i256`, and llc
    // stopped with "unsupported library call operation". This writes such a conversion as
    // integer operations, as x86-64 does already.
    llc_cmd.arg("-expand-fp-convert-bits=128");
    // On x86-64, a small loop that crosses a 64-byte line can take more cycles than the same loop
    // inside one line. The flip loop of fannkuch-redux took 7% more. So each loop starts a line,
    // and its speed does not depend on where the linker puts it.
    if triple.starts_with("x86_64") {
        llc_cmd.arg("-align-loops=64");
    }
    llc_cmd.args(["-filetype=obj", "-relocation-model=pic"]);
    llc_cmd.arg(&temp_opt_ll);
    llc_cmd.arg("-o");
    llc_cmd.arg(&temp_obj);
    llc_cmd.args(mattr);
    run_cmd(llc_cmd, "llc")?;
    Ok(temp_obj)
}

/// Compile MLIR text and link the program to `exe`. Unlike `run-jit`, this can
/// attempt a foreign link when a target and sysroot are supplied. The target's
/// runtime and MLIR dependencies must also be available for that target.
pub fn build_program(
    mlir_src: &str,
    exe: &std::path::Path,
    opt_level: u8,
    disable_llvm_optimizations: bool,
    profile: Option<&Profile>,
    target: Option<&TargetSpec>,
) -> Result<(), String> {
    build_program_from(
        MlirInput::Text(mlir_src),
        exe,
        opt_level,
        disable_llvm_optimizations,
        profile,
        target,
    )
}

/// As `build_program`, from a module that the driver built. The target is set on `module`.
pub(crate) fn build_program_from_module<'c>(
    context: &'c melior::Context,
    module: &mut melior::ir::Module<'c>,
    exe: &std::path::Path,
    opt_level: u8,
    disable_llvm_optimizations: bool,
    profile: Option<&Profile>,
    target: Option<&crate::arch::TargetSpec>,
) -> Result<(), String> {
    build_program_from(
        MlirInput::Module(context, module),
        exe,
        opt_level,
        disable_llvm_optimizations,
        profile,
        target,
    )
}

fn build_program_from(
    input: MlirInput<'_, '_>,
    exe: &std::path::Path,
    opt_level: u8,
    disable_llvm_optimizations: bool,
    profile: Option<&Profile>,
    target: Option<&crate::arch::TargetSpec>,
) -> Result<(), String> {
    let cross_link = cross_link_config_for_target(target)?;
    let temp_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let obj = compile_to_object(
        input,
        temp_dir.path(),
        opt_level,
        None,
        disable_llvm_optimizations,
        false,
        profile,
        false,
        target,
    )?;
    let exe = exe
        .to_str()
        .ok_or_else(|| format!("the path '{}' is not UTF-8", exe.display()))?;
    link_program(
        &obj,
        exe,
        temp_dir.path(),
        false,
        profile == Some(&Profile::Generate),
        false,
        target,
        cross_link.as_ref(),
    )?;
    Ok(())
}

/// Link the object file `obj` into the program `exe`, with the libraries that a Vx program
/// needs. `scratch` holds files that only the link reads. With `progress`, it prints a `[JIT]`
/// line first. Answers LLVM's library directory.
#[allow(clippy::too_many_arguments)]
fn link_program(
    obj: &str,
    exe: &str,
    scratch: &std::path::Path,
    thread_sanitizer: bool,
    profile_generate: bool,
    progress: bool,
    target: Option<&TargetSpec>,
    cross_link: Option<&CrossLinkConfig>,
) -> Result<String, String> {
    // A sysroot is only supplied for a foreign target. Host LLVM runner libraries,
    // compiler-built shims, and the compiler's own dispatch plugin cannot be linked into
    // that target.
    let is_cross_link = cross_link.is_some();
    // A foreign link uses only a target dispatch library named by VX_DISPATCH_LIB.
    // The compiler's own dispatch library is built for the host and must not be linked.
    let lib_npu: Option<String> = if is_cross_link {
        match std::env::var("VX_DISPATCH_LIB") {
            Ok(val) if !val.trim().is_empty() => {
                if !std::path::Path::new(&val).is_file() {
                    return Err(format!(
                        "VX_DISPATCH_LIB '{}' is not a file (build the dispatch backend for the target and set VX_DISPATCH_LIB)",
                        val
                    ));
                }
                Some(val)
            }
            _ => None,
        }
    } else {
        Some(dispatch_library_path())
    };
    let target_os = target
        .map(|spec| triple_arch_and_os(spec.triple).1)
        .unwrap_or(std::env::consts::OS);

    if progress {
        println!("[JIT] Linking executable...");
    }

    // Resolve through PATH by default (config.local puts the intended LLVM
    // first), matching how build.rs locates the toolchain. Hardcoding a
    // Homebrew prefix here made the JIT unusable on Linux.
    let llvm_config_path =
        std::env::var("LLVM_CONFIG_PATH").unwrap_or_else(|_| "llvm-config".to_string());

    let mut llvm_config_cmd = Command::new(&llvm_config_path);
    llvm_config_cmd.arg("--libdir");
    let llvm_libdir_out = llvm_config_cmd.output().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            format!(
                "Compiler toolchain error: '{}' was not found. Please ensure LLVM is installed and in your PATH, or set LLVM_CONFIG_PATH.",
                llvm_config_path
            )
        } else {
            format!("Failed to run {}: {}", llvm_config_path, e)
        }
    })?;
    let llvm_libdir = String::from_utf8_lossy(&llvm_libdir_out.stdout)
        .trim()
        .to_string();

    let clang_path = std::env::var("CLANG_PATH").unwrap_or_else(|_| "clang".to_string());
    let mut clang_cmd = Command::new(&clang_path);

    clang_cmd.args(clang_target_link_args(
        target,
        cross_link.map(|config| config.sysroot.as_path()),
        cross_link.map(|config| config.gcc_toolchain.as_path()),
    ));

    // Each of our own libraries names itself `@rpath/<file>`, so that a program built by an
    // installed toolchain does not carry this machine's paths. The cost is that every directory
    // we link out of has to be named here: an unlisted one is a program that builds and then
    // cannot start. They do not share a directory -- in a checkout the runtime sits in
    // `target/<profile>` and the shims in the build script's OUT_DIR.
    let runtime_lib = if let Some(config) = cross_link {
        config.runtime_library.to_string_lossy().into_owned()
    } else {
        runtime_library_path()?
    };
    let (mlir_runner_libs, shims) = if is_cross_link {
        let (runner_libs, shims) = foreign_mlir_link_inputs()?;
        (runner_libs, Some(shims))
    } else {
        let shims = mlir_shims_path();
        (
            vec![
                format!(
                    "{}/libmlir_c_runner_utils{}",
                    llvm_libdir,
                    std::env::consts::DLL_SUFFIX
                ),
                format!(
                    "{}/libmlir_runner_utils{}",
                    llvm_libdir,
                    std::env::consts::DLL_SUFFIX
                ),
            ],
            (!shims.is_empty()).then_some(shims),
        )
    };
    let parent_of = |p: &str| {
        std::path::Path::new(p)
            .parent()
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| ".".to_string())
    };

    // Rpaths
    if !is_cross_link {
        clang_cmd.args([
            &format!("-Wl,-rpath,{}", llvm_libdir),
            &format!("-Wl,-rpath,{}", parent_of(&runtime_lib)),
        ]);
        if let Some(shims) = &shims {
            clang_cmd.arg(format!("-Wl,-rpath,{}", parent_of(shims)));
        }
    }

    // Input obj and output exe
    clang_cmd.args([obj, "-o", exe]);

    // Libraries
    clang_cmd.args(&mlir_runner_libs);
    clang_cmd.arg(&runtime_lib);
    // libmlir_c_runner_utils needs libMLIR and libLLVM, and GNU ld reads all of their symbols to
    // check the library, which took most of the time of a link. The loader still checks each
    // symbol when the program starts, and the symbols of the program are still checked here.
    // A cross link names target runner libraries. They can leave references for the target
    // loader to resolve at program start.
    if target_os == "linux" {
        clang_cmd.arg("-Wl,--allow-shlib-undefined");
    }

    // The plain half-precision printers MLIR exports only packed. Linked here as well as handed to
    // the execution engine, because this path builds an executable with clang rather than loading
    // shared libraries into a JIT. For a native link, its rpath went in with the others above.
    if let Some(shims) = &shims {
        clang_cmd.arg(shims);
    }

    // The dispatch runtime provides vx_plugin_dispatch_async, which any program
    // containing a non-CPU `spawn on` calls. macOS gets the ANE/AMX backend
    // (runtime/npu_dispatch.mm); other platforms get the portable host shim
    // (runtime/host_dispatch.cpp). Both call outlined kernels through libffi.
    // A native link resolves the compiler's own dispatch library; a foreign link
    // uses only VX_DISPATCH_LIB, resolved and checked above. Existence, not just
    // non-emptiness. The default is an absolute path into the OUT_DIR of the
    // machine that BUILT this compiler, so in an installed toolchain it names a file
    // that was never shipped -- and handing clang a path that is not there fails
    // the link outright with "no such file or directory", rather than falling back
    // to host execution. The sibling resolution in `shared_library_paths` has
    // always checked this; the link path had not.
    if let Some(lib_npu) = lib_npu
        .as_deref()
        .filter(|path| !path.is_empty() && std::path::Path::new(path).exists())
    {
        if !is_cross_link {
            clang_cmd.arg(format!("-Wl,-rpath,{}", parent_of(lib_npu)));
        }
        // Linked only if the program actually uses it. A program with no
        // `spawn on` never calls the plugin, and a dispatch backend linked
        // anyway drags its whole vendor runtime into every binary -- which is
        // not free. libsycl's initializer calls `read`, and a Vx program that
        // happens to define a function named `read` exports that name from the
        // executable, interposes libc's `read` for the whole process, and the
        // initializer then reads with garbage arguments before `main` runs.
        // Keeping an unused backend out of the link is the backend's job, and
        // the flag that does it is the linker's, so it differs by platform.
        // `dispatch_backend_link_args` holds that difference where a test can
        // read it back on a machine that is not the one being linked for.
        clang_cmd.args(dispatch_backend_link_args(target_os, lib_npu));
        // A foreign link resolves -lffi from the target sysroot; it must carry libffi
        // built for the target.
        clang_cmd.arg("-lffi");

        // The dispatcher resolves the outlined kernel with
        // dlsym(RTLD_DEFAULT, "_vx_ciface_..."), which searches the running
        // executable's dynamic symbol table. Mach-O exports those symbols
        // anyway; ELF does not unless asked, so Linux asks for exactly them.
        // The helper holds the version script that keeps every other symbol
        // out, and a test reads both flags back on any machine. A sanitized
        // program is the exception and keeps the whole table, because
        // ThreadSanitizer's interceptors live in it.
        clang_cmd.args(outlined_kernel_link_args(
            target_os,
            scratch,
            thread_sanitizer,
        )?);

        // With the CUDA plugin, a program's own `extern` block may call cuBLAS or the CUDA
        // runtime directly, passing device pointers it took with `as_ptr()`. So the link names
        // those libraries. `--as-needed` keeps them only for a program that calls them: the
        // plugin itself opens the CUDA runtime of CUDA 13 or 12 with dlopen, so any other
        // program runs on a machine with either version.
        if let Some(cuda_libdir) = option_env!("VX_CUDA_LIBDIR") {
            if !is_cross_link && lib_npu.contains("vx_cuda_dispatch") && !cuda_libdir.is_empty() {
                clang_cmd.arg(format!("-L{cuda_libdir}"));
                clang_cmd.arg(format!("-Wl,-rpath,{cuda_libdir}"));
                clang_cmd.args([
                    "-Wl,--as-needed",
                    "-lcublas",
                    "-lcudart",
                    "-Wl,--no-as-needed",
                ]);
            }
        }
    }

    clang_cmd.arg("-lm");
    if thread_sanitizer {
        clang_cmd.arg("-fsanitize=thread");
    }
    // clang adds LLVM's profile runtime, which writes the counters when the program ends.
    if profile_generate {
        clang_cmd.arg("-fprofile-generate");
    }

    run_cmd(clang_cmd, "clang")?;

    Ok(llvm_libdir)
}

/// Compile and run a program. The program reads its standard input from `stdin`.
///
/// `target` is the machine a host file declares. This function refuses foreign targets
/// because `--run` links for the machine running vxc. `VX_RUN_WITH` wraps that native program.
#[allow(clippy::too_many_arguments)]
pub fn execute_mlir_streams(
    mlir_src: &str,
    program_args: Vec<std::ffi::OsString>,
    opt_level: u8,
    disable_llvm_optimizations: bool,
    thread_sanitizer: bool,
    profile: Option<&Profile>,
    stdin: Stdio,
    target: Option<&TargetSpec>,
) -> Result<ProgramOutput, String> {
    execute_streams(
        MlirInput::Text(mlir_src),
        program_args,
        opt_level,
        disable_llvm_optimizations,
        thread_sanitizer,
        profile,
        stdin,
        target,
    )
}

/// As `execute_mlir_streams`, from a module that the driver built. The target is set on `module`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_mlir_module_streams<'c>(
    context: &'c melior::Context,
    module: &mut melior::ir::Module<'c>,
    program_args: Vec<std::ffi::OsString>,
    opt_level: u8,
    disable_llvm_optimizations: bool,
    thread_sanitizer: bool,
    profile: Option<&Profile>,
    stdin: Stdio,
    target: Option<&crate::arch::TargetSpec>,
) -> Result<ProgramOutput, String> {
    execute_streams(
        MlirInput::Module(context, module),
        program_args,
        opt_level,
        disable_llvm_optimizations,
        thread_sanitizer,
        profile,
        stdin,
        target,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_streams(
    input: MlirInput<'_, '_>,
    program_args: Vec<std::ffi::OsString>,
    opt_level: u8,
    disable_llvm_optimizations: bool,
    thread_sanitizer: bool,
    profile: Option<&Profile>,
    stdin: Stdio,
    target: Option<&crate::arch::TargetSpec>,
) -> Result<ProgramOutput, String> {
    let temp_dir = tempfile::tempdir().map_err(|e| e.to_string())?;

    refuse_foreign_execution(target)?;

    let temp_obj = compile_to_object(
        input,
        temp_dir.path(),
        opt_level,
        None,
        disable_llvm_optimizations,
        thread_sanitizer,
        profile,
        true,
        target,
    )?;

    let temp_exe = temp_dir
        .path()
        .join("temp.out")
        .to_string_lossy()
        .into_owned();
    let llvm_libdir = link_program(
        &temp_obj,
        &temp_exe,
        temp_dir.path(),
        thread_sanitizer,
        profile == Some(&Profile::Generate),
        true,
        None,
        None,
    )?;

    let with = run_with_command()?;
    match &with {
        Some(with) => println!(
            "[JIT] Executing native binary through '{}'...",
            with.join(" ")
        ),
        None => println!("[JIT] Executing native binary..."),
    }
    let mut exe_cmd = match &with {
        Some(with) => {
            let (program, args) = with.split_first().expect("run_with_command gives a word");
            let mut cmd = Command::new(program);
            cmd.args(args);
            cmd.arg(&temp_exe);
            cmd
        }
        None => Command::new(&temp_exe),
    };
    exe_cmd.args(program_args);
    if std::env::var("RUST_BACKTRACE").is_err() {
        exe_cmd.env("RUST_BACKTRACE", "1");
    }
    // The crash report of the runtime names its frames with this program.
    let symbolizer = std::path::Path::new(&llvm_libdir).with_file_name("bin/llvm-symbolizer");
    if std::env::var_os("LLVM_SYMBOLIZER_PATH").is_none() && symbolizer.exists() {
        exe_cmd.env("LLVM_SYMBOLIZER_PATH", &symbolizer);
    }
    if thread_sanitizer {
        // The Rust runtime has no checks of ThreadSanitizer, and orders its own memory with locks
        // that ThreadSanitizer does not see. So its `memcpy` and `malloc` calls report races in
        // the runtime, not in the program. The user's own TSAN_OPTIONS come after, and win.
        let user = std::env::var("TSAN_OPTIONS").unwrap_or_default();
        exe_cmd.env(
            "TSAN_OPTIONS",
            format!("ignore_noninstrumented_modules=1 {user}"),
        );
    }

    // Without this, `output()` gives the program `/dev/null` as its standard input.
    exe_cmd.stdin(stdin);
    let exe_out = exe_cmd.output().map_err(|e| match &with {
        Some(with) => format!(
            "Failed to start wrapper command '{}' from VX_RUN_WITH: {e}",
            with[0]
        ),
        None => format!("Failed to start native program: {e}"),
    })?;

    if !exe_out.status.success() {
        let err_str = String::from_utf8_lossy(&exe_out.stderr);
        let out_str = String::from_utf8_lossy(&exe_out.stdout);
        // A process killed by a signal has no exit code, and reporting the
        // `unwrap_or` fallback as if it were one turned every crash into
        // "exited with code -1" -- which reads like the program returned -1 and
        // says nothing about a segfault, an abort or an out-of-memory kill.
        //
        // Only the signal case is new wording. Both exit-code messages are
        // byte-identical to what they were, because callers match on them: the
        // differential harness parses the number off the end of the error, and
        // a monomorphization test looks for "exited with code: 8".
        let killed = killed_by_signal(&exe_out.status);
        match &killed {
            Some(how) => println!("[JIT] Program {}", how),
            None => println!(
                "[JIT] Program exited with code: {}",
                exe_out.status.code().unwrap_or(-1)
            ),
        }
        // As the program wrote it, with no newline added, so that an error that follows it comes
        // where it would on a terminal.
        print!("{}", out_str);
        // The program's standard error goes to ours, as it does when the program succeeds. A
        // panic and a failed assert write there.
        if !err_str.is_empty() {
            use std::io::Write;
            let _ = std::io::stdout().flush();
            eprint!("{}", err_str);
        }
        return Err(match killed {
            Some(how) => format!("Program {how}"),
            None => format!(
                "Program exited with non-zero code: {}",
                exe_out.status.code().unwrap_or(-1)
            ),
        });
    }

    Ok(ProgramOutput {
        stdout: String::from_utf8_lossy(&exe_out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&exe_out.stderr).into_owned(),
    })
}

/// The arguments that put the dispatch backend on the link line.
///
/// Only Linux links libsycl, so only Linux needs `--as-needed` to keep an
/// unused backend's initializer out of a program that defines `read`. macOS
/// takes no flag: the Apple linker knows no `--as-needed`, and
/// `-dead_strip_dylibs` would also drop the runner utils the shims call into.
fn dispatch_backend_link_args(target_os: &str, lib_npu: &str) -> Vec<String> {
    if target_os == "linux" {
        vec![
            "-Wl,--as-needed".to_string(),
            lib_npu.to_string(),
            "-Wl,--no-as-needed".to_string(),
        ]
    } else {
        vec![lib_npu.to_string()]
    }
}

/// The version script `outlined_kernel_link_args` writes, read by GNU ld.
///
/// Only the outlined kernels stay in the dynamic symbol table; `global: *`
/// would be `-rdynamic` again.
const KERNEL_EXPORT_RULES: &str = "{\n  global: _vx_ciface_*;\n  local: *;\n};\n";

/// The linker arguments that export the outlined kernels and nothing else.
///
/// The dispatcher finds a kernel with `dlsym(RTLD_DEFAULT, "_vx_ciface_...")`,
/// which reads the running executable's dynamic symbol table. Mach-O exports
/// those symbols already, so macOS takes no flag.
///
/// On ELF, `--export-dynamic-symbol` adds `_vx_ciface_*` to that table but is
/// not a whitelist: GNU ld also exports an executable's definition of a symbol
/// a linked shared library refers to. libsycl and `libvx_std_core` both call
/// `read`, so a program's `pub fn read` reached libsycl's initializer in place
/// of libc's even before `-rdynamic` was used. The version script is what makes
/// every other symbol local, `read` included.
///
/// `dir` must outlive the link and the run -- the caller passes the JIT's
/// temporary directory, which it keeps until the program has exited.
///
/// A sanitizer build is the exception. ThreadSanitizer's interceptors have to
/// stay in the dynamic symbol table, and a version script making every other
/// symbol local made it crash inside its own `__tsan_func_entry`, before it
/// could report anything. So a sanitized program keeps the old `-rdynamic` and
/// gives up the interposition fix: a diagnostic that cannot run is worth less
/// than a program that runs.
pub fn outlined_kernel_link_args(
    target_os: &str,
    dir: &Path,
    sanitized: bool,
) -> Result<Vec<String>, String> {
    if target_os != "linux" {
        return Ok(Vec::new());
    }
    if sanitized {
        return Ok(vec!["-rdynamic".to_string()]);
    }
    let map = dir.join("vx_kernel_exports.map");
    std::fs::write(&map, KERNEL_EXPORT_RULES)
        .map_err(|e| format!("cannot write {}: {e}", map.display()))?;
    Ok(vec![
        "-Wl,--export-dynamic-symbol=_vx_ciface_*".to_string(),
        format!("-Wl,--version-script={}", map.display()),
    ])
}

/// The signal that killed a run, in words, or `None` for an ordinary exit.
///
/// A signal is not an exit code: `ExitStatus::code` answers `None` for one, so
/// the usual `unwrap_or(-1)` turns every crash into "exited with code -1" --
/// which reads as though the program returned -1 and hides the difference
/// between a wrong answer and a segfault.
fn killed_by_signal(status: &std::process::ExitStatus) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            let name = match sig {
                4 => " (SIGILL)",
                6 => " (SIGABRT, often a failed assert)",
                8 => " (SIGFPE)",
                9 => " (SIGKILL, killed by the system rather than crashing)",
                10 => " (SIGBUS)",
                11 => " (SIGSEGV, a bad memory access; a stack overflow reaches here too)",
                _ => "",
            };
            return Some(format!("was killed by signal {sig}{name}"));
        }
    }
    let _ = status;
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_mlir_link_inputs_select_target_libraries_and_shim() {
        let dir = tempfile::tempdir().expect("temporary target library directory");
        for name in [
            "libmlir_c_runner_utils.so",
            "libmlir_runner_utils.so",
            "libmlir_float16_utils.so",
            "libvx_mlir_shims.so",
        ] {
            std::fs::write(dir.path().join(name), b"").expect("create test library");
        }

        let (runners, shims) = foreign_mlir_link_inputs_from_dir(dir.path())
            .expect("all target link inputs are present");
        assert_eq!(
            runners,
            [
                dir.path()
                    .join("libmlir_c_runner_utils.so")
                    .to_string_lossy(),
                dir.path().join("libmlir_runner_utils.so").to_string_lossy(),
            ]
        );
        assert_eq!(
            shims,
            dir.path().join("libvx_mlir_shims.so").to_string_lossy()
        );
    }

    #[test]
    fn foreign_mlir_link_inputs_report_a_missing_target_dependency() {
        let dir = tempfile::tempdir().expect("temporary target library directory");
        for name in ["libmlir_c_runner_utils.so", "libmlir_runner_utils.so"] {
            std::fs::write(dir.path().join(name), b"").expect("create test library");
        }

        let err = foreign_mlir_link_inputs_from_dir(dir.path())
            .expect_err("the float16 dependency and shim are required");
        assert!(err.contains("libmlir_float16_utils.so"), "{err}");
        assert!(err.contains("VX_MLIR_RUNNER_LIB_DIR"), "{err}");
    }

    /// The wrapper command splits into words, and a blank value runs nothing extra.
    #[test]
    fn vx_run_with_splits_into_a_command() {
        let with = parse_run_with("qemu-riscv64 -L /usr/riscv64-linux-gnu")
            .expect("the command is not blank");
        assert_eq!(
            with,
            ["qemu-riscv64", "-L", "/usr/riscv64-linux-gnu"],
            "the command splits on whitespace, in order"
        );
        assert!(parse_run_with("   ").is_none(), "blank is unset");
    }

    /// The cross-run check compares what a triple *names*, not how it spells it: an
    /// Apple Silicon Mac and a declared aarch64 Linux host share an arch under two
    /// spellings, and `darwin27` and `darwin` share an OS.
    #[test]
    fn triple_arch_and_os_names_the_machine_a_triple_names() {
        let (arch, os) = triple_arch_and_os("arm64-apple-darwin27.4.0");
        assert_eq!(arch, "aarch64");
        assert_eq!(os, "darwin");
        let (arch, os) = triple_arch_and_os("aarch64-unknown-linux-gnu");
        assert_eq!(arch, "aarch64");
        assert_eq!(os, "linux");
        let (arch, os) = triple_arch_and_os("x86_64-unknown-linux-gnu");
        assert_eq!(arch, "x86_64");
        assert_eq!(os, "linux");
        let (arch, os) = triple_arch_and_os("x86_64-apple-macosx15.0");
        assert_eq!(arch, "x86_64");
        assert_eq!(os, "darwin");
    }

    #[test]
    fn clang_link_args_leave_the_native_target_untouched() {
        assert!(clang_target_link_args(None, None, None).is_empty());
    }

    #[test]
    fn clang_link_args_use_the_declared_riscv_triple_abi_and_sysroot() {
        let target =
            TargetSpec::from_declared("riscv64", None, &[]).expect("riscv64 is a declared target");
        let args =
            clang_target_link_args(Some(&target), Some(Path::new("/")), Some(Path::new("/usr")));
        let args: Vec<String> = args
            .into_iter()
            .map(|arg| arg.into_string().expect("test arguments are UTF-8"))
            .collect();

        assert_eq!(
            args,
            [
                "--target=riscv64-unknown-linux-gnu",
                "-mabi=lp64d",
                "-fuse-ld=lld",
                "--sysroot",
                "/",
                "--gcc-toolchain=/usr",
            ]
        );
    }

    #[test]
    fn clang_link_args_do_not_pass_the_codegen_cpu_to_the_linker() {
        let target = TargetSpec::from_declared("riscv64", Some("sifive-u74"), &[])
            .expect("sifive-u74 is a declared CPU");
        let args = clang_target_link_args(Some(&target), None, None);
        let args: Vec<String> = args
            .into_iter()
            .map(|arg| arg.into_string().expect("test arguments are UTF-8"))
            .collect();

        assert_eq!(args, ["--target=riscv64-unknown-linux-gnu", "-mabi=lp64d",]);
    }

    /// `llc` knows CPUs by name, and a profile such as `rva23u64` is not one. The
    /// check refuses a name `llc` would only warn about, and accepts a CPU name with
    /// a hyphen, which the host file writes as `isa:`.
    #[test]
    fn llc_refuses_a_name_that_is_not_a_cpu() {
        let llc = std::env::var("LLC_PATH").unwrap_or_else(|_| "llc".to_string());
        ensure_llc_knows_cpu(&llc, "riscv64-unknown-linux-gnu", "sifive-u74")
            .expect("sifive-u74 is a CPU");
        let err = ensure_llc_knows_cpu(&llc, "riscv64-unknown-linux-gnu", "rva23u64")
            .expect_err("a profile is not a CPU");
        assert!(err.contains("rva23u64"), "{err}");
        assert!(err.contains("features:"), "{err}");
    }

    /// Without the shared library every test that runs a program fails, and each one reports
    /// only a clang error naming a file it has never heard of. This one names the cause.
    /// A toolchain unpacked anywhere, `bin/vxc` and `lib/<dispatch library>`, finds its own
    /// dispatch library. `VX_DISPATCH_LIB` still wins, and with neither the build's path is used.
    #[test]
    fn the_dispatch_library_is_found_next_to_the_compiler() {
        let root = std::env::temp_dir().join(format!("vx-dispatch-{}", std::process::id()));
        let (bin, lib) = (root.join("bin"), root.join("lib"));
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&lib).unwrap();
        let exe = bin.join("vxc");
        let built = "/build/out/libvx_cuda_dispatch.so";

        assert_eq!(dispatch_library_in(None, Some(&exe), built), built);
        std::fs::write(lib.join("libvx_cuda_dispatch.so"), b"").unwrap();
        let found = dispatch_library_in(None, Some(&exe), built);
        assert!(
            found.ends_with("bin/../lib/libvx_cuda_dispatch.so"),
            "{found}"
        );
        let named = dispatch_library_in(Some("/x/libmine.so".into()), Some(&exe), built);
        assert_eq!(named, "/x/libmine.so");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_runtime_library_the_jit_links_is_present() {
        if let Err(why) = runtime_library_path() {
            panic!("{why}");
        }
    }

    /// libsycl is what needs `--as-needed`, and only Linux links it. macOS must get the plain
    /// path: the Apple linker does not know that flag, and `-dead_strip_dylibs` also drops
    /// `libmlir_c_runner_utils`, which `libvx_mlir_shims` calls into without listing it as a
    /// dependency. The fixture that would catch that is
    /// `tests/backend/pass/tensor_print_narrow.vx`, which aborts in the runner's printer.
    #[test]
    fn macos_links_the_dispatch_backend_with_no_linker_flag() {
        assert_eq!(
            dispatch_backend_link_args("macos", "/lib/libvx_dispatch.dylib"),
            ["/lib/libvx_dispatch.dylib"]
        );
    }

    /// The other side of the same branch: a change that drops `--as-needed` on Linux is a
    /// program that defines `read` dying before `main`, because libsycl's initializer calls it.
    #[test]
    fn linux_links_the_dispatch_backend_only_as_needed() {
        assert_eq!(
            dispatch_backend_link_args("linux", "/lib/libvx_dispatch.so"),
            [
                "-Wl,--as-needed",
                "/lib/libvx_dispatch.so",
                "-Wl,--no-as-needed"
            ]
        );
    }

    /// The dispatcher finds a kernel through the executable's dynamic symbol table, so
    /// `_vx_ciface_*` has to be there. Nothing else does: a program's `pub fn read` in that
    /// table is called by libsycl's initializer with libc's arguments, and aborts before
    /// `main`. `--export-dynamic-symbol` alone leaves `read` there, because GNU ld also
    /// exports a definition a linked shared library refers to; the version script is what
    /// removes it.
    #[test]
    fn linux_exports_only_the_outlined_kernels() {
        let dir = std::env::temp_dir().join(format!("vx-kernel-exports-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let map = dir.join("vx_kernel_exports.map");
        assert_eq!(
            outlined_kernel_link_args("linux", &dir, false).unwrap(),
            [
                "-Wl,--export-dynamic-symbol=_vx_ciface_*".to_string(),
                format!("-Wl,--version-script={}", map.display()),
            ]
        );
        assert_eq!(std::fs::read_to_string(&map).unwrap(), KERNEL_EXPORT_RULES);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A sanitizer keeps the dynamic symbol table it needs. ThreadSanitizer's interceptors have
    /// to stay visible, and a version script making everything else local crashed it inside its
    /// own `__tsan_func_entry` before it could report anything, so a sanitized program gets the
    /// old `-rdynamic` and no script.
    #[test]
    fn linux_exports_everything_when_the_program_is_sanitized() {
        let dir = std::env::temp_dir().join(format!("vx-tsan-exports-{}", std::process::id()));
        assert_eq!(
            outlined_kernel_link_args("linux", &dir, true).unwrap(),
            ["-rdynamic".to_string()]
        );
        assert!(!dir.join("vx_kernel_exports.map").exists());
    }

    /// Mach-O exports the kernel entry point already, and the Apple linker knows neither
    /// `--export-dynamic-symbol` nor `--version-script`.
    #[test]
    fn macos_exports_the_outlined_kernels_with_no_linker_flag() {
        assert!(outlined_kernel_link_args("macos", Path::new("/tmp"), false)
            .unwrap()
            .is_empty());
    }

    /// A macOS dylib records the path it expects to be found at, and every program the JIT
    /// links copies that string verbatim. An absolute build path there means the programs run
    /// on the machine that built the library and nowhere else -- which is how v0.0.1 shipped a
    /// runtime pointing into a release runner's home directory.
    #[test]
    #[cfg(target_os = "macos")]
    fn the_libraries_we_ship_name_themselves_relocatably() {
        let mut checked = 0;
        for lib in [
            runtime_library_path().expect("runtime library not found"),
            mlir_shims_path(),
            std::env!("NPU_SHARED_LIB_PATH").to_string(),
        ] {
            if lib.is_empty() {
                continue; // The shims are optional; only half-precision printing needs them.
            }
            let out = Command::new("otool")
                .args(["-D", &lib])
                .output()
                .expect("otool should be present on macOS");
            let name = String::from_utf8_lossy(&out.stdout)
                .lines()
                .last()
                .unwrap_or_default()
                .trim()
                .to_string();
            assert!(
                name.starts_with("@rpath/"),
                "{lib} calls itself '{name}', so a program linked against it looks there on \
                 every machine. It should start with '@rpath/', leaving the location to the \
                 -rpath the linker passes."
            );
            checked += 1;
        }
        assert!(checked > 0, "no shipped library was checked");
    }

    /// The Mac dispatch library uses Metal APIs from macOS 15. If the build machine runs a
    /// newer macOS, clang can build the library for that macOS, and macOS 15 cannot load it.
    #[test]
    #[cfg(target_os = "macos")]
    fn the_mac_dispatch_library_is_built_for_macos_15() {
        let lib = std::env!("NPU_SHARED_LIB_PATH");
        let out = Command::new("otool")
            .args(["-l", lib])
            .output()
            .expect("otool should be present on macOS");
        let text = String::from_utf8_lossy(&out.stdout);
        let minos: Vec<&str> = text
            .lines()
            .filter_map(|line| line.trim().strip_prefix("minos "))
            .collect();
        assert_eq!(
            minos,
            ["15.0"],
            "{lib} needs macOS {minos:?}, not 15.0. So macOS 15 cannot load it."
        );
    }

    const ENZYME: &str = "/toolchain/lib/enzyme/LLVMEnzyme-22.dylib";
    const USES_GRAD: &[u8] = b"declare double @__enzyme_autodiff_grad_square(ptr, double)\n";

    /// A program without grad, vjp or jvp never loads Enzyme, so a plugin that cannot load
    /// does not stop it from compiling.
    #[test]
    fn a_program_without_autodiff_does_not_load_enzyme() {
        let ir = b"define i32 @main() {\n  ret i32 42\n}\n";
        assert_eq!(enzyme_plugin_for(ir, Some(ENZYME.to_string())), Ok(None));
    }

    #[test]
    fn a_program_with_autodiff_loads_enzyme() {
        assert_eq!(
            enzyme_plugin_for(USES_GRAD, Some(ENZYME.to_string())),
            Ok(Some(ENZYME.to_string()))
        );
    }

    /// Without the plugin, the program would fail to link on an undefined `__enzyme_` symbol.
    #[test]
    fn a_program_with_autodiff_and_no_enzyme_says_what_is_missing() {
        let err = enzyme_plugin_for(USES_GRAD, None).unwrap_err();
        assert!(
            err.contains("grad, vjp or jvp") && err.contains("ENZYME_LIB"),
            "{err}"
        );
    }

    const X86_TRIPLE: &str = "x86_64-unknown-linux-gnu";

    fn x86_layout() -> &'static str {
        crate::arch::base_for_arch("x86_64").unwrap().1
    }

    /// A task's block: a `getelementptr` one past a null pointer gives the size of its struct.
    /// On x86-64 the struct is 80 bytes. LLVM's default layout aligns an `i64` to 4 and gives 72.
    const TASK_BLOCK_SIZE: &str = r#"module {
  llvm.func @size() -> i64 {
    %0 = llvm.mlir.zero : !llvm.ptr
    %1 = llvm.getelementptr %0[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, struct<(ptr, ptr, i64, struct<(ptr, i32, i32)>)>, struct<(i1, i64, i32)>)>
    %2 = llvm.ptrtoint %1 : !llvm.ptr to i64
    llvm.return %2 : i64
  }
}
"#;

    fn opt_path() -> String {
        std::env::var("OPT_PATH").unwrap_or_else(|_| "opt".to_string())
    }

    fn mlir_translate_path() -> String {
        std::env::var("MLIR_TRANSLATE_PATH").unwrap_or_else(|_| "mlir-translate".to_string())
    }

    /// The LLVM IR that `mlir-translate` makes from `mlir`.
    fn translate(mlir: &str) -> String {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.mlir");
        std::fs::write(&path, mlir).unwrap();
        let out = Command::new(mlir_translate_path())
            .arg("--mlir-to-llvmir")
            .arg(&path)
            .output()
            .expect("mlir-translate did not start");
        assert!(
            out.status.success(),
            "mlir-translate failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    /// The data layouts that `arch::base_for_arch` pins are the ones that LLVM gives each triple.
    #[test]
    fn target_data_layout_is_the_layout_llvm_gives_the_triple() {
        let opt = opt_path();
        for arch in ["x86_64", "aarch64", "riscv64"] {
            let (triple, layout, _, _) = crate::arch::base_for_arch(arch).unwrap();
            assert_eq!(
                target_data_layout(&opt, triple).as_deref(),
                Ok(layout),
                "{triple}"
            );
        }
    }

    /// The machine that runs the tests gets a data layout. On Linux, it is the one Vx pins.
    #[test]
    fn target_data_layout_answers_the_host_triple() {
        let triple = host_target_triple().unwrap();
        let layout = target_data_layout(&opt_path(), &triple).unwrap();
        if cfg!(target_os = "linux") {
            let pinned = crate::arch::base_for_arch(std::env::consts::ARCH)
                .unwrap()
                .1;
            assert_eq!(layout, pinned, "{triple}");
        }
    }

    #[test]
    fn target_data_layout_refuses_a_triple_llvm_does_not_know() {
        let err = target_data_layout(&opt_path(), "nonsense-unknown-linux-gnu").unwrap_err();
        assert!(err.contains("nonsense-unknown-linux-gnu"), "{err}");
    }

    /// This is the size that `malloc` gets for a task that takes `{ bool, i64, i32 }`.
    #[test]
    fn with_the_target_a_struct_with_padding_gets_its_x86_64_size() {
        assert!(
            translate(TASK_BLOCK_SIZE).contains("ret i64 72"),
            "without a data layout, LLVM no longer gives the size that caused the bug"
        );
        let stamped = stamp_mlir_target(TASK_BLOCK_SIZE, X86_TRIPLE, x86_layout()).unwrap();
        let ir = translate(&stamped);
        assert!(ir.contains("ret i64 80"), "{ir}");
        assert!(
            ir.contains(&format!("target datalayout = \"{}\"", x86_layout())),
            "{ir}"
        );
        assert!(
            ir.contains(&format!("target triple = \"{X86_TRIPLE}\"")),
            "{ir}"
        );
    }

    /// The module attributes of Vx stay, and a target that the module names already is replaced.
    #[test]
    fn stamp_mlir_target_keeps_other_attributes_and_replaces_an_old_target() {
        let src = r#"module attributes {llvm.data_layout = "e", llvm.target_triple = "riscv64-unknown-linux-gnu", vx.drops, vx.source = "main.vx"} {
}
"#;
        let out = stamp_mlir_target(src, X86_TRIPLE, x86_layout()).unwrap();
        assert!(out.contains("vx.drops"), "{out}");
        assert!(out.contains("vx.source = \"main.vx\""), "{out}");
        assert_eq!(out.matches("llvm.target_triple").count(), 1, "{out}");
        assert_eq!(out.matches("llvm.data_layout").count(), 1, "{out}");
        assert!(
            out.contains(&format!("llvm.target_triple = \"{X86_TRIPLE}\"")),
            "{out}"
        );
        assert!(
            out.contains(&format!("llvm.data_layout = \"{}\"", x86_layout())),
            "{out}"
        );
    }

    /// `mlir-translate` makes DWARF from the source locations, so they must stay in the text.
    #[test]
    fn stamp_mlir_target_keeps_source_locations() {
        let src = r#"module {
  llvm.func @zero() -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64 loc("prog.vx":3:5)
    llvm.return %0 : i64
  }
}
"#;
        let out = stamp_mlir_target(src, X86_TRIPLE, x86_layout()).unwrap();
        assert!(out.contains("\"prog.vx\":3:5"), "{out}");
    }

    /// The driver passes the module it built. The target is set on that module, with no parse.
    #[test]
    fn a_module_from_the_driver_gets_the_target_in_place() {
        use melior::ir::operation::OperationLike;

        let context = melior::Context::new();
        let registry = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&registry);
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        let src = TASK_BLOCK_SIZE.replacen(
            "module {",
            r#"module attributes {llvm.data_layout = "e", llvm.target_triple = "riscv64-unknown-linux-gnu", vx.source = "main.vx"} {"#,
            1,
        );
        let src = src.replacen(
            "llvm.return %2 : i64",
            r#"llvm.return %2 : i64 loc("prog.vx":3:5)"#,
            1,
        );
        let mut module = melior::ir::Module::parse(&context, &src).unwrap();

        let out = stamp_mlir_input(
            MlirInput::Module(&context, &mut module),
            X86_TRIPLE,
            x86_layout(),
        )
        .unwrap();

        let triple = module
            .as_operation()
            .attribute("llvm.target_triple")
            .unwrap();
        assert_eq!(triple.to_string(), format!("\"{X86_TRIPLE}\""));
        assert!(out.contains("vx.source = \"main.vx\""), "{out}");
        assert!(out.contains("\"prog.vx\":3:5"), "{out}");
        assert_eq!(out.matches("llvm.target_triple").count(), 1, "{out}");
        assert_eq!(out.matches("llvm.data_layout").count(), 1, "{out}");
        let ir = translate(&out);
        assert!(ir.contains("ret i64 80"), "{ir}");
        assert!(
            ir.contains(&format!("target triple = \"{X86_TRIPLE}\"")),
            "{ir}"
        );
    }

    #[test]
    fn stamp_mlir_target_reports_text_that_is_not_mlir() {
        let bad = "module {\n  llvm.func @bad() -> i32 {\n    %0 = llvm.mlir.constant(1 : i32) : i32\n    %1 = llvm.add %0, %missing : i32\n    llvm.return %1 : i32\n  }\n}\n";
        let err = stamp_mlir_target(bad, X86_TRIPLE, x86_layout()).unwrap_err();
        assert!(err.contains("could not parse the MLIR module"), "{err}");
        assert!(err.contains(":4:23"), "{err}");
    }
}
