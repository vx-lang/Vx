//===- cuda_plugin_runs_with_cuda_12_or_13.rs - Vx Compiler -----*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! The CUDA plugin opens the CUDA runtime and cuBLAS with dlopen, the pair of
//! CUDA 13 or else the pair of CUDA 12. Before, it named `libcudart.so.12` and
//! `libcublas.so.12` in its link, so it did not load on a machine with only
//! CUDA 13, and a program that used it did not start there.
//!
//! These tests check only a build that made the CUDA plugin, that is a build on
//! a machine with the CUDA toolkit. Linux only, because they read ELF files and
//! use `LD_PRELOAD`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The CUDA plugin of this build, or `None` when the build made another plugin.
fn cuda_plugin() -> Option<PathBuf> {
    let library = PathBuf::from(env!("NPU_SHARED_LIB_PATH"));
    let name = library.file_name()?.to_string_lossy().into_owned();
    name.contains("vx_cuda_dispatch").then_some(library)
}

/// The output of `tool args file`, or an error that says the file was not checked.
fn read_with(tool: &str, args: &[&str], file: &Path) -> Result<String, String> {
    let output = Command::new(tool)
        .args(args)
        .arg(file)
        .output()
        .map_err(|e| {
            format!(
                "cannot run {tool} ({e}), so {} was not checked",
                file.display()
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "{tool} could not read {}: {}",
            file.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The libraries that `file` names to load with it.
fn needed(file: &Path) -> Result<Vec<String>, String> {
    let dynamic = read_with("readelf", &["-d"], file)?;
    Ok(dynamic
        .lines()
        .filter(|line| line.contains("(NEEDED)"))
        .map(|line| {
            line.rsplit('[')
                .next()
                .unwrap_or("")
                .trim_end_matches(']')
                .to_string()
        })
        .collect())
}

fn is_cuda_runtime_library(name: &str) -> bool {
    name.starts_with("libcudart") || name.starts_with("libcublas")
}

/// The names of the dynamic symbols that `nm -D` lists with `filter`.
fn symbols(library: &Path, filter: &str) -> Result<Vec<String>, String> {
    let listing = read_with("nm", &["-D", filter], library)?;
    Ok(listing
        .lines()
        .filter_map(|line| line.split_whitespace().last())
        .map(str::to_string)
        .collect())
}

fn is_cuda_function(name: &str) -> bool {
    name.starts_with("cuda") || name.starts_with("cublas")
}

#[test]
fn the_cuda_plugin_names_no_cuda_runtime_library() -> Result<(), String> {
    let Some(plugin) = cuda_plugin() else {
        return Ok(());
    };
    let named: Vec<String> = needed(&plugin)?
        .into_iter()
        .filter(|name| is_cuda_runtime_library(name))
        .collect();
    assert!(
        named.is_empty(),
        "the plugin names {named:?} to load with it"
    );
    // A function that the plugin calls and does not define itself would be
    // looked up when the plugin loads, and the load would fail.
    let undefined: Vec<String> = symbols(&plugin, "--undefined-only")?
        .into_iter()
        .filter(|name| is_cuda_function(name))
        .collect();
    assert!(
        undefined.is_empty(),
        "the plugin calls {undefined:?} with no definition"
    );
    // The plugin keeps its own definitions, so a program that calls cuBLAS gets the real ones.
    let exported: Vec<String> = symbols(&plugin, "--defined-only")?
        .into_iter()
        .filter(|name| is_cuda_function(name))
        .collect();
    assert!(exported.is_empty(), "the plugin exports {exported:?}");
    Ok(())
}

/// An `LD_PRELOAD` library whose `dlopen` refuses the CUDA runtime and cuBLAS, as a
/// machine with neither CUDA 12 nor CUDA 13 does.
const NO_CUDA_RUNTIME: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
void *dlopen(const char *name, int flags) {
  static void *(*real)(const char *, int);
  if (!real) real = (void *(*)(const char *, int))dlsym(RTLD_NEXT, "dlopen");
  if (name && (strncmp(name, "libcudart", 9) == 0 || strncmp(name, "libcublas", 9) == 0))
    return NULL;
  return real(name, flags);
}
"#;

#[test]
fn a_gpu_program_runs_on_the_cpu_on_a_machine_with_no_cuda_runtime() -> Result<(), String> {
    if cuda_plugin().is_none() {
        return Ok(());
    }
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let program = dir.path().join("program");
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/backend/pass/spawn_value_moves_out_of_its_region.vx");
    let built = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg(&source)
        .args(["--action", "emit-exe", "-o"])
        .arg(&program)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        built.status.success(),
        "vxc failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let named: Vec<String> = needed(&program)?
        .into_iter()
        .filter(|name| is_cuda_runtime_library(name))
        .collect();
    assert!(
        named.is_empty(),
        "the program names {named:?} to load with it"
    );

    let shim_source = dir.path().join("no_cuda_runtime.c");
    let shim = dir.path().join("no_cuda_runtime.so");
    std::fs::write(&shim_source, NO_CUDA_RUNTIME).map_err(|e| e.to_string())?;
    let clang = std::env::var("CLANG_PATH").unwrap_or_else(|_| "clang".to_string());
    let compiled = Command::new(clang)
        .args(["-shared", "-fPIC", "-o"])
        .arg(&shim)
        .arg(&shim_source)
        .arg("-ldl")
        .status()
        .map_err(|e| format!("cannot run clang ({e}), so the program was not run"))?;
    assert!(
        compiled.success(),
        "clang could not build the LD_PRELOAD library"
    );

    let run = Command::new(&program)
        .env("LD_PRELOAD", &shim)
        .env("VX_DISPATCH_VERBOSE", "1")
        .output()
        .map_err(|e| e.to_string())?;
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "the program failed:\n{stdout}\n{stderr}"
    );
    assert_eq!(stdout.trim(), "6 | 10", "the output of the program");
    assert!(
        stderr.contains("no CUDA runtime"),
        "the plugin did not say that it found no CUDA runtime:\n{stderr}"
    );
    Ok(())
}
