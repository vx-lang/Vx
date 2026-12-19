//===- build.rs - Vx Compiler ----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! Vx Build Script (`build.rs`)
//!
//! This script is automatically executed by Cargo before compiling the `vxc` compiler.
//!
//! # Why does Vx need this?
//! Vx supports two execution modes: JIT Execution and AOT (Ahead-of-Time) Compilation.
//!
//! 1. **JIT Execution**: Managed dynamically by `src/jit.rs`, which shells out to `clang++` at
//!    runtime to build `.dylib` files for `lli`.
//! 2. **AOT Compilation**: If a user uses `vxc` to compile their Vx code into a standalone
//!    executable binary, the linker needs a static version of the Objective-C++ hardware dispatcher.
//!
//! This script ensures that `libnpu_dispatch.a` is pre-compiled into Cargo's `OUT_DIR` so that
//! the standalone AOT linker can statically bundle the Apple Accelerate AMX hardware dispatcher
//! directly into the final application.

use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};

/// One C++ file of the MLIR dialect, and the object file it compiles to.
struct DialectUnit<'a> {
    source: &'a str,
    object: &'a str,
    extra_args: &'a [&'a str],
}

/// The most dialect files to compile at the same time. It leaves two cores idle, so a
/// small CI machine does not run out of memory.
fn dialect_compile_jobs(unit_count: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    cores.saturating_sub(2).max(1).min(unit_count)
}

/// Where a usable CUDA toolkit lives, as (root, library directory), or `None`
/// to build the portable host shim instead.
///
/// A GPU is not required here and deliberately not looked for: the build host
/// and the run host are different machines in this project's workflow, and the
/// backend decides at run time whether a device is present (see
/// `cuda_available()` in runtime/cuda_dispatch.cpp). What must be present to
/// build is the toolkit -- headers plus libcudart and libcublas.
///
/// Set VX_DISABLE_CUDA to build the host shim on a machine that has CUDA.
fn cuda_root() -> Option<(PathBuf, PathBuf)> {
    for var in ["VX_DISABLE_CUDA", "CUDA_HOME", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={}", var);
    }
    if env::var_os("VX_DISABLE_CUDA").is_some() {
        return None;
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(dir) = env::var_os(var) {
            candidates.push(PathBuf::from(dir));
        }
    }
    candidates.push(PathBuf::from("/usr/local/cuda"));
    candidates.push(PathBuf::from("/usr"));

    for root in candidates {
        if !root.join("include/cuda_runtime.h").exists() {
            continue;
        }
        for lib in ["lib64", "lib/x86_64-linux-gnu", "lib"] {
            let libdir = root.join(lib);
            if libdir.join("libcudart.so").exists() {
                return Some((root, libdir));
            }
        }
    }

    None
}

/// A oneAPI install that can build the Intel XPU dispatch library.
struct XpuToolchain {
    /// The oneAPI root, for the message that says which one was found.
    root: PathBuf,
    /// `icpx`, which compiles and links the library.
    compiler: PathBuf,
    /// One `-I` per directory, the compiler's and oneMKL's.
    include_dirs: Vec<PathBuf>,
    /// One `-L` (and `-rpath`) per directory, the compiler's and oneMKL's.
    lib_dirs: Vec<PathBuf>,
}

/// Where a usable oneAPI toolchain lives, or `None` to build the portable host
/// shim instead.
///
/// The XPU backend needs oneAPI three times over: oneMKL's SYCL interface is
/// C++ that only DPC++ compiles, the image goes in through Level Zero, and the
/// device it was measured on is reached through SYCL. A GPU is not required
/// here and deliberately not looked for -- the library decides at run time
/// whether a device is present (see `xpu_available()` in
/// runtime/xpu_dispatch.cpp), exactly as the CUDA backend does -- so only the
/// toolkit is looked for.
///
/// Set VX_DISABLE_XPU to build the host shim on a machine that has oneAPI.
fn xpu_root() -> Option<XpuToolchain> {
    // Which library a build links is decided here, so a change of either
    // setting has to run this script again: without this, `VX_DISABLE_XPU=1
    // cargo build` after a build with oneAPI succeeds and keeps linking
    // `libvx_xpu_dispatch`, because every input file is unchanged.
    for var in ["VX_DISABLE_XPU", "ONEAPI_ROOT"] {
        println!("cargo:rerun-if-env-changed={}", var);
    }
    if env::var_os("VX_DISABLE_XPU").is_some() {
        return None;
    }

    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dir) = env::var_os("ONEAPI_ROOT") {
        roots.push(PathBuf::from(dir));
    }
    roots.push(PathBuf::from("/opt/intel/oneapi"));

    for root in roots {
        // `latest` is the symlink the installer writes; a root with no such
        // link is not one this looks into rather than being guessed at.
        let compiler = root.join("compiler/latest");
        let mkl = root.join("mkl/latest");
        if !compiler.join("include/sycl/sycl.hpp").exists()
            || !compiler.join("bin/icpx").exists()
            || !mkl.join("include/oneapi/mkl.hpp").exists()
            || !mkl.join("lib/libmkl_sycl_blas.so").exists()
        {
            continue;
        }
        return Some(XpuToolchain {
            root,
            compiler: compiler.join("bin/icpx"),
            include_dirs: vec![compiler.join("include"), mkl.join("include")],
            lib_dirs: vec![compiler.join("lib"), mkl.join("lib")],
        });
    }

    None
}

/// The directory LLVM installs its runtime libraries in, or `None` if `llvm-config` cannot say.
fn llvm_libdir() -> Option<PathBuf> {
    let llvm_config = env::var("LLVM_CONFIG_PATH").unwrap_or_else(|_| "llvm-config".to_string());
    let out = Command::new(&llvm_config).arg("--libdir").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let dir = String::from_utf8(out.stdout).ok()?;
    let dir = dir.trim();
    (!dir.is_empty()).then(|| PathBuf::from(dir))
}

fn main() {
    // Cargo's jobserver holds the job tokens of the `-j` limit. Cargo, rustc and build
    // scripts take a token for each job they run. It is `None` outside Cargo.
    // SAFETY: this is the first statement of `main`, so the file descriptors that Cargo
    // names for the jobserver are not in use for anything else.
    let cargo_jobserver = unsafe { jobserver::Client::from_env() };

    // Ensure llvm-config is in PATH because the `melior` and `tblgen` dependencies require it.
    let llvm_configs = [
        "llvm-config-22",
        "llvm-config-21",
        "llvm-config-20",
        "llvm-config-19",
        "llvm-config-18",
        "llvm-config-17",
        "llvm-config-16",
        "llvm-config-15",
        "llvm-config",
    ];
    let mut found = false;
    for cfg in llvm_configs.iter() {
        if Command::new(cfg).arg("--version").output().is_ok() {
            found = true;
            break;
        }
    }

    if !found {
        println!(
            "cargo:warning=⚠️  LLVM is not in PATH! `melior` and `tblgen` will fail to build."
        );
        println!("cargo:warning=On macOS with Homebrew, run: export PATH=\"/opt/homebrew/opt/llvm/bin:$PATH\"");
        println!("cargo:warning=On Ubuntu, run: sudo apt-get install llvm-22 llvm-22-dev");
        panic!("llvm-config not found in PATH. Make sure LLVM 15+ is installed.");
    }

    // The fleet headers, and the two the dispatch plan is built from. Every
    // backend compiles these -- npu_dispatch.mm as much as cuda_dispatch.cpp --
    // so they are listed here, above the platform split, rather than inside one
    // arm of it.
    //
    // They were listed only in the `else`. On macOS that made editing
    // vx_remote_client.h rebuild nothing: cargo reported "Finished" in a tenth
    // of a second, the JIT linked the previous dispatch library, and the change
    // appeared to have no effect. Which is an hour spent debugging a binary
    // that does not contain the fix, with no sign of it anywhere -- and it
    // happened twice, because the first fix was written into whichever branch
    // was open at the time (#348).
    println!("cargo:rerun-if-changed=runtime/vx_mlir_shims.c");

    // The half-precision memref printers MLIR exports only in packed form. Built here rather than
    // into vx_std_core, which has no MLIR dependency and should not gain one; see the source.
    {
        let out_dir = std::env::var("OUT_DIR").unwrap();
        let shim_path = std::path::PathBuf::from(&out_dir).join(format!(
            "{}vx_mlir_shims{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        ));
        let cc = std::env::var("CC").unwrap_or_else(|_| "clang".to_string());
        let mut cmd = std::process::Command::new(&cc);
        cmd.args(["-shared", "-fPIC", "runtime/vx_mlir_shims.c"]);
        // The forwarded `_mlir_ciface_*` symbols resolve from MLIR's runner utils, which is loaded
        // alongside this. ELF shared objects allow that by default; Mach-O has to be told.
        if cfg!(target_os = "macos") {
            cmd.args(["-undefined", "dynamic_lookup"]);
            // Otherwise the library records this OUT_DIR as the path it lives at, and every
            // program linked against it looks for the build machine's directory.
            cmd.arg("-Wl,-install_name,@rpath/libvx_mlir_shims.dylib");
        } else if cfg!(target_os = "linux") {
            // Without a SONAME, GNU ld records the link path (a relative build
            // directory) in every program's DT_NEEDED entry.
            cmd.arg(format!(
                "-Wl,-soname,{}vx_mlir_shims{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            ));
            // The shim calls the half-precision printers in the runner utils. lld does not
            // resolve a needed shared library's undefined symbols through another library on
            // the executable's link line, so record the dependency in the shim itself. The
            // executable's RUNPATH does not apply to the shim's DT_NEEDED entry, so the shim
            // gets its own rpath: the LLVM directory in a checkout, or the bundled directory
            // in an installed toolchain.
            if let Some(libdir) = llvm_libdir() {
                let runner = libdir.join(format!(
                    "{}mlir_runner_utils{}",
                    std::env::consts::DLL_PREFIX,
                    std::env::consts::DLL_SUFFIX
                ));
                if runner.exists() {
                    cmd.args(["-Wl,--no-as-needed", "-Wl,--allow-shlib-undefined"]);
                    cmd.arg(&runner);
                    cmd.arg(format!("-Wl,-rpath,{}", libdir.display()));
                    cmd.arg("-Wl,-rpath,$ORIGIN/../llvm/lib");
                    cmd.arg("-Wl,--as-needed");
                }
            }
        }
        cmd.args(["-o", shim_path.to_str().unwrap()]);
        match cmd.status() {
            Ok(st) if st.success() => {
                println!("cargo:rustc-env=VX_MLIR_SHIMS_PATH={}", shim_path.display())
            }
            // Not fatal: only half-precision printing depends on it, and a compiler that cannot
            // build one shim should still build.
            _ => {
                println!("cargo:rustc-env=VX_MLIR_SHIMS_PATH=");
                println!(
                    "cargo:warning=Could not build runtime/vx_mlir_shims.c; printing a bf16 or f16 \
                     tensor will fail to link."
                );
            }
        }
    }

    println!("cargo:rerun-if-changed=runtime/vx_remote_routing.h");
    println!("cargo:rerun-if-changed=runtime/vx_remote_client.h");
    println!("cargo:rerun-if-changed=runtime/vx_remote_region.h");
    println!("cargo:rerun-if-changed=runtime/vx_manifest.h");
    println!("cargo:rerun-if-changed=runtime/vx_transport.h");
    println!("cargo:rerun-if-changed=runtime/vx_wire.h");
    println!("cargo:rerun-if-changed=runtime/vx_agent.h");
    println!("cargo:rerun-if-changed=runtime/vx_device_pool.h");
    println!("cargo:rerun-if-changed=runtime/vx_dispatch_plan.h");
    println!("cargo:rerun-if-changed=runtime/vx_host_call.h");
    println!("cargo:rerun-if-changed=runtime/vx_declared_gpu.h");
    println!("cargo:rerun-if-changed=include/vx_hardware_runtime.h");

    // Check if we're on macOS
    if cfg!(target_os = "macos") {
        println!("cargo:rerun-if-changed=runtime/npu_dispatch.mm");
        println!("cargo:rerun-if-changed=runtime/metal_dispatch.mm");
        println!("cargo:rerun-if-changed=runtime/npu_dispatch.h");
        println!("cargo:rerun-if-changed=scripts/tools/generate_ane_primitives.py");
        // A new interpreter or a recreated venv can build models that the old one could not.
        // Cargo reruns this script on every build for a watched file that is missing, so
        // watch only the venvs that exist.
        println!("cargo:rerun-if-env-changed=VX_PYTHON");
        for cfg in ["venv-ane/pyvenv.cfg", "venv/pyvenv.cfg"] {
            if Path::new(cfg).exists() {
                println!("cargo:rerun-if-changed={cfg}");
            }
        }

        let out_dir = env::var("OUT_DIR").unwrap();
        let obj_path = PathBuf::from(&out_dir).join("npu_dispatch.o");
        let metal_obj_path = PathBuf::from(&out_dir).join("metal_dispatch.o");
        let lib_path = PathBuf::from(&out_dir).join("libnpu_dispatch.a");

        // Square f16 matmul sizes to build Neural Engine primitives for.
        // Adding one is a change here and nowhere else: the dispatcher looks the
        // model up by shape and falls back when there is none (Vx#173).
        const VX_ANE_DIMS: &str = "512,1024";

        // --- Automate ANE Primitive Generation ---
        eprintln!("Building ANE primitive models via CoreML...");

        // The interpreter has to be one that can actually *build* a model, which
        // the first `python3` on PATH generally cannot: this checkout keeps
        // coremltools in its own venv. Picking by name rather than by capability
        // meant the models were never generated on a machine provisioned for
        // them, and the warning was the same one a machine with no coremltools at
        // all prints.
        //
        // The probe imports `libmilstoragepython`, not just `coremltools`.
        // coremltools is part pure Python and part compiled extension, and only
        // the pure half installs on an interpreter it ships no wheel for -- so
        // `import coremltools` succeeds on a Python too new for it and the model
        // build then dies much later with `RuntimeError: BlobWriter not loaded`.
        // Probing the half that is missing is what makes the fallback work.
        let python = ["VX_PYTHON"]
            .iter()
            .filter_map(|k| env::var(k).ok())
            .chain(
                [
                    // The checkout keeps a coremltools that can build a model in
                    // `venv-ane`; without this a machine provisioned for the ANE
                    // still reports that no interpreter can build the models.
                    "venv-ane/bin/python3",
                    "venv/bin/python3",
                    "python3",
                    "python3.13",
                    "python3.12",
                    "python3.11",
                ]
                .iter()
                .map(|s| s.to_string()),
            )
            .find(|p| {
                Command::new(p)
                    .args(["-c", "import coremltools, coremltools.libmilstoragepython"])
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
            });

        match &python {
            Some(p) => eprintln!("ANE models: generating with {p}"),
            None => println!(
                "cargo:warning=No interpreter can build the ANE models: none of $VX_PYTHON, \
                 venv-ane/bin/python3, venv/bin/python3, python3, python3.13, python3.12 or \
                 python3.11 has a working coremltools (the compiled half, libmilstoragepython, \
                 is what is checked). Dispatch will use the CPU shim. Set VX_PYTHON to one that \
                 does."
            ),
        }

        let py_status = python.as_ref().map(|p| {
            Command::new(p)
                .args([
                    "scripts/tools/generate_ane_primitives.py",
                    "--out-dir",
                    &out_dir,
                    "--dim",
                    "4",
                    "--ane-dims",
                    VX_ANE_DIMS,
                ])
                .status()
        });

        if let Some(Ok(status)) = py_status {
            if status.success() {
                // Compile the .mlpackage into .mlmodelc
                // The fp16 512x512 is the one the Neural Engine will actually take:
                // CoreML prefers the CPU or the GPU for every fp32 matmul, never
                // the Neural Engine, and the CPU for fp16 below 512. The 4x4 matmul
                // stays because the dispatcher's fp32 matmul route is written
                // against it.
                for model_name in &["matmul_4x4", "matmul_512x512_fp16", "matmul_1024x1024_fp16"] {
                    let pkg_path =
                        PathBuf::from(&out_dir).join(format!("{}.mlpackage", model_name));
                    let modelc_path =
                        PathBuf::from(&out_dir).join(format!("{}.mlmodelc", model_name));

                    // coremlc compile <pkg> <out_dir>
                    //
                    // `coremlc` ships with Xcode and not with the Command Line
                    // Tools, so `xcrun` cannot find it when `xcode-select` points
                    // at the CLT -- which is the default on a machine that has
                    // both. Pointing DEVELOPER_DIR at Xcode for this one call
                    // fixes that without `sudo xcode-select -s`, which is not a
                    // build script's business.
                    let mut coremlc = Command::new("xcrun");
                    if Command::new("xcrun")
                        .args(["--find", "coremlc"])
                        .output()
                        .map(|o| !o.status.success())
                        .unwrap_or(true)
                    {
                        let xcode = "/Applications/Xcode.app/Contents/Developer";
                        if PathBuf::from(xcode).exists() {
                            coremlc.env("DEVELOPER_DIR", xcode);
                        }
                    }
                    let coremlc_status = coremlc
                        .args(["coremlc", "compile", pkg_path.to_str().unwrap(), &out_dir])
                        .status();

                    if let Ok(c_status) = coremlc_status {
                        if c_status.success() {
                            // One directory for every primitive, rather than five
                            // bundles loose in the checkout root. The dispatcher
                            // looks here; see vx_find_ane_model in
                            // runtime/npu_dispatch.mm for the full search order.
                            let root_dir = env::current_dir().unwrap();
                            let dest_dir = root_dir.join("ane-primitives");
                            let _ = std::fs::create_dir_all(&dest_dir);
                            let target_modelc = dest_dir.join(format!("{}.mlmodelc", model_name));
                            // Delete old one if exists
                            let _ = std::fs::remove_dir_all(&target_modelc);
                            // A copy left in the root by an older build would
                            // still be found by the search path's last candidate,
                            // so a stale bundle could answer for a fresh one.
                            let _ = std::fs::remove_dir_all(
                                root_dir.join(format!("{}.mlmodelc", model_name)),
                            );
                            let cp_status = Command::new("cp")
                                .args([
                                    "-R",
                                    modelc_path.to_str().unwrap(),
                                    target_modelc.to_str().unwrap(),
                                ])
                                .status();

                            if cp_status.is_ok() && cp_status.unwrap().success() {
                                eprintln!("Successfully compiled {}.mlmodelc", model_name);
                            }
                        } else {
                            println!(
                                "cargo:warning=Failed to compile {} with coremlc",
                                model_name
                            );
                        }
                    }
                }
            } else {
                println!("cargo:warning=Python script failed to generate ANE models.");
            }
        } else if python.is_some() {
            println!(
                "cargo:warning=Failed to invoke the ANE model generator; \
                 dispatch will use the CPU shim"
            );
        }

        // Determine compiler and flags
        let cxx = env::var("CXX").unwrap_or_else(|_| "clang++".to_string());
        let cxxflags_env =
            env::var("CXXFLAGS").unwrap_or_else(|_| "-O3 -Wno-deprecated-declarations".to_string());
        // The Metal runtime uses macOS 15 APIs. Without this flag, clang can pick a
        // newer macOS, and then the library does not load on macOS 15.
        let mut cxxflags = vec!["-mmacosx-version-min=15.0"];
        cxxflags.extend(cxxflags_env.split_whitespace());

        // Compile the Objective-C++ runtime file for AOT (Static Archive)
        let mut clang_cmd = Command::new(&cxx);
        clang_cmd.args([
            "-c",
            "runtime/npu_dispatch.mm",
            "-o",
            obj_path.to_str().unwrap(),
            "-fobjc-arc",
        ]);
        clang_cmd.args(&cxxflags);

        let status = clang_cmd
            .status()
            .unwrap_or_else(|_| panic!("Failed to execute {}", cxx));

        assert!(status.success(), "clang++ compilation failed");

        // The Apple GPU half of the same library.
        let mut metal_cmd = Command::new(&cxx);
        metal_cmd.args([
            "-c",
            "runtime/metal_dispatch.mm",
            "-o",
            metal_obj_path.to_str().unwrap(),
            "-fobjc-arc",
        ]);
        metal_cmd.args(&cxxflags);
        let status = metal_cmd
            .status()
            .unwrap_or_else(|_| panic!("Failed to execute {}", cxx));
        assert!(
            status.success(),
            "clang++ compilation failed for metal_dispatch"
        );

        // Determine archiver and flags
        let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
        let arflags_env = env::var("ARFLAGS").unwrap_or_else(|_| "rcs".to_string());
        let arflags: Vec<&str> = arflags_env.split_whitespace().collect();

        // Create the static archive
        let mut ar_cmd = Command::new(&ar);
        ar_cmd.args(&arflags);
        ar_cmd.args([
            lib_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            metal_obj_path.to_str().unwrap(),
        ]);

        let status = ar_cmd
            .status()
            .unwrap_or_else(|_| panic!("Failed to execute {}", ar));

        assert!(status.success(), "{} archiving failed", ar);

        // --- Compile the Objective-C++ runtime file for JIT (Shared Library) ---
        // Named like the other platforms' backends, so the release packaging finds it.
        let lib_shared_path = PathBuf::from(&out_dir).join("libvx_npu_dispatch.dylib");
        let mut clang_shared_cmd = Command::new(&cxx);
        clang_shared_cmd.args([
            "-shared",
            "-fPIC",
            "-fobjc-arc",
            "runtime/npu_dispatch.mm",
            "runtime/metal_dispatch.mm",
            "-framework",
            "Accelerate",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "MetalPerformanceShaders",
            "-framework",
            "CoreML",
            "-lffi",
            // Otherwise every program linked against it looks for it in this OUT_DIR.
            "-Wl,-install_name,@rpath/libvx_npu_dispatch.dylib",
            "-o",
            lib_shared_path.to_str().unwrap(),
        ]);
        clang_shared_cmd.args(&cxxflags);

        let status = clang_shared_cmd
            .status()
            .unwrap_or_else(|_| panic!("Failed to execute clang++ for shared library"));

        assert!(
            status.success(),
            "clang++ compilation failed for shared library"
        );

        // Pass the path to the shared library to the Rust compiler
        println!(
            "cargo:rustc-env=NPU_SHARED_LIB_PATH={}",
            lib_shared_path.display()
        );

        // Tell cargo to link against the generated static library
        println!("cargo:rustc-link-search=native={}", out_dir);
        println!("cargo:rustc-link-lib=static=npu_dispatch");

        // Link required Apple frameworks and C++ standard library
        println!("cargo:rustc-link-lib=dylib=c++");
        // libffi: used by vx_plugin_dispatch_async to call JIT kernels per the C ABI
        println!("cargo:rustc-link-lib=dylib=ffi");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
        println!("cargo:rustc-link-lib=framework=CoreML");
    } else {
        // A program containing a non-CPU `spawn on` needs a provider for the
        // vx_plugin_* ABI or it will not link, so one is always built. Which
        // one depends on what the machine has: the CUDA backend where a toolkit
        // is installed (runtime/cuda_dispatch.cpp), the Intel XPU backend where
        // oneAPI is (runtime/xpu_dispatch.cpp), and otherwise the portable
        // shim that runs outlined kernels on the CPU through libffi
        // (runtime/host_dispatch.cpp). Each falls back to the host for anything
        // it cannot route, so the choice affects speed, not results.
        println!("cargo:rerun-if-changed=runtime/host_dispatch.cpp");
        println!("cargo:rerun-if-changed=runtime/host_dispatch_common.h");
        println!("cargo:rerun-if-changed=runtime/x86_dispatch.cpp");
        println!("cargo:rerun-if-changed=runtime/arm64_dispatch.cpp");
        println!("cargo:rerun-if-changed=runtime/cuda_dispatch.cpp");
        println!("cargo:rerun-if-changed=runtime/xpu_dispatch.cpp");
        println!("cargo:rerun-if-changed=runtime/vx_kernel_launch.h");

        // Which backend answers the plugin ABI. CUDA wins where a toolkit is
        // installed, then oneAPI where it is, otherwise the target's own CPU
        // backend, and the portable one for an architecture nobody has looked
        // at yet. The order is the precedence: one library serves the process,
        // so a machine with both toolkits takes the first row.
        //
        // Every target gets a backend, which is what lets the compiler emit
        // allocate/transfer/free unconditionally and never name a vendor.
        let cuda = cuda_root();
        let xpu = xpu_root();
        let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let (source, lib_stem) = match (&cuda, &xpu, arch.as_str()) {
            (Some(_), _, _) => ("runtime/cuda_dispatch.cpp", "vx_cuda_dispatch"),
            (None, Some(_), _) => ("runtime/xpu_dispatch.cpp", "vx_xpu_dispatch"),
            (None, None, "x86_64") => ("runtime/x86_dispatch.cpp", "vx_x86_dispatch"),
            (None, None, "aarch64") => ("runtime/arm64_dispatch.cpp", "vx_arm64_dispatch"),
            (None, None, _) => ("runtime/host_dispatch.cpp", "vx_host_dispatch"),
        };
        let use_xpu = cuda.is_none() && xpu.is_some();

        let out_dir = env::var("OUT_DIR").unwrap();
        let lib_shared_path = PathBuf::from(&out_dir).join(format!(
            "{}{}{}",
            std::env::consts::DLL_PREFIX,
            lib_stem,
            std::env::consts::DLL_SUFFIX
        ));

        // The XPU library is built with oneAPI's compiler rather than clang++,
        // which is the one difference this backend has from the other three:
        // oneMKL's SYCL interface is C++ that needs DPC++ to compile and to
        // link.
        let cxx = if use_xpu {
            xpu.as_ref().unwrap().compiler.clone()
        } else {
            PathBuf::from(env::var("CXX").unwrap_or_else(|_| "clang++".to_string()))
        };
        let cxxflags_env = env::var("CXXFLAGS").unwrap_or_else(|_| "-O3".to_string());
        let cxxflags: Vec<&str> = cxxflags_env.split_whitespace().collect();

        let mut clang_shared_cmd = Command::new(&cxx);
        clang_shared_cmd.args([
            "-shared",
            "-fPIC",
            source,
            "-lffi",
            "-o",
            lib_shared_path.to_str().unwrap(),
        ]);
        if use_xpu {
            let toolchain = xpu.as_ref().unwrap();
            clang_shared_cmd.arg("-fsycl");
            // Level Zero is the layer the image is loaded through; its loader
            // comes from the system, so it is named and not path-qualified.
            clang_shared_cmd.arg("-lze_loader");
            for dir in &toolchain.include_dirs {
                clang_shared_cmd.arg(format!("-I{}", dir.display()));
            }
            for dir in &toolchain.lib_dirs {
                clang_shared_cmd.arg(format!("-L{}", dir.display()));
                // The rpath matters because this library is loaded by the
                // programs vxc links, not by vxc itself: without it a program
                // would have to be run with oneAPI on LD_LIBRARY_PATH.
                clang_shared_cmd.arg(format!("-Wl,-rpath,{}", dir.display()));
            }
            clang_shared_cmd.args([
                "-lmkl_sycl_blas",
                "-lmkl_intel_ilp64",
                "-lmkl_sequential",
                "-lmkl_core",
                "-lsycl",
                "-lOpenCL",
                "-lpthread",
                "-lm",
                "-ldl",
            ]);
        }
        clang_shared_cmd.args(&cxxflags);

        if let Some((root, libdir)) = &cuda {
            // A program's own `extern` may name a cuBLAS or CUDA runtime entry point, so the
            // native link needs the toolkit's library directory too (src/jit.rs).
            println!("cargo:rustc-env=VX_CUDA_LIBDIR={}", libdir.display());
            // The rpath matters because this library is loaded by the programs
            // vxc links, not by vxc itself: without it a program would have to
            // be run with the toolkit on LD_LIBRARY_PATH.
            clang_shared_cmd.arg(format!("-I{}/include", root.display()));
            clang_shared_cmd.arg(format!("-L{}", libdir.display()));
            clang_shared_cmd.arg(format!("-Wl,-rpath,{}", libdir.display()));
            // No `-lcuda`, `-lcudart` or `-lcublas`: the plugin opens these libraries with
            // dlopen. Only a driver installs libcuda.so.1, and the runtime and cuBLAS can be
            // those of CUDA 12 or of CUDA 13 (runtime/cuda_dispatch.cpp).
            clang_shared_cmd.args(["-ldl"]);
        }

        let status = clang_shared_cmd
            .status()
            .unwrap_or_else(|_| panic!("Failed to execute {} for {}", cxx.display(), source));
        assert!(
            status.success(),
            "{} failed to build {}",
            cxx.display(),
            source
        );

        println!(
            "cargo:rustc-env=NPU_SHARED_LIB_PATH={}",
            lib_shared_path.display()
        );
        match (&cuda, &xpu) {
            (Some((root, _)), _) => eprintln!(
                "Built the CUDA dispatch backend against {}; \
                 recognised matmuls run on the GPU, everything else on the CPU.",
                root.display()
            ),
            (None, Some(toolchain)) if use_xpu => eprintln!(
                "Built the Intel XPU dispatch backend against {}; \
                 placed kernels run on the GPU through Level Zero and oneMKL.",
                toolchain.root.display()
            ),
            _ => eprintln!(
                "Built the {} dispatch backend; kernels run on the CPU via libffi.",
                source
            ),
        }
    }

    let out_dir = env::var("OUT_DIR").unwrap();
    let cxx = env::var("CXX").unwrap_or_else(|_| "clang++".to_string());

    // Get LLVM CXXFLAGS via llvm-config
    let llvm_cxxflags_out = Command::new("llvm-config")
        .arg("--cxxflags")
        .output()
        .expect("Failed to get llvm-config cxxflags");
    let llvm_cxxflags = String::from_utf8_lossy(&llvm_cxxflags_out.stdout)
        .trim()
        .to_string();
    let llvm_cxxflags_vec: Vec<&str> = llvm_cxxflags.split_whitespace().collect();

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let arflags_env = env::var("ARFLAGS").unwrap_or_else(|_| "rcs".to_string());
    let arflags: Vec<&str> = arflags_env.split_whitespace().collect();

    println!("cargo:rustc-link-search=native={}", out_dir);

    // --- Compile Vx MLIR Dialect ---
    println!("cargo:rerun-if-changed=include/VxDialect.td");
    println!("cargo:rerun-if-changed=include/VxDialect.h");

    let llvm_bindir_out = Command::new("llvm-config")
        .arg("--bindir")
        .output()
        .expect("Failed to get llvm-config bindir");
    let llvm_bindir = String::from_utf8_lossy(&llvm_bindir_out.stdout)
        .trim()
        .to_string();
    let tblgen = PathBuf::from(&llvm_bindir).join("mlir-tblgen");
    let tblgen_str = tblgen.to_str().unwrap();

    let llvm_includedir_out = Command::new("llvm-config")
        .arg("--includedir")
        .output()
        .expect("Failed to get llvm-config includedir");
    let llvm_include = String::from_utf8_lossy(&llvm_includedir_out.stdout)
        .trim()
        .to_string();

    // The dialect, its ops and the interfaces of its ops, from VxDialect.td.
    for (generator, file) in [
        ("-gen-dialect-decls", "VxDialect.h.inc"),
        ("-gen-dialect-defs", "VxDialect.cpp.inc"),
        ("-gen-op-decls", "VxOps.h.inc"),
        ("-gen-op-defs", "VxOps.cpp.inc"),
        ("-gen-op-interface-decls", "VxOpInterfaces.h.inc"),
        ("-gen-op-interface-defs", "VxOpInterfaces.cpp.inc"),
    ] {
        let status = Command::new(tblgen_str)
            .args([
                generator,
                "-I",
                &llvm_include,
                "include/VxDialect.td",
                "-o",
                &format!("{}/{}", out_dir, file),
            ])
            .status()
            .unwrap_or_else(|e| panic!("mlir-tblgen {generator} did not start: {e}"));
        assert!(status.success(), "mlir-tblgen {generator} failed");
    }
    println!("cargo:rerun-if-changed=src/dialect/SpirvKernelArgs.h");

    // The SPIR-V device image is written by LLVM's SPIR-V code generator, and the functions
    // that register it exist only in an LLVM built with that target. The LLVM that
    // scripts/provision/build_llvm.sh builds has it, and an LLVM from elsewhere may not, so the
    // calls need to be behind this define or the file does not compile there. `llvm-config` is
    // how the build script already asks LLVM about itself.
    let llvm_targets_built = Command::new("llvm-config")
        .arg("--targets-built")
        .output()
        .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
        .unwrap_or_default();
    // The driver refuses a host whose arch has no backend in this LLVM.
    println!(
        "cargo:rustc-env=VX_LLVM_TARGETS_BUILT={}",
        llvm_targets_built.trim()
    );

    // `-I<out_dir>` finds the generated .inc files, and `-Iinclude` finds VxDialect.h.
    let out_dir_include = format!("-I{}", out_dir);
    let mlir_args = [out_dir_include.as_str(), "-Iinclude"];
    let spirv_args = [out_dir_include.as_str(), "-Iinclude", "-Isrc/dialect"];
    let target_defines: Vec<String> = llvm_targets_built
        .split_whitespace()
        .filter(|target| ["SPIRV", "X86", "AArch64", "RISCV", "WebAssembly"].contains(target))
        .map(|target| format!("-DVX_LLVM_HAS_{}_TARGET", target.to_uppercase()))
        .collect();
    let mut lowering_args = mlir_args.to_vec();
    lowering_args.extend(target_defines.iter().map(String::as_str));

    // The slowest files come first, so that they start first when fewer workers than files run.
    let units = [
        DialectUnit {
            source: "src/dialect/VxLowering.cpp",
            object: "VxLowering.o",
            extra_args: &lowering_args,
        },
        DialectUnit {
            source: "src/dialect/MetalImage.cpp",
            object: "MetalImage.o",
            extra_args: &[],
        },
        DialectUnit {
            source: "src/dialect/VxDialect.cpp",
            object: "VxDialect.o",
            extra_args: &mlir_args,
        },
        DialectUnit {
            source: "src/dialect/SpirvKernelArgs.cpp",
            object: "SpirvKernelArgs.o",
            extra_args: &spirv_args,
        },
        DialectUnit {
            source: "src/dialect/CAbi.cpp",
            object: "CAbi.o",
            extra_args: &[],
        },
        DialectUnit {
            source: "src/dialect/DropScopes.cpp",
            object: "DropScopes.o",
            extra_args: &[],
        },
        DialectUnit {
            source: "src/dialect/NarrowFloats.cpp",
            object: "NarrowFloats.o",
            extra_args: &[],
        },
        DialectUnit {
            source: "src/dialect/vx-opt.cpp",
            object: "vx-opt.o",
            extra_args: &mlir_args,
        },
    ];
    for unit in &units {
        println!("cargo:rerun-if-changed={}", unit.source);
    }
    let object_paths: Vec<PathBuf> = units
        .iter()
        .map(|unit| PathBuf::from(&out_dir).join(unit.object))
        .collect();

    // A debug build (OPT_LEVEL 0) compiles fast at -O0. Release and test builds get -O2.
    // It comes after the llvm-config flags, so it wins over an -O0 in them.
    let optimize = env::var("OPT_LEVEL").unwrap_or_else(|_| "0".to_string()) != "0";

    // The build script holds one job token from Cargo, and the main thread compiles with it.
    // Each extra worker waits for one more token, so the `-j` limit also counts clang++.
    let extra_workers = dialect_compile_jobs(units.len()) - 1;
    let jobserver = cargo_jobserver.unwrap_or_else(|| {
        jobserver::Client::new(extra_workers).expect("Failed to create a jobserver")
    });
    // A message is `Some` for a job token, and `None` when no files remain to compile.
    let (message_sender, message_receiver) = mpsc::channel();
    let token_sender = message_sender.clone();
    let token_requests = jobserver
        .into_helper_thread(move |token| {
            let _ = token_sender.send(Some(token));
        })
        .expect("Failed to start the thread that takes job tokens");
    for _ in 0..extra_workers {
        token_requests.request_token();
    }
    let message_receiver = Mutex::new(message_receiver);

    // Each caller takes the next file until none remain or one compile fails.
    let next_unit = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let compile_units = || {
        let mut done = Vec::new();
        while !failed.load(Ordering::Relaxed) {
            let index = next_unit.fetch_add(1, Ordering::Relaxed);
            let Some(unit) = units.get(index) else {
                break;
            };
            let mut cmd = Command::new(&cxx);
            cmd.args(["-c", unit.source, "-o"])
                .arg(&object_paths[index])
                .arg("-std=c++17");
            cmd.args(unit.extra_args);
            cmd.args(&llvm_cxxflags_vec);
            if optimize {
                cmd.arg("-O2");
            }
            let result = cmd.output();
            if !matches!(&result, Ok(out) if out.status.success()) {
                failed.store(true, Ordering::Relaxed);
            }
            done.push((index, result));
        }
        done
    };
    let mut outcomes: Vec<(usize, io::Result<Output>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..extra_workers)
            .map(|_| {
                scope.spawn(|| {
                    let message = message_receiver.lock().unwrap().recv().unwrap();
                    let Some(token) = message else {
                        return Vec::new();
                    };
                    let _token = token.expect("Failed to take a job token from Cargo");
                    compile_units()
                })
            })
            .collect();
        let mut done = compile_units();
        // This thread has no more files to compile. Stop the token requests and the
        // workers that still wait for a token.
        drop(token_requests);
        for _ in 0..extra_workers {
            message_sender.send(None).unwrap();
        }
        for worker in workers {
            done.extend(worker.join().unwrap());
        }
        done
    });
    outcomes.sort_by_key(|(index, _)| *index);

    // Cargo reads build script stdout for `cargo:` lines, so compiler messages go to stderr.
    let mut failures = Vec::new();
    {
        let mut stderr = io::stderr().lock();
        for (index, result) in &outcomes {
            let source = units[*index].source;
            match result {
                Ok(out) => {
                    let _ = stderr.write_all(&out.stdout);
                    let _ = stderr.write_all(&out.stderr);
                    if !out.status.success() {
                        failures.push(format!("{source} ({})", out.status));
                    }
                }
                Err(e) => failures.push(format!("{source} ({cxx} did not start: {e})")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{cxx} compilation failed for {}",
        failures.join(", ")
    );

    let dialect_lib_path = PathBuf::from(&out_dir).join("libvx_dialect.a");
    // Remove an old archive so `ar rcs` writes members in the table order.
    if let Err(e) = std::fs::remove_file(&dialect_lib_path) {
        assert_eq!(
            e.kind(),
            io::ErrorKind::NotFound,
            "Failed to remove {}: {e}",
            dialect_lib_path.display()
        );
    }
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.args(&arflags);
    ar_cmd.arg(&dialect_lib_path);
    ar_cmd.args(&object_paths);
    let status = ar_cmd.status().expect("Failed to archive libvx_dialect.a");
    assert!(status.success(), "ar failed for libvx_dialect");

    println!("cargo:rustc-link-lib=static=vx_dialect");
}
