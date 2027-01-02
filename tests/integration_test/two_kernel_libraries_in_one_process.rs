//===- two_kernel_libraries_in_one_process.rs - Vx Compiler -----*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A C program calls a function from each of two objects that `vxc --action
// emit-obj` built. Each function fills a tensor with a different number, in a
// kernel that runs on the host copy when there is no GPU.
//
// `vxc` puts a hash of the path of the file in the name of each kernel of an
// object without `main`. In the first test, both objects come from a file at
// the same path. So both libraries use the same kernel name, and each call must
// run the kernel of its own library. In the second test, the two objects come
// from different files, and they link into one library and into one program.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

const FILL: &str = "
Memory CPU_DRAM {}

extern fn NAME(out: &mut Tensor<f32, [?]>, n: i32EXTRA) -> void {
  let mut d = transfer(Tensor<f32, [?]>::new([n as i64]), Memory::HBM);
  spawn on(Topology::Device) {
    for b in 0..(n + 255) / 256 across blocks {
      for t in 0..256 across lanes {
        if b * 256 + t < n {
          d[b * 256 + t] = VALUE;
        }
      }
    }
  }
  let h = transfer(d, Memory::CPU_DRAM);
  for i in 0..n {
    out[i] = h[i];
  }
  return;
}
";

const LOADER: &str = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
typedef void (*fill_one_fn)(float *, float *, int64_t, int64_t, int64_t, int32_t);
typedef void (*fill_two_fn)(float *, float *, int64_t, int64_t, int64_t, int32_t,
                            int32_t);
int main(int argc, char **argv) {
  void *one = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  void *two = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!one || !two) {
    printf("dlopen: %s\n", dlerror());
    return 1;
  }
  float x[4] = {0}, y[4] = {0};
  ((fill_one_fn)dlsym(one, "fill_one"))(x, x, 0, 4, 1, 4);
  ((fill_two_fn)dlsym(two, "fill_two"))(y, y, 0, 4, 1, 4, 7);
  printf("fill_one: %g %g %g %g\n", x[0], x[1], x[2], x[3]);
  printf("fill_two: %g %g %g %g\n", y[0], y[1], y[2], y[3]);
  return 0;
}
"#;

const PROGRAM: &str = r#"
#include <stdint.h>
#include <stdio.h>
void fill_one(float *, float *, int64_t, int64_t, int64_t, int32_t);
void fill_two(float *, float *, int64_t, int64_t, int64_t, int32_t, int32_t);
int main(void) {
  float x[4] = {0}, y[4] = {0};
  fill_one(x, x, 0, 4, 1, 4);
  fill_two(y, y, 0, 4, 1, 4, 7);
  printf("fill_one: %g %g %g %g\n", x[0], x[1], x[2], x[3]);
  printf("fill_two: %g %g %g %g\n", y[0], y[1], y[2], y[3]);
  return 0;
}
"#;

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().expect("the command did not start");
    assert!(
        out.status.success(),
        "{cmd:?} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Compiles a function `name` that fills its tensor with `value`. The source
/// goes to the file `source`, and the object to `<name>.o` in `dir`.
fn object(dir: &Path, source: &Path, name: &str, value: &str, extra: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let object = dir.join(format!("{name}.o"));
    let text = FILL
        .replace("NAME", name)
        .replace("VALUE", value)
        .replace("EXTRA", extra);
    std::fs::write(source, text).unwrap();
    run(Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg("--machine")
        .arg(root.join("fleet/a100-80.vx"))
        .arg(source)
        .args(["--action", "emit-obj", "-o"])
        .arg(&object));
    object
}

/// The C function of the one kernel in `object`, which the runtime finds by its
/// name.
fn kernel_name(object: &Path) -> String {
    let symbols = run(Command::new("nm").arg("--defined-only").arg(object));
    let names: Vec<&str> = symbols
        .lines()
        .filter_map(|line| line.split_whitespace().last())
        .filter(|name| name.starts_with("_vx_ciface_vx_npu_kernel_"))
        .collect();
    assert_eq!(names.len(), 1, "{symbols}");
    names[0].to_string()
}

/// Links `objects` and the dispatch library into `lib<name>.so` in `dir`.
fn library(dir: &Path, name: &str, objects: &[&Path]) -> String {
    let dispatch = Path::new(env!("NPU_SHARED_LIB_PATH"));
    let library = dir.join(format!("lib{name}.so"));
    run(Command::new("cc")
        .arg("-shared")
        .args(objects)
        .arg(dispatch)
        .arg(format!(
            "-Wl,-rpath,{}",
            dispatch.parent().unwrap().display()
        ))
        .arg("-o")
        .arg(&library));
    library.to_string_lossy().into_owned()
}

/// Builds the program that loads two libraries and calls `fill_one` from the
/// first and `fill_two` from the second.
fn loader(dir: &Path) -> PathBuf {
    let loader_source = dir.join("loader.c");
    let loader = dir.join("loader");
    std::fs::write(&loader_source, LOADER).unwrap();
    run(Command::new("cc")
        .arg(&loader_source)
        .arg("-o")
        .arg(&loader)
        .arg("-ldl"));
    loader
}

fn check(output: &str) {
    assert!(output.contains("fill_one: 1 1 1 1"), "{output}");
    assert!(output.contains("fill_two: 2 2 2 2"), "{output}");
}

#[test]
fn each_library_runs_its_own_kernel() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("fill.vx");
    let one = object(dir.path(), &source, "fill_one", "1.0", "");
    let two = object(dir.path(), &source, "fill_two", "2.0", ", k: i32");
    assert_eq!(kernel_name(&one), kernel_name(&two));
    let one = library(dir.path(), "fill_one", &[&one]);
    let two = library(dir.path(), "fill_two", &[&two]);
    check(&run(Command::new(loader(dir.path())).args([&one, &two])));
}

#[test]
fn two_objects_link_into_one_library_and_one_program() {
    let dir = tempfile::tempdir().unwrap();
    let one_source = dir.path().join("fill_one.vx");
    let two_source = dir.path().join("fill_two.vx");
    let one = object(dir.path(), &one_source, "fill_one", "1.0", "");
    let two = object(dir.path(), &two_source, "fill_two", "2.0", ", k: i32");
    assert_ne!(kernel_name(&one), kernel_name(&two));

    let both = library(dir.path(), "both", &[&one, &two]);
    check(&run(Command::new(loader(dir.path())).args([&both, &both])));

    // `-rdynamic` puts the kernels in the table that `dlsym` reads.
    let dispatch = Path::new(env!("NPU_SHARED_LIB_PATH"));
    let program_source = dir.path().join("program.c");
    let program = dir.path().join("program");
    std::fs::write(&program_source, PROGRAM).unwrap();
    run(Command::new("cc")
        .arg(&program_source)
        .arg(&one)
        .arg(&two)
        .arg(dispatch)
        .arg(format!(
            "-Wl,-rpath,{}",
            dispatch.parent().unwrap().display()
        ))
        .arg("-rdynamic")
        .arg("-o")
        .arg(&program));
    check(&run(&mut Command::new(&program)));
}
