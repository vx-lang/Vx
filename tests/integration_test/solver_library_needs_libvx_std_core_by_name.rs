//===- solver_library_needs_libvx_std_core_by_name.rs ----------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An installed toolchain has libvx_solver.so and libvx_std_core.so in its lib/ folder. The solver
// library finds libvx_std_core.so there through its RUNPATH, but the loader uses the RUNPATH only
// for a name with no slash. A name with the path of the build folder works on the machine that
// built the toolchain and fails on every other one: each proof in std then fails with E8006.
//
// Linux only, because it reads the dynamic section of an ELF library.
//
//===----------------------------------------------------------------------===//

use std::path::PathBuf;
use std::process::Command;

#[test]
fn the_solver_library_needs_libvx_std_core_by_its_file_name() -> Result<(), String> {
    let vxc = PathBuf::from(env!("CARGO_BIN_EXE_vxc"));
    let library = vxc.parent().unwrap().join("libvx_solver.so");
    if !library.exists() {
        return Err(format!(
            "{} is missing. Build it with: scripts/build_solver_library.sh {}",
            library.display(),
            vxc.display()
        ));
    }
    let output = Command::new("readelf")
        .arg("-d")
        .arg(&library)
        .output()
        .map_err(|e| {
            format!(
                "cannot run readelf ({e}), so {} was not checked",
                library.display()
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "readelf could not read {}: {}",
            library.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    // A line such as ` 0x0000000000000001 (NEEDED)  Shared library: [libc.so.6]`.
    let text = String::from_utf8_lossy(&output.stdout);
    let needed: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("(NEEDED)"))
        .filter_map(|line| line.split('[').nth(1)?.split(']').next())
        .collect();
    let with_a_path: Vec<&str> = needed
        .iter()
        .copied()
        .filter(|name| name.contains('/'))
        .collect();
    if !with_a_path.is_empty() {
        return Err(format!(
            "{} needs {with_a_path:?} by a path. The loader looks only at that path, so the \
             library fails to load on another machine",
            library.display()
        ));
    }
    if !needed.contains(&"libvx_std_core.so") {
        return Err(format!(
            "{} does not need libvx_std_core.so. It needs {needed:?}",
            library.display()
        ));
    }
    Ok(())
}
