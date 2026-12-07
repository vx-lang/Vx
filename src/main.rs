//===- main.rs - Vx Compiler -----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is the main executable entry point for the Vx compiler CLI.
// It parses command-line arguments using clap and orchestrates compilation
// via the driver module.
//
//===----------------------------------------------------------------------===//

use clap::Parser;
use std::{panic, process, thread};
use vxc::config::COMPILER_STACK_SIZE;
use vxc::driver::{CompilerDriver, DriverOptions};

fn main() {
    panic::set_hook(Box::new(|panic_info| {
        eprintln!("Vx Compiler Internal Error: {}", panic_info);
        eprintln!("Please report this bug at: https://github.com/vx-lang/Vx/issues");
    }));

    let options = DriverOptions::parse();

    // The operating system sets the stack size of the main thread, so the compile runs on a
    // thread with a stack of COMPILER_STACK_SIZE.
    let compile = thread::Builder::new()
        .name("vxc".into())
        .stack_size(COMPILER_STACK_SIZE)
        .spawn(move || CompilerDriver::new(options).execute())
        .expect("could not start the compiler thread");

    match compile.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            eprintln!("{}", e);
            process::exit(1);
        }
        // The panic hook already printed the message. This exits with the code of a panic.
        Err(payload) => panic::resume_unwind(payload),
    }
}
