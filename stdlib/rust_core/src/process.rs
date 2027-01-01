//===- process.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The Rust core behind `Processes::run` in `std::process`: start another program and wait until
// it ends.
//
//===----------------------------------------------------------------------===//

use std::ffi::c_void;
use std::process::Command;

/// The `len` bytes at `ptr`, which come from a Vx `String` and so are UTF-8.
fn text_of<'a>(ptr: *const u8, len: i64) -> &'a str {
    assert!(len >= 0);
    if len == 0 {
        return "";
    }
    assert!(!ptr.is_null());
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    std::str::from_utf8(bytes).expect("a Vx String holds UTF-8")
}

/// A new command that starts the program named by the `len` bytes at `program`.
/// `vx_process_run` frees it.
#[no_mangle]
pub extern "C" fn vx_process_new(program: *const u8, len: i64) -> *mut c_void {
    Box::into_raw(Box::new(Command::new(text_of(program, len)))) as *mut c_void
}

/// Adds the `len` bytes at `arg` to the arguments of `command`.
#[no_mangle]
pub extern "C" fn vx_process_arg(command: *mut c_void, arg: *const u8, len: i64) {
    assert!(!command.is_null());
    let command = unsafe { &mut *(command as *mut Command) };
    command.arg(text_of(arg, len));
}

/// Starts `command`, waits until the program ends, and frees `command`. 0 and the exit code in
/// `*code`, 1 when the program did not start, 2 and the number of the signal in `*code` when a
/// signal stopped the program.
#[no_mangle]
pub extern "C" fn vx_process_run(command: *mut c_void, code: *mut i32) -> i32 {
    assert!(!command.is_null() && !code.is_null());
    let mut command = unsafe { Box::from_raw(command as *mut Command) };
    // The program writes to the same standard output, so write what this program printed first.
    crate::io::lines::flush();
    unsafe { libc::fflush(std::ptr::null_mut()) };
    let Ok(status) = command.status() else {
        return 1;
    };
    if let Some(exit) = status.code() {
        unsafe { *code = exit };
        return 0;
    }
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status).unwrap_or(0);
    #[cfg(not(unix))]
    let signal = 0;
    unsafe { *code = signal };
    2
}

/// The real user ID of this process, for `std::process::current_uid`.
#[no_mangle]
pub extern "C" fn vx_process_uid() -> u32 {
    unsafe { libc::getuid() }
}

/// The effective user ID of this process, for `std::process::effective_uid`.
#[no_mangle]
pub extern "C" fn vx_process_effective_uid() -> u32 {
    unsafe { libc::geteuid() }
}

/// The process ID of this process, for `std::process::process_id`.
#[no_mangle]
pub extern "C" fn vx_process_id() -> i32 {
    std::process::id() as i32
}
