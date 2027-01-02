//===- io.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the standard library I/O primitives.
// It contains the Rust-side FFI implementations for file system operations,
// console printing, and basic input/output functionality exposed to Vx programs.
//
//===----------------------------------------------------------------------===//
//! FFI bindings for `std::fs::File`.

use crate::{instantiate_file_ffi, instantiate_stdio_ffi};

instantiate_file_ffi!(
    crate::ffi::io::off_the_worker,
    crate::ffi::io::on_the_worker_unless_it_can_wait,
    crate::ffi::io::read_file
);
instantiate_stdio_ffi!();

pub mod folder;
pub mod map;
pub mod terminal;

/// While a task runs, each thread keeps what it prints until a newline, and then writes the
/// whole line at once. So the lines of tasks that print at the same time do not mix. With no
/// task running, each piece is written at once, as before, so its order with output from C is
/// the order of the calls.
pub(crate) mod lines {
    use std::cell::RefCell;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static RUNNING_TASKS: AtomicUsize = AtomicUsize::new(0);

    thread_local! {
        static LINE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        /// Set between the two `vx_print_to_stderr` calls around an `eprint!` or a `panic`.
        static TO_STDERR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub(crate) fn set_stderr(on: bool) {
        TO_STDERR.with(|flag| flag.set(on));
    }

    /// Swaps the line and the stderr flag of this thread with these. The shared runtime gives
    /// each fiber its own, so that the lines of two fibers on one thread do not mix.
    pub(crate) fn swap_with_thread(line: &mut Vec<u8>, to_stderr: &mut bool) {
        LINE.with(|l| std::mem::swap(&mut *l.borrow_mut(), line));
        TO_STDERR.with(|flag| *to_stderr = flag.replace(*to_stderr));
    }

    /// Takes what this thread keeps of its line.
    #[cfg(test)]
    pub(crate) fn take_line() -> Vec<u8> {
        LINE.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    pub(crate) fn task_started() {
        RUNNING_TASKS.fetch_add(1, Ordering::SeqCst);
    }

    /// At the end of a task on its own thread: writes what is left of its line.
    pub(crate) fn task_ended() {
        flush();
        RUNNING_TASKS.fetch_sub(1, Ordering::SeqCst);
    }

    /// Writes what is left of this thread's line.
    pub(crate) fn flush() {
        LINE.with(|line| {
            let mut line = line.borrow_mut();
            if !line.is_empty() {
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(&line);
                let _ = out.flush();
                line.clear();
            }
        });
    }

    pub(crate) fn print(text: &str) {
        // Standard error is not buffered, and a task's line on it is not kept apart.
        if TO_STDERR.with(|flag| flag.get()) {
            let _ = std::io::stderr().lock().write_all(text.as_bytes());
            return;
        }
        LINE.with(|line| {
            let mut line = line.borrow_mut();
            if RUNNING_TASKS.load(Ordering::SeqCst) == 0 && line.is_empty() {
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(text.as_bytes());
                let _ = out.flush();
                return;
            }
            line.extend_from_slice(text.as_bytes());
            if let Some(end) = line.iter().rposition(|&b| b == b'\n') {
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(&line[..=end]);
                let _ = out.flush();
                line.drain(..=end);
            }
        });
    }
}

#[no_mangle]
pub extern "C" fn vx_print_i32(val: i32) -> i32 {
    lines::print(&format!("{}", val));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_i64(val: i64) -> i32 {
    lines::print(&format!("{}", val));
    0
}

/// The unsigned counterparts of `vx_print_i32`/`vx_print_i64`. MLIR's integer types are signless,
/// so a Vx `u64` and `i64` reach codegen as the same `i64` and only the element type says
/// which is which; without these every value above the signed range printed as a negative
/// number. One per width, so the element type alone decides the call.
#[no_mangle]
pub extern "C" fn vx_print_u8(val: u8) -> i32 {
    lines::print(&format!("{}", val));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_u16(val: u16) -> i32 {
    lines::print(&format!("{}", val));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_u32(val: u32) -> i32 {
    lines::print(&format!("{}", val));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_u64(val: u64) -> i32 {
    lines::print(&format!("{}", val));
    0
}

/// An `i128` or a `u128`, as its low and its high 64 bits. The caller splits the value, because
/// a 128-bit integer has no calling convention that every target agrees on.
#[no_mangle]
pub extern "C" fn vx_print_i128(low: u64, high: u64) -> i32 {
    lines::print(&format!(
        "{}",
        (((high as u128) << 64) | low as u128) as i128
    ));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_u128(low: u64, high: u64) -> i32 {
    lines::print(&format!("{}", ((high as u128) << 64) | low as u128));
    0
}

/// The decimal digits of a 256-bit number with no sign, given as four 64-bit parts, lowest
/// first. It divides by 10^19 again and again, and each remainder gives 19 digits.
fn u256_to_decimal(mut parts: [u64; 4]) -> String {
    const TEN_TO_19: u128 = 10_000_000_000_000_000_000;
    let mut groups = Vec::new();
    while parts.iter().any(|&p| p != 0) {
        let mut remainder: u128 = 0;
        for part in parts.iter_mut().rev() {
            let current = (remainder << 64) | *part as u128;
            *part = (current / TEN_TO_19) as u64;
            remainder = current % TEN_TO_19;
        }
        groups.push(remainder as u64);
    }
    let Some((first, rest)) = groups.split_last() else {
        return "0".to_string();
    };
    let mut text = first.to_string();
    for group in rest.iter().rev() {
        text += &format!("{group:019}");
    }
    text
}

/// An `i256` written as text. A negative number prints as `-` and the size of the number.
fn i256_to_decimal(parts: [u64; 4]) -> String {
    if parts[3] >> 63 == 0 {
        return u256_to_decimal(parts);
    }
    // The size of a negative number is its bits inverted, plus one.
    let mut size = parts.map(|p| !p);
    for part in size.iter_mut() {
        let (sum, carry) = part.overflowing_add(1);
        *part = sum;
        if !carry {
            break;
        }
    }
    format!("-{}", u256_to_decimal(size))
}

/// An `i256` or a `u256`, as four 64-bit parts, lowest first, as for the 128-bit helpers.
#[no_mangle]
pub extern "C" fn vx_print_i256(p0: u64, p1: u64, p2: u64, p3: u64) -> i32 {
    lines::print(&i256_to_decimal([p0, p1, p2, p3]));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_u256(p0: u64, p1: u64, p2: u64, p3: u64) -> i32 {
    lines::print(&u256_to_decimal([p0, p1, p2, p3]));
    0
}

/// A `bool`, widened to an `i32` by the caller: prints `true` or `false`, as Rust does.
#[no_mangle]
pub extern "C" fn vx_print_bool(val: i32) -> i32 {
    lines::print(&format!("{}", val != 0));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_f32(val: f32) -> i32 {
    lines::print(&format!("{}", val));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_f64(val: f64) -> i32 {
    lines::print(&format!("{}", val));
    0
}

/// Print `val` with `decimals` decimals, as Rust's `{:.N}` does, for a `{:.N}` in `print!`. An
/// `f32` comes here widened to `f64`, which does not change its value or its text.
#[no_mangle]
pub extern "C" fn vx_print_f64_fixed(val: f64, decimals: i32) -> i32 {
    lines::print(&format!("{:.*}", decimals.max(0) as usize, val));
    0
}

#[no_mangle]
pub extern "C" fn vx_print_str(piece: *const libc::c_char) -> i32 {
    if piece.is_null() {
        return 0;
    }
    if let Ok(s) = unsafe { std::ffi::CStr::from_ptr(piece) }.to_str() {
        lines::print(s);
    }
    0
}

/// Print the `len` bytes at `ptr`. The code generators call it to print a Vx `String`, whose
/// bytes are UTF-8 and have no NUL at the end.
#[no_mangle]
pub extern "C" fn vx_print_bytes(ptr: *const u8, len: i32) -> i32 {
    assert!(len >= 0, "vx_print_bytes: negative length {len}");
    if len == 0 {
        return 0;
    }
    assert!(!ptr.is_null(), "vx_print_bytes: null bytes");
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    lines::print(&String::from_utf8_lossy(bytes));
    0
}

#[no_mangle]
pub extern "C" fn vx_println() -> i32 {
    lines::print("\n");
    0
}

/// With `on` non-zero, the `vx_print_*` functions write to standard error on this thread until the
/// next call with zero. The code generators put an `eprint!` between two calls, and `vx_panic_at`
/// makes the two calls itself.
#[no_mangle]
pub extern "C" fn vx_print_to_stderr(on: i32) -> i32 {
    lines::set_stderr(on != 0);
    0
}

/// A `panic(msg)` in CPU code. It prints `panic: <msg>` and `  at <file>:<line>` to standard error,
/// as an `eprintln!` does. Then it stops the program. One call keeps the caller small enough to
/// inline. Its symbol starts with `$`, so that no function of a Vx program has the same name.
#[export_name = "$vx_panic_at"]
#[cold]
pub extern "C" fn vx_panic_at(msg: *const libc::c_char, file: *const libc::c_char, line: i32) -> ! {
    vx_print_to_stderr(1);
    vx_print_str(c"panic: ".as_ptr());
    vx_print_str(msg);
    vx_print_str(c"\n  at ".as_ptr());
    vx_print_str(file);
    vx_print_str(c":".as_ptr());
    vx_print_i32(line);
    vx_print_str(c"\n".as_ptr());
    vx_print_to_stderr(0);
    std::process::abort()
}

#[cfg(test)]
mod decimal_tests {
    use super::{i256_to_decimal, u256_to_decimal};

    #[test]
    fn a_256_bit_number_prints_in_decimal() {
        assert_eq!(u256_to_decimal([0; 4]), "0");
        assert_eq!(u256_to_decimal([7, 0, 0, 0]), "7");
        // 10^19 is one whole group, so its zeroes must be printed.
        assert_eq!(
            u256_to_decimal([10_000_000_000_000_000_000, 0, 0, 0]),
            "10000000000000000000"
        );
        assert_eq!(
            u256_to_decimal([u64::MAX; 4]),
            "115792089237316195423570985008687907853269984665640564039457584007913129639935"
        );
        assert_eq!(i256_to_decimal([u64::MAX; 4]), "-1");
        assert_eq!(
            i256_to_decimal([0, 0, 0, 1 << 63]),
            "-57896044618658097711785492504343953926634992332820282019728792003956564819968"
        );
        assert_eq!(
            i256_to_decimal([u64::MAX, u64::MAX, u64::MAX, u64::MAX >> 1]),
            "57896044618658097711785492504343953926634992332820282019728792003956564819967"
        );
    }
}
