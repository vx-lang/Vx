//===- valgrind.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Two requests to Memcheck, the default tool of Valgrind, for a check of constant-time code. A
// test marks secret bytes as undefined. Memcheck then reports each branch and each memory
// address that depends on them. A program marks bytes as defined when they are public.
//
// A request is a sequence of instructions that does nothing on a CPU. Valgrind sees the sequence
// and does the request. This file has the sequence of x86-64 only. On another CPU, each
// function does nothing.
//
//===----------------------------------------------------------------------===//

/// The first request of Memcheck: `VG_USERREQ_TOOL_BASE('M', 'C')` in memcheck.h.
const MEMCHECK_BASE: u64 = ((b'M' as u64) << 24) | ((b'C' as u64) << 16);
/// `VALGRIND_MAKE_MEM_UNDEFINED` of memcheck.h.
const MAKE_MEM_UNDEFINED: u64 = MEMCHECK_BASE + 1;
/// `VALGRIND_MAKE_MEM_DEFINED` of memcheck.h.
const MAKE_MEM_DEFINED: u64 = MEMCHECK_BASE + 2;

/// Sends `request` for the `len` bytes at `p` to Valgrind. Valgrind reads the request and its
/// arguments from the array at rax, and writes its answer in rdx. The four rotations turn rdi by
/// 128 bits in all, so rdi keeps its value. `xchg rbx, rbx` keeps rbx. This is the sequence of
/// valgrind.h for amd64.
#[cfg(target_arch = "x86_64")]
fn request(request: u64, p: *const u8, len: i64) {
    let args: [u64; 6] = [request, p as u64, len as u64, 0, 0, 0];
    let mut _answer: u64 = 0;
    unsafe {
        std::arch::asm!(
            "rol rdi, 3",
            "rol rdi, 13",
            "rol rdi, 61",
            "rol rdi, 51",
            "xchg rbx, rbx",
            inout("rdx") _answer,
            in("rax") args.as_ptr(),
            options(nostack),
        );
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn request(_request: u64, _p: *const u8, _len: i64) {}

/// Tells Memcheck that the `len` bytes at `p` are secret. It then reports each branch and each
/// memory address that depends on them.
#[no_mangle]
pub extern "C" fn vx_valgrind_mark_secret(p: *const u8, len: i64) {
    request(MAKE_MEM_UNDEFINED, p, len);
}

/// Tells Memcheck that the `len` bytes at `p` are public.
#[no_mangle]
pub extern "C" fn vx_valgrind_mark_public(p: *const u8, len: i64) {
    request(MAKE_MEM_DEFINED, p, len);
}
