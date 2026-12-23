//===- entropy.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Random bytes from the operating system, for `Entropy::fill` in `std::entropy`.
//
//===----------------------------------------------------------------------===//

/// Puts `len` random bytes at `buf`. When the operating system gives no random bytes, the program
/// stops: a key from a weak source looks like any other key, so no caller could notice it.
#[no_mangle]
pub extern "C" fn vx_entropy_fill(buf: *mut u8, len: u64) {
    if len == 0 {
        return;
    }
    assert!(!buf.is_null());
    let out = unsafe { std::slice::from_raw_parts_mut(buf, len as usize) };
    if let Err(e) = fill(out) {
        eprintln!("the operating system gave no random bytes: {e}");
        std::process::abort();
    }
}

/// `getrandom` can give fewer bytes than asked, and a signal can stop it before it gives any.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn fill(out: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0;
    while done < out.len() {
        let rest = &mut out[done..];
        let n = unsafe { libc::getrandom(rest.as_mut_ptr().cast(), rest.len(), 0) };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        done += n as usize;
    }
    Ok(())
}

/// `getentropy` gives at most 256 bytes a call.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn fill(out: &mut [u8]) -> std::io::Result<()> {
    for chunk in out.chunks_mut(256) {
        if unsafe { libc::getentropy(chunk.as_mut_ptr().cast(), chunk.len()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}
