//===- terminal.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Read a passphrase from /dev/tty with echo, line mode and signal keys off.
// Sources: POSIX.1-2024 General Terminal Interface (chapter 11) and section 10.1 (/dev/tty),
// Linux man page termios(3).
//===----------------------------------------------------------------------===//
//! The Rust core behind `std::terminal::read_passphrase`.

/// Passphrase read succeeded.
pub const VX_TERMINAL_STATUS_OK: i32 = 0;
/// Process has no controlling terminal or descriptor is not a terminal.
pub const VX_TERMINAL_STATUS_NO_TERMINAL: i32 = 1;
/// User pressed the interrupt, quit or suspend key.
pub const VX_TERMINAL_STATUS_CANCELLED: i32 = 2;
/// User pressed EOF on an empty line, or the terminal closed.
pub const VX_TERMINAL_STATUS_END_OF_INPUT: i32 = 3;
/// The line held more bytes than the output capacity.
pub const VX_TERMINAL_STATUS_TOO_LONG: i32 = 4;
/// Another operating system error occurred; `*native_code` holds the error number.
pub const VX_TERMINAL_STATUS_OS_ERROR: i32 = 5;
/// An argument was null or outside its allowed range.
pub const VX_TERMINAL_STATUS_INVALID_ARGUMENT: i32 = -1;

/// Largest passphrase length in bytes.
pub const VX_TERMINAL_MAX_CAPACITY: u64 = 65536;
/// Largest prompt length in bytes.
pub const VX_TERMINAL_MAX_PROMPT_LEN: u64 = 4096;

/// Flags used to open `/dev/tty`.
#[cfg(unix)]
pub const DEV_TTY_OPEN_FLAGS: libc::c_int = libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC;

/// Returns true when the arguments to `vx_terminal_read_passphrase` are valid.
fn arguments_are_good(
    prompt: *const u8,
    prompt_len: u64,
    out: *mut u8,
    capacity: u64,
    count: *mut u64,
    native_code: *mut i32,
) -> bool {
    if count.is_null() || native_code.is_null() || out.is_null() {
        return false;
    }
    if prompt.is_null() && prompt_len > 0 {
        return false;
    }
    if capacity == 0 || capacity > VX_TERMINAL_MAX_CAPACITY {
        return false;
    }
    if prompt_len > VX_TERMINAL_MAX_PROMPT_LEN {
        return false;
    }
    true
}

/// Writes 0 to `slot` with a volatile write so the optimizer keeps it.
fn wipe_byte(slot: &mut u8) {
    unsafe {
        std::ptr::write_volatile(slot, 0);
    }
}

/// Writes 0 to every byte of `buf` with volatile writes.
fn wipe_bytes(buf: &mut [u8]) {
    for slot in buf.iter_mut() {
        wipe_byte(slot);
    }
}

#[cfg(unix)]
mod unix {
    use super::{
        wipe_byte, wipe_bytes, DEV_TTY_OPEN_FLAGS, VX_TERMINAL_STATUS_CANCELLED,
        VX_TERMINAL_STATUS_END_OF_INPUT, VX_TERMINAL_STATUS_NO_TERMINAL, VX_TERMINAL_STATUS_OK,
        VX_TERMINAL_STATUS_OS_ERROR, VX_TERMINAL_STATUS_TOO_LONG,
    };
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

    #[cfg(target_os = "linux")]
    const VDISABLE: libc::cc_t = 0;
    #[cfg(not(target_os = "linux"))]
    const VDISABLE: libc::cc_t = 0xff;

    const QUIET_LFLAG_CLEAR: libc::tcflag_t = libc::ECHO
        | libc::ECHOE
        | libc::ECHOK
        | libc::ECHONL
        | libc::ICANON
        | libc::ISIG
        | libc::IEXTEN;

    fn last_errno() -> i32 {
        std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or_default()
    }

    struct RestoreGuard {
        fd: RawFd,
        saved: libc::termios,
    }

    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            let _ = set_settings(self.fd, &self.saved);
            let _ = write_all(self.fd, b"\n");
        }
    }

    /// Sets the settings of the terminal `fd` after it drops the input that is not read yet.
    /// Tries again after `EINTR`, because a failed restore leaves the echo off. Gives 0 or the
    /// error number.
    fn set_settings(fd: RawFd, settings: &libc::termios) -> i32 {
        loop {
            if unsafe { libc::tcsetattr(fd, libc::TCSAFLUSH, settings) } == 0 {
                return 0;
            }
            let err = last_errno();
            if err != libc::EINTR {
                return err;
            }
        }
    }

    /// Waits until the process is in the foreground of the terminal `fd`. A process in the
    /// background can read the settings of the terminal, but those are the settings of the
    /// shell's line editor, with the echo off. `tcflush` stops a process in the background with
    /// `SIGTTOU` until `fg`, and `tcgetattr` does not. The flush drops only the input that was
    /// typed before the prompt, as the quiet settings do.
    fn wait_for_the_foreground(fd: RawFd) {
        while unsafe { libc::tcflush(fd, libc::TCIFLUSH) } != 0 && last_errno() == libc::EINTR {}
    }

    struct SecretByte(u8);

    impl Drop for SecretByte {
        fn drop(&mut self) {
            wipe_byte(&mut self.0);
        }
    }

    fn make_quiet_termios(saved: &libc::termios) -> libc::termios {
        let mut quiet = *saved;
        quiet.c_lflag &= !QUIET_LFLAG_CLEAR;
        quiet.c_cc[libc::VMIN] = 1;
        quiet.c_cc[libc::VTIME] = 0;
        quiet
    }

    fn matches_cc(saved: &libc::termios, index: usize, byte: u8) -> bool {
        let ch = saved.c_cc[index];
        ch != VDISABLE && byte == ch
    }

    /// Writes all of `data` to `fd`, retrying short writes and `EINTR`.
    pub(super) fn write_all(fd: RawFd, mut data: &[u8]) -> Result<(), i32> {
        while !data.is_empty() {
            let written =
                unsafe { libc::write(fd, data.as_ptr().cast::<libc::c_void>(), data.len()) };
            match usize::try_from(written) {
                Ok(0) => return Err(libc::EIO),
                Ok(n) => data = &data[n..],
                Err(_) => {
                    let err = last_errno();
                    if err != libc::EINTR {
                        return Err(err);
                    }
                }
            }
        }
        Ok(())
    }

    /// Removes the last character from `out[..*len]` and zeros each removed byte.
    fn erase_last_char(out: &mut [u8], len: &mut usize) {
        while *len > 0 {
            *len -= 1;
            let is_cont = (out[*len] & 0b1100_0000) == 0b1000_0000;
            wipe_byte(&mut out[*len]);
            if !is_cont {
                break;
            }
        }
    }

    /// Prompts on `fd`, reads one line with echo and signals off, and restores `fd`.
    pub(super) fn read_quietly(fd: RawFd, prompt: &[u8], out: &mut [u8]) -> (i32, usize, i32) {
        wait_for_the_foreground(fd);
        let mut saved = std::mem::MaybeUninit::<libc::termios>::uninit();
        if unsafe { libc::tcgetattr(fd, saved.as_mut_ptr()) } != 0 {
            let err = last_errno();
            wipe_bytes(out);
            return (VX_TERMINAL_STATUS_NO_TERMINAL, 0, err);
        }
        let saved = unsafe { saved.assume_init() };

        let quiet = make_quiet_termios(&saved);
        let err = set_settings(fd, &quiet);
        if err != 0 {
            wipe_bytes(out);
            return (VX_TERMINAL_STATUS_OS_ERROR, 0, err);
        }
        let _guard = RestoreGuard { fd, saved };

        if let Err(err) = write_all(fd, prompt) {
            wipe_bytes(out);
            return (VX_TERMINAL_STATUS_OS_ERROR, 0, err);
        }

        let mut byte = SecretByte(0);
        let mut len: usize = 0;
        let mut too_long = false;

        loop {
            let n = unsafe { libc::read(fd, (&mut byte.0 as *mut u8).cast::<libc::c_void>(), 1) };
            let eof = match usize::try_from(n) {
                Ok(1) => false,
                Ok(_) => true,
                Err(_) => {
                    let err = last_errno();
                    if err == libc::EINTR {
                        continue;
                    }
                    if err != libc::EIO {
                        wipe_bytes(out);
                        return (VX_TERMINAL_STATUS_OS_ERROR, 0, err);
                    }
                    true
                }
            };
            if eof {
                wipe_bytes(out);
                return (VX_TERMINAL_STATUS_END_OF_INPUT, 0, 0);
            }

            if byte.0 == b'\n' || byte.0 == b'\r' {
                if too_long {
                    wipe_bytes(out);
                    return (VX_TERMINAL_STATUS_TOO_LONG, 0, 0);
                }
                return (VX_TERMINAL_STATUS_OK, len, 0);
            }

            if matches_cc(&saved, libc::VINTR, byte.0)
                || matches_cc(&saved, libc::VQUIT, byte.0)
                || matches_cc(&saved, libc::VSUSP, byte.0)
            {
                wipe_bytes(out);
                return (VX_TERMINAL_STATUS_CANCELLED, 0, 0);
            }

            if matches_cc(&saved, libc::VEOF, byte.0) {
                if len == 0 {
                    wipe_bytes(out);
                    return (VX_TERMINAL_STATUS_END_OF_INPUT, 0, 0);
                }
                continue;
            }

            if matches_cc(&saved, libc::VERASE, byte.0) || byte.0 == 0x7f || byte.0 == 0x08 {
                erase_last_char(out, &mut len);
                continue;
            }

            if matches_cc(&saved, libc::VKILL, byte.0) {
                // The line starts again, so a line that was too long is gone too.
                wipe_bytes(&mut out[..len]);
                len = 0;
                too_long = false;
                continue;
            }

            if len < out.len() {
                out[len] = byte.0;
                len += 1;
            } else {
                too_long = true;
            }
        }
    }

    /// Builds a byte slice from raw FFI prompt arguments without passing null to `from_raw_parts`.
    pub(super) unsafe fn prompt_slice<'a>(prompt: *const u8, prompt_len: u64) -> &'a [u8] {
        if prompt_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(prompt, prompt_len as usize) }
        }
    }

    /// Opens `/dev/tty` and reads one passphrase from it.
    pub(super) fn read_from_dev_tty(prompt: &[u8], out: &mut [u8]) -> (i32, usize, i32) {
        let fd = unsafe { libc::open(c"/dev/tty".as_ptr(), DEV_TTY_OPEN_FLAGS) };
        if fd < 0 {
            let err = last_errno();
            wipe_bytes(out);
            return (VX_TERMINAL_STATUS_NO_TERMINAL, 0, err);
        }
        let tty = unsafe { OwnedFd::from_raw_fd(fd) };
        read_quietly(tty.as_raw_fd(), prompt, out)
    }
}

/// Reads a passphrase from `/dev/tty` with echo, canonical mode and signal keys disabled.
///
/// # Safety
/// If `prompt_len > 0`, `prompt` must point to `prompt_len` readable bytes.
/// `out` must point to `capacity` writable bytes.
/// `count` and `native_code`, when non-null, must be aligned and writable.
#[no_mangle]
pub unsafe extern "C" fn vx_terminal_read_passphrase(
    prompt: *const u8,
    prompt_len: u64,
    out: *mut u8,
    capacity: u64,
    count: *mut u64,
    native_code: *mut i32,
) -> i32 {
    if !count.is_null() {
        unsafe { *count = 0 };
    }
    if !native_code.is_null() {
        unsafe { *native_code = 0 };
    }
    if !arguments_are_good(prompt, prompt_len, out, capacity, count, native_code) {
        return VX_TERMINAL_STATUS_INVALID_ARGUMENT;
    }

    #[cfg(not(unix))]
    {
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out, capacity as usize) };
        wipe_bytes(out_bytes);
        return VX_TERMINAL_STATUS_NO_TERMINAL;
    }

    #[cfg(unix)]
    {
        let prompt_bytes = unsafe { unix::prompt_slice(prompt, prompt_len) };
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out, capacity as usize) };
        let (status, len, err) =
            crate::ffi::io::off_the_worker(|| unix::read_from_dev_tty(prompt_bytes, out_bytes));
        unsafe {
            *count = len as u64;
            *native_code = err;
        }
        status
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::unix::{prompt_slice, read_quietly, write_all};
    use super::{arguments_are_good, vx_terminal_read_passphrase, DEV_TTY_OPEN_FLAGS};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::ptr::{null, null_mut};
    use std::time::{Duration, Instant};

    const SEVEN_LFLAGS: libc::tcflag_t = libc::ECHO
        | libc::ECHOE
        | libc::ECHOK
        | libc::ECHONL
        | libc::ICANON
        | libc::ISIG
        | libc::IEXTEN;

    struct PtyOutcome {
        status: i32,
        count: usize,
        native_code: i32,
        buffer: Vec<u8>,
        output: Vec<u8>,
    }

    fn open_pty() -> (OwnedFd, OwnedFd) {
        let (mut m, mut s) = (-1, -1);
        let rc = unsafe { libc::openpty(&mut m, &mut s, null_mut(), null_mut(), null_mut()) };
        assert_eq!(rc, 0, "openpty failed");
        unsafe { (OwnedFd::from_raw_fd(m), OwnedFd::from_raw_fd(s)) }
    }

    fn get_termios(fd: RawFd) -> libc::termios {
        let mut t = std::mem::MaybeUninit::<libc::termios>::uninit();
        assert_eq!(unsafe { libc::tcgetattr(fd, t.as_mut_ptr()) }, 0);
        unsafe { t.assume_init() }
    }

    fn set_nonblocking(fd: RawFd) {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        assert!(flags >= 0);
        let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
        assert_eq!(rc, 0);
    }

    fn read_available(fd: RawFd) -> Vec<u8> {
        set_nonblocking(fd);
        let mut out = Vec::new();
        let mut chunk = [0u8; 256];
        loop {
            let n = unsafe { libc::read(fd, chunk.as_mut_ptr().cast(), chunk.len()) };
            if n > 0 {
                out.extend_from_slice(&chunk[..n as usize]);
            } else if n == 0 {
                break;
            } else {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EAGAIN || err == libc::EWOULDBLOCK || err == libc::EIO {
                    break;
                }
                assert_eq!(err, libc::EINTR, "unexpected read error on pty: {err}");
            }
        }
        out
    }

    fn wait_for_quiet_settings(slave: RawFd, before: &libc::termios) {
        let deadline = Instant::now() + Duration::from_secs(5);
        let q = loop {
            let cur = get_termios(slave);
            if (cur.c_lflag & libc::ECHO) == 0 {
                break cur;
            }
            assert!(Instant::now() < deadline, "timed out waiting for ECHO off");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(q.c_iflag, before.c_iflag);
        assert_eq!(q.c_oflag, before.c_oflag);
        assert_eq!(q.c_cflag, before.c_cflag);
        assert_eq!(q.c_lflag, before.c_lflag & !SEVEN_LFLAGS);
        assert_eq!((q.c_cc[libc::VMIN], q.c_cc[libc::VTIME]), (1, 0));
        for i in 0..before.c_cc.len() {
            if i != libc::VMIN && i != libc::VTIME {
                assert_eq!(q.c_cc[i], before.c_cc[i], "c_cc[{i}] changed");
            }
        }
    }

    fn assert_restored(slave: RawFd, before: &libc::termios) {
        let a = get_termios(slave);
        assert_eq!(a.c_iflag, before.c_iflag);
        assert_eq!(a.c_oflag, before.c_oflag);
        assert_eq!(a.c_cflag, before.c_cflag);
        assert_eq!(a.c_lflag, before.c_lflag);
        assert_eq!(a.c_cc, before.c_cc);
    }

    fn prepare_cooked_slave(
        slave: RawFd,
        customize: impl FnOnce(&mut libc::termios),
    ) -> libc::termios {
        let mut before = get_termios(slave);
        before.c_lflag |= SEVEN_LFLAGS;
        before.c_oflag |= libc::OPOST | libc::ONLCR;
        before.c_cc[libc::VMIN] = 2;
        before.c_cc[libc::VTIME] = 3;
        customize(&mut before);
        assert_eq!(unsafe { libc::tcsetattr(slave, libc::TCSANOW, &before) }, 0);
        let c = get_termios(slave);
        assert_eq!(c.c_lflag & SEVEN_LFLAGS, SEVEN_LFLAGS);
        assert_eq!((c.c_cc[libc::VMIN], c.c_cc[libc::VTIME]), (2, 3));
        c
    }

    fn write_pty(fd: RawFd, mut data: &[u8]) {
        while !data.is_empty() {
            let n = unsafe { libc::write(fd, data.as_ptr().cast(), data.len()) };
            if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            assert!(n > 0, "pty write failed");
            data = &data[n as usize..];
        }
    }

    fn run_pty_case(
        prompt: &[u8],
        capacity: usize,
        type_ahead: &[u8],
        input: &[u8],
        customize: impl FnOnce(&mut libc::termios),
    ) -> (PtyOutcome, OwnedFd, OwnedFd) {
        let (master, slave) = open_pty();
        let before = prepare_cooked_slave(slave.as_raw_fd(), customize);
        if !type_ahead.is_empty() {
            write_pty(master.as_raw_fd(), type_ahead);
            let mut pfd = libc::pollfd {
                fd: slave.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            assert_eq!(unsafe { libc::poll(&mut pfd, 1, 5000) }, 1);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (slave_fd, prompt_vec) = (slave.as_raw_fd(), prompt.to_vec());
        let handle = std::thread::spawn(move || {
            let mut buffer = vec![0xAAu8; capacity];
            let (status, count, native_code) = read_quietly(slave_fd, &prompt_vec, &mut buffer);
            let _ = tx.send((status, count, native_code, buffer));
        });
        wait_for_quiet_settings(slave.as_raw_fd(), &before);
        if !input.is_empty() {
            write_pty(master.as_raw_fd(), input);
        }
        let (status, count, native_code, buffer) = match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(v) => v,
            Err(_) => {
                drop(master);
                let _ = handle.join();
                panic!("read_quietly timed out");
            }
        };
        handle.join().expect("reader thread panicked");
        let output = read_available(master.as_raw_fd());
        assert_restored(slave.as_raw_fd(), &before);
        assert!(output.ends_with(b"\r\n"), "missing CRLF: {output:?}");
        let res = PtyOutcome {
            status,
            count,
            native_code,
            buffer,
            output,
        };
        (res, master, slave)
    }

    fn run_pty(input: &[u8]) -> PtyOutcome {
        run_pty_case(b"pw: ", 32, b"", input, |_| {}).0
    }

    fn assert_ok(r: &PtyOutcome, expected: &[u8]) {
        assert_eq!((r.status, r.count, r.native_code), (0, expected.len(), 0));
        assert_eq!(&r.buffer[..expected.len()], expected);
    }

    fn assert_wiped_err(r: &PtyOutcome, expected_status: i32) {
        assert_eq!((r.status, r.count, r.native_code), (expected_status, 0, 0));
        assert!(r.buffer.iter().all(|&b| b == 0));
    }

    #[test]
    fn reads_plain_passphrase_and_does_not_echo_it() {
        let (res, ..) = run_pty_case(b"Passphrase: ", 32, b"", b"hunter2\n", |_| {});
        assert_ok(&res, b"hunter2");
        assert!(res.output.windows(12).any(|w| w == b"Passphrase: "));
        assert!(!res.output.windows(7).any(|w| w == b"hunter2"));
    }

    #[test]
    fn carriage_return_ends_the_line() {
        let (res, ..) = run_pty_case(b":", 32, b"", b"abc\r", |_| {});
        assert_ok(&res, b"abc");
    }

    #[test]
    fn erase_with_del_bs_and_custom_verase_removes_and_zeros_byte() {
        assert_ok(&run_pty(b"abx\x7fc\n"), b"abc");
        assert_ok(&run_pty(b"abx\x08c\n"), b"abc");
        assert_ok(&run_pty(b"a\x7f\n"), b"");
        let res_zero = run_pty(b"abx\x7f\n");
        assert_ok(&res_zero, b"ab");
        assert_eq!(res_zero.buffer[2], 0);
        assert_ok(&run_pty(b"\x7f\n"), b"");
        let (res_c, ..) = run_pty_case(b"pw: ", 32, b"", b"abx\x02c\n", |t| {
            t.c_cc[libc::VERASE] = 0x02;
        });
        assert_ok(&res_c, b"abc");
    }

    #[test]
    fn erase_removes_utf8_character_and_zeros_its_bytes() {
        let r2 = run_pty(b"a\xc3\xa9\x7f\n");
        assert_ok(&r2, b"a");
        assert_eq!(&r2.buffer[1..3], &[0, 0]);
        let r3 = run_pty(b"a\xe2\x82\xac\x7f\n");
        assert_ok(&r3, b"a");
        assert_eq!(&r3.buffer[1..4], &[0, 0, 0]);
        let ro = run_pty(b"\x80\x7f\n");
        assert_ok(&ro, b"");
        assert_eq!(ro.buffer[0], 0);
    }

    #[test]
    fn kill_removes_all_bytes_and_zeros_them() {
        // The new line is shorter than the old one, so each old byte that it does not cover must
        // be 0.
        let res = run_pty(b"abc\x15x\n");
        assert_ok(&res, b"x");
        assert_eq!(&res.buffer[1..3], &[0, 0]);
    }

    #[test]
    fn remapped_and_disabled_keys_follow_the_saved_settings() {
        #[cfg(target_os = "linux")]
        let vdisable: libc::cc_t = 0;
        #[cfg(not(target_os = "linux"))]
        let vdisable: libc::cc_t = 0xff;
        let remap = |t: &mut libc::termios| {
            t.c_cc[libc::VKILL] = 0x0b;
            t.c_cc[libc::VEOF] = 0x0e;
            t.c_cc[libc::VQUIT] = vdisable;
            t.c_cc[libc::VSUSP] = vdisable;
        };
        // The new keys kill and end the input. The old ones, and the disabled ones, are bytes.
        let (res, ..) = run_pty_case(b"pw: ", 16, b"", b"ab\x0bcd\x0e\x1c\x1a\x15\x04\n", remap);
        assert_ok(&res, &[b'c', b'd', 0x1c, 0x1a, 0x15, 0x04]);
        let (eof, ..) = run_pty_case(b"pw: ", 16, b"", b"\x0e", remap);
        assert_wiped_err(&eof, 3);
    }

    #[test]
    fn kill_after_a_line_that_is_too_long_starts_a_new_line() {
        let (res, ..) = run_pty_case(b"pw: ", 4, b"", b"abcdef\x15xy\n", |_| {});
        assert_ok(&res, b"xy");
        assert!(res.buffer[2..].iter().all(|&b| b == 0));
    }

    #[test]
    fn signal_keys_cancel_and_wipe_buffer() {
        for key in [0x03u8, 0x1c, 0x1a] {
            assert_wiped_err(&run_pty(&[b'a', b'b', key]), 2);
        }
    }

    #[test]
    fn eof_at_start_gives_end_of_input_and_ignored_after_bytes() {
        assert_wiped_err(&run_pty(b"\x04"), 3);
        assert_ok(&run_pty(b"ab\x04c\n"), b"abc");
    }

    #[test]
    fn capacity_boundary_accepts_exact_and_rejects_overflow() {
        let (ok, ..) = run_pty_case(b"pw: ", 4, b"", b"abcd\n", |_| {});
        assert_ok(&ok, b"abcd");
        let (long, ..) = run_pty_case(b"pw: ", 4, b"", b"abcde\n", |_| {});
        assert_wiped_err(&long, 4);
    }

    #[test]
    fn empty_line_gives_ok_with_zero_count() {
        let (res, ..) = run_pty_case(b"", 16, b"", b"\n", |_| {});
        assert_ok(&res, b"");
    }

    #[test]
    fn custom_vintr_and_disabled_vintr_follow_saved_termios() {
        let (rc, ..) = run_pty_case(b"pw: ", 16, b"", b"\x07", |t| t.c_cc[libc::VINTR] = 0x07);
        assert_wiped_err(&rc, 2);

        let (rp, ..) = run_pty_case(b"pw: ", 16, b"", b"a\x03b\n", |t| {
            t.c_cc[libc::VINTR] = 0x07;
        });
        assert_ok(&rp, &[b'a', 0x03, b'b']);

        #[cfg(target_os = "linux")]
        let vdisable: libc::cc_t = 0;
        #[cfg(not(target_os = "linux"))]
        let vdisable: libc::cc_t = 0xff;
        let (rd, ..) = run_pty_case(b"pw: ", 16, b"", &[b'a', vdisable, b'b', b'\n'], |t| {
            t.c_cc[libc::VINTR] = vdisable;
        });
        assert_ok(&rd, &[b'a', vdisable, b'b']);
    }

    #[test]
    fn type_ahead_is_flushed_before_reading() {
        let (res, ..) = run_pty_case(b"pw: ", 16, b"early\n", b"late\n", |_| {});
        assert_ok(&res, b"late");
    }

    #[test]
    fn input_after_newline_is_flushed_on_restore() {
        let (res, _master, slave) = run_pty_case(b"pw: ", 16, b"", b"pw\nrest\n", |_| {});
        assert_ok(&res, b"pw");
        set_nonblocking(slave.as_raw_fd());
        let mut byte = 0u8;
        let n = unsafe { libc::read(slave.as_raw_fd(), (&mut byte as *mut u8).cast(), 1) };
        assert_eq!(n, -1);
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        assert!(err == libc::EAGAIN || err == libc::EWOULDBLOCK);
    }

    #[test]
    fn closing_master_gives_end_of_input() {
        let (master, slave) = open_pty();
        let before = prepare_cooked_slave(slave.as_raw_fd(), |_| {});
        let (tx, rx) = std::sync::mpsc::channel();
        let slave_fd = slave.as_raw_fd();
        let handle = std::thread::spawn(move || {
            let mut buffer = vec![0xAAu8; 16];
            let (status, count, native_code) = read_quietly(slave_fd, b"pw: ", &mut buffer);
            let _ = tx.send((status, count, native_code, buffer));
        });
        wait_for_quiet_settings(slave.as_raw_fd(), &before);
        drop(master);
        let (status, count, native_code, buffer) = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("closing master did not unblock read_quietly");
        handle.join().expect("reader thread panicked");
        assert_eq!((status, count, native_code), (3, 0, 0));
        assert!(buffer.iter().all(|&b| b == 0));
    }

    #[test]
    fn pipe_instead_of_terminal_gives_no_terminal_and_enotty() {
        let mut fds = [-1 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let read_end = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        let _write_end = unsafe { OwnedFd::from_raw_fd(fds[1]) };
        let mut buffer = vec![0xAAu8; 16];
        let (status, count, native_code) = read_quietly(read_end.as_raw_fd(), b"pw: ", &mut buffer);
        assert_eq!((status, count, native_code), (1, 0, libc::ENOTTY));
        assert!(buffer.iter().all(|&b| b == 0));
        assert_eq!(write_all(read_end.as_raw_fd(), b"x"), Err(libc::EBADF));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn write_and_read_os_errors_restore_terminal() {
        let (_master, slave) = open_pty();
        let before = prepare_cooked_slave(slave.as_raw_fd(), |_| {});
        let path = std::ffi::CString::new(format!("/proc/self/fd/{}", slave.as_raw_fd())).unwrap();

        let ro_fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_NOCTTY) };
        assert!(ro_fd >= 0);
        let ro_slave = unsafe { OwnedFd::from_raw_fd(ro_fd) };
        let mut buffer = vec![0xAAu8; 16];
        let (status, count, native_code) = read_quietly(ro_slave.as_raw_fd(), b"pw: ", &mut buffer);
        assert_eq!((status, count, native_code), (5, 0, libc::EBADF));
        assert!(buffer.iter().all(|&b| b == 0));
        assert_restored(slave.as_raw_fd(), &before);

        let wo_fd = unsafe { libc::open(path.as_ptr(), libc::O_WRONLY | libc::O_NOCTTY) };
        assert!(wo_fd >= 0);
        let wo_slave = unsafe { OwnedFd::from_raw_fd(wo_fd) };
        buffer.fill(0xAA);
        let (status, count, native_code) = read_quietly(wo_slave.as_raw_fd(), b"pw: ", &mut buffer);
        assert_eq!((status, count, native_code), (5, 0, libc::EBADF));
        assert!(buffer.iter().all(|&b| b == 0));
        assert_restored(slave.as_raw_fd(), &before);
    }

    #[test]
    fn bad_arguments_give_minus_one_and_clear_outputs() {
        let p = b"pw: ".as_ptr();
        let mut out = [0u8; 16];
        let o = out.as_mut_ptr();
        let mut native_code: i32 = 99;
        let s = unsafe { vx_terminal_read_passphrase(p, 4, o, 16, null_mut(), &mut native_code) };
        assert_eq!((s, native_code), (-1, 0));

        let mut count: u64 = 99;
        let s = unsafe { vx_terminal_read_passphrase(p, 4, o, 16, &mut count, null_mut()) };
        assert_eq!((s, count), (-1, 0));

        let bad_cases = [
            (p, 4, null_mut(), 16),
            (null(), 1, o, 16),
            (p, 4, o, 0),
            (p, 4, o, 65537),
            (p, 4097, o, 16),
        ];
        for (ptr, plen, out_ptr, cap) in bad_cases {
            (count, native_code) = (99, 99);
            let s = unsafe {
                vx_terminal_read_passphrase(ptr, plen, out_ptr, cap, &mut count, &mut native_code)
            };
            assert_eq!((s, count, native_code), (-1, 0, 0));
        }

        let mut ok =
            |ptr, plen, cap| arguments_are_good(ptr, plen, o, cap, &mut count, &mut native_code);
        assert!(ok(p, 4096, 65536));
        assert!(ok(null(), 0, 1));
        assert!(!ok(p, 4097, 65536));
        assert!(!ok(p, 4096, 65537));
        assert!(!ok(p, 0, 0));
        assert_eq!(unsafe { prompt_slice(null(), 0) }, b"");
        assert_eq!(unsafe { prompt_slice(p, 4) }, b"pw: ");
    }

    #[test]
    fn open_flags_include_rdwr_noctty_and_cloexec() {
        assert_eq!(DEV_TTY_OPEN_FLAGS & libc::O_ACCMODE, libc::O_RDWR);
        assert_ne!(DEV_TTY_OPEN_FLAGS & libc::O_NOCTTY, 0);
        assert_ne!(DEV_TTY_OPEN_FLAGS & libc::O_CLOEXEC, 0);
        assert_eq!(
            DEV_TTY_OPEN_FLAGS,
            libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC
        );
    }
}
