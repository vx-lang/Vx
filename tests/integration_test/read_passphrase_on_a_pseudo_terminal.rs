//===- read_passphrase_on_a_pseudo_terminal.rs - Vx Compiler ---*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `std::terminal::read_passphrase` reads from the terminal of the program, `/dev/tty`. These tests
// give a Vx program a pseudo-terminal as its terminal and type at each prompt. They check what
// the program got, that the terminal never showed a passphrase, and that the terminal shows a
// plain line again after the prompts. The second test starts the program in the background of
// an interactive bash, as `program &` and `fg` do. The unit tests in
// `stdlib/rust_core/src/io/terminal.rs` check each key on a pseudo-terminal without `/dev/tty`.
//
//===----------------------------------------------------------------------===//

use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Five prompts, then a plain read of standard input. It prints each passphrase in hex, so a
/// passphrase never shows as text.
const PROGRAM: &str = r#"import core::ct;
import core::result;
import std::ct_bytes;
import std::io;
import std::string;
import std::terminal;
import std::vec;

fn hex_digit(d : u8) -> u8 {
  if d < 10u8 {
    return 48u8 + d;
  }
  return 87u8 + d;
}

fn ask(input : &mut Stdin, prompt : &String, max : i32) -> void {
  match read_passphrase(input, prompt, max) {
    Result<SecretBytes, PassphraseError>::Ok(p) => {
      let mut hex = String::new();
      for i in 0..p.len() {
        let b = p[i].declassify();
        hex.push_ascii(hex_digit(b / 16u8));
        hex.push_ascii(hex_digit(b % 16u8));
      }
      println!("got {} bytes: {}", p.len(), hex);
    }
    Result<SecretBytes, PassphraseError>::Err(e) => {
      match e {
        PassphraseError::NoTerminal => {
          println!("NoTerminal");
        }
        PassphraseError::Cancelled => {
          println!("Cancelled");
        }
        PassphraseError::EndOfInput => {
          println!("EndOfInput");
        }
        PassphraseError::TooLong => {
          println!("TooLong");
        }
        PassphraseError::Os(n) => {
          println!("Os {}", n);
        }
      }
    }
  }
}

fn main(root : Root) -> i32 {
  let mut input = root.stdin;
  ask(&mut input, &String::from_literal("P1: "), 64);
  ask(&mut input, &String::from_literal("P2: "), 64);
  ask(&mut input, &String::from_literal("P3: "), 64);
  ask(&mut input, &String::from_literal("P4: "), 4);
  ask(&mut input, &String::from_literal("P5: "), 4);
  let mut buffer = Vec<u8>::new();
  for _i in 0..64 {
    buffer.push(0u8);
  }
  match input.read(&mut buffer) {
    Result<u64, StdioError>::Ok(n) => {
      println!("plain line: {} bytes", n);
    }
    Result<u64, StdioError>::Err(_e) => {
      println!("plain line: error");
    }
  }
  return 0;
}
"#;

/// What the user types at each prompt, and the line that the program prints for it.
const STEPS: [(&[u8], &[u8], &str); 5] = [
    (b"P1: ", b"hunter2\r", "got 7 bytes: 68756e74657232"),
    (b"P2: ", b"ab\x03", "Cancelled"),
    (b"P3: ", b"\x04", "EndOfInput"),
    (b"P4: ", b"abcde\r", "TooLong"),
    (b"P5: ", b"abcde\x15xy\x7fz\r", "got 2 bytes: 787a"),
];

/// The lines that the program prints, in order.
fn expected_lines() -> Vec<&'static str> {
    let mut lines: Vec<&str> = STEPS.iter().map(|(_, _, line)| *line).collect();
    lines.push("plain line: 8 bytes");
    lines
}

/// A new, empty directory for one test, with the program built in it as `ask`.
fn build_program(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ask.vx"), PROGRAM).unwrap();
    let built = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .current_dir(&dir)
        .args(["--action", "emit-exe", "ask.vx", "-o", "ask"])
        .output()
        .expect("failed to run vxc");
    assert!(
        built.status.success(),
        "vxc did not build the program: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    dir
}

/// A new pseudo-terminal: the side the test types into, and the side the program reads.
fn open_pty() -> (OwnedFd, OwnedFd) {
    let (mut typing, mut reading) = (-1, -1);
    let made = unsafe {
        libc::openpty(
            &mut typing,
            &mut reading,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(
        made,
        0,
        "openpty failed: {}",
        std::io::Error::last_os_error()
    );
    unsafe { (OwnedFd::from_raw_fd(typing), OwnedFd::from_raw_fd(reading)) }
}

/// Start `command` in a new session whose terminal is the pseudo-terminal `reading`, which is
/// also its standard input. Its `/dev/tty` is then the pseudo-terminal.
fn start_on_the_terminal(command: &mut Command, reading: &OwnedFd) -> Child {
    command.stdin(Stdio::from(reading.try_clone().unwrap()));
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() < 0 || libc::ioctl(0, libc::TIOCSCTTY, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command.spawn().expect("failed to start the program")
}

/// Read what the terminal shows until it shows `pattern` after byte `from` of `shown`. Give the
/// index just past `pattern`.
fn wait_for(typing: &OwnedFd, shown: &mut Vec<u8>, from: usize, pattern: &[u8]) -> usize {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(i) = shown[from..]
            .windows(pattern.len())
            .position(|w| w == pattern)
        {
            return from + i + pattern.len();
        }
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(
            !left.is_zero(),
            "the terminal did not show {:?}. It showed: {:?}",
            String::from_utf8_lossy(pattern),
            String::from_utf8_lossy(shown)
        );
        let mut poll = libc::pollfd {
            fd: typing.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ready = unsafe { libc::poll(&mut poll, 1, left.as_millis().min(1000) as i32) };
        if ready == 1 {
            let mut chunk = [0u8; 4096];
            let n =
                unsafe { libc::read(typing.as_raw_fd(), chunk.as_mut_ptr().cast(), chunk.len()) };
            assert!(
                n > 0,
                "the terminal closed. It showed: {:?}",
                String::from_utf8_lossy(shown)
            );
            shown.extend_from_slice(&chunk[..n as usize]);
        }
    }
}

fn type_bytes(typing: &OwnedFd, keys: &[u8]) {
    let n = unsafe { libc::write(typing.as_raw_fd(), keys.as_ptr().cast(), keys.len()) };
    assert_eq!(n, keys.len() as isize, "a write to the terminal failed");
}

/// Type at each prompt of `STEPS`, then type a plain line. Give the index in `shown` after the
/// plain line.
fn answer_the_prompts(typing: &OwnedFd, shown: &mut Vec<u8>, mut at: usize) -> usize {
    for (prompt, keys, _) in STEPS {
        at = wait_for(typing, shown, at, prompt);
        type_bytes(typing, keys);
        // The program writes a newline after it restores the terminal settings.
        at = wait_for(typing, shown, at, b"\r\n");
    }
    // The settings are back, so the terminal shows this line as the user types it.
    type_bytes(typing, b"visible\r");
    wait_for(typing, shown, at, b"visible")
}

/// Wait at most 30 seconds for `child` to end.
fn wait_until_it_ends(child: &mut Child) -> ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("the program did not end");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The terminal never showed what the user typed at a prompt.
fn assert_no_passphrase_shown(shown: &[u8]) {
    let on_screen = String::from_utf8_lossy(shown);
    for typed in ["hunter2", "abcde", "xz"] {
        assert!(
            !on_screen.contains(typed),
            "the terminal showed {typed:?}: {on_screen:?}"
        );
    }
}

#[test]
fn read_passphrase_reads_the_terminal_of_the_program_with_the_echo_off() {
    let dir = build_program("read_passphrase_on_a_pseudo_terminal");
    let (typing, reading) = open_pty();
    let mut program = Command::new(dir.join("ask"));
    program.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = start_on_the_terminal(&mut program, &reading);
    drop(reading);

    let mut shown = Vec::new();
    answer_the_prompts(&typing, &mut shown, 0);
    let status = wait_until_it_ends(&mut child);
    let mut printed = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut printed)
        .unwrap();
    let lines: Vec<&str> = printed.lines().collect();
    assert_eq!(lines, expected_lines(), "the program printed: {printed}");
    assert_no_passphrase_shown(&shown);
    assert!(status.success(), "the program failed: {status:?}");
}

/// A program that starts in the background reads the settings of the terminal while the shell's
/// line editor has them: echo and line mode off. It must stop there, and read them only after
/// `fg`. Else it puts the settings of the line editor back, and its plain read gets one byte.
#[test]
fn read_passphrase_in_a_background_job_restores_the_foreground_settings() {
    let dir = build_program("read_passphrase_in_a_background_job");
    let (typing, reading) = open_pty();
    let mut shell = Command::new("bash");
    shell
        .args(["--norc", "--noprofile", "-i"])
        .current_dir(&dir)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("PS1", "$ ")
        .env("TERM", "xterm")
        .stdout(Stdio::from(reading.try_clone().unwrap()))
        .stderr(Stdio::from(reading.try_clone().unwrap()));
    let mut child = start_on_the_terminal(&mut shell, &reading);
    drop(reading);

    let mut shown = Vec::new();
    let mut at = wait_for(&typing, &mut shown, 0, b"$ ");
    // `set -b` reports the stop at once. The job asks one second later, while the line editor
    // of bash has the terminal.
    type_bytes(&typing, b"set -b; (sleep 1; ./ask) &\r");
    at = wait_for(&typing, &mut shown, at, b"Stopped");
    type_bytes(&typing, b"fg\r");
    let job = at;
    at = answer_the_prompts(&typing, &mut shown, at);
    let end = wait_for(&typing, &mut shown, at, b"plain line: ");
    wait_for(&typing, &mut shown, end, b"\r\n");
    type_bytes(&typing, b"exit\r");
    wait_until_it_ends(&mut child);

    // The program prints each line to the terminal as it goes.
    let on_screen = String::from_utf8_lossy(&shown[job..]).replace('\r', "");
    for line in expected_lines() {
        assert!(
            on_screen.contains(&format!("{line}\n")),
            "the program did not print {line:?}. The terminal showed: {on_screen:?}"
        );
    }
    assert_no_passphrase_shown(&shown);
}
