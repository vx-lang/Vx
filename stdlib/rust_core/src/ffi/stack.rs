//===- stack.rs - Vx Compiler ----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Task stacks for the second runtime, where many tasks share a few OS threads
// (docs/discussions/waiting_tasks_channels_and_task_errors.md, W3).
//
// A stack never moves, because a task can borrow the locals of its parent. So each task that can
// park gets a fixed stack from a pool, with a guard page below it. `switch` saves the registers
// of the running code on its stack, and continues the code that another stack holds.
//
// With shadow stacks on (arm64's Guarded Control Stack, or Intel CET on x86-64), each stack also
// gets a shadow stack, and `switch` moves both. docs/testing_shadow_stacks_with_qemu.md says how to test this.
//
//===----------------------------------------------------------------------===//

use std::sync::Mutex;

fn page_bytes() -> usize {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// One stack and the guard page below it. The kernel commits a page only when a task touches it.
pub struct Stack {
    /// The start of the mapping. The guard page is the first page.
    map: *mut u8,
    map_bytes: usize,
    /// The shadow stack, when shadow stacks are on.
    shadow: Option<Shadow>,
}

/// A shadow stack from `map_shadow_stack`, with a token in its top word. A switch to the stack
/// names that token. Linux keeps a guard gap next to each shadow-stack mapping, so this needs no
/// guard page of its own.
struct Shadow {
    map: *mut u8,
    bytes: usize,
}

unsafe impl Send for Stack {}

impl Stack {
    /// The lowest address that a task can write.
    pub fn bottom(&self) -> *mut u8 {
        unsafe { self.map.add(page_bytes()) }
    }

    /// The address above the last byte. A stack grows down from here.
    pub fn top(&self) -> *mut u8 {
        unsafe { self.map.add(self.map_bytes) }
    }
}

/// The stacks that no task uses now.
pub struct StackPool {
    stack_bytes: usize,
    /// Shadow stacks were on when the pool started. A program cannot turn them off later.
    shadow: bool,
    free: Mutex<Vec<Stack>>,
}

impl StackPool {
    /// A pool of stacks with room for `stack_bytes` each, rounded up to a page.
    pub fn new(stack_bytes: usize) -> StackPool {
        let shadow = shadow_stacks_are_on();
        let page = page_bytes();
        StackPool {
            stack_bytes: stack_bytes.div_ceil(page) * page,
            shadow,
            free: Mutex::new(Vec::new()),
        }
    }

    /// Gives `stack` a new shadow stack, when shadow stacks are on. False when the kernel gives
    /// no more mappings.
    fn add_shadow(&self, stack: &mut Stack) -> bool {
        if !self.shadow {
            return true;
        }
        // A frame that calls keeps its return address in at least 16 bytes of the stack, and the
        // shadow stack keeps it in 8.
        let page = page_bytes();
        let bytes = (self.stack_bytes / 2).div_ceil(page) * page;
        stack.shadow = map_shadow(bytes).map(|map| Shadow { map, bytes });
        stack.shadow.is_some()
    }

    /// A stack from the pool, or a new one. `None` when the kernel gives no more mappings.
    pub fn take(&self) -> Option<Stack> {
        let reused = self.free.lock().unwrap().pop();
        if let Some(mut stack) = reused {
            if !self.add_shadow(&mut stack) {
                self.free.lock().unwrap().push(stack);
                return None;
            }
            return Some(stack);
        }
        let page = page_bytes();
        let map_bytes = self.stack_bytes + page;
        unsafe {
            let map = libc::mmap(
                std::ptr::null_mut(),
                map_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                MAP_FLAGS,
                -1,
                0,
            );
            if map == libc::MAP_FAILED {
                return None;
            }
            let mut stack = Stack {
                map: map as *mut u8,
                map_bytes,
                shadow: None,
            };
            if libc::mprotect(map, page, libc::PROT_NONE) != 0 {
                drop_mapping(&stack);
                return None;
            }
            // A huge page would commit 2 MiB for a stack that uses a few KiB.
            #[cfg(target_os = "linux")]
            libc::madvise(
                stack.bottom() as *mut libc::c_void,
                self.stack_bytes,
                libc::MADV_NOHUGEPAGE,
            );
            if !self.add_shadow(&mut stack) {
                drop_mapping(&stack);
                return None;
            }
            Some(stack)
        }
    }

    /// Clears `stack` and keeps it for the next task. The next task cannot read the data of the
    /// last one, and the kernel gets the pages back.
    ///
    /// The shadow stack goes back to the kernel. It still holds the return addresses of the
    /// last task, and a token in the middle, so the next task gets a new one.
    pub fn give_back(&self, mut stack: Stack) {
        clear(&stack, self.stack_bytes);
        drop_shadow(&mut stack);
        self.free.lock().unwrap().push(stack);
    }
}

impl Drop for StackPool {
    fn drop(&mut self) {
        for mut stack in self.free.get_mut().unwrap().drain(..) {
            drop_shadow(&mut stack);
            drop_mapping(&stack);
        }
    }
}

#[cfg(target_os = "linux")]
const MAP_FLAGS: libc::c_int =
    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_STACK;
#[cfg(not(target_os = "linux"))]
const MAP_FLAGS: libc::c_int = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

#[cfg(target_os = "linux")]
fn clear(stack: &Stack, bytes: usize) {
    let r = unsafe {
        libc::madvise(
            stack.bottom() as *mut libc::c_void,
            bytes,
            libc::MADV_DONTNEED,
        )
    };
    assert_eq!(r, 0, "madvise of a task stack failed");
}

/// macOS keeps the data of a page after `MADV_DONTNEED`. A new mapping in the same place clears it.
#[cfg(not(target_os = "linux"))]
fn clear(stack: &Stack, bytes: usize) {
    let map = unsafe {
        libc::mmap(
            stack.bottom() as *mut libc::c_void,
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            MAP_FLAGS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    assert!(map != libc::MAP_FAILED, "mmap of a task stack failed");
}

fn drop_mapping(stack: &Stack) {
    let r = unsafe { libc::munmap(stack.map as *mut libc::c_void, stack.map_bytes) };
    assert_eq!(r, 0, "munmap of a task stack failed");
}

fn drop_shadow(stack: &mut Stack) {
    if let Some(shadow) = stack.shadow.take() {
        let r = unsafe { libc::munmap(shadow.map as *mut libc::c_void, shadow.bytes) };
        assert_eq!(r, 0, "munmap of a shadow stack failed");
    }
}

/// A new shadow stack of `bytes`, with a token in its top word, or `None`.
#[cfg(target_os = "linux")]
fn map_shadow(bytes: usize) -> Option<*mut u8> {
    const SYS_MAP_SHADOW_STACK: libc::c_long = 453;
    const SHADOW_STACK_SET_TOKEN: libc::c_long = 1;
    let r = unsafe { libc::syscall(SYS_MAP_SHADOW_STACK, 0, bytes, SHADOW_STACK_SET_TOKEN) };
    (r != -1).then_some(r as *mut u8)
}

#[cfg(not(target_os = "linux"))]
fn map_shadow(_bytes: usize) -> Option<*mut u8> {
    unreachable!("shadow stacks are on only on Linux")
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn shadow_stacks_are_on() -> bool {
    const ARCH_SHSTK_STATUS: libc::c_long = 0x5005;
    const ARCH_SHSTK_SHSTK: u64 = 1;
    let mut status: u64 = 0;
    // A kernel with no shadow stacks gives an error, and then they are off.
    let r = unsafe {
        libc::syscall(
            libc::SYS_arch_prctl,
            ARCH_SHSTK_STATUS,
            &mut status as *mut u64,
        )
    };
    r == 0 && status & ARCH_SHSTK_SHSTK != 0
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn shadow_stacks_are_on() -> bool {
    const PR_GET_SHADOW_STACK_STATUS: libc::c_int = 74;
    const PR_SHADOW_STACK_ENABLE: u64 = 1;
    let mut status: u64 = 0;
    let r = unsafe { libc::prctl(PR_GET_SHADOW_STACK_STATUS, &mut status as *mut u64, 0, 0, 0) };
    r == 0 && status & PR_SHADOW_STACK_ENABLE != 0
}

#[cfg(not(target_os = "linux"))]
fn shadow_stacks_are_on() -> bool {
    false
}

// Shadow stacks (Zicfiss) are currently disabled on riscv64.
// QEMU cannot emulate them either.
#[cfg(all(target_os = "linux", target_arch = "riscv64"))]
fn shadow_stacks_are_on() -> bool {
    false
}

/// The function that the first switch to a new stack calls. It must never return: it ends with a
/// switch to another stack, and nothing switches back to it.
pub type StackEntry = unsafe extern "C" fn(arg: *mut u8) -> !;

/// Prepares `stack` so that the first `switch` to the result calls `entry(arg)` on it.
///
/// # Safety
/// The stack must stay mapped until `entry` switches away for the last time.
pub unsafe fn start_on(stack: &Stack, entry: StackEntry, arg: *mut u8) -> *mut u8 {
    let top = stack.top() as usize & !15;
    // The token in the top word of the shadow stack.
    let token = stack
        .shadow
        .as_ref()
        .map_or(0, |s| s.map as usize + s.bytes - 8);
    arch::first_frame(top as *mut usize, entry, arg, token)
}

/// Saves the registers that a call must keep, stores the stack pointer in `*from`, and continues
/// the code whose stack pointer is `to`. The call returns when another switch gives `*from` back.
///
/// # Safety
/// `to` must come from `start_on` or from an earlier `switch`, and no other code may continue it.
pub unsafe fn switch(from: *mut *mut u8, to: *mut u8) {
    arch::vx_stack_switch(from, to)
}

#[cfg(target_arch = "x86_64")]
mod arch {
    use super::StackEntry;

    // The saved frame, from the stack pointer up: the shadow word, MXCSR and the x87 control word,
    // r15, r14, r13, r12, rbx, rbp, and the address that the switch continues at.
    //
    // The shadow word is the address of the restore token on the shadow stack of the frame, or 0
    // with shadow stacks off. Bit 0 says that the frame is new: no call put `start` on its shadow
    // stack, so the switch jumps to it and does not return to it.
    const SAVED_WORDS: usize = 9;

    // Never inlined: rustc 1.93 inlined this function into a caller in another codegen unit.
    // That unit had no symbol for the private naked `start`, so the link failed.
    #[inline(never)]
    pub unsafe fn first_frame(
        top: *mut usize,
        entry: StackEntry,
        arg: *mut u8,
        shadow_token: usize,
    ) -> *mut u8 {
        // After the switch takes the address of `start`, the stack pointer is a multiple of 16, as
        // a call needs.
        let frame = top.sub(SAVED_WORDS + 2);
        let words: [usize; SAVED_WORDS] = [
            shadow_token | 1,
            0x037F_0000_1F80, // the default MXCSR, and the default x87 control word above it
            0,
            0,
            arg as usize,
            entry as *const () as usize,
            0,
            0,
            start as *const () as usize,
        ];
        std::ptr::copy_nonoverlapping(words.as_ptr(), frame, SAVED_WORDS);
        frame as *mut u8
    }

    // The switch jumps here, so it starts with `endbr64`.
    #[unsafe(naked)]
    unsafe extern "C" fn start() {
        core::arch::naked_asm!("endbr64", "mov rdi, r13", "call r12", "ud2")
    }

    #[unsafe(naked)]
    pub unsafe extern "C" fn vx_stack_switch(from: *mut *mut u8, to: *mut u8) {
        core::arch::naked_asm!(
            "endbr64",
            "push rbp",
            "push rbx",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "sub rsp, 16",
            "stmxcsr [rsp + 8]",
            "fnstcw [rsp + 12]",
            "mov qword ptr [rsp], 0",
            // `rdsspq` reads the shadow-stack pointer. A CPU with shadow stacks off runs it as a
            // no-op, and rax stays 0.
            "xor eax, eax",
            "rdsspq rax",
            "test rax, rax",
            "jz 1f",
            // Move to the shadow stack of `to` (`rstorssp`). Then put a restore token on the old
            // one, below the return address of this switch (`saveprevssp`), and keep its address
            // in the frame that this switch saves.
            "mov rcx, [rsi]",
            "and rcx, -2",
            "rstorssp [rcx]",
            "saveprevssp",
            "sub rax, 8",
            "mov [rsp], rax",
            "1:",
            "mov [rdi], rsp",
            "mov rsp, rsi",
            "ldmxcsr [rsp + 8]",
            "fldcw [rsp + 12]",
            "mov rcx, [rsp]",
            "add rsp, 16",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbx",
            "pop rbp",
            "test cl, 1",
            "jnz 2f",
            "ret",
            "2:",
            "pop rcx",
            "jmp rcx",
        )
    }
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::StackEntry;

    // The saved frame, from the stack pointer up: x19 to x28, x29, x30 (the return address),
    // d8 to d15, FPCR, and the shadow word. 22 words, a multiple of 16 bytes.
    //
    // The shadow word is the address of the token on the shadow stack of the frame, or 0 with
    // shadow stacks off. Bit 0 says that the frame is new: no call put `start` on its shadow
    // stack, so the switch branches to it and does not return to it.
    const SAVED_WORDS: usize = 22;

    // Never inlined: rustc 1.93 inlined this function into a caller in another codegen unit.
    // That unit had no symbol for the private naked `start`, so the link failed.
    #[inline(never)]
    pub unsafe fn first_frame(
        top: *mut usize,
        entry: StackEntry,
        arg: *mut u8,
        shadow_token: usize,
    ) -> *mut u8 {
        let frame = top.sub(SAVED_WORDS);
        std::ptr::write_bytes(frame, 0, SAVED_WORDS);
        *frame.add(0) = entry as *const () as usize; // x19
        *frame.add(1) = arg as usize; // x20
        *frame.add(11) = start as *const () as usize; // x30
        *frame.add(21) = shadow_token | 1;
        frame as *mut u8
    }

    // `hint #38` is `bti jc`: the switch branches here.
    #[unsafe(naked)]
    unsafe extern "C" fn start() {
        core::arch::naked_asm!("hint #38", "mov x0, x20", "blr x19", "brk #1")
    }

    #[unsafe(naked)]
    pub unsafe extern "C" fn vx_stack_switch(from: *mut *mut u8, to: *mut u8) {
        core::arch::naked_asm!(
            "sub sp, sp, #176",
            "stp x19, x20, [sp, #0]",
            "stp x21, x22, [sp, #16]",
            "stp x23, x24, [sp, #32]",
            "stp x25, x26, [sp, #48]",
            "stp x27, x28, [sp, #64]",
            "stp x29, x30, [sp, #80]",
            "stp d8, d9, [sp, #96]",
            "stp d10, d11, [sp, #112]",
            "stp d12, d13, [sp, #128]",
            "stp d14, d15, [sp, #144]",
            "mrs x9, fpcr",
            "str x9, [sp, #160]",
            "str xzr, [sp, #168]",
            // `hint #40` is `chkfeat x16`. It clears bit 0 when shadow stacks are on, and a CPU
            // with no shadow stacks runs it as a no-op.
            "mov x16, #1",
            "hint #40",
            "tbnz x16, #0, 1f",
            // Move to the shadow stack of `to` (`gcsss1`). Then put a token on the old one, and
            // keep its address in the frame that this switch saves (`gcsss2`).
            "ldr x9, [x1, #168]",
            "and x9, x9, #0xfffffffffffffffe",
            "sys #3, c7, c7, #2, x9",
            "sysl x10, #3, c7, c7, #3",
            "str x10, [sp, #168]",
            "1:",
            "mov x9, sp",
            "str x9, [x0]",
            "mov sp, x1",
            "ldr x9, [sp, #160]",
            "msr fpcr, x9",
            "ldr x10, [sp, #168]",
            "ldp x19, x20, [sp, #0]",
            "ldp x21, x22, [sp, #16]",
            "ldp x23, x24, [sp, #32]",
            "ldp x25, x26, [sp, #48]",
            "ldp x27, x28, [sp, #64]",
            "ldp x29, x30, [sp, #80]",
            "ldp d8, d9, [sp, #96]",
            "ldp d10, d11, [sp, #112]",
            "ldp d12, d13, [sp, #128]",
            "ldp d14, d15, [sp, #144]",
            "add sp, sp, #176",
            "tbnz x10, #0, 2f",
            "ret",
            "2:",
            "br x30",
        )
    }
}

#[cfg(target_arch = "riscv64")]
mod arch {
    use super::StackEntry;

    // The saved frame, from the stack pointer up: ra, s0 to s11, fs0 to fs11, FCSR, the shadow
    // word, and one pad word. 28 words, a multiple of 16 bytes.
    //
    // The shadow word is the address of the token on the shadow stack of the frame, or 0 with
    // shadow stacks off. Bit 0 says that the frame is new: no call put `start` on its shadow
    // stack, so the switch jumps to it and does not return to it. RISC-V shadow-stack support
    // (Zicfiss) is not implemented yet; until then, the word only carries the bit.
    const SAVED_WORDS: usize = 28;

    // Never inlined: rustc 1.93 inlined this function into a caller in another codegen unit.
    // That unit had no symbol for the private naked `start`, so the link failed.
    #[inline(never)]
    pub unsafe fn first_frame(
        top: *mut usize,
        entry: StackEntry,
        arg: *mut u8,
        shadow_token: usize,
    ) -> *mut u8 {
        let frame = top.sub(SAVED_WORDS);

        std::ptr::write_bytes(frame, 0, SAVED_WORDS);

        // s1 = entry, s2 = argument
        *frame.add(2) = entry as *const () as usize;
        *frame.add(3) = arg as usize;

        // ra = start trampoline
        *frame.add(0) = start as *const () as usize;

        // Shadow marker: bit 0 indicates a newly-created frame.
        *frame.add(26) = shadow_token | 1;

        frame as *mut u8
    }

    // The switch restores s1 and s2 from the new frame, so `start` finds the entry and the
    // argument that `first_frame` stashed there.
    #[unsafe(naked)]
    unsafe extern "C" fn start() {
        core::arch::naked_asm!("mv a0, s2", "jalr s1", "unimp")
    }

    // The thin LTO step of rustc 1.98 assembles this code again without the D extension of
    // riscv64gc, and fails. So the code turns D on for itself.
    #[unsafe(naked)]
    pub unsafe extern "C" fn vx_stack_switch(from: *mut *mut u8, to: *mut u8) {
        core::arch::naked_asm!(
            ".option push",
            ".option arch, +d",
            "addi sp, sp, -224",
            // Save the return address and callee-saved integer and floating-point state.
            "sd ra, 0(sp)",
            "sd s0, 8(sp)",
            "sd s1, 16(sp)",
            "sd s2, 24(sp)",
            "sd s3, 32(sp)",
            "sd s4, 40(sp)",
            "sd s5, 48(sp)",
            "sd s6, 56(sp)",
            "sd s7, 64(sp)",
            "sd s8, 72(sp)",
            "sd s9, 80(sp)",
            "sd s10, 88(sp)",
            "sd s11, 96(sp)",
            "fsd fs0, 104(sp)",
            "fsd fs1, 112(sp)",
            "fsd fs2, 120(sp)",
            "fsd fs3, 128(sp)",
            "fsd fs4, 136(sp)",
            "fsd fs5, 144(sp)",
            "fsd fs6, 152(sp)",
            "fsd fs7, 160(sp)",
            "fsd fs8, 168(sp)",
            "fsd fs9, 176(sp)",
            "fsd fs10, 184(sp)",
            "fsd fs11, 192(sp)",
            "frcsr t0",
            "sd t0, 200(sp)",
            // RISC-V shadow stacks are not implemented yet; resumed frames have a zero marker.
            "sd zero, 208(sp)",
            "sd zero, 216(sp)",
            // Save the current stack pointer and switch to the destination stack.
            "mv t0, sp",
            "sd t0, 0(a0)",
            "mv sp, a1",
            // Restore the destination frame.
            "ld t0, 208(sp)",
            "ld ra, 0(sp)",
            "ld s0, 8(sp)",
            "ld s1, 16(sp)",
            "ld s2, 24(sp)",
            "ld s3, 32(sp)",
            "ld s4, 40(sp)",
            "ld s5, 48(sp)",
            "ld s6, 56(sp)",
            "ld s7, 64(sp)",
            "ld s8, 72(sp)",
            "ld s9, 80(sp)",
            "ld s10, 88(sp)",
            "ld s11, 96(sp)",
            "fld fs0, 104(sp)",
            "fld fs1, 112(sp)",
            "fld fs2, 120(sp)",
            "fld fs3, 128(sp)",
            "fld fs4, 136(sp)",
            "fld fs5, 144(sp)",
            "fld fs6, 152(sp)",
            "fld fs7, 160(sp)",
            "fld fs8, 168(sp)",
            "fld fs9, 176(sp)",
            "fld fs10, 184(sp)",
            "fld fs11, 192(sp)",
            "ld t1, 200(sp)",
            "fscsr t1",
            "addi sp, sp, 224",
            // Keep the new-frame marker check for the future Zicfiss distinction.
            "andi t0, t0, 1",
            "bnez t0, 1f",
            "ret",
            "1:",
            "jr ra",
            ".option pop",
        );
    }
}

/// Turns on shadow stacks for this thread, with a system call that returns through no
/// function. False when the CPU or the kernel has none.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn turn_on_shadow_stacks() -> bool {
    const ARCH_SHSTK_ENABLE: i64 = 0x5001;
    const ARCH_SHSTK_SHSTK: i64 = 1;
    let r: i64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") libc::SYS_arch_prctl => r,
            in("rdi") ARCH_SHSTK_ENABLE,
            in("rsi") ARCH_SHSTK_SHSTK,
            lateout("rcx") _,
            lateout("r11") _,
        );
    }
    r == 0
}

/// Turns on shadow stacks for this thread, with a system call that returns through no
/// function. False when the CPU or the kernel has none.
#[cfg(all(test, target_os = "linux", target_arch = "aarch64"))]
#[inline(always)]
pub(crate) fn turn_on_shadow_stacks() -> bool {
    const PR_SET_SHADOW_STACK_STATUS: i64 = 75;
    const PR_SHADOW_STACK_ENABLE: i64 = 1;
    let r: i64;
    unsafe {
        core::arch::asm!(
            "svc #0",
            inlateout("x0") PR_SET_SHADOW_STACK_STATUS => r,
            in("x1") PR_SHADOW_STACK_ENABLE,
            in("x2") 0,
            in("x3") 0,
            in("x4") 0,
            in("x8") libc::SYS_prctl,
        );
    }
    r == 0
}

/// A test with shadow stacks found none. When VX_REQUIRE_SHADOW_STACKS is not empty, as in CI,
/// the test fails. Otherwise it passes and says that it checked nothing.
#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) fn found_no_shadow_stacks() {
    let message = "this CPU or kernel has no shadow stacks, so the test checked nothing";
    if std::env::var_os("VX_REQUIRE_SHADOW_STACKS").is_some_and(|v| !v.is_empty()) {
        panic!("{message}, and VX_REQUIRE_SHADOW_STACKS is set");
    }
    eprintln!("{message}");
}

/// Closes each file that a child of `fork` got from the test program, except standard input,
/// output and error. Another test can close a socket while the child holds a copy, and the peer
/// then sees the close only when the child ends.
#[cfg(test)]
pub(crate) fn close_the_files_of_the_parent() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if unsafe { libc::close_range(3, libc::c_uint::MAX, 0) } == 0 {
        return;
    }
    // Another system, or an old kernel, has no `close_range`.
    let limit = unsafe { libc::sysconf(libc::_SC_OPEN_MAX) }.clamp(3, 1 << 16);
    for fd in 3..limit as libc::c_int {
        unsafe { libc::close(fd) };
    }
}

// To run these tests for aarch64 on an x86_64 machine, install qemu-user and
// gcc-aarch64-linux-gnu, and set:
//   CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
//   CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"
// Then run `cargo test --lib --target aarch64-unknown-linux-gnu stack` in stdlib/rust_core.
#[cfg(test)]
mod tests {
    use super::*;

    const STACK_BYTES: usize = 256 << 10;

    /// What a test task shares with the test.
    struct Switches {
        test: *mut u8,
        task: *mut u8,
        stack_bottom: usize,
        stack_top: usize,
        /// The address of a local of the task, which shows on which stack it ran.
        local_at: usize,
        rounds: u64,
        task_result: u64,
    }

    /// Keeps twelve integers and twelve floats live across each call of `between`, so the
    /// switch carries more values than a call may change. The compiler may put some of them on
    /// the stack, which no switch loses, so this test catches the values that it keeps in a
    /// register. On riscv64, `a_switch_keeps_every_callee_saved_register` checks each
    /// callee-saved register by name.
    fn live_values(rounds: u64, mut between: impl FnMut()) -> u64 {
        let (mut a, mut b, mut c, mut d, mut e, mut f) = (1u64, 2u64, 3u64, 5u64, 7u64, 11u64);
        let (mut g, mut h, mut i, mut j, mut k, mut l) = (13u64, 17u64, 19u64, 23u64, 29u64, 31u64);
        let (mut m, mut n, mut o, mut p, mut q, mut r) =
            (1.5f64, 2.5f64, 3.5f64, 4.5f64, 5.5f64, 6.5f64);
        let (mut s, mut t, mut u, mut v, mut w, mut x) =
            (7.5f64, 8.5f64, 9.5f64, 10.5f64, 11.5f64, 12.5f64);
        for round in 0..rounds {
            a = a.wrapping_mul(31).wrapping_add(round);
            b = b.rotate_left(7) ^ a;
            c = c.wrapping_add(b).wrapping_mul(3);
            d ^= c.rotate_right(11);
            e = e.wrapping_sub(d) ^ round;
            f = f.wrapping_mul(5).wrapping_add(e);
            g = g.rotate_left(13) ^ f;
            h = h.wrapping_add(g).wrapping_mul(7);
            i ^= h.rotate_right(9);
            j = j.wrapping_mul(3).wrapping_add(i);
            k = k.wrapping_sub(j) ^ round;
            l = l.rotate_right(5) ^ k;
            let step = (round % 7) as f64;
            m = m * 0.75 + step;
            n = n * 0.5 + m;
            o = o * 0.25 + n;
            p = p * 0.125 + o;
            q = q * 0.75 - p;
            r = r * 0.5 - q;
            s = s * 0.25 - r;
            t = t * 0.125 - s;
            u = u * 0.75 + t;
            v = v * 0.5 + u;
            w = w * 0.25 + v;
            x = x * 0.125 - w;
            between();
        }
        let floats = [m, n, o, p, q, r, s, t, u, v, w, x].map(f64::to_bits);
        [a, b, c, d, e, f, g, h, i, j, k, l]
            .into_iter()
            .chain(floats)
            .fold(0, |hash, v| hash.wrapping_mul(1_000_003) ^ v)
    }

    unsafe extern "C" fn count_rounds(arg: *mut u8) -> ! {
        let s = arg as *mut Switches;
        let local = 0u8;
        (*s).local_at = &local as *const u8 as usize;
        (*s).task_result = live_values((*s).rounds, || switch(&raw mut (*s).task, (*s).test));
        switch(&raw mut (*s).task, (*s).test);
        unreachable!("nothing continues a task that ended");
    }

    #[test]
    fn a_task_runs_on_its_own_stack_and_keeps_its_state_across_switches() {
        let pool = StackPool::new(STACK_BYTES);
        let stack = pool.take().expect("a stack");
        let mut s = Switches {
            test: std::ptr::null_mut(),
            task: std::ptr::null_mut(),
            stack_bottom: stack.bottom() as usize,
            stack_top: stack.top() as usize,
            local_at: 0,
            rounds: 1000,
            task_result: 0,
        };
        let rounds = s.rounds;
        let p = &raw mut s;
        let test_result = unsafe {
            (*p).task = start_on(&stack, count_rounds, p as *mut u8);
            live_values(rounds + 1, || switch(&raw mut (*p).test, (*p).task))
        };
        assert!(
            (s.stack_bottom..s.stack_top).contains(&s.local_at),
            "the task ran on another stack"
        );
        assert_eq!(
            s.task_result,
            live_values(rounds, || ()),
            "the task lost a value"
        );
        assert_eq!(
            test_result,
            live_values(rounds + 1, || ()),
            "the test lost a value"
        );
        pool.give_back(stack);
    }

    // A call must keep s0 to s11 and fs0 to fs11. This function puts a known value from
    // `table` in each register, switches to another stack and back through the C switch, and
    // returns the number of the first register that came back with another value (0 when all
    // match). It names the registers in asm, so the compiler cannot keep a value on the stack
    // instead. It turns D on for the reason that `vx_stack_switch` gives.
    #[cfg(target_arch = "riscv64")]
    #[unsafe(naked)]
    unsafe extern "C" fn check_callee_saved_registers(
        from: *mut *mut u8,
        to: *mut u8,
        switch: *const (),
        table: *const u64,
    ) -> i32 {
        core::arch::naked_asm!(
            ".option push",
            ".option arch, +d",
            "addi sp, sp, -256",
            "sd ra, 0(sp)",
            "sd s0, 8(sp)",
            "sd s1, 16(sp)",
            "sd s2, 24(sp)",
            "sd s3, 32(sp)",
            "sd s4, 40(sp)",
            "sd s5, 48(sp)",
            "sd s6, 56(sp)",
            "sd s7, 64(sp)",
            "sd s8, 72(sp)",
            "sd s9, 80(sp)",
            "sd s10, 88(sp)",
            "sd s11, 96(sp)",
            "fsd fs0, 104(sp)",
            "fsd fs1, 112(sp)",
            "fsd fs2, 120(sp)",
            "fsd fs3, 128(sp)",
            "fsd fs4, 136(sp)",
            "fsd fs5, 144(sp)",
            "fsd fs6, 152(sp)",
            "fsd fs7, 160(sp)",
            "fsd fs8, 168(sp)",
            "fsd fs9, 176(sp)",
            "fsd fs10, 184(sp)",
            "fsd fs11, 192(sp)",
            "sd a3, 224(sp)",
            "ld t0, 0(a3)",
            "mv s0, t0",
            "ld t0, 8(a3)",
            "mv s1, t0",
            "ld t0, 16(a3)",
            "mv s2, t0",
            "ld t0, 24(a3)",
            "mv s3, t0",
            "ld t0, 32(a3)",
            "mv s4, t0",
            "ld t0, 40(a3)",
            "mv s5, t0",
            "ld t0, 48(a3)",
            "mv s6, t0",
            "ld t0, 56(a3)",
            "mv s7, t0",
            "ld t0, 64(a3)",
            "mv s8, t0",
            "ld t0, 72(a3)",
            "mv s9, t0",
            "ld t0, 80(a3)",
            "mv s10, t0",
            "ld t0, 88(a3)",
            "mv s11, t0",
            "ld t0, 96(a3)",
            "fmv.d.x fs0, t0",
            "ld t0, 104(a3)",
            "fmv.d.x fs1, t0",
            "ld t0, 112(a3)",
            "fmv.d.x fs2, t0",
            "ld t0, 120(a3)",
            "fmv.d.x fs3, t0",
            "ld t0, 128(a3)",
            "fmv.d.x fs4, t0",
            "ld t0, 136(a3)",
            "fmv.d.x fs5, t0",
            "ld t0, 144(a3)",
            "fmv.d.x fs6, t0",
            "ld t0, 152(a3)",
            "fmv.d.x fs7, t0",
            "ld t0, 160(a3)",
            "fmv.d.x fs8, t0",
            "ld t0, 168(a3)",
            "fmv.d.x fs9, t0",
            "ld t0, 176(a3)",
            "fmv.d.x fs10, t0",
            "ld t0, 184(a3)",
            "fmv.d.x fs11, t0",
            "jalr a2",
            "ld a3, 224(sp)",
            "li a0, 1",
            "ld t0, 0(a3)",
            "bne s0, t0, 9f",
            "li a0, 2",
            "ld t0, 8(a3)",
            "bne s1, t0, 9f",
            "li a0, 3",
            "ld t0, 16(a3)",
            "bne s2, t0, 9f",
            "li a0, 4",
            "ld t0, 24(a3)",
            "bne s3, t0, 9f",
            "li a0, 5",
            "ld t0, 32(a3)",
            "bne s4, t0, 9f",
            "li a0, 6",
            "ld t0, 40(a3)",
            "bne s5, t0, 9f",
            "li a0, 7",
            "ld t0, 48(a3)",
            "bne s6, t0, 9f",
            "li a0, 8",
            "ld t0, 56(a3)",
            "bne s7, t0, 9f",
            "li a0, 9",
            "ld t0, 64(a3)",
            "bne s8, t0, 9f",
            "li a0, 10",
            "ld t0, 72(a3)",
            "bne s9, t0, 9f",
            "li a0, 11",
            "ld t0, 80(a3)",
            "bne s10, t0, 9f",
            "li a0, 12",
            "ld t0, 88(a3)",
            "bne s11, t0, 9f",
            "li a0, 13",
            "ld t0, 96(a3)",
            "fmv.x.d t1, fs0",
            "bne t1, t0, 9f",
            "li a0, 14",
            "ld t0, 104(a3)",
            "fmv.x.d t1, fs1",
            "bne t1, t0, 9f",
            "li a0, 15",
            "ld t0, 112(a3)",
            "fmv.x.d t1, fs2",
            "bne t1, t0, 9f",
            "li a0, 16",
            "ld t0, 120(a3)",
            "fmv.x.d t1, fs3",
            "bne t1, t0, 9f",
            "li a0, 17",
            "ld t0, 128(a3)",
            "fmv.x.d t1, fs4",
            "bne t1, t0, 9f",
            "li a0, 18",
            "ld t0, 136(a3)",
            "fmv.x.d t1, fs5",
            "bne t1, t0, 9f",
            "li a0, 19",
            "ld t0, 144(a3)",
            "fmv.x.d t1, fs6",
            "bne t1, t0, 9f",
            "li a0, 20",
            "ld t0, 152(a3)",
            "fmv.x.d t1, fs7",
            "bne t1, t0, 9f",
            "li a0, 21",
            "ld t0, 160(a3)",
            "fmv.x.d t1, fs8",
            "bne t1, t0, 9f",
            "li a0, 22",
            "ld t0, 168(a3)",
            "fmv.x.d t1, fs9",
            "bne t1, t0, 9f",
            "li a0, 23",
            "ld t0, 176(a3)",
            "fmv.x.d t1, fs10",
            "bne t1, t0, 9f",
            "li a0, 24",
            "ld t0, 184(a3)",
            "fmv.x.d t1, fs11",
            "bne t1, t0, 9f",
            "li a0, 0",
            "9:",
            "ld ra, 0(sp)",
            "ld s0, 8(sp)",
            "ld s1, 16(sp)",
            "ld s2, 24(sp)",
            "ld s3, 32(sp)",
            "ld s4, 40(sp)",
            "ld s5, 48(sp)",
            "ld s6, 56(sp)",
            "ld s7, 64(sp)",
            "ld s8, 72(sp)",
            "ld s9, 80(sp)",
            "ld s10, 88(sp)",
            "ld s11, 96(sp)",
            "fld fs0, 104(sp)",
            "fld fs1, 112(sp)",
            "fld fs2, 120(sp)",
            "fld fs3, 128(sp)",
            "fld fs4, 136(sp)",
            "fld fs5, 144(sp)",
            "fld fs6, 152(sp)",
            "fld fs7, 160(sp)",
            "fld fs8, 168(sp)",
            "fld fs9, 176(sp)",
            "fld fs10, 184(sp)",
            "fld fs11, 192(sp)",
            "addi sp, sp, 256",
            "ret",
            ".option pop",
        )
    }

    #[cfg(target_arch = "riscv64")]
    #[test]
    fn a_switch_keeps_every_callee_saved_register() {
        let table: [u64; 24] = [
            0x0102030405060708,
            0x1112131415161718,
            0x2122232425262728,
            0x3132333435363738,
            0x4142434445464748,
            0x5152535455565758,
            0x6162636465666768,
            0x7172737475767778,
            0x8182838485868788,
            0x9192939495969798,
            0xa1a2a3a4a5a6a7a8,
            0xb1b2b3b4b5b6b7b8,
            0x3ff4000000000000,
            0x4004000000000000,
            0x400e000000000000,
            0x4014000000000000,
            0x4019000000000000,
            0x401e000000000000,
            0x4021800000000000,
            0x4024000000000000,
            0x4026800000000000,
            0x4029000000000000,
            0x402b800000000000,
            0x402e000000000000,
        ];
        let pool = StackPool::new(STACK_BYTES);
        let stack = pool.take().expect("a stack");

        struct Bounce {
            main: *mut u8,
            task: *mut u8,
        }
        unsafe extern "C" fn bounce(arg: *mut u8) -> ! {
            let b = arg as *mut Bounce;
            switch(&raw mut (*b).task, (*b).main);
            unreachable!("nothing continues a task that ended");
        }

        let mut b = Bounce {
            main: std::ptr::null_mut(),
            task: std::ptr::null_mut(),
        };
        let p = &raw mut b;
        let bad = unsafe {
            (*p).task = start_on(&stack, bounce, p as *mut u8);
            check_callee_saved_registers(
                &raw mut b.main,
                b.task,
                super::arch::vx_stack_switch as *const (),
                table.as_ptr(),
            )
        };
        assert_eq!(bad, 0, "the switch lost the value of register {bad}");
        pool.give_back(stack);
    }

    #[test]
    fn a_stack_that_goes_back_to_the_pool_is_cleared() {
        let pool = StackPool::new(STACK_BYTES);
        let stack = pool.take().expect("a stack");
        let bottom = stack.bottom();
        unsafe {
            std::ptr::write_bytes(bottom, 0xAB, STACK_BYTES);
        }
        pool.give_back(stack);
        let again = pool.take().expect("a stack");
        assert_eq!(again.bottom(), bottom, "the pool gives the same stack back");
        let bytes = unsafe { std::slice::from_raw_parts(again.bottom(), STACK_BYTES) };
        assert!(
            bytes.iter().all(|&b| b == 0),
            "the stack still holds data of the last task"
        );
        pool.give_back(again);
    }

    #[test]
    #[cfg_attr(
        target_arch = "riscv64",
        ignore = "the guard-page fault wedges under qemu-riscv64; a native board says whether the test is right"
    )]
    fn a_write_below_a_stack_faults_on_its_guard_page() {
        let pool = StackPool::new(STACK_BYTES);
        let stack = pool.take().expect("a stack");
        let below = unsafe { stack.bottom().sub(1) };
        // The write must fault, so it runs in a child process.
        let child = unsafe { libc::fork() };
        assert!(child >= 0, "fork failed");
        if child == 0 {
            close_the_files_of_the_parent();
            unsafe {
                std::ptr::write_volatile(below, 1);
                libc::_exit(0);
            }
        }
        let mut status = 0;
        unsafe { libc::waitpid(child, &mut status, 0) };
        assert!(
            libc::WIFSIGNALED(status),
            "the write below the stack did not fault"
        );
        let signal = libc::WTERMSIG(status);
        assert!(
            signal == libc::SIGSEGV || signal == libc::SIGBUS,
            "signal {signal}"
        );
        pool.give_back(stack);
    }

    /// The rounding mode is stored in MXCSR on x86_64, FPCR on aarch64, and
    /// fcsr on riscv64.
    #[cfg(target_arch = "x86_64")]
    mod fp {
        pub const DEFAULT: u64 = 0x1F80;
        pub const ROUND_TOWARD_ZERO: u64 = 0x6000;

        pub fn control() -> u64 {
            let mut csr: u32 = 0;
            unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr) };
            csr as u64
        }

        pub fn set_control(csr: u64) {
            let csr = csr as u32;
            unsafe { core::arch::asm!("ldmxcsr [{}]", in(reg) &csr) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod fp {
        pub const DEFAULT: u64 = 0;
        pub const ROUND_TOWARD_ZERO: u64 = 0b11 << 22;

        pub fn control() -> u64 {
            let fpcr: u64;
            unsafe { core::arch::asm!("mrs {}, fpcr", out(reg) fpcr) };
            fpcr
        }

        pub fn set_control(fpcr: u64) {
            unsafe { core::arch::asm!("msr fpcr, {}", in(reg) fpcr) };
        }
    }

    #[cfg(target_arch = "riscv64")]
    mod fp {
        pub const DEFAULT: u64 = 0;
        pub const ROUND_TOWARD_ZERO: u64 = 1 << 5;

        pub fn control() -> u64 {
            let csr: u64;
            unsafe { core::arch::asm!("frcsr {}", out(reg) csr) };
            csr
        }

        pub fn set_control(csr: u64) {
            // The old value goes to x0, which discards it: `fscsr rd, rs` always reads back.
            unsafe { core::arch::asm!("fscsr x0, {}", in(reg) csr) };
        }
    }

    /// The rounding mode that a new task saw, and the stack pointers of the switch.
    struct Rounding {
        test: *mut u8,
        task: *mut u8,
        task_saw: u64,
    }

    unsafe extern "C" fn read_rounding(arg: *mut u8) -> ! {
        let r = arg as *mut Rounding;
        (*r).task_saw = fp::control();
        switch(&raw mut (*r).task, (*r).test);
        unreachable!("nothing continues a task that ended");
    }

    /// A task starts with the default rounding mode, and a switch keeps the rounding mode of
    /// each stack.
    #[test]
    fn each_stack_keeps_its_own_rounding_mode() {
        let pool = StackPool::new(STACK_BYTES);
        let stack = pool.take().expect("a stack");
        let mut r = Rounding {
            test: std::ptr::null_mut(),
            task: std::ptr::null_mut(),
            task_saw: 0,
        };
        let p = &raw mut r;
        let before = fp::control();
        fp::set_control(before | fp::ROUND_TOWARD_ZERO);
        unsafe {
            (*p).task = start_on(&stack, read_rounding, p as *mut u8);
            switch(&raw mut (*p).test, (*p).task);
        }
        let after = fp::control();
        fp::set_control(before);
        assert_eq!(
            r.task_saw,
            fp::DEFAULT,
            "a new task did not start with the default rounding mode"
        );
        assert_eq!(
            after,
            before | fp::ROUND_TOWARD_ZERO,
            "the switch back lost the rounding mode"
        );
        pool.give_back(stack);
    }

    /// Exit codes of the child process.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    const NO_SHADOW_STACKS: i32 = 77;

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn tasks_switch_with_shadow_stacks_on() {
        // A return to a frame from before shadow stacks were on fails, so the child turns them
        // on, and then ends with `_exit`, which does not return.
        let child = unsafe { libc::fork() };
        assert!(child >= 0, "fork failed");
        if child == 0 {
            close_the_files_of_the_parent();
            if !turn_on_shadow_stacks() {
                unsafe { libc::_exit(NO_SHADOW_STACKS) };
            }
            let pool = StackPool::new(STACK_BYTES);
            assert!(pool.shadow, "the pool did not see the shadow stacks");
            // Twice, so that a stack from the pool also gets a working shadow stack.
            for _ in 0..2 {
                let stack = pool.take().expect("a stack");
                assert!(stack.shadow.is_some(), "the stack has no shadow stack");
                let mut s = Switches {
                    test: std::ptr::null_mut(),
                    task: std::ptr::null_mut(),
                    stack_bottom: stack.bottom() as usize,
                    stack_top: stack.top() as usize,
                    local_at: 0,
                    rounds: 100,
                    task_result: 0,
                };
                let rounds = s.rounds;
                let p = &raw mut s;
                let test_result = unsafe {
                    (*p).task = start_on(&stack, count_rounds, p as *mut u8);
                    live_values(rounds + 1, || switch(&raw mut (*p).test, (*p).task))
                };
                assert_eq!(s.task_result, live_values(rounds, || ()));
                assert_eq!(test_result, live_values(rounds + 1, || ()));
                pool.give_back(stack);
            }
            unsafe { libc::_exit(0) };
        }
        let mut status = 0;
        unsafe { libc::waitpid(child, &mut status, 0) };
        if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == NO_SHADOW_STACKS {
            found_no_shadow_stacks();
            return;
        }
        assert!(
            libc::WIFEXITED(status),
            "the child stopped with signal {}: a switch broke the shadow stack, or a check failed",
            libc::WTERMSIG(status)
        );
        assert_eq!(libc::WEXITSTATUS(status), 0, "a check in the child failed");
    }
}
