//===- tsan.rs - Vx Compiler -----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The calls of ThreadSanitizer that the runtime makes when the program runs under it
// (`vxc --sanitize=thread`). This library is not built for ThreadSanitizer, so it does not see
// the futexes under a Rust `Mutex`, or the switch of the shared runtime to the stack of a task.
// These calls tell it. Without ThreadSanitizer, the program has none of these functions, and
// each call does nothing.
//
//===----------------------------------------------------------------------===//

use std::ffi::{c_void, CStr};
use std::sync::OnceLock;

/// `__tsan_switch_to_fiber` does not order the two fibers.
const NO_SYNC: u32 = 1;

type Order = unsafe extern "C" fn(*const c_void);
type Current = unsafe extern "C" fn() -> *mut c_void;
type Create = unsafe extern "C" fn(u32) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type Switch = unsafe extern "C" fn(*mut c_void, u32);
type Range = unsafe extern "C" fn(usize, usize);

struct Hooks {
    acquire: Order,
    release: Order,
    current_fiber: Current,
    create_fiber: Create,
    destroy_fiber: Destroy,
    switch_to_fiber: Switch,
    new_memory: Range,
    free_memory: Range,
}

fn hooks() -> Option<&'static Hooks> {
    static HOOKS: OnceLock<Option<Hooks>> = OnceLock::new();
    HOOKS
        .get_or_init(|| {
            let find = |name: &CStr| unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
            let all = [
                find(c"__tsan_acquire"),
                find(c"__tsan_release"),
                find(c"__tsan_get_current_fiber"),
                find(c"__tsan_create_fiber"),
                find(c"__tsan_destroy_fiber"),
                find(c"__tsan_switch_to_fiber"),
                find(c"__tsan_java_alloc"),
                find(c"__tsan_java_free"),
            ];
            if all.iter().any(|f| f.is_null()) {
                return None;
            }
            unsafe {
                Some(Hooks {
                    acquire: std::mem::transmute::<*mut c_void, Order>(all[0]),
                    release: std::mem::transmute::<*mut c_void, Order>(all[1]),
                    current_fiber: std::mem::transmute::<*mut c_void, Current>(all[2]),
                    create_fiber: std::mem::transmute::<*mut c_void, Create>(all[3]),
                    destroy_fiber: std::mem::transmute::<*mut c_void, Destroy>(all[4]),
                    switch_to_fiber: std::mem::transmute::<*mut c_void, Switch>(all[5]),
                    new_memory: std::mem::transmute::<*mut c_void, Range>(all[6]),
                    free_memory: std::mem::transmute::<*mut c_void, Range>(all[7]),
                })
            }
        })
        .as_ref()
}

/// What the current thread or fiber did before a `release` at the same address happens before
/// what it does next.
pub(crate) fn acquire<T>(at: &T) {
    if let Some(h) = hooks() {
        unsafe { (h.acquire)(at as *const T as *const c_void) };
    }
}

/// The other half of `acquire`.
pub(crate) fn release<T>(at: &T) {
    if let Some(h) = hooks() {
        unsafe { (h.release)(at as *const T as *const c_void) };
    }
}

/// The fiber of ThreadSanitizer that runs now, or null without ThreadSanitizer.
pub(crate) fn current_fiber() -> *mut c_void {
    hooks().map_or(std::ptr::null_mut(), |h| unsafe { (h.current_fiber)() })
}

/// A new fiber of ThreadSanitizer for a task, or null without ThreadSanitizer. What the caller
/// did before happens before the start of the fiber.
pub(crate) fn create_fiber() -> *mut c_void {
    hooks().map_or(std::ptr::null_mut(), |h| unsafe { (h.create_fiber)(0) })
}

pub(crate) fn destroy_fiber(fiber: *mut c_void) {
    if let Some(h) = hooks() {
        unsafe { (h.destroy_fiber)(fiber) };
    }
}

/// Call it just before the switch of the stack to `fiber`. The switch does not order the two
/// fibers. Two tasks that run one after the other on one worker are not ordered, so a race
/// between them is still found.
pub(crate) fn switch_to_fiber(fiber: *mut c_void) {
    if let Some(h) = hooks() {
        unsafe { (h.switch_to_fiber)(fiber, NO_SYNC) };
    }
}

/// A fiber for the code of one task on a task thread. Two tasks that run one after the other on
/// the thread are then not ordered, as on two threads. The work of the runtime before and after
/// the task stays in the fiber of the thread: ThreadSanitizer sees its locks, and in the fiber of
/// the task they would order the task before a later `spawn`, and hide a race.
pub(crate) struct TaskFiber {
    thread: *mut c_void,
    task: *mut c_void,
}

impl TaskFiber {
    /// Switches to a new fiber. What the thread did before happens before the start of the fiber.
    pub(crate) fn start() -> TaskFiber {
        let thread = current_fiber();
        let task = create_fiber();
        switch_to_fiber(task);
        TaskFiber { thread, task }
    }

    /// Switches back to the fiber of the thread, and destroys the fiber of the task.
    pub(crate) fn end(self) {
        switch_to_fiber(self.thread);
        destroy_fiber(self.task);
    }
}

/// The lowest address of the stack of this thread, or `None` without ThreadSanitizer.
pub(crate) fn stack_bottom() -> Option<usize> {
    hooks()?;
    stack_bottom_of_this_thread()
}

#[cfg(target_os = "macos")]
fn stack_bottom_of_this_thread() -> Option<usize> {
    let me = unsafe { libc::pthread_self() };
    let top = unsafe { libc::pthread_get_stackaddr_np(me) } as usize;
    Some(top - unsafe { libc::pthread_get_stacksize_np(me) })
}

#[cfg(target_os = "linux")]
fn stack_bottom_of_this_thread() -> Option<usize> {
    let mut attr: libc::pthread_attr_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::pthread_getattr_np(libc::pthread_self(), &mut attr) } != 0 {
        return None;
    }
    let mut bottom = std::ptr::null_mut();
    let mut size = 0;
    let found = unsafe { libc::pthread_attr_getstack(&attr, &mut bottom, &mut size) } == 0;
    unsafe { libc::pthread_attr_destroy(&mut attr) };
    found.then_some(bottom as usize)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn stack_bottom_of_this_thread() -> Option<usize> {
    None
}

/// ThreadSanitizer forgets each access to the stack of this thread from `bottom` up to `top`, as
/// at the start of a new thread. A task that runs on a thread after another task uses the same
/// stack, and without this, their local variables look like a race. Call `end_the_stack` with the
/// same range at the end of the task.
///
/// `AnnotateNewMemory` does nothing in LLVM 22. `__tsan_java_alloc` clears the record of the
/// range, as for a new allocation, and needs no other call of the Java interface.
pub(crate) fn start_a_new_stack(bottom: usize, top: usize) {
    if let Some(h) = hooks() {
        if bottom < top {
            unsafe { (h.new_memory)(bottom, top - bottom) };
        }
    }
}

/// Frees what `start_a_new_stack` kept for the range.
pub(crate) fn end_the_stack(bottom: usize, top: usize) {
    if let Some(h) = hooks() {
        if bottom < top {
            unsafe { (h.free_memory)(bottom, top - bottom) };
        }
    }
}
