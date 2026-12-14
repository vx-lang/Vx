//===- task_threads.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The OS threads that run the tasks of the default runtime. A thread whose task ended waits a
// short time for the next `spawn` before it ends. A program that starts tasks again and again,
// as `run_jobs` in a loop does, then reuses its threads: a `spawn` costs a wake, not a new
// thread and its stacks. A task still has a thread of its own while it runs, so a task that
// waits for another one behaves as on a new thread. As a new thread does, the thread gets the
// CPUs of the thread that started the task.
//
//===----------------------------------------------------------------------===//

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// What a thread runs for one task. The job calls its argument before it says that it ended, so
/// that the code that waits for the end finds the thread ready for the next task.
pub(crate) type Job = Box<dyn FnOnce(&dyn Fn()) + Send>;

/// The threads of the tasks of the default runtime.
pub(crate) static TASK_THREADS: ThreadCache = ThreadCache::new(
    // A program that runs tasks in a loop starts the next ones within this time. A thread that
    // sleeps takes longer to wake: with a spin of 50 us, `run_jobs` in a loop was slower than with
    // a new thread for each task.
    Duration::from_millis(1),
    Duration::from_secs(1),
    256,
    cpu_count,
);

/// The number of CPUs that the program may use.
fn cpu_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// A job, and the CPUs of the thread that started it.
struct Handoff {
    job: Job,
    cpus: Option<Cpus>,
}

/// The CPUs that a thread may run on.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct Cpus(libc::cpu_set_t);

#[cfg(target_os = "linux")]
impl Cpus {
    fn of_this_thread() -> Option<Cpus> {
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::cpu_set_t>();
        (unsafe { libc::sched_getaffinity(0, size, &mut set) } == 0).then_some(Cpus(set))
    }

    fn give_to_this_thread(&self) {
        if let Some(now) = Cpus::of_this_thread() {
            if unsafe { libc::CPU_EQUAL(&now.0, &self.0) } {
                return;
            }
        }
        unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &self.0) };
    }
}

#[cfg(not(target_os = "linux"))]
struct Cpus;

#[cfg(not(target_os = "linux"))]
impl Cpus {
    fn of_this_thread() -> Option<Cpus> {
        None
    }

    fn give_to_this_thread(&self) {}
}

/// A thread that waits for its next task.
struct Idle {
    job: Mutex<Option<Handoff>>,
    /// Set with `job`, so that the thread can check for a job with no lock while it spins.
    has_job: AtomicBool,
    woken: Condvar,
}

/// The threads that wait for a task, and the process that has them. A child of `fork` has none
/// of the threads of its parent.
struct Waiting {
    pid: u32,
    threads: Vec<Arc<Idle>>,
}

pub(crate) struct ThreadCache {
    waiting: Mutex<Waiting>,
    /// How long a thread whose task ended checks for the next task before it sleeps.
    spin: Duration,
    /// How long a thread waits for a task before it ends.
    keep: Duration,
    /// The most threads that wait at once. A thread that ends its task when this many wait ends.
    most_waiting: usize,
    /// The threads that spin now.
    spinning: AtomicUsize,
    /// The threads that run a task now, also when the task waits.
    running: AtomicUsize,
    /// The CPUs for the tasks and the threads that spin. A thread spins only while the threads
    /// that run a task and the threads that spin are fewer, so that the threads that spin do not
    /// take the CPUs of the tasks. A thread that cannot spin sleeps at once.
    most_spinning: fn() -> usize,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl ThreadCache {
    pub(crate) const fn new(
        spin: Duration,
        keep: Duration,
        most_waiting: usize,
        most_spinning: fn() -> usize,
    ) -> Self {
        ThreadCache {
            waiting: Mutex::new(Waiting {
                pid: 0,
                threads: Vec::new(),
            }),
            spin,
            keep,
            most_waiting,
            spinning: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            most_spinning,
        }
    }

    fn waiting(&self) -> MutexGuard<'_, Waiting> {
        let mut w = lock(&self.waiting);
        let pid = std::process::id();
        if w.pid != pid {
            w.pid = pid;
            w.threads.clear();
            self.spinning.store(0, Ordering::Relaxed);
        }
        w
    }

    /// Runs `job` on a thread that waits for a task, or else on a new thread with a stack of
    /// `stack_bytes`.
    pub(crate) fn run(&'static self, job: Job, stack_bytes: usize) -> std::io::Result<()> {
        let idle = self.waiting().threads.pop();
        if let Some(idle) = idle {
            let cpus = Cpus::of_this_thread();
            // ThreadSanitizer does not see the futex under the lock. What the caller did before
            // must happen before the job.
            crate::ffi::tsan::release(&*idle);
            let mut slot = lock(&idle.job);
            *slot = Some(Handoff { job, cpus });
            idle.has_job.store(true, Ordering::Release);
            idle.woken.notify_one();
            return Ok(());
        }
        std::thread::Builder::new()
            .stack_size(stack_bytes)
            .spawn(move || {
                crate::ffi::crash_report::give_this_thread_a_signal_stack();
                self.serve(job);
            })?;
        Ok(())
    }

    /// Runs `first`, and then each job that `run` gives this thread, until no job comes in time.
    fn serve(&self, first: Job) {
        let me = Arc::new(Idle {
            job: Mutex::new(None),
            has_job: AtomicBool::new(false),
            woken: Condvar::new(),
        });
        let mut job = first;
        // Each task uses the stack below this frame. ThreadSanitizer keeps its record of memory in
        // cells of 8 bytes.
        let here = 0u8;
        let stack_top = (std::hint::black_box(&here) as *const u8 as usize) & !7;
        let stack_bottom = crate::ffi::tsan::stack_bottom().unwrap_or(stack_top);
        loop {
            let waits = std::cell::Cell::new(None);
            let ready = || {
                if waits.get().is_none() {
                    waits.set(Some(self.offer(&me)));
                }
            };
            // Each task starts on a new stack, as on a new thread. Else ThreadSanitizer takes the
            // local variables of two tasks that ran here one after the other for a race.
            crate::ffi::tsan::start_a_new_stack(stack_bottom, stack_top);
            self.running.fetch_add(1, Ordering::Relaxed);
            // A Vx panic stops the program (T6). A Rust panic in a task is a bug of the runtime.
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(&ready)));
            self.running.fetch_sub(1, Ordering::Relaxed);
            crate::ffi::tsan::end_the_stack(stack_bottom, stack_top);
            if ran.is_err() {
                eprintln!("vx: a task stopped with a panic of the runtime");
                std::process::abort();
            }
            ready();
            if waits.get() != Some(true) {
                return;
            }
            match self.next_job(&me) {
                Some(next) => job = next,
                None => return,
            }
        }
    }

    /// Puts this thread on the list of threads that wait for a task. False when the list is full,
    /// and the thread then ends.
    fn offer(&self, me: &Arc<Idle>) -> bool {
        let mut w = self.waiting();
        if w.threads.len() >= self.most_waiting {
            return false;
        }
        w.threads.push(me.clone());
        true
    }

    fn next_job(&self, me: &Arc<Idle>) -> Option<Job> {
        let start = Instant::now();
        let most = (self.most_spinning)().saturating_sub(self.running.load(Ordering::Relaxed));
        let mut now = self.spinning.load(Ordering::Relaxed);
        let spins = loop {
            if now >= most {
                break false;
            }
            match self.spinning.compare_exchange_weak(
                now,
                now + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break true,
                Err(seen) => now = seen,
            }
        };
        if spins {
            while !me.has_job.load(Ordering::Acquire) && start.elapsed() < self.spin {
                // Another thread that can run gets the CPU, for example the one that will start
                // the next task.
                std::thread::yield_now();
            }
            self.spinning.fetch_sub(1, Ordering::Relaxed);
        }
        if !me.has_job.load(Ordering::Acquire) {
            return self.sleep_for_job(me, start + self.keep);
        }
        let handoff = lock(&me.job).take();
        Some(Self::took(me, handoff))
    }

    fn sleep_for_job(&self, me: &Arc<Idle>, until: Instant) -> Option<Job> {
        let mut slot = lock(&me.job);
        loop {
            if let Some(handoff) = slot.take() {
                return Some(Self::took(me, Some(handoff)));
            }
            let now = Instant::now();
            if now < until {
                slot = me
                    .woken
                    .wait_timeout(slot, until - now)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                continue;
            }
            drop(slot);
            let mut w = self.waiting();
            if let Some(i) = w.threads.iter().position(|t| Arc::ptr_eq(t, me)) {
                w.threads.swap_remove(i);
                return None;
            }
            drop(w);
            // A `run` took this thread off the list, so its job comes now.
            slot = lock(&me.job);
            while slot.is_none() {
                slot = me.woken.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    fn took(me: &Idle, handoff: Option<Handoff>) -> Job {
        me.has_job.store(false, Ordering::Relaxed);
        crate::ffi::tsan::acquire(me);
        let handoff = handoff.expect("a thread with a job has it in its slot");
        if let Some(cpus) = handoff.cpus {
            cpus.give_to_this_thread();
        }
        handoff.job
    }

    #[cfg(test)]
    fn waiting_count(&self) -> usize {
        self.waiting().threads.len()
    }

    #[cfg(test)]
    fn spinning_count(&self) -> usize {
        self.spinning.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread::ThreadId;

    fn cache(spin_us: u64, keep_ms: u64, most: usize) -> &'static ThreadCache {
        Box::leak(Box::new(ThreadCache::new(
            Duration::from_micros(spin_us),
            Duration::from_millis(keep_ms),
            most,
            cpu_count,
        )))
    }

    /// Runs a job on `cache` and gives the thread that ran it.
    fn thread_of_a_job(cache: &'static ThreadCache) -> ThreadId {
        let (tx, rx) = mpsc::channel();
        cache
            .run(
                Box::new(move |_: &dyn Fn()| tx.send(std::thread::current().id()).unwrap()),
                1 << 20,
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(10))
            .expect("the job ran")
    }

    /// Waits until `n` threads of `cache` wait for a job, for at most 10 seconds.
    fn wait_until_waiting(cache: &ThreadCache, n: usize) {
        let start = Instant::now();
        while cache.waiting_count() != n {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "{} threads wait, not {n}",
                cache.waiting_count()
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_thread_whose_job_ended_runs_the_next_job() {
        let cache = cache(50, 10_000, 4);
        let first = thread_of_a_job(cache);
        wait_until_waiting(cache, 1);
        assert_eq!(thread_of_a_job(cache), first);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_thread_that_runs_a_new_job_gets_the_cpus_of_the_thread_that_starts_it() {
        let all = Cpus::of_this_thread().expect("the CPUs of this thread");
        let count = unsafe { libc::CPU_COUNT(&all.0) } as usize;
        // With one CPU, no job can have fewer CPUs than this thread.
        if count < 2 {
            return;
        }
        let first = (0..libc::CPU_SETSIZE as usize)
            .find(|&c| unsafe { libc::CPU_ISSET(c, &all.0) })
            .unwrap();
        let cache = cache(50, 10_000, 4);
        let (tx, rx) = mpsc::channel();
        let keep_one_cpu = move |_: &dyn Fn()| {
            let mut one: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            unsafe { libc::CPU_SET(first, &mut one) };
            unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &one) };
            tx.send(std::thread::current().id()).unwrap();
        };
        cache.run(Box::new(keep_one_cpu), 1 << 20).unwrap();
        let first_thread = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the job ran");
        wait_until_waiting(cache, 1);
        let (tx, rx) = mpsc::channel();
        let count_cpus = move |_: &dyn Fn()| {
            let cpus = Cpus::of_this_thread().expect("the CPUs of the job");
            let n = unsafe { libc::CPU_COUNT(&cpus.0) } as usize;
            tx.send((std::thread::current().id(), n)).unwrap();
        };
        cache.run(Box::new(count_cpus), 1 << 20).unwrap();
        let (thread, cpus) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the job ran");
        assert_eq!(thread, first_thread, "the second job ran on a new thread");
        assert_eq!(cpus, count, "the second job kept the CPU of the first job");
    }

    #[test]
    fn a_thread_that_sleeps_wakes_for_the_next_job() {
        // No spin, so the thread sleeps before the second job comes. It would wake at the end
        // of its time without the wake, long after `thread_of_a_job` gives up.
        let cache = cache(0, 60_000, 4);
        let first = thread_of_a_job(cache);
        wait_until_waiting(cache, 1);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(thread_of_a_job(cache), first);
    }

    #[test]
    fn a_thread_with_no_job_for_its_time_ends() {
        let cache = cache(50, 20, 4);
        let first = thread_of_a_job(cache);
        wait_until_waiting(cache, 1);
        wait_until_waiting(cache, 0);
        assert_ne!(thread_of_a_job(cache), first);
    }

    /// Adds 1 to `gate`, then waits until it is `n`, for at most 10 seconds. True when it got there.
    fn arrive(gate: &AtomicUsize, n: usize) -> bool {
        gate.fetch_add(1, Ordering::SeqCst);
        let start = Instant::now();
        while gate.load(Ordering::SeqCst) < n {
            if start.elapsed() > Duration::from_secs(10) {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    /// Runs `jobs` jobs on `cache` that each arrive at a gate with this thread. True when all
    /// of them and this thread arrived, so that each job had a thread at the same time.
    fn jobs_meet(cache: &'static ThreadCache, jobs: usize) -> bool {
        let gate = Arc::new(AtomicUsize::new(0));
        let met = Arc::new(AtomicUsize::new(0));
        for _ in 0..jobs {
            let (g, m) = (gate.clone(), met.clone());
            let job = move |_: &dyn Fn()| {
                if arrive(&g, jobs + 1) {
                    m.fetch_add(1, Ordering::SeqCst);
                }
            };
            cache.run(Box::new(job), 1 << 20).unwrap();
        }
        let here = arrive(&gate, jobs + 1);
        let start = Instant::now();
        while here && met.load(Ordering::SeqCst) < jobs && start.elapsed() < Duration::from_secs(10)
        {
            std::thread::yield_now();
        }
        here && met.load(Ordering::SeqCst) == jobs
    }

    #[test]
    fn jobs_at_the_same_time_each_get_a_thread() {
        // Two threads wait. Then four jobs that wait for each other need two more threads.
        let cache = cache(50, 10_000, 8);
        assert!(jobs_meet(cache, 2));
        wait_until_waiting(cache, 2);
        assert!(jobs_meet(cache, 4));
        wait_until_waiting(cache, 4);
    }

    #[test]
    fn at_most_the_given_number_of_threads_spin() {
        // One thread may spin, for 300 ms. Two jobs end, and only one of their threads spins.
        let cache: &'static ThreadCache = Box::leak(Box::new(ThreadCache::new(
            Duration::from_millis(300),
            Duration::from_secs(10),
            4,
            || 1,
        )));
        assert!(jobs_meet(cache, 2));
        wait_until_waiting(cache, 2);
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(100) {
            let n = cache.spinning_count();
            assert!(n <= 1, "{n} threads spin");
            std::thread::yield_now();
        }
        // The spin ends, and the thread that did not spin still takes a job.
        let start = Instant::now();
        while cache.spinning_count() != 0 {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "a thread still spins"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(jobs_meet(cache, 2));
    }

    #[test]
    fn a_thread_spins_only_on_a_cpu_that_no_task_uses() {
        // Two CPUs, and a spin of 300 ms. Two jobs hold both CPUs while a third job ends, so the
        // thread of the third job sleeps at once. Then one of the two jobs ends. That frees a
        // CPU, and its thread spins.
        let cache: &'static ThreadCache = Box::leak(Box::new(ThreadCache::new(
            Duration::from_millis(300),
            Duration::from_secs(10),
            4,
            || 2,
        )));
        let ended = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(AtomicUsize::new(0));
        for i in 1..=2 {
            let (e, s) = (ended.clone(), started.clone());
            let job = move |_: &dyn Fn()| {
                s.fetch_add(1, Ordering::SeqCst);
                while e.load(Ordering::SeqCst) < i {
                    std::thread::sleep(Duration::from_millis(1));
                }
            };
            cache.run(Box::new(job), 1 << 20).unwrap();
        }
        let start = Instant::now();
        while started.load(Ordering::SeqCst) < 2 {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "the jobs did not start"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        thread_of_a_job(cache);
        wait_until_waiting(cache, 1);
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(100) {
            let n = cache.spinning_count();
            assert_eq!(n, 0, "a thread spins while two tasks have the two CPUs");
            std::thread::yield_now();
        }
        ended.store(1, Ordering::SeqCst);
        wait_until_waiting(cache, 2);
        let start = Instant::now();
        while cache.spinning_count() == 0 && start.elapsed() < Duration::from_millis(200) {
            std::thread::yield_now();
        }
        assert_eq!(
            cache.spinning_count(),
            1,
            "the thread of the task that ended does not spin on its free CPU"
        );
        ended.store(2, Ordering::SeqCst);
        wait_until_waiting(cache, 3);
    }

    #[test]
    fn a_thread_ends_when_the_most_threads_wait() {
        let cache = cache(50, 10_000, 2);
        assert!(jobs_meet(cache, 3));
        wait_until_waiting(cache, 2);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(cache.waiting_count(), 2);
    }
}
