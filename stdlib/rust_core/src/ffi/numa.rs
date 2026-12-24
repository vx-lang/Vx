//===- numa.rs - Vx Compiler -----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The NUMA nodes of the machine, and the copy and the fill of a large range on a pool of threads,
// for `std::numa`.
//
// The pool starts at the first large call. It has a thread for each CPU that the process may use,
// less one, because the calling thread works too. On a machine with two or more nodes, each thread
// of the pool stays on the CPUs of one node, and takes the parts on its own node first. A part goes
// to the node that holds its first page. A part that is not in memory yet goes to a node by its
// place in the range, and its first write puts its pages on that node.
//
//===----------------------------------------------------------------------===//

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::ffi::tsan;

/// A copy of fewer bytes runs on the calling thread. On a Xeon 6975P the pool was slower than one
/// `memcpy` at 1 MiB, which stays in the cache of one core, and faster from 1.5 MiB.
const COPY_PARALLEL_FROM: usize = 2 << 20;

/// A fill of fewer bytes runs on the calling thread. One `memset` was faster at 2 MiB, and the pool
/// from 3 MiB.
const FILL_PARALLEL_FROM: usize = 4 << 20;

/// The smallest part for one thread.
const MIN_PART: usize = 256 << 10;

/// The CPUs in a list such as `0-8,18-26`, as the files under `/sys/devices/system/node` give them.
/// `None` for text that is not such a list.
#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for item in text.trim().split(',').filter(|i| !i.is_empty()) {
        match item.split_once('-') {
            Some((first, last)) => {
                let first: usize = first.parse().ok()?;
                let last: usize = last.parse().ok()?;
                if last < first {
                    return None;
                }
                cpus.extend(first..=last);
            }
            None => cpus.push(item.parse().ok()?),
        }
    }
    Some(cpus)
}

/// A NUMA node, and the CPUs of it that this process may use. A node of memory only has no CPUs.
struct Node {
    id: usize,
    cpus: Vec<usize>,
}

struct Machine {
    nodes: Vec<Node>,
    page: usize,
}

/// The nodes of the machine. One node with every CPU of the process when the system does not say.
fn machine() -> &'static Machine {
    static MACHINE: OnceLock<Machine> = OnceLock::new();
    MACHINE.get_or_init(|| {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page = if page > 0 { page as usize } else { 4096 };
        let allowed = allowed_cpus();
        let mut nodes = read_nodes(&allowed);
        if nodes.is_empty() {
            nodes.push(Node {
                id: 0,
                cpus: allowed,
            });
        }
        Machine { nodes, page }
    })
}

#[cfg(target_os = "linux")]
fn read_nodes(allowed: &[usize]) -> Vec<Node> {
    let read = |path: &str| {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|t| parse_cpu_list(&t))
    };
    let Some(ids) = read("/sys/devices/system/node/online") else {
        return Vec::new();
    };
    ids.into_iter()
        .filter_map(|id| {
            let cpus = read(&format!("/sys/devices/system/node/node{id}/cpulist"))?;
            Some(Node {
                id,
                cpus: cpus.into_iter().filter(|c| allowed.contains(c)).collect(),
            })
        })
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn read_nodes(_allowed: &[usize]) -> Vec<Node> {
    Vec::new()
}

/// The CPUs that the calling thread may run on.
#[cfg(target_os = "linux")]
fn allowed_cpus() -> Vec<usize> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect()
    }
}

#[cfg(not(target_os = "linux"))]
fn allowed_cpus() -> Vec<usize> {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    (0..n).collect()
}

/// Keeps the calling thread on `cpus`. It does nothing when the system cannot.
#[cfg(target_os = "linux")]
fn stay_on(cpus: &[usize]) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
fn stay_on(_cpus: &[usize]) {}

/// The node that holds the page at `addr`, or `None` when the page is not in memory yet. The
/// question does not put the page in memory.
#[cfg(target_os = "linux")]
fn node_of_page(addr: usize) -> Option<usize> {
    let mut page = [(addr & !(machine().page - 1)) as *mut libc::c_void];
    let mut status = [0i32];
    let rc = unsafe {
        libc::syscall(
            libc::SYS_move_pages,
            0,
            1usize,
            page.as_mut_ptr(),
            std::ptr::null::<i32>(),
            status.as_mut_ptr(),
            0,
        )
    };
    (rc == 0 && status[0] >= 0).then_some(status[0] as usize)
}

#[cfg(not(target_os = "linux"))]
fn node_of_page(_addr: usize) -> Option<usize> {
    None
}

/// The number of NUMA nodes. 1 when the system does not say.
#[no_mangle]
pub extern "C" fn vx_numa_node_count() -> i32 {
    machine().nodes.len() as i32
}

/// The node that holds the page at `p`, or -1 when the page is not in memory yet, or the system
/// does not say.
#[no_mangle]
pub extern "C" fn vx_numa_node_of(p: *const u8) -> i32 {
    node_of_page(p as usize).map_or(-1, |n| n as i32)
}

/// The places and lengths of the parts of `count` bytes at `dst`, for `threads` threads. Each part
/// but the first starts at a page, so that no page is in two parts.
fn split(dst: usize, count: usize, threads: usize, page: usize) -> Vec<(usize, usize)> {
    let parts = (count / MIN_PART).clamp(1, threads.max(1));
    let mut starts: Vec<usize> = (0..parts)
        .map(|k| {
            let at = dst + count / parts * k;
            (at & !(page - 1)).max(dst) - dst
        })
        .collect();
    starts.dedup();
    let mut out = Vec::with_capacity(starts.len());
    for (i, &lo) in starts.iter().enumerate() {
        let hi = starts.get(i + 1).copied().unwrap_or(count);
        if hi > lo {
            out.push((lo, hi - lo));
        }
    }
    out
}

/// The node for part `k` of `parts` when its first page is not in memory yet: the parts go to the
/// nodes that have CPUs in order, a block of parts for each node.
fn node_by_place(k: usize, parts: usize, with_cpus: &[usize]) -> Option<usize> {
    if with_cpus.is_empty() {
        return None;
    }
    Some(with_cpus[k * with_cpus.len() / parts.max(1)])
}

/// One call of `vx_copy_parallel` or `vx_fill_parallel`.
struct Call {
    /// The parts that have not ended.
    left: AtomicUsize,
    done: Mutex<bool>,
    ended: Condvar,
    /// The byte of a fill.
    byte: u8,
}

struct Part {
    call: Arc<Call>,
    dst: usize,
    /// 0 for a fill.
    src: usize,
    len: usize,
    node: Option<usize>,
}

impl Call {
    /// Returns after every part of the call ends, and after the writes of each part.
    fn wait(&self) {
        let mut done = self.done.lock().unwrap();
        while !*done {
            done = self.ended.wait(done).unwrap();
        }
        tsan::acquire(self);
    }
}

impl Part {
    fn run(self) {
        tsan::acquire(&*self.call);
        unsafe {
            if self.src == 0 {
                std::ptr::write_bytes(self.dst as *mut u8, self.call.byte, self.len);
            } else {
                std::ptr::copy_nonoverlapping(self.src as *const u8, self.dst as *mut u8, self.len);
            }
        }
        tsan::release(&*self.call);
        if self.call.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            *self.call.done.lock().unwrap() = true;
            self.call.ended.notify_all();
        }
    }
}

struct Pool {
    queue: Mutex<VecDeque<Part>>,
    work: Condvar,
    /// The threads of a call: the pool's and the calling thread.
    threads: usize,
    /// The process that started the pool. A child of `fork` has none of its threads.
    pid: u32,
}

/// Takes the first part of `call` on `node`, or else the first part of `call`. With no `call`,
/// it takes the first part on `node`, or else the first part.
fn take(queue: &mut VecDeque<Part>, call: Option<&Arc<Call>>, node: Option<usize>) -> Option<Part> {
    let ours = |p: &Part| call.is_none_or(|c| Arc::ptr_eq(c, &p.call));
    let at = queue
        .iter()
        .position(|p| ours(p) && node.is_some() && p.node == node)
        .or_else(|| queue.iter().position(ours))?;
    queue.remove(at)
}

/// The number of threads that `VX_COPY_THREADS` sets, or the CPUs of the process.
fn thread_count() -> usize {
    let cpus = machine()
        .nodes
        .iter()
        .map(|n| n.cpus.len())
        .sum::<usize>()
        .max(1);
    match std::env::var("VX_COPY_THREADS") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if n >= 1 => n,
            _ => {
                eprintln!("vx: VX_COPY_THREADS must be a number of threads, 1 or more, not `{v}`");
                std::process::abort();
            }
        },
        Err(_) => cpus,
    }
}

/// The pool, or `None` when a call should run on the calling thread alone.
fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<Pool>> = OnceLock::new();
    let pool = POOL
        .get_or_init(|| {
            let threads = thread_count();
            if threads < 2 {
                return None;
            }
            Some(Pool {
                queue: Mutex::new(VecDeque::new()),
                work: Condvar::new(),
                threads,
                pid: std::process::id(),
            })
        })
        .as_ref()?;
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| start_threads(pool));
    (pool.pid == std::process::id()).then_some(pool)
}

/// Starts the threads of the pool, less one for the calling thread. With two or more nodes, the
/// threads go to the nodes in turn, each node as many times as it has CPUs.
fn start_threads(pool: &'static Pool) {
    let nodes = &machine().nodes;
    let many = nodes.len() > 1;
    let mut homes: Vec<Option<usize>> = Vec::new();
    let longest = nodes.iter().map(|n| n.cpus.len()).max().unwrap_or(0);
    for i in 0..longest {
        homes.extend(
            nodes
                .iter()
                .filter(|n| i < n.cpus.len())
                .map(|n| Some(n.id)),
        );
    }
    if !many || homes.is_empty() {
        homes = vec![None; pool.threads];
    }
    for t in 0..pool.threads - 1 {
        let home = homes[t % homes.len()];
        std::thread::Builder::new()
            .name(format!("vx-copy-{t}"))
            .spawn(move || {
                crate::ffi::crash_report::give_this_thread_a_signal_stack();
                if let Some(id) = home {
                    if let Some(node) = machine().nodes.iter().find(|n| n.id == id) {
                        stay_on(&node.cpus);
                    }
                }
                loop {
                    let part = {
                        let mut q = pool.queue.lock().unwrap();
                        loop {
                            if let Some(p) = take(&mut q, None, home) {
                                break p;
                            }
                            q = pool.work.wait(q).unwrap();
                        }
                    };
                    part.run();
                }
            })
            .expect("vx: could not start a thread for copy_parallel");
    }
}

/// Runs the parts of a copy (`src` not 0) or a fill of `count` bytes at `dst`.
fn run(dst: usize, src: usize, byte: u8, count: usize) {
    let from = if src == 0 {
        FILL_PARALLEL_FROM
    } else {
        COPY_PARALLEL_FROM
    };
    let pool = if count < from { None } else { pool() };
    let m = machine();
    let parts = pool.map_or_else(Vec::new, |p| split(dst, count, p.threads, m.page));
    let (Some(pool), true) = (pool, parts.len() > 1) else {
        unsafe {
            if src == 0 {
                std::ptr::write_bytes(dst as *mut u8, byte, count);
            } else {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, count);
            }
        }
        return;
    };
    let with_cpus: Vec<usize> = m
        .nodes
        .iter()
        .filter(|n| !n.cpus.is_empty())
        .map(|n| n.id)
        .collect();
    let many = m.nodes.len() > 1;
    let call = Arc::new(Call {
        left: AtomicUsize::new(parts.len()),
        done: Mutex::new(false),
        ended: Condvar::new(),
        byte,
    });
    tsan::release(&*call);
    {
        let mut q = pool.queue.lock().unwrap();
        for (k, &(lo, len)) in parts.iter().enumerate() {
            let node = many
                .then(|| {
                    node_of_page(dst + lo).or_else(|| node_by_place(k, parts.len(), &with_cpus))
                })
                .flatten();
            q.push_back(Part {
                call: Arc::clone(&call),
                dst: dst + lo,
                src: if src == 0 { 0 } else { src + lo },
                len,
                node,
            });
        }
    }
    pool.work.notify_all();
    // The calling thread runs parts of its own call too, so the call ends even when every thread of
    // the pool works for other calls.
    loop {
        let part = take(&mut pool.queue.lock().unwrap(), Some(&call), None);
        match part {
            Some(p) => p.run(),
            None => break,
        }
    }
    call.wait();
}

/// Copies `count` bytes from `src` to `dst`, as `memcpy` does, on the threads of the pool. The two
/// ranges must not overlap.
///
/// # Safety
/// `src` must be valid for `count` reads and `dst` for `count` writes.
#[no_mangle]
pub unsafe extern "C" fn vx_copy_parallel(dst: *mut u8, src: *const u8, count: i64) {
    if count > 0 {
        run(dst as usize, src as usize, 0, count as usize);
    }
}

/// Sets each of the `count` bytes at `dst` to `byte`, as `memset` does, on the threads of the pool.
///
/// # Safety
/// `dst` must be valid for `count` writes.
#[no_mangle]
pub unsafe extern "C" fn vx_fill_parallel(dst: *mut u8, byte: u8, count: i64) {
    if count > 0 {
        run(dst as usize, 0, byte, count as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists_parse_as_the_kernel_writes_them() {
        assert_eq!(parse_cpu_list("0-3\n"), Some(vec![0, 1, 2, 3]));
        assert_eq!(parse_cpu_list("0-1,4,6-7"), Some(vec![0, 1, 4, 6, 7]));
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list("\n"), Some(vec![]));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("a-b"), None);
    }

    #[test]
    fn parts_cover_the_range_once_and_start_at_pages() {
        let page = 4096;
        for dst in [0x10000usize, 0x10010, 0x10fff] {
            for count in [MIN_PART, 3 * MIN_PART + 17, 64 << 20, (64 << 20) + 123] {
                for threads in [1, 2, 3, 14, 64] {
                    let parts = split(dst, count, threads, page);
                    assert!(!parts.is_empty() && parts.len() <= threads.max(1));
                    let mut at = 0;
                    for (i, &(lo, len)) in parts.iter().enumerate() {
                        assert_eq!(lo, at, "parts of {count} bytes at {dst:#x} for {threads}");
                        assert!(len > 0);
                        if i > 0 {
                            assert_eq!((dst + lo) % page, 0);
                        }
                        at = lo + len;
                    }
                    assert_eq!(at, count);
                }
            }
        }
    }

    #[test]
    fn parts_go_to_the_nodes_in_blocks() {
        let nodes = [0, 1];
        let got: Vec<_> = (0..8).map(|k| node_by_place(k, 8, &nodes)).collect();
        assert_eq!(got, [0, 0, 0, 0, 1, 1, 1, 1].map(Some));
        let three = [0, 2, 3];
        let got: Vec<_> = (0..6).map(|k| node_by_place(k, 6, &three)).collect();
        assert_eq!(got, [0, 0, 2, 2, 3, 3].map(Some));
        assert_eq!(node_by_place(0, 4, &[]), None);
    }

    #[test]
    fn a_part_on_its_node_goes_first() {
        let call = Arc::new(Call {
            left: AtomicUsize::new(0),
            done: Mutex::new(false),
            ended: Condvar::new(),
            byte: 0,
        });
        let other = Arc::new(Call {
            left: AtomicUsize::new(0),
            done: Mutex::new(false),
            ended: Condvar::new(),
            byte: 0,
        });
        let part = |c: &Arc<Call>, dst, node| Part {
            call: Arc::clone(c),
            dst,
            src: 0,
            len: 1,
            node,
        };
        let mut q: VecDeque<Part> = [
            part(&other, 1, Some(1)),
            part(&call, 2, Some(0)),
            part(&call, 3, Some(1)),
        ]
        .into_iter()
        .collect();
        // A thread on node 1 takes the first part on node 1, of any call.
        assert_eq!(take(&mut q, None, Some(1)).map(|p| p.dst), Some(1));
        // The caller takes its own parts, on its node first.
        assert_eq!(take(&mut q, Some(&call), Some(1)).map(|p| p.dst), Some(3));
        assert_eq!(take(&mut q, Some(&call), Some(1)).map(|p| p.dst), Some(2));
        assert!(take(&mut q, Some(&call), None).is_none());
    }

    #[test]
    fn a_copy_and_a_fill_on_the_pool_match_memcpy_and_memset() {
        for count in [
            0usize,
            1,
            COPY_PARALLEL_FROM - 1,
            COPY_PARALLEL_FROM,
            FILL_PARALLEL_FROM - 1,
            FILL_PARALLEL_FROM,
            (8 << 20) + 4097,
        ] {
            let src: Vec<u8> = (0..count + 64).map(|i| (i * 7 % 251) as u8).collect();
            let mut dst = vec![0xEEu8; count + 64];
            unsafe { vx_copy_parallel(dst.as_mut_ptr().add(3), src.as_ptr().add(5), count as i64) };
            assert_eq!(&dst[3..3 + count], &src[5..5 + count]);
            assert!(dst[..3].iter().chain(&dst[3 + count..]).all(|&b| b == 0xEE));
            let mut filled = vec![0xEEu8; count + 64];
            unsafe { vx_fill_parallel(filled.as_mut_ptr().add(1), 0x5A, count as i64) };
            assert!(filled[1..1 + count].iter().all(|&b| b == 0x5A));
            assert!(filled[..1]
                .iter()
                .chain(&filled[1 + count..])
                .all(|&b| b == 0xEE));
        }
    }

    #[test]
    fn a_call_waits_for_a_part_that_ends_late() {
        let call = Arc::new(Call {
            left: AtomicUsize::new(1),
            done: Mutex::new(false),
            ended: Condvar::new(),
            byte: 9,
        });
        let mut buf = [0u8; 1];
        let part = Part {
            call: Arc::clone(&call),
            dst: buf.as_mut_ptr() as usize,
            src: 0,
            len: 1,
            node: None,
        };
        let late = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            part.run();
        });
        call.wait();
        assert_eq!(unsafe { std::ptr::read_volatile(buf.as_ptr()) }, 9);
        late.join().unwrap();
    }

    /// At 64 MiB the threads of the pool run some of the parts. `a_call_waits_for_a_part_that_ends_late`
    /// tests the wait for them.
    #[test]
    fn a_large_copy_on_the_pool_gives_every_byte() {
        let count = 64 << 20;
        let src = vec![7u8; count];
        for round in 0..4u8 {
            let mut dst = vec![round; count];
            unsafe { vx_copy_parallel(dst.as_mut_ptr(), src.as_ptr(), count as i64) };
            // The last byte of each part first. A part that is still running has not written it.
            let threads = pool().map_or(1, |p| p.threads);
            for (lo, len) in split(dst.as_ptr() as usize, count, threads, machine().page) {
                assert_eq!(dst[lo + len - 1], 7, "round {round}: the part at {lo}");
            }
            assert!(dst.iter().all(|&b| b == 7), "round {round}");
        }
    }

    #[test]
    fn calls_from_many_threads_at_once_each_get_their_bytes() {
        let count = 4 << 20;
        let handles: Vec<_> = (0..6u8)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut buf = vec![0u8; count];
                    for _ in 0..4 {
                        unsafe { vx_fill_parallel(buf.as_mut_ptr(), t + 1, count as i64) };
                        assert!(buf.iter().all(|&b| b == t + 1));
                        let src = vec![t + 100; count];
                        unsafe { vx_copy_parallel(buf.as_mut_ptr(), src.as_ptr(), count as i64) };
                        assert!(buf.iter().all(|&b| b == t + 100));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_page_in_memory_has_a_node_and_a_new_page_has_none() {
        let len = 1 << 20;
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        let p = p as *mut u8;
        // qemu-user and kernels without NUMA have no move_pages.
        let mut probe = [p as *mut libc::c_void];
        let mut status = [0i32];
        let rc = unsafe {
            libc::syscall(
                libc::SYS_move_pages,
                0,
                1usize,
                probe.as_mut_ptr(),
                std::ptr::null::<i32>(),
                status.as_mut_ptr(),
                0,
            )
        };
        if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOSYS) {
            eprintln!("skipped: this system has no move_pages");
            unsafe { libc::munmap(p as *mut libc::c_void, len) };
            return;
        }
        assert_eq!(
            vx_numa_node_of(p),
            -1,
            "a page that nothing wrote is not in memory"
        );
        unsafe { p.write(1) };
        let node = vx_numa_node_of(p);
        assert!(
            node >= 0 && node < vx_numa_node_count(),
            "node {node} of a written page"
        );
        assert_eq!(vx_numa_node_of(unsafe { p.add(len - 1) }), -1);
        unsafe { libc::munmap(p as *mut libc::c_void, len) };
    }
}
