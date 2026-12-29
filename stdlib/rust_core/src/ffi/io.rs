//===- io.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A task of the shared runtime that waits for a socket parks, so that its worker can run other
// tasks (W4 in docs/discussions/waiting_tasks_channels_and_task_errors.md).
//
// Each socket of `std::net` is non-blocking. When a call would block, the caller waits here
// until the socket is ready, and then tries the call again. The caller puts its socket on the
// list of a poller, and waits on a word of its stack (wait.rs): a fiber parks, and a thread
// sleeps. The poller calls poll(2) on the sockets of the list. When one is ready, it adds 1 to
// the word and wakes the caller. A `select` puts each of its sockets on the list with the word
// of its waiter. A connect starts on a non-blocking socket, and waits until the socket is ready
// to write.
//
// A thread uses the list of the vx-io thread, which polls with no end. A fiber of the shared
// runtime uses the list of its scheduler. A worker with no ready fiber polls that list itself,
// in place of a sleep, so that a ready socket needs no other thread (sched.rs).
//
// A cancel stops the wait (F4). The caller takes its socket off the list before it returns,
// and the poller sets a word only under the lock of the list. So the poller cannot write to a
// word after its wait returned. The call then gives an error. No kernel call still holds the
// buffer of the caller at that point, so the cancel needs no more (F5).
//
// A file is not a socket: poll(2) says that a regular file is always ready, and then a read
// still waits for the disk. So a fiber runs a file call that can wait on a helper thread, and
// parks until the call ends. A cancel does not stop that wait, because the call still uses the
// buffer of the caller (F5). The lookup of a host name also waits, for a DNS server, so it runs
// on a helper thread too.
//
// Most calls on a regular file do not wait for the disk, and a helper costs two thread wakes.
// So a fiber writes and seeks a regular file on its worker: a write goes to the page cache. A
// read first takes only the bytes that the page cache holds (Linux), and uses a helper only when
// the cache does not hold them. If the kernel holds a write back, the monitor starts another
// worker for the ready tasks (W8). Each call on `/dev/null`, `/dev/zero`, `/dev/full` or
// `/dev/urandom` also runs on the worker, because these devices never wait. An open, and a call
// on a pipe, a terminal or another device, uses a helper.
//
// poll(2) works the same on Linux and on macOS. epoll and kqueue can replace it when a program
// waits on many sockets.
//
//===----------------------------------------------------------------------===//

use crate::ffi::{sched, wait};
use std::collections::VecDeque;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

/// The error of a wait for a socket that a cancel stopped (F4).
#[derive(Debug)]
struct Cancelled;

/// The error of an address that is not `host:port`, or of a host with no address.
#[derive(Debug)]
struct BadAddress;

/// The error of a bind to a chosen local address before a connect, with the error number of
/// the system.
#[derive(Debug)]
pub struct CannotBind(pub i32);

/// The error of a bind to a network device, such as `eth0`, before a connect, with the error
/// number of the system.
#[derive(Debug)]
pub struct CannotBindDevice(pub i32);

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the wait was cancelled")
    }
}

impl std::fmt::Display for BadAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the address is not host:port, or the host has no address")
    }
}

impl std::fmt::Display for CannotBind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the bind to the local address failed with error {}",
            self.0
        )
    }
}

impl std::fmt::Display for CannotBindDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the bind to the network device failed with error {}",
            self.0
        )
    }
}

impl std::error::Error for Cancelled {}
impl std::error::Error for BadAddress {}
impl std::error::Error for CannotBind {}
impl std::error::Error for CannotBindDevice {}

/// The error number of a failed bind, when `e` is a `CannotBind` or a `CannotBindDevice`.
pub fn bind_error(e: &std::io::Error) -> Option<i32> {
    let inner = e.get_ref()?;
    inner
        .downcast_ref::<CannotBind>()
        .map(|b| b.0)
        .or_else(|| inner.downcast_ref::<CannotBindDevice>().map(|b| b.0))
}

/// The status that a network call of `std/net.vx` gives for `e`: a number below 0 for each
/// error that `NetError` names, or the error number of the system. `std/net.vx` reads the same
/// numbers.
pub fn net_status(e: &std::io::Error) -> i32 {
    use std::io::ErrorKind as K;
    let inner = e.get_ref();
    if inner.is_some_and(|x| x.is::<Cancelled>()) {
        return -1;
    }
    if inner.is_some_and(|x| x.is::<BadAddress>()) {
        return -2;
    }
    if inner.is_some_and(|x| x.is::<CannotBind>()) {
        return -7;
    }
    if inner.is_some_and(|x| x.is::<CannotBindDevice>()) {
        return -8;
    }
    match e.kind() {
        K::ConnectionRefused => -3,
        K::ConnectionReset | K::ConnectionAborted | K::BrokenPipe => -4,
        K::AddrInUse => -5,
        _ => e.raw_os_error().filter(|&n| n > 0).unwrap_or(-6),
    }
}

/// Runs `call` until it does not give `WouldBlock` or `Interrupted`. Before each new try, it
/// waits until `fd` is ready to read, or to write when `write` is set. A cancel of the block of
/// the caller stops the wait, and gives an error.
pub fn when_ready<T>(
    fd: RawFd,
    write: bool,
    mut call: impl FnMut() -> std::io::Result<T>,
) -> std::io::Result<T> {
    loop {
        match call() {
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if !wait_ready(fd, write) {
                    return Err(std::io::Error::other(Cancelled));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            r => return r,
        }
    }
}

/// Waits until `fd` is ready, and gives false when a cancel stopped the wait. It can return
/// early, so the caller tries its call again.
fn wait_ready(fd: RawFd, write: bool) -> bool {
    let events = if write { libc::POLLOUT } else { libc::POLLIN };
    let ready = AtomicI64::new(0);
    let p = poller_here();
    p.add(fd, events, ready.as_ptr() as usize);
    while ready.load(Ordering::SeqCst) == 0 {
        if crate::ffi::tasks::vx_cancelled() != 0 && p.remove(&ready) {
            return false;
        }
        unsafe { wait::vx_wait_while_or_cancel(ready.as_ptr(), 0) };
    }
    true
}

/// Whether `fd` can be read now with no wait, from a `poll` with a time limit of 0. A regular
/// file can always be read, and so can a pipe that holds bytes or whose writer closed it.
fn readable_now(fd: RawFd) -> bool {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    (unsafe { libc::poll(&mut p, 1, 0) }) == 1
}

/// The addresses of `addr`, written as `host:port`. A fiber looks up the host on a helper
/// thread, as for `off_the_worker`.
pub fn lookup(addr: &str) -> std::io::Result<Vec<std::net::SocketAddr>> {
    off_the_worker(|| {
        #[cfg(test)]
        tests::before_a_lookup(addr);
        let addrs: Vec<_> = std::net::ToSocketAddrs::to_socket_addrs(addr)
            .map_err(|_| std::io::Error::other(BadAddress))?
            .collect();
        if addrs.is_empty() {
            return Err(std::io::Error::other(BadAddress));
        }
        Ok(addrs)
    })
}

/// The IP addresses of `host`, a name or an address with no port, as for `lookup`.
fn lookup_host(host: &str) -> std::io::Result<Vec<std::net::IpAddr>> {
    off_the_worker(|| {
        let addrs: Vec<_> = std::net::ToSocketAddrs::to_socket_addrs(&(host, 0u16))
            .map_err(|_| std::io::Error::other(BadAddress))?
            .map(|a| a.ip())
            .collect();
        if addrs.is_empty() {
            return Err(std::io::Error::other(BadAddress));
        }
        Ok(addrs)
    })
}

/// Look up the IP addresses of the C string `host`, for `std::net::lookup`. Each address goes
/// into `out` as one byte with its length, 4 or 16, and then its bytes in network order. It
/// writes the addresses that fit in `cap` bytes, and puts their number in `*count`. 0, or a
/// status of `net_status`.
///
/// # Safety
/// `host` must be a C string, `out` must have room for `cap` bytes, and `count` must point at a
/// `u64`.
#[no_mangle]
pub unsafe extern "C" fn vx_net_lookup_host(
    host: *const std::ffi::c_char,
    out: *mut u8,
    cap: u64,
    count: *mut u64,
) -> i32 {
    assert!(!host.is_null() && !out.is_null() && !count.is_null());
    unsafe { *count = 0 };
    let host = unsafe { std::ffi::CStr::from_ptr(host) }.to_string_lossy();
    let addrs = match lookup_host(&host) {
        Ok(addrs) => addrs,
        Err(e) => return net_status(&e),
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out, cap as usize) };
    let mut at = 0;
    for a in addrs {
        let bytes = match a {
            std::net::IpAddr::V4(v4) => v4.octets().to_vec(),
            std::net::IpAddr::V6(v6) => v6.octets().to_vec(),
        };
        if at + 1 + bytes.len() > out.len() {
            break;
        }
        out[at] = bytes.len() as u8;
        out[at + 1..at + 1 + bytes.len()].copy_from_slice(&bytes);
        at += 1 + bytes.len();
        unsafe { *count += 1 };
    }
    0
}

/// Connects to `addr`, written as `host:port`, and tries each address of the host in turn. The
/// wait for each connection is as for `when_ready`. After a failure, `failed_from` holds the
/// local address of the last try, when its socket had one.
pub fn connect(
    addr: &str,
    failed_from: &mut Option<std::net::SocketAddr>,
) -> std::io::Result<std::net::TcpStream> {
    connect_through(addr, None, None, failed_from)
}

/// Connects to `addr` as `connect` does, from the local address `local`, written as `ip:port`.
/// Port 0 lets the system choose the port. It tries each address of `addr` with each address of
/// `local` of the same family. A failed bind gives a `CannotBind`, and so does an `addr` with no
/// address of the family of `local`. `failed_from` is as for `connect`.
pub fn connect_from(
    addr: &str,
    local: &str,
    failed_from: &mut Option<std::net::SocketAddr>,
) -> std::io::Result<std::net::TcpStream> {
    connect_through(addr, Some(local), None, failed_from)
}

/// Connects to `addr` as `connect_from` does, or as `connect` does when `local` is `None`. Each
/// socket is bound to the network device `device`, such as `eth0`, before its connect. A failed
/// device bind gives a `CannotBindDevice` at once, before any connect.
pub fn connect_on(
    addr: &str,
    device: &std::ffi::CStr,
    local: Option<&str>,
    failed_from: &mut Option<std::net::SocketAddr>,
) -> std::io::Result<std::net::TcpStream> {
    connect_through(addr, local, Some(device), failed_from)
}

/// Tries each address of `addr` with each address of `local` of the same family, or with no
/// local address when `local` is `None`.
fn connect_through(
    addr: &str,
    local: Option<&str>,
    device: Option<&std::ffi::CStr>,
    failed_from: &mut Option<std::net::SocketAddr>,
) -> std::io::Result<std::net::TcpStream> {
    let (locals, mut last) = match local {
        Some(local) => (
            lookup(local)?.into_iter().map(Some).collect(),
            std::io::Error::other(CannotBind(libc::EAFNOSUPPORT)),
        ),
        None => (vec![None], std::io::Error::other(BadAddress)),
    };
    for a in lookup(addr)? {
        for l in locals
            .iter()
            .filter(|l| l.is_none_or(|l| l.is_ipv4() == a.is_ipv4()))
        {
            match connect_to(a, *l, device, failed_from) {
                Ok(stream) => return Ok(stream),
                Err(e) if e.get_ref().is_some_and(|x| x.is::<CannotBindDevice>()) => {
                    return Err(e);
                }
                Err(e) => last = e,
            }
        }
    }
    Err(last)
}

/// Connects one socket to `addr`, from `local` when it is `Some`. After a failure,
/// `failed_from` holds the local address of the socket, as `getsockname` gives it before the
/// socket closes. It is `None` when the socket had no address yet.
fn connect_to(
    addr: std::net::SocketAddr,
    local: Option<std::net::SocketAddr>,
    device: Option<&std::ffi::CStr>,
    failed_from: &mut Option<std::net::SocketAddr>,
) -> std::io::Result<std::net::TcpStream> {
    *failed_from = None;
    let (family, storage, len) = socket_address(addr);
    let fd = unsafe { libc::socket(family, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // The stream closes the socket on each error below.
    let stream = unsafe { <std::net::TcpStream as std::os::fd::FromRawFd>::from_raw_fd(fd) };
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    if let Some(device) = device {
        bind_to_device(fd, device, addr.is_ipv6())?;
    }
    let result = start_and_wait(&stream, local, &storage, len);
    if result.is_err() {
        // An unbound socket gives the unspecified address with port 0.
        *failed_from = stream.local_addr().ok().filter(|a| a.port() != 0);
    }
    result.map(|()| stream)
}

/// Binds the socket `fd` to the network device `device`, so that its traffic goes only through
/// that device.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn bind_to_device(fd: RawFd, device: &std::ffi::CStr, _ipv6: bool) -> std::io::Result<()> {
    let name = device.to_bytes_with_nul();
    let set = unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_BINDTODEVICE,
            name.as_ptr().cast(),
            name.len() as libc::socklen_t,
        )
    };
    if set != 0 {
        return Err(cannot_bind_device());
    }
    Ok(())
}

/// Binds the socket `fd` to the network device `device`, by the index of the device.
#[cfg(target_vendor = "apple")]
fn bind_to_device(fd: RawFd, device: &std::ffi::CStr, ipv6: bool) -> std::io::Result<()> {
    let index = unsafe { libc::if_nametoindex(device.as_ptr()) };
    if index == 0 {
        return Err(cannot_bind_device());
    }
    let (level, option) = if ipv6 {
        (libc::IPPROTO_IPV6, libc::IPV6_BOUND_IF)
    } else {
        (libc::IPPROTO_IP, libc::IP_BOUND_IF)
    };
    let set = unsafe {
        libc::setsockopt(
            fd,
            level,
            option,
            (&raw const index).cast(),
            std::mem::size_of_val(&index) as libc::socklen_t,
        )
    };
    if set != 0 {
        return Err(cannot_bind_device());
    }
    Ok(())
}

/// No device bind on this system.
#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn bind_to_device(_fd: RawFd, _device: &std::ffi::CStr, _ipv6: bool) -> std::io::Result<()> {
    Err(std::io::Error::other(CannotBindDevice(libc::EOPNOTSUPP)))
}

/// A `CannotBindDevice` with the error number of the last system call.
#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn cannot_bind_device() -> std::io::Error {
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    std::io::Error::other(CannotBindDevice(errno))
}

/// Binds `stream` to `local` when it is `Some`, connects it to the address that `storage` and
/// `len` hold, and waits for the connection.
fn start_and_wait(
    stream: &std::net::TcpStream,
    local: Option<std::net::SocketAddr>,
    storage: &libc::sockaddr_storage,
    len: libc::socklen_t,
) -> std::io::Result<()> {
    let fd = std::os::fd::AsRawFd::as_raw_fd(stream);
    stream.set_nonblocking(true)?;
    if let Some(local) = local {
        let (_, local_storage, local_len) = socket_address(local);
        if unsafe { libc::bind(fd, (&raw const local_storage).cast(), local_len) } != 0 {
            let e = std::io::Error::last_os_error();
            return Err(std::io::Error::other(CannotBind(
                e.raw_os_error().unwrap_or(0),
            )));
        }
    }
    let started =
        unsafe { libc::connect(fd, (storage as *const libc::sockaddr_storage).cast(), len) };
    if started == 0 {
        return Ok(());
    }
    let e = std::io::Error::last_os_error();
    // After EINTR, the connection goes on as after EINPROGRESS.
    if !matches!(
        e.raw_os_error(),
        Some(libc::EINPROGRESS) | Some(libc::EINTR)
    ) {
        return Err(e);
    }
    loop {
        if !wait_ready(fd, true) {
            return Err(std::io::Error::other(Cancelled));
        }
        if let Some(e) = stream.take_error()? {
            return Err(e);
        }
        // A wait can return early. The connection is made once the socket has a peer.
        if stream.peer_addr().is_ok() {
            return Ok(());
        }
    }
}

/// The C form of `addr`: its family, a `sockaddr_storage` that holds it, and its length.
fn socket_address(addr: std::net::SocketAddr) -> (i32, libc::sockaddr_storage, libc::socklen_t) {
    let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    let len = match addr {
        std::net::SocketAddr::V4(a) => {
            let mut sin: libc::sockaddr_in = unsafe { std::mem::zeroed() };
            sin.sin_family = libc::AF_INET as libc::sa_family_t;
            sin.sin_port = a.port().to_be();
            sin.sin_addr.s_addr = u32::from_ne_bytes(a.ip().octets());
            #[cfg(target_os = "macos")]
            {
                sin.sin_len = std::mem::size_of::<libc::sockaddr_in>() as u8;
            }
            unsafe { (&raw mut storage).cast::<libc::sockaddr_in>().write(sin) };
            std::mem::size_of::<libc::sockaddr_in>()
        }
        std::net::SocketAddr::V6(a) => {
            let mut sin6: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
            sin6.sin6_family = libc::AF_INET6 as libc::sa_family_t;
            sin6.sin6_port = a.port().to_be();
            sin6.sin6_flowinfo = a.flowinfo();
            sin6.sin6_addr.s6_addr = a.ip().octets();
            sin6.sin6_scope_id = a.scope_id();
            #[cfg(target_os = "macos")]
            {
                sin6.sin6_len = std::mem::size_of::<libc::sockaddr_in6>() as u8;
            }
            unsafe { (&raw mut storage).cast::<libc::sockaddr_in6>().write(sin6) };
            std::mem::size_of::<libc::sockaddr_in6>()
        }
    };
    let family = match addr {
        std::net::SocketAddr::V4(_) => libc::AF_INET,
        std::net::SocketAddr::V6(_) => libc::AF_INET6,
    };
    (family, storage, len as libc::socklen_t)
}

/// A list of sockets that callers wait for, and a pipe that ends a poll of the list.
pub(crate) struct Poller {
    /// The sockets that callers wait for: the fd, its events, and the address of the word to set.
    waiting: Mutex<Vec<(RawFd, i16, usize)>>,
    /// The length of `waiting`, to read with no lock.
    entries: AtomicUsize,
    /// A thread polls the list now. A new entry, or an entry taken off, then writes to the pipe,
    /// so that the poll reads the list again. A worker sets it under the lock of the ready queue.
    polling: AtomicBool,
    wake_read: RawFd,
    /// A byte on this pipe makes the poller read the list again.
    wake_write: RawFd,
    /// The number of sockets of the last poll that waits. A test waits on this word.
    #[cfg(test)]
    sockets_of_last_wait: AtomicI64,
}

static POLLER: OnceLock<&'static Poller> = OnceLock::new();

impl Poller {
    /// A poller that lives until the program ends. With `own_thread`, a thread of its own polls
    /// the list all the time, as the vx-io thread does.
    pub(crate) fn new(own_thread: bool) -> &'static Poller {
        let mut pipe = [0; 2];
        assert_eq!(
            unsafe { libc::pipe(pipe.as_mut_ptr()) },
            0,
            "the system could not make the pipe of the I/O poller"
        );
        for fd in pipe {
            unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) };
        }
        Box::leak(Box::new(Poller {
            waiting: Mutex::new(Vec::new()),
            entries: AtomicUsize::new(0),
            polling: AtomicBool::new(own_thread),
            wake_read: pipe[0],
            wake_write: pipe[1],
            #[cfg(test)]
            sockets_of_last_wait: AtomicI64::new(-1),
        }))
    }

    fn waiting(&self) -> MutexGuard<'_, Vec<(RawFd, i16, usize)>> {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether a caller waits for a socket of the list.
    pub(crate) fn has_entries(&self) -> bool {
        self.entries.load(Ordering::SeqCst) > 0
    }

    pub(crate) fn is_polling(&self) -> bool {
        self.polling.load(Ordering::SeqCst)
    }

    pub(crate) fn set_polling(&self, polling: bool) {
        self.polling.store(polling, Ordering::SeqCst);
    }

    fn add(&self, fd: RawFd, events: i16, word: usize) {
        let mut waiting = self.waiting();
        waiting.push((fd, events, word));
        self.entries.store(waiting.len(), Ordering::SeqCst);
        drop(waiting);
        self.interrupt_a_poll_of_the_old_list();
    }

    /// Call after a change to the list. A poller reads the list after it sets `polling`, and
    /// this reads `polling` after the change. So the poll sees the change, or this sees the poll.
    fn interrupt_a_poll_of_the_old_list(&self) {
        if self.is_polling() {
            self.interrupt();
        }
    }

    /// Makes the poll that runs now, or the next one, return.
    pub(crate) fn interrupt(&self) {
        // A full pipe already wakes the poller, so a write that fails loses nothing.
        let byte = 1u8;
        unsafe { libc::write(self.wake_write, (&raw const byte).cast(), 1) };
    }

    /// Takes the entry of `word` off the list. False when the poller took it first, and so
    /// already set the word.
    ///
    /// A poll holds each socket of its list open until it returns, and the caller may close its
    /// socket next. So a removal interrupts the poll, else the peer does not see the close.
    fn remove(&self, word: &AtomicI64) -> bool {
        let mut waiting = self.waiting();
        let before = waiting.len();
        waiting.retain(|&(_, _, w)| w != word.as_ptr() as usize);
        self.entries.store(waiting.len(), Ordering::SeqCst);
        let took = waiting.len() < before;
        drop(waiting);
        if took {
            self.interrupt_a_poll_of_the_old_list();
        }
        took
    }

    /// Takes one entry of `fd` and `word` off the list, if the poller did not take it first.
    /// It interrupts the poll, as `remove` does.
    fn remove_one(&self, fd: RawFd, word: usize) {
        let mut waiting = self.waiting();
        let found = waiting.iter().position(|&(f, _, w)| f == fd && w == word);
        if let Some(i) = found {
            waiting.swap_remove(i);
        }
        self.entries.store(waiting.len(), Ordering::SeqCst);
        drop(waiting);
        if found.is_some() {
            self.interrupt_a_poll_of_the_old_list();
        }
    }

    /// Polls the sockets of the list for at most `timeout` milliseconds, or with no end for -1,
    /// and sets the word of each ready one. Gives the words to wake with `wake_words`.
    pub(crate) fn poll_once(&self, timeout: i32) -> Vec<usize> {
        let mut fds = Vec::new();
        let mut words = Vec::new();
        fds.push(libc::pollfd {
            fd: self.wake_read,
            events: libc::POLLIN,
            revents: 0,
        });
        for &(fd, events, word) in self.waiting().iter() {
            fds.push(libc::pollfd {
                fd,
                events,
                revents: 0,
            });
            words.push(word);
        }
        #[cfg(test)]
        if timeout != 0 {
            self.sockets_of_last_wait
                .store(words.len() as i64, Ordering::SeqCst);
            sched::note_a_change();
        }
        if unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout) } <= 0 {
            return Vec::new();
        }
        if fds[0].revents != 0 {
            let mut bytes = [0u8; 64];
            while unsafe { libc::read(self.wake_read, bytes.as_mut_ptr().cast(), bytes.len()) } > 0
            {
            }
        }
        let fired: Vec<(RawFd, usize)> = (0..words.len())
            .filter(|&i| fds[i + 1].revents != 0)
            .map(|i| (fds[i + 1].fd, words[i]))
            .collect();
        if fired.is_empty() {
            return Vec::new();
        }
        // A cancelled caller can take its entry off the list during the poll, and then its
        // word is gone. So only an entry that is still on the list gets its word set, under
        // the lock. A new entry at the same address gets a spurious wake, and tries again. A
        // `select` has one entry for each socket, all with one word, so the poller adds 1.
        let mut woken = Vec::new();
        let mut waiting = self.waiting();
        waiting.retain(|&(fd, _, word)| {
            if !fired.contains(&(fd, word)) {
                return true;
            }
            unsafe { (*(word as *const AtomicI64)).fetch_add(1, Ordering::SeqCst) };
            woken.push(word);
            false
        });
        self.entries.store(waiting.len(), Ordering::SeqCst);
        // An entry counts until its wake ended, so `pending` does not see an empty list
        // before the wake. The count goes up before the lock is let go.
        WAKING.fetch_add(woken.len(), Ordering::SeqCst);
        woken
    }
}

/// Wakes the words that `poll_once` gave.
pub(crate) fn wake_words(woken: Vec<usize>) {
    for &word in &woken {
        // The wake reads only the address, so the word can be gone by now.
        unsafe { wait::vx_wake_all(word as *const i64) };
    }
    WAKING.fetch_sub(woken.len(), Ordering::SeqCst);
}

/// The poller of the caller: the list of its scheduler for a fiber that can park, else the list
/// of the vx-io thread. A scheduler with a seed has no workers to poll, so its fibers use the
/// vx-io thread too.
fn poller_here() -> &'static Poller {
    if !sched::fiber_that_can_park().is_null() {
        if let Some(p) = sched::current_scheduler().and_then(|s| s.poller()) {
            return p;
        }
    }
    poller()
}

/// The status that a call of `std/io.vx` gives for `e`: -1 for a cancel, -2 when the reader of
/// the output closed it, or the error number of the system. `std/io.vx` reads the same numbers.
fn stdio_status(e: &std::io::Error) -> i32 {
    if e.get_ref().is_some_and(|x| x.is::<Cancelled>()) {
        return -1;
    }
    if e.kind() == std::io::ErrorKind::BrokenPipe {
        return -2;
    }
    e.raw_os_error().filter(|&n| n > 0).unwrap_or(libc::EIO)
}

/// Read up to `len` bytes of standard input into `buffer`, and put how many arrived in `*out`.
/// 0 bytes means that the input ended. A task parks until standard input can be read, so a
/// cancel stops the wait. The read goes to the file itself, with no buffer in between, so a
/// `select` on standard input sees every byte that a read can take.
///
/// # Safety
/// `buffer` must have room for `len` bytes, and `out` must point at a `u64`.
#[no_mangle]
pub unsafe extern "C" fn vx_stdin_read_some(buffer: *mut u8, len: u64, out: *mut u64) -> i32 {
    assert!(!buffer.is_null() && !out.is_null() && len <= isize::MAX as u64);
    unsafe { *out = 0 };
    if len == 0 {
        return 0;
    }
    loop {
        // Input that can be read now needs no wait, so the read does not go through the poller
        // thread. A cancelled task gets `Cancelled` in both cases, as from the wait.
        if crate::ffi::tasks::vx_cancelled() != 0
            || (!readable_now(libc::STDIN_FILENO) && !wait_ready(libc::STDIN_FILENO, false))
        {
            return stdio_status(&std::io::Error::other(Cancelled));
        }
        let n = unsafe { libc::read(libc::STDIN_FILENO, buffer.cast(), len as usize) };
        if n >= 0 {
            unsafe { *out = n as u64 };
            return 0;
        }
        let e = std::io::Error::last_os_error();
        if !matches!(
            e.kind(),
            std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock
        ) {
            return stdio_status(&e);
        }
    }
}

/// Write all `len` bytes of `buffer` to standard error when `to_stderr` is 1, else to standard
/// output, and flush them. It writes through the same buffer as `print!`, so the two keep their
/// order.
///
/// # Safety
/// `buffer` must have `len` bytes to read.
#[no_mangle]
pub unsafe extern "C" fn vx_stdio_write_all(to_stderr: i32, buffer: *const u8, len: u64) -> i32 {
    assert!(!buffer.is_null() && len <= isize::MAX as u64);
    let bytes = unsafe { std::slice::from_raw_parts(buffer, len as usize) };
    let written = if to_stderr == 1 {
        let mut err = std::io::stderr().lock();
        std::io::Write::write_all(&mut err, bytes).and_then(|()| std::io::Write::flush(&mut err))
    } else {
        let mut out = std::io::stdout().lock();
        std::io::Write::write_all(&mut out, bytes).and_then(|()| std::io::Write::flush(&mut out))
    };
    match written {
        Ok(()) => 0,
        Err(e) => stdio_status(&e),
    }
}

/// Connect to the Unix-domain socket at the path `c_path`, for `UnixStream::connect`. A fiber
/// connects on a helper thread, as for `off_the_worker`, and the stream is non-blocking after.
/// 0 and a stream in `*out`, or a status of `net_status`.
///
/// # Safety
/// `c_path` must be a C string, and `out` must point at a pointer.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_stream_connect(
    c_path: *const std::ffi::c_char,
    out: *mut *mut std::ffi::c_void,
) -> i32 {
    assert!(!c_path.is_null() && !out.is_null());
    let path = unsafe { std::ffi::CStr::from_ptr(c_path) }
        .to_string_lossy()
        .into_owned();
    match off_the_worker(|| std::os::unix::net::UnixStream::connect(&path))
        .and_then(|s| s.set_nonblocking(true).map(|()| s))
    {
        Ok(stream) => {
            unsafe { *out = Box::into_raw(Box::new(stream)).cast() };
            0
        }
        Err(e) => net_status(&e),
    }
}

/// Read up to `len` bytes of the stream into `buffer`, and put their number in `*out`. A task
/// parks until the stream can be read. 0, or a status of `net_status`.
///
/// # Safety
/// `ptr` must be a stream of `vx_unix_stream_connect` or `vx_unix_listener_accept`, `buffer`
/// must have room for `len` bytes, and `out` must point at a `u64`.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_stream_read(
    ptr: *mut std::ffi::c_void,
    buffer: *mut u8,
    len: u64,
    out: *mut u64,
) -> i32 {
    assert!(!ptr.is_null() && !buffer.is_null() && !out.is_null() && len <= isize::MAX as u64);
    unsafe { *out = 0 };
    if len == 0 {
        return 0;
    }
    let stream = unsafe { &mut *(ptr as *mut std::os::unix::net::UnixStream) };
    let bytes = unsafe { std::slice::from_raw_parts_mut(buffer, len as usize) };
    let fd = std::os::fd::AsRawFd::as_raw_fd(stream);
    match when_ready(fd, false, || std::io::Read::read(stream, bytes)) {
        Ok(n) => {
            unsafe { *out = n as u64 };
            0
        }
        Err(e) => net_status(&e),
    }
}

/// Write up to `len` bytes of `buffer` to the stream, and put how many it took in `*out`. A
/// task parks until the stream can take bytes. 0, or a status of `net_status`.
///
/// # Safety
/// As for `vx_unix_stream_read`, with `len` bytes to read in `buffer`.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_stream_write(
    ptr: *mut std::ffi::c_void,
    buffer: *const u8,
    len: u64,
    out: *mut u64,
) -> i32 {
    assert!(!ptr.is_null() && !buffer.is_null() && !out.is_null() && len <= isize::MAX as u64);
    unsafe { *out = 0 };
    if len == 0 {
        return 0;
    }
    let stream = unsafe { &mut *(ptr as *mut std::os::unix::net::UnixStream) };
    let bytes = unsafe { std::slice::from_raw_parts(buffer, len as usize) };
    let fd = std::os::fd::AsRawFd::as_raw_fd(stream);
    match when_ready(fd, true, || std::io::Write::write(stream, bytes)) {
        Ok(n) => {
            unsafe { *out = n as u64 };
            0
        }
        Err(e) => net_status(&e),
    }
}

/// The file descriptor of the stream.
///
/// # Safety
/// `ptr` must be a stream that is not dropped.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_stream_fd(ptr: *const std::ffi::c_void) -> i32 {
    assert!(!ptr.is_null());
    std::os::fd::AsRawFd::as_raw_fd(unsafe { &*(ptr as *const std::os::unix::net::UnixStream) })
}

/// The credentials of the process at the other end of the stream, as the kernel recorded them:
/// its user ID in `*uid`, its group ID in `*gid`, and its process ID in `*pid`, or -1 where the
/// system does not give one. 0, or a status of `net_status`.
///
/// # Safety
/// `ptr` must be a stream that is not dropped, and `uid`, `gid` and `pid` must point at numbers.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_stream_peer_credentials(
    ptr: *const std::ffi::c_void,
    uid: *mut u32,
    gid: *mut u32,
    pid: *mut i32,
) -> i32 {
    assert!(!ptr.is_null() && !uid.is_null() && !gid.is_null() && !pid.is_null());
    match peer_credentials(unsafe { vx_unix_stream_fd(ptr) }) {
        Ok((u, g, p)) => {
            unsafe {
                *uid = u;
                *gid = g;
                *pid = p.unwrap_or(-1);
            }
            0
        }
        Err(e) => net_status(&e),
    }
}

/// The user ID, group ID and process ID of the peer of the socket `fd`, from `SO_PEERCRED`. A
/// peer in a PID namespace that this process cannot see has the process ID 0.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn peer_credentials(fd: RawFd) -> std::io::Result<(u32, u32, Option<i32>)> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let out = (&mut cred as *mut libc::ucred).cast();
    let r = unsafe { libc::getsockopt(fd, libc::SOL_SOCKET, libc::SO_PEERCRED, out, &mut len) };
    if r != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((cred.uid, cred.gid, (cred.pid > 0).then_some(cred.pid)))
}

/// The user ID and group ID of the peer of the socket `fd`, from `getpeereid`. Only macOS and iOS
/// also give the process ID, from `LOCAL_PEERPID`.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
fn peer_credentials(fd: RawFd) -> std::io::Result<(u32, u32, Option<i32>)> {
    let mut uid: libc::uid_t = 0;
    let mut gid: libc::gid_t = 0;
    if unsafe { libc::getpeereid(fd, &mut uid, &mut gid) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let pid = {
        let mut pid: libc::pid_t = 0;
        let mut len = std::mem::size_of::<libc::pid_t>() as libc::socklen_t;
        let out = (&mut pid as *mut libc::pid_t).cast();
        let r =
            unsafe { libc::getsockopt(fd, libc::SOL_LOCAL, libc::LOCAL_PEERPID, out, &mut len) };
        (r == 0 && pid > 0).then_some(pid)
    };
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    let pid = None;
    Ok((uid, gid, pid))
}

/// This system has no call here that gives the peer of a socket, so the call fails with `ENOSYS`.
#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
)))]
fn peer_credentials(_fd: RawFd) -> std::io::Result<(u32, u32, Option<i32>)> {
    Err(std::io::Error::from_raw_os_error(libc::ENOSYS))
}

/// Close the stream and release it.
///
/// # Safety
/// `ptr` must be a stream that is not dropped, and nothing may use it after.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_stream_drop(ptr: *mut std::ffi::c_void) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr as *mut std::os::unix::net::UnixStream) });
    }
}

/// Make a Unix-domain socket at the path `c_path` and listen on it, for `UnixListener::bind`.
/// 0 and a listener in `*out`, or a status of `net_status`.
///
/// # Safety
/// `c_path` must be a C string, and `out` must point at a pointer.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_listener_bind(
    c_path: *const std::ffi::c_char,
    out: *mut *mut std::ffi::c_void,
) -> i32 {
    assert!(!c_path.is_null() && !out.is_null());
    let path = unsafe { std::ffi::CStr::from_ptr(c_path) }
        .to_string_lossy()
        .into_owned();
    match std::os::unix::net::UnixListener::bind(&path)
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
    {
        Ok(listener) => {
            unsafe { *out = Box::into_raw(Box::new(listener)).cast() };
            0
        }
        Err(e) => net_status(&e),
    }
}

/// Take the next connection of the listener. A task parks until one comes. 0 and a stream in
/// `*out`, or a status of `net_status`.
///
/// # Safety
/// `ptr` must be a listener of `vx_unix_listener_bind`, and `out` must point at a pointer.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_listener_accept(
    ptr: *mut std::ffi::c_void,
    out: *mut *mut std::ffi::c_void,
) -> i32 {
    assert!(!ptr.is_null() && !out.is_null());
    let listener = unsafe { &mut *(ptr as *mut std::os::unix::net::UnixListener) };
    let fd = std::os::fd::AsRawFd::as_raw_fd(listener);
    // A stream from `accept` does not keep the flag of the listener.
    match when_ready(fd, false, || listener.accept())
        .and_then(|(s, _)| s.set_nonblocking(true).map(|()| s))
    {
        Ok(stream) => {
            unsafe { *out = Box::into_raw(Box::new(stream)).cast() };
            0
        }
        Err(e) => net_status(&e),
    }
}

/// Close the listener and release it. The socket file stays.
///
/// # Safety
/// `ptr` must be a listener that is not dropped, and nothing may use it after.
#[no_mangle]
pub unsafe extern "C" fn vx_unix_listener_drop(ptr: *mut std::ffi::c_void) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(ptr as *mut std::os::unix::net::UnixListener) });
    }
}

/// 1 when a read of `fd` does not wait: bytes or a connection arrived, or the peer closed the
/// socket, or it has an error. Else 0.
#[no_mangle]
pub extern "C" fn vx_fd_can_read(fd: i32) -> i32 {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    (unsafe { libc::poll(&mut p, 1, 0) } > 0 && p.revents != 0) as i32
}

/// Until `vx_unwatch_fd`, the poller adds 1 to `waiter` and wakes it when a read of `fd` does
/// not wait. The poller then takes the entry off its list.
///
/// # Safety
/// `waiter` must stay valid until `vx_unwatch_fd` of the same pair returns.
#[no_mangle]
pub unsafe extern "C" fn vx_watch_fd(fd: i32, waiter: *mut i64) {
    poller_here().add(fd, libc::POLLIN, waiter as usize);
}

/// Undo one `vx_watch_fd` of the same pair. After it returns, the poller does not touch
/// `waiter`.
#[no_mangle]
pub extern "C" fn vx_unwatch_fd(fd: i32, waiter: *mut i64) {
    poller_here().remove_one(fd, waiter as usize);
}

/// Runs `call`. A fiber runs it on a helper thread, and parks until it ends, so that its worker
/// can run other tasks. A thread that runs no fiber runs it itself.
pub fn off_the_worker<T>(call: impl FnOnce() -> T) -> T {
    if sched::fiber_that_can_park().is_null() {
        return call();
    }
    #[cfg(test)]
    HANDED_OFF.with(|n| n.set(n.get() + 1));
    let mut out = None;
    let done = AtomicI64::new(0);
    let job: Box<dyn FnOnce() + '_> = Box::new(|| out = Some(call()));
    // The fiber waits below until the helper set `done`, so `call`, `out` and `done` live
    // until the helper no longer uses them. The fiber does not run while the helper runs the
    // call, so the call is the only code that uses what it captured.
    let job: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(job) };
    let word = done.as_ptr() as usize;
    BUSY.fetch_add(1, Ordering::SeqCst);
    helpers().run(Box::new(move || {
        // A panic would leave the fiber parked forever.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
            eprintln!("vx: a call panicked on a helper thread. The program stops.");
            std::process::abort();
        }
        unsafe {
            (*(word as *const AtomicI64)).store(1, Ordering::SeqCst);
            // The wake reads only the address, so the word can be gone by now.
            wait::vx_wake_all(word as *const i64);
        }
        // The call counts until its wake ended. Before the wake, the fiber still looks parked,
        // and the deadlock watcher must not see an idle helper.
        BUSY.fetch_sub(1, Ordering::SeqCst);
    }));
    while done.load(Ordering::SeqCst) == 0 {
        unsafe { wait::vx_wait_while(done.as_ptr(), 0) };
    }
    out.expect("the helper ran the call")
}

/// Runs `call`, a write or a seek of `file`. A fiber runs it on its worker when `file` is a
/// regular file or a device that never waits, and else on a helper thread, as `off_the_worker`
/// does.
pub fn on_the_worker_unless_it_can_wait<T>(
    file: &mut std::fs::File,
    call: impl FnOnce(&mut std::fs::File) -> T,
) -> T {
    if sched::fiber_that_can_park().is_null() || kind_of(file) != FileKind::Other {
        return call(file);
    }
    off_the_worker(|| call(file))
}

/// Runs `read`, a read of `file` into the `len` bytes at `buffer`. A fiber reads a device that
/// never waits on its worker. On Linux, it first takes the bytes of a regular file that the page
/// cache holds, on its worker. Else it runs `read` on a helper thread, as `off_the_worker` does.
///
/// # Safety
/// `buffer` must be valid for writes of `len` bytes.
pub unsafe fn read_file(
    file: &mut std::fs::File,
    buffer: *mut u8,
    len: usize,
    read: impl FnOnce(&mut std::fs::File) -> std::io::Result<usize>,
) -> std::io::Result<usize> {
    if sched::fiber_that_can_park().is_null() {
        return read(file);
    }
    match kind_of(file) {
        FileKind::NoWaitDevice => return read(file),
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        FileKind::Regular => {
            if let Some(cached) = unsafe { read_from_the_cache(file, buffer, len) } {
                return cached;
            }
        }
        _ => {}
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let _ = (buffer, len);
    off_the_worker(|| read(file))
}

/// What a call on a file can wait for.
#[derive(PartialEq)]
enum FileKind {
    /// A regular file. A write goes to the page cache, but a read can wait for the disk.
    Regular,
    /// `/dev/null`, `/dev/zero`, `/dev/full` or `/dev/urandom`, which answer each call at once.
    NoWaitDevice,
    /// A pipe, a terminal, a socket or another device. A call on it can wait with no end.
    Other,
}

fn kind_of(file: &std::fs::File) -> FileKind {
    use std::os::fd::AsRawFd;
    let mut status: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(file.as_raw_fd(), &mut status) } != 0 {
        return FileKind::Other;
    }
    match status.st_mode & libc::S_IFMT {
        libc::S_IFREG => FileKind::Regular,
        libc::S_IFCHR if no_wait_devices().contains(&status.st_rdev) => FileKind::NoWaitDevice,
        _ => FileKind::Other,
    }
}

/// The device numbers of `/dev/null`, `/dev/zero`, `/dev/full` and `/dev/urandom`, where the
/// system has them. `/dev/random` is not one of them, because a read of it can wait at boot.
fn no_wait_devices() -> &'static [libc::dev_t] {
    static DEVICES: OnceLock<Vec<libc::dev_t>> = OnceLock::new();
    DEVICES.get_or_init(|| {
        [c"/dev/null", c"/dev/zero", c"/dev/full", c"/dev/urandom"]
            .iter()
            .filter_map(|path| {
                let mut status: libc::stat = unsafe { std::mem::zeroed() };
                let found = unsafe { libc::stat(path.as_ptr(), &mut status) } == 0
                    && status.st_mode & libc::S_IFMT == libc::S_IFCHR;
                found.then_some(status.st_rdev)
            })
            .collect()
    })
}

/// The read of `file` into `buffer`, when the page cache holds at least one byte at the position
/// of the file. `None` when the read would wait for the disk, or when the file system cannot read
/// with no wait.
///
/// # Safety
/// `buffer` must be valid for writes of `len` bytes.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
unsafe fn read_from_the_cache(
    file: &std::fs::File,
    buffer: *mut u8,
    len: usize,
) -> Option<std::io::Result<usize>> {
    use std::os::fd::AsRawFd;
    let part = libc::iovec {
        iov_base: buffer.cast(),
        iov_len: len,
    };
    // The offset -1 reads at the position of the file and moves it, as read(2) does.
    let count = unsafe { libc::preadv2(file.as_raw_fd(), &part, 1, -1, libc::RWF_NOWAIT) };
    if count >= 0 {
        return Some(Ok(count as usize));
    }
    let error = std::io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::EAGAIN | libc::EOPNOTSUPP | libc::EINVAL | libc::ENOSYS) => None,
        _ => Some(Err(error)),
    }
}

/// The calls that helper threads run now.
static BUSY: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// The calls that the fibers on this thread gave to a helper thread.
    static HANDED_OFF: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

/// The entries that the poller took off its list and did not wake yet.
static WAKING: AtomicUsize = AtomicUsize::new(0);

type Job = Box<dyn FnOnce() + Send>;

/// Threads that run file calls and host lookups for fibers. A thread stays when its call ends, and waits for
/// the next one. There is one more thread when each one is busy.
struct Helpers {
    /// The calls that no thread took yet, and the count of threads that wait for one.
    state: Mutex<(VecDeque<Job>, usize)>,
    cond: Condvar,
}

static HELPERS: OnceLock<Helpers> = OnceLock::new();

fn helpers() -> &'static Helpers {
    HELPERS.get_or_init(|| Helpers {
        state: Mutex::new((VecDeque::new(), 0)),
        cond: Condvar::new(),
    })
}

impl Helpers {
    fn state(&self) -> MutexGuard<'_, (VecDeque<Job>, usize)> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run(&'static self, job: Job) {
        let mut s = self.state();
        s.0.push_back(job);
        // A thread that waits counts until it takes the lock again. So more calls than such
        // threads means that one call has no thread.
        if s.0.len() > s.1 {
            std::thread::Builder::new()
                .name("vx-helper".into())
                .spawn(move || {
                    crate::ffi::crash_report::give_this_thread_a_signal_stack();
                    self.serve()
                })
                .expect("the system could not start a helper thread");
        }
        drop(s);
        self.cond.notify_one();
    }

    fn serve(&self) {
        let mut s = self.state();
        loop {
            if let Some(job) = s.0.pop_front() {
                drop(s);
                job();
                s = self.state();
                continue;
            }
            s.1 += 1;
            s = self.cond.wait(s).unwrap_or_else(|e| e.into_inner());
            s.1 -= 1;
        }
    }
}

/// Whether a task or thread waits for a socket, or a helper runs a call, or the wake of
/// either did not end. That wake can let a task go on.
pub(crate) fn pending() -> bool {
    BUSY.load(Ordering::SeqCst) > 0
        || WAKING.load(Ordering::SeqCst) > 0
        || POLLER.get().is_some_and(|p| p.has_entries())
        || sched::program_scheduler()
            .and_then(|s| s.poller_if_made())
            .is_some_and(|p| p.has_entries())
}

/// The poller of the vx-io thread. The first call starts the thread.
fn poller() -> &'static Poller {
    POLLER.get_or_init(|| {
        let p = Poller::new(true);
        std::thread::Builder::new()
            .name("vx-io".into())
            .spawn(move || {
                crate::ffi::crash_report::give_this_thread_a_signal_stack();
                loop {
                    wake_words(p.poll_once(-1));
                }
            })
            .expect("the system could not start the I/O poller thread");
        p
    })
}

#[cfg(test)]
mod tests {
    use crate::ffi::sched::Scheduler;
    use crate::ffi::tasks::{tasks_begin, vx_task_start, vx_tasks_end, vx_tasks_wait};
    use crate::ffi::wait::{vx_wait_while, vx_wake_all};
    use crate::net::{
        vx_tcp_listener_accept, vx_tcp_listener_bind, vx_tcp_listener_drop, vx_tcp_stream_connect,
        vx_tcp_stream_drop, vx_tcp_stream_read, vx_tcp_stream_write, vx_udp_socket_bind,
        vx_udp_socket_drop, vx_udp_socket_send_to,
    };
    use std::ffi::{c_void, CString};
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Each network call gives a status, and its value through a pointer. These give both.
    fn connect(addr: &CString) -> (*mut c_void, i32) {
        let mut stream = std::ptr::null_mut();
        let status = vx_tcp_stream_connect(addr.as_ptr(), &mut stream);
        (stream, status)
    }

    fn listen(addr: &CString) -> (*mut c_void, i32) {
        let mut listener = std::ptr::null_mut();
        let status = vx_tcp_listener_bind(addr.as_ptr(), &mut listener);
        (listener, status)
    }

    fn accept(listener: *mut c_void) -> (*mut c_void, i32) {
        let mut stream = std::ptr::null_mut();
        let status = vx_tcp_listener_accept(listener, &mut stream);
        (stream, status)
    }

    fn read(stream: *mut c_void, byte: &mut u8) -> (u64, i32) {
        let mut n = 0;
        let status = vx_tcp_stream_read(stream, byte, 1, &mut n);
        (n, status)
    }

    fn write(stream: *mut c_void, byte: &u8) -> (u64, i32) {
        let mut n = 0;
        let status = vx_tcp_stream_write(stream, byte, 1, &mut n);
        (n, status)
    }

    fn bind_udp(addr: &CString) -> (*mut c_void, i32) {
        let mut socket = std::ptr::null_mut();
        let status = vx_udp_socket_bind(addr.as_ptr(), &mut socket);
        (socket, status)
    }

    struct Talk {
        listener: *mut c_void,
        address: CString,
        /// 1 after the server accepted.
        accepted: AtomicI64,
        got: Mutex<Vec<u8>>,
    }

    fn talk(env: *mut u8) -> &'static Talk {
        unsafe { &**(env as *const *const Talk) }
    }

    /// Accepts, and then reads before the client wrote. Both wait for the client task, which
    /// runs on the same worker.
    extern "C" fn server(env: *mut u8) {
        let t = talk(env);
        let (stream, _) = accept(t.listener);
        t.accepted.store(1, Ordering::SeqCst);
        unsafe { vx_wake_all(t.accepted.as_ptr()) };
        let mut byte = 0u8;
        let (n, _) = read(stream, &mut byte);
        t.got.lock().unwrap().extend(&[byte][..n as usize]);
        vx_tcp_stream_drop(stream);
    }

    /// Connects, and writes only after the server accepted, so that the read of the server
    /// waits.
    extern "C" fn client(env: *mut u8) {
        let t = talk(env);
        let (stream, _) = connect(&t.address);
        while t.accepted.load(Ordering::SeqCst) == 0 {
            unsafe { vx_wait_while(t.accepted.as_ptr(), 0) };
        }
        let byte = b'V';
        assert_eq!(write(stream, &byte), (1, 0));
        vx_tcp_stream_drop(stream);
    }

    fn env_with<T>(value: T) -> *mut u8 {
        unsafe {
            let e = libc::malloc(std::mem::size_of::<T>()) as *mut T;
            e.write(value);
            e as *mut u8
        }
    }

    /// Stops the test program when a test runs longer than 10 seconds, and names the test.
    /// It also makes the tests that hold one run one at a time, because a test looks at the
    /// whole list of the poller.
    struct Watchdog {
        done: std::sync::Arc<AtomicI64>,
        _turn: std::sync::MutexGuard<'static, ()>,
    }

    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    impl Watchdog {
        fn new(test: &'static str) -> Watchdog {
            let turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let done = std::sync::Arc::new(AtomicI64::new(0));
            let seen = done.clone();
            std::thread::spawn(move || {
                let end = Instant::now() + Duration::from_secs(10);
                while seen.load(Ordering::SeqCst) == 0 {
                    if Instant::now() > end {
                        // Not `eprintln!`: the test captures it, and the abort loses it.
                        let line = format!("{test} hangs: a wait for I/O did not end\n");
                        let _ = std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes());
                        std::process::abort();
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            });
            Watchdog { done, _turn: turn }
        }
    }

    impl Drop for Watchdog {
        fn drop(&mut self) {
            self.done.store(1, Ordering::SeqCst);
        }
    }

    /// A read of standard input skips the poller thread when `readable_now` gives true. An empty
    /// pipe must give false, so that the read waits. A pipe with a byte, and a pipe whose writer
    /// closed it, must give true, because a read of them does not block.
    #[test]
    fn readable_now_is_true_for_a_pipe_with_a_byte_or_with_no_writer() {
        let mut fds: [std::os::fd::RawFd; 2] = [0; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (reader, writer) = (fds[0], fds[1]);
        assert!(!super::readable_now(reader), "an empty pipe was readable");
        let byte = 1u8;
        assert_eq!(
            unsafe { libc::write(writer, (&raw const byte).cast(), 1) },
            1
        );
        assert!(
            super::readable_now(reader),
            "a pipe with a byte was not readable"
        );
        let mut got = 0u8;
        assert_eq!(unsafe { libc::read(reader, (&raw mut got).cast(), 1) }, 1);
        unsafe { libc::close(writer) };
        assert!(
            super::readable_now(reader),
            "a pipe with no writer was not readable"
        );
        unsafe { libc::close(reader) };
    }

    #[test]
    fn a_task_that_waits_for_a_socket_lets_another_task_run_on_its_worker() {
        let _watchdog =
            Watchdog::new("a_task_that_waits_for_a_socket_lets_another_task_run_on_its_worker");
        // One worker, and the monitor cannot add one. A wait that blocked the worker would
        // leave the client task with no thread to run on.
        let sched = Scheduler::start(1, 1);
        let any_port = CString::new("127.0.0.1:0").unwrap();
        let (listener, _) = listen(&any_port);
        assert!(!listener.is_null(), "the test could not listen");
        let bound = unsafe { &*(listener as *const std::net::TcpListener) };
        let t = Talk {
            listener,
            address: CString::new(bound.local_addr().unwrap().to_string()).unwrap(),
            accepted: AtomicI64::new(0),
            got: Mutex::new(Vec::new()),
        };
        let group = tasks_begin(Some(sched));
        unsafe {
            vx_task_start(group, server, env_with(&t as *const Talk));
            vx_task_start(group, client, env_with(&t as *const Talk));
            vx_tasks_end(group);
        }
        vx_tcp_listener_drop(t.listener);
        assert_eq!(*t.got.lock().unwrap(), b"V");
    }

    /// A thread that runs no fiber sleeps until the socket is ready. The client connects and writes only
    /// later, so the accept and the read each find nothing at first.
    #[test]
    fn a_thread_that_waits_for_a_socket_gets_the_data_that_comes_later() {
        let _watchdog =
            Watchdog::new("a_thread_that_waits_for_a_socket_gets_the_data_that_comes_later");
        let any_port = CString::new("127.0.0.1:0").unwrap();
        let (listener, _) = listen(&any_port);
        assert!(!listener.is_null(), "the test could not listen");
        let bound = unsafe { &*(listener as *const std::net::TcpListener) };
        let address = bound.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let mut s = std::net::TcpStream::connect(address).unwrap();
            std::thread::sleep(Duration::from_millis(50));
            std::io::Write::write_all(&mut s, b"V").unwrap();
        });
        let (stream, _) = accept(listener);
        assert!(
            !stream.is_null(),
            "the accept gave up before the client connected"
        );
        let mut byte = 0u8;
        let (n, _) = read(stream, &mut byte);
        assert_eq!(
            (n, byte),
            (1, b'V'),
            "the read gave up before the client wrote"
        );
        client.join().unwrap();
        vx_tcp_stream_drop(stream);
        vx_tcp_listener_drop(listener);
    }

    /// The lists of the vx-io thread and of `sched`, where a caller puts its socket.
    fn lists(sched: Option<&'static Scheduler>) -> Vec<&'static super::Poller> {
        let mut lists: Vec<_> = super::POLLER.get().copied().into_iter().collect();
        lists.extend(sched.and_then(|s| s.poller_if_made()));
        lists
    }

    /// Whether a thread, or a task of `sched`, waits for `fd`.
    fn waits_for(fd: i32, sched: Option<&'static Scheduler>) -> bool {
        lists(sched)
            .iter()
            .any(|p| p.waiting().iter().any(|&(f, _, _)| f == fd))
    }

    struct Quiet {
        stream: *mut c_void,
        got: AtomicI64,
    }

    /// Reads from a socket that gets no data.
    extern "C" fn read_until_cancelled(env: *mut u8) {
        let q = unsafe { &**(env as *const *const Quiet) };
        let mut byte = 0u8;
        let (_, status) = read(q.stream, &mut byte);
        q.got.store(status as i64, Ordering::SeqCst);
    }

    /// Leaves a block early while its task waits for a socket that gets no data. The cancel
    /// must stop the wait, and the poller must forget the socket.
    fn a_cancel_stops_a_read(test: &'static str, sched: Option<&'static Scheduler>) {
        let _watchdog = Watchdog::new(test);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let server = listener.accept().unwrap().0;
        server.set_nonblocking(true).unwrap();
        let fd = std::os::fd::AsRawFd::as_raw_fd(&server);
        let q = Quiet {
            stream: Box::into_raw(Box::new(server)).cast(),
            got: AtomicI64::new(-1),
        };
        let group = tasks_begin(sched);
        unsafe {
            vx_task_start(group, read_until_cancelled, env_with(&q as *const Quiet));
            let end = Instant::now() + Duration::from_secs(5);
            while !waits_for(fd, sched) {
                assert!(Instant::now() < end, "the task did not wait for the socket");
                std::thread::sleep(Duration::from_millis(1));
            }
            vx_tasks_wait(group);
            vx_tasks_end(group);
        }
        assert_eq!(
            q.got.load(Ordering::SeqCst),
            -1,
            "the cancelled read did not give the status of Cancelled"
        );
        assert!(
            !waits_for(fd, sched),
            "the poller still waits for the socket"
        );
        vx_tcp_stream_drop(q.stream);
    }

    #[test]
    fn a_cancel_stops_a_task_that_waits_for_a_socket() {
        a_cancel_stops_a_read(
            "a_cancel_stops_a_task_that_waits_for_a_socket",
            Some(Scheduler::start(1, 1)),
        );
    }

    #[test]
    fn a_cancel_stops_a_task_thread_that_waits_for_a_socket() {
        a_cancel_stops_a_read("a_cancel_stops_a_task_thread_that_waits_for_a_socket", None);
    }

    /// On Linux, a refused connect still has the local port that the system chose for it, and
    /// `vx_tcp_stream_try_connect` gives it, as curl's `-v` prints it. The port of a listener that
    /// closed is free, so nothing listens there.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_refused_connect_gives_the_local_port_that_the_system_chose() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let addr = CString::new(format!("127.0.0.1:{port}")).unwrap();
        let mut stream = std::ptr::null_mut();
        let mut bind_errno = 0;
        let mut local = [0u8; 64];
        let mut len = 0u64;
        let status = crate::net::vx_tcp_stream_try_connect(
            addr.as_ptr(),
            std::ptr::null(),
            &mut stream,
            &mut bind_errno,
            local.as_mut_ptr(),
            local.len() as u64,
            &mut len,
        );
        assert_eq!(status, -3, "the connect is refused");
        let local: std::net::SocketAddr = std::str::from_utf8(&local[..len as usize])
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(local.ip().to_string(), "127.0.0.1");
        assert_ne!(local.port(), 0, "the system chose a port");
    }

    /// The device that the socket of `stream` is bound to, as `SO_BINDTODEVICE` gives it, or
    /// `None` when the system cannot read the option back. QEMU's user mode cannot, and gives
    /// `EINVAL`.
    #[cfg(target_os = "linux")]
    fn bound_device(stream: &std::net::TcpStream) -> Option<String> {
        let mut name = [0u8; 64];
        let mut len = name.len() as libc::socklen_t;
        let got = unsafe {
            libc::getsockopt(
                std::os::fd::AsRawFd::as_raw_fd(stream),
                libc::SOL_SOCKET,
                libc::SO_BINDTODEVICE,
                name.as_mut_ptr().cast(),
                &mut len,
            )
        };
        if got != 0 {
            let e = std::io::Error::last_os_error();
            assert!(
                e.raw_os_error() == Some(libc::EINVAL),
                "getsockopt of SO_BINDTODEVICE: {e}"
            );
            return None;
        }
        let name = &name[..len as usize];
        Some(String::from_utf8(name.split(|&b| b == 0).next().unwrap().to_vec()).unwrap())
    }

    /// `vx_tcp_stream_try_connect_on` binds the socket to the device before the connect, with
    /// and with no local address. A device that does not exist gives -8 and its error number.
    /// The device bind comes before the bind to the local address, so that socket has no local
    /// address.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_connect_on_a_device_binds_the_socket_to_it() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = CString::new(listener.local_addr().unwrap().to_string()).unwrap();
        let try_on = |device: &str, local: Option<&str>| {
            let device = CString::new(device).unwrap();
            let local = local.map(|l| CString::new(l).unwrap());
            let mut stream = std::ptr::null_mut();
            let mut bind_errno = 0;
            let mut local_out = [0u8; 64];
            let mut len = 0u64;
            let status = crate::net::vx_tcp_stream_try_connect_on(
                addr.as_ptr(),
                device.as_ptr(),
                local.as_ref().map_or(std::ptr::null(), |l| l.as_ptr()),
                &mut stream,
                &mut bind_errno,
                local_out.as_mut_ptr(),
                local_out.len() as u64,
                &mut len,
            );
            (status, stream, bind_errno, len)
        };
        for (local, from) in [(None, "127.0.0.1"), (Some("127.0.0.2:0"), "127.0.0.2")] {
            let (status, stream, _, _) = try_on("lo", local);
            assert_eq!(status, 0, "a connect on lo from {local:?}");
            let stream = unsafe { Box::from_raw(stream.cast::<std::net::TcpStream>()) };
            if let Some(device) = bound_device(&stream) {
                assert_eq!(device, "lo", "from {local:?}");
            }
            assert_eq!(stream.local_addr().unwrap().ip().to_string(), from);
            listener.accept().unwrap();
        }
        let (status, stream, bind_errno, len) = try_on("vx-no-such0", Some("127.0.0.1:0"));
        assert_eq!(status, -8, "a device that does not exist");
        assert!(stream.is_null());
        assert_eq!(bind_errno, libc::ENODEV);
        assert_eq!(len, 0, "the socket had no local address");
    }

    /// A connected pair of sockets: the client, and the non-blocking server end.
    fn socket_pair() -> (std::net::TcpStream, std::net::TcpStream) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let server = listener.accept().unwrap().0;
        server.set_nonblocking(true).unwrap();
        (client, server)
    }

    #[test]
    fn a_select_that_watches_two_sockets_gets_1_added_for_the_one_that_is_ready() {
        use super::{vx_fd_can_read, vx_unwatch_fd, vx_watch_fd};
        use std::io::Write;
        use std::os::fd::AsRawFd;
        let _watchdog = Watchdog::new(
            "a_select_that_watches_two_sockets_gets_1_added_for_the_one_that_is_ready",
        );
        let (mut client_a, server_a) = socket_pair();
        let (_client_b, server_b) = socket_pair();
        let (a, b) = (server_a.as_raw_fd(), server_b.as_raw_fd());
        let waiter = AtomicI64::new(5);
        assert_eq!(vx_fd_can_read(a), 0, "a socket with no bytes is ready");
        unsafe {
            vx_watch_fd(a, waiter.as_ptr());
            vx_watch_fd(b, waiter.as_ptr());
        }
        assert!(
            waits_for(a, None) && waits_for(b, None),
            "the poller does not watch both sockets"
        );
        client_a.write_all(&[7]).unwrap();
        let end = Instant::now() + Duration::from_secs(5);
        while waiter.load(Ordering::SeqCst) == 5 {
            assert!(Instant::now() < end, "the poller did not wake the waiter");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            waits_for(b, None),
            "the poller forgot the socket that did not get ready"
        );
        assert_eq!(
            waiter.load(Ordering::SeqCst),
            6,
            "the poller did not add 1 to the waiter"
        );
        assert_eq!(vx_fd_can_read(a), 1, "a socket with a byte is not ready");
        assert!(
            !waits_for(a, None),
            "the poller still watches the socket that got ready"
        );
        vx_unwatch_fd(a, waiter.as_ptr());
        vx_unwatch_fd(b, waiter.as_ptr());
        assert!(
            !waits_for(b, None),
            "the unwatch left the socket on the list"
        );
    }

    #[cfg(target_os = "linux")]
    struct Dial {
        address: CString,
        /// 1 when the connect gave a stream, 0 when it gave null.
        connected: AtomicI64,
        other_ran: AtomicI64,
    }

    #[cfg(target_os = "linux")]
    extern "C" fn connect_to_a_full_listener(env: *mut u8) {
        let d = unsafe { &**(env as *const *const Dial) };
        let (stream, status) = connect(&d.address);
        d.connected.store(status as i64, Ordering::SeqCst);
        vx_tcp_stream_drop(stream);
    }

    #[cfg(target_os = "linux")]
    extern "C" fn note_that_it_ran(env: *mut u8) {
        let d = unsafe { &**(env as *const *const Dial) };
        d.other_ran.store(1, Ordering::SeqCst);
    }

    /// Whether a task of `sched` waits to write, as a connect does.
    #[cfg(target_os = "linux")]
    fn waits_to_write(sched: &'static Scheduler) -> bool {
        lists(Some(sched))
            .iter()
            .any(|p| p.waiting().iter().any(|&(_, e, _)| e == libc::POLLOUT))
    }

    /// Linux drops a new connection to a listener whose queue of connections is full. So a
    /// connect to it waits. On one worker, the other task must still run, and leaving the
    /// block early must stop the connect.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_task_that_connects_parks_and_a_cancel_stops_it() {
        let _watchdog = Watchdog::new("a_task_that_connects_parks_and_a_cancel_stops_it");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let fd = std::os::fd::AsRawFd::as_raw_fd(&listener);
        // A queue of one connection, and one connection that fills it.
        assert_eq!(unsafe { libc::listen(fd, 0) }, 0);
        let _first = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let d = Dial {
            address: CString::new(listener.local_addr().unwrap().to_string()).unwrap(),
            connected: AtomicI64::new(-1),
            other_ran: AtomicI64::new(0),
        };
        let sched = Scheduler::start(1, 1);
        let group = tasks_begin(Some(sched));
        unsafe {
            vx_task_start(
                group,
                connect_to_a_full_listener,
                env_with(&d as *const Dial),
            );
            vx_task_start(group, note_that_it_ran, env_with(&d as *const Dial));
            let end = Instant::now() + Duration::from_secs(5);
            while !(waits_to_write(sched) && d.other_ran.load(Ordering::SeqCst) == 1) {
                assert!(
                    Instant::now() < end,
                    "the connect did not wait, or the other task did not run"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            vx_tasks_wait(group);
            vx_tasks_end(group);
        }
        assert_eq!(
            d.connected.load(Ordering::SeqCst),
            -1,
            "the cancelled connect did not give the status of Cancelled"
        );
        assert!(
            !waits_to_write(sched),
            "the poller still waits for the connect"
        );
    }

    /// A connect to a port where nothing listens gives the status of `Refused`, after the wait
    /// for the socket.
    #[test]
    fn a_refused_connect_gives_refused() {
        let _watchdog = Watchdog::new("a_refused_connect_gives_refused");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = CString::new(listener.local_addr().unwrap().to_string()).unwrap();
        drop(listener);
        let (stream, status) = connect(&address);
        assert!(stream.is_null(), "a refused connect gave a stream");
        assert_eq!(
            status, -3,
            "a refused connect did not give the status of Refused"
        );
    }

    struct Fifo {
        path: CString,
        /// 1 after the reader opened the FIFO.
        opened: AtomicI64,
        got: AtomicI64,
    }

    /// An open of a FIFO to read waits until a writer opens it, and the read waits for data.
    extern "C" fn read_the_fifo(env: *mut u8) {
        let f = unsafe { &**(env as *const *const Fifo) };
        let file = crate::io::vx_file_open(f.path.as_ptr(), 0);
        f.opened.store(1, Ordering::SeqCst);
        unsafe { vx_wake_all(f.opened.as_ptr()) };
        let mut byte = 0u8;
        if crate::io::vx_file_read(file, &mut byte, 1) == 1 {
            f.got.store(byte as i64, Ordering::SeqCst);
        }
        crate::io::vx_file_drop(file);
    }

    extern "C" fn write_the_fifo(env: *mut u8) {
        let f = unsafe { &**(env as *const *const Fifo) };
        let file = crate::io::vx_file_open(f.path.as_ptr(), 1);
        // The write comes after the reader opened, so the read of the reader waits.
        while f.opened.load(Ordering::SeqCst) == 0 {
            unsafe { vx_wait_while(f.opened.as_ptr(), 0) };
        }
        let byte = b'V';
        assert_eq!(crate::io::vx_file_write(file, &byte, 1), 1);
        crate::io::vx_file_drop(file);
    }

    /// On one worker, a task opens and reads a FIFO before the other task opens it to write,
    /// and before it writes. The file calls of the reader must not block the worker.
    #[test]
    fn a_task_that_waits_for_a_file_lets_another_task_run_on_its_worker() {
        let _watchdog =
            Watchdog::new("a_task_that_waits_for_a_file_lets_another_task_run_on_its_worker");
        let path = std::env::temp_dir().join(format!("vx-io-test-fifo-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = CString::new(path.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        let f = Fifo {
            path,
            opened: AtomicI64::new(0),
            got: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(Scheduler::start(1, 1)));
        unsafe {
            vx_task_start(group, read_the_fifo, env_with(&f as *const Fifo));
            vx_task_start(group, write_the_fifo, env_with(&f as *const Fifo));
            vx_tasks_end(group);
        }
        unsafe { libc::unlink(f.path.as_ptr()) };
        assert_eq!(
            f.got.load(Ordering::SeqCst),
            b'V' as i64,
            "the reader did not get the byte"
        );
    }

    /// The FIFO of `fill_the_fifo` and `drain_the_fifo`, and the bytes that went through.
    struct FullPipe {
        path: CString,
        wrote: AtomicI64,
        got: AtomicI64,
    }

    /// More bytes than a pipe holds, so that one write waits for the reader.
    const PIPE_FILL: usize = 1 << 18;

    extern "C" fn fill_the_fifo(env: *mut u8) {
        let f = unsafe { &**(env as *const *const FullPipe) };
        let file = crate::io::vx_file_open(f.path.as_ptr(), 1);
        let bytes = vec![7u8; PIPE_FILL];
        let (mut count, mut code, mut has_code) = (0u64, 0i32, false);
        let status = unsafe {
            crate::io::_vx_file_try_write(
                file,
                bytes.as_ptr(),
                PIPE_FILL as u64,
                &mut count,
                &mut code,
                &mut has_code,
            )
        };
        f.wrote.store(
            if status == 0 { count as i64 } else { -1 },
            Ordering::SeqCst,
        );
        crate::io::vx_file_drop(file);
    }

    extern "C" fn drain_the_fifo(env: *mut u8) {
        let f = unsafe { &**(env as *const *const FullPipe) };
        let file = crate::io::vx_file_open(f.path.as_ptr(), 0);
        let mut part = vec![0u8; 1 << 16];
        let (mut count, mut code, mut has_code) = (0u64, 0i32, false);
        loop {
            let status = unsafe {
                crate::io::_vx_file_try_read(
                    file,
                    part.as_mut_ptr(),
                    part.len() as u64,
                    &mut count,
                    &mut code,
                    &mut has_code,
                )
            };
            if status != 0 || count == 0 {
                break;
            }
            f.got.fetch_add(count as i64, Ordering::SeqCst);
        }
        crate::io::vx_file_drop(file);
    }

    /// On one worker, a task writes more to a FIFO than a pipe holds, before the reader of the
    /// FIFO runs. A write to a pipe is not a write to a regular file, so it must not block the
    /// worker: else the reader never runs.
    #[test]
    fn a_task_that_fills_a_pipe_lets_the_reader_run_on_its_worker() {
        let _watchdog = Watchdog::new("a_task_that_fills_a_pipe_lets_the_reader_run_on_its_worker");
        let path = std::env::temp_dir().join(format!("vx-io-test-full-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = CString::new(path.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        let f = FullPipe {
            path,
            wrote: AtomicI64::new(0),
            got: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(Scheduler::start(1, 1)));
        unsafe {
            vx_task_start(group, fill_the_fifo, env_with(&f as *const FullPipe));
            vx_task_start(group, drain_the_fifo, env_with(&f as *const FullPipe));
            vx_tasks_end(group);
        }
        unsafe { libc::unlink(f.path.as_ptr()) };
        assert_eq!(
            f.wrote.load(Ordering::SeqCst),
            PIPE_FILL as i64,
            "the write failed"
        );
        assert_eq!(
            f.got.load(Ordering::SeqCst),
            PIPE_FILL as i64,
            "the reader lost bytes"
        );
    }

    /// The calls that the fibers on this thread gave to a helper thread so far.
    fn handed_off() -> i64 {
        super::HANDED_OFF.with(|n| n.get())
    }

    /// A regular file that a task writes, seeks and reads, and what the task saw.
    struct Regular {
        path: CString,
        /// The calls that the task gave to a helper thread during the writes and the seek, and
        /// during the reads.
        handed_writing: AtomicI64,
        handed_reading: AtomicI64,
        /// 1 when each read gave the bytes that the write at that place wrote.
        same: AtomicI64,
    }

    const BLOCK: usize = 4096;

    extern "C" fn write_seek_and_read(env: *mut u8) {
        let r = unsafe { &**(env as *const *const Regular) };
        let file = crate::io::vx_file_open(r.path.as_ptr(), 2);
        assert!(!file.is_null(), "the file did not open");
        let (mut count, mut code, mut has_code) = (0u64, 0i32, false);
        let before = handed_off();
        for k in 0..64u8 {
            let block = [k; BLOCK];
            let status = unsafe {
                crate::io::_vx_file_try_write(
                    file,
                    block.as_ptr(),
                    BLOCK as u64,
                    &mut count,
                    &mut code,
                    &mut has_code,
                )
            };
            assert_eq!((status, count), (0, BLOCK as u64), "a write failed");
        }
        let mut position = 0u64;
        let status = unsafe {
            crate::io::_vx_file_try_seek(file, 0, 0, &mut position, &mut code, &mut has_code)
        };
        assert_eq!((status, position), (0, 0), "the seek failed");
        r.handed_writing
            .store(handed_off() - before, Ordering::SeqCst);
        let before = handed_off();
        let mut same = true;
        for k in 0..64u8 {
            let mut block = [0u8; BLOCK];
            let status = unsafe {
                crate::io::_vx_file_try_read(
                    file,
                    block.as_mut_ptr(),
                    BLOCK as u64,
                    &mut count,
                    &mut code,
                    &mut has_code,
                )
            };
            same &= status == 0 && count == BLOCK as u64 && block.iter().all(|&b| b == k);
        }
        r.handed_reading
            .store(handed_off() - before, Ordering::SeqCst);
        r.same.store(same as i64, Ordering::SeqCst);
        crate::io::vx_file_drop(file);
    }

    /// Whether this system can read a regular file at `path` with no wait for the disk. Linux
    /// can, but not on tmpfs, and not under QEMU's user mode.
    fn reads_with_no_wait(path: &std::path::Path) -> bool {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            use std::os::fd::AsRawFd;
            std::fs::write(path, [1u8]).unwrap();
            let file = std::fs::File::open(path).unwrap();
            let mut byte = 0u8;
            let part = libc::iovec {
                iov_base: (&mut byte as *mut u8).cast(),
                iov_len: 1,
            };
            let count = unsafe { libc::preadv2(file.as_raw_fd(), &part, 1, 0, libc::RWF_NOWAIT) };
            let _ = std::fs::remove_file(path);
            count == 1
        }
        #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
        {
            let _ = path;
            false
        }
    }

    /// On one worker, a task writes 64 blocks to a regular file, seeks to its start, and reads
    /// the blocks back. The writes and the seek run on the worker. The page cache holds the
    /// blocks, so the reads run on the worker too where the system can read with no wait. Else
    /// each read goes to a helper thread. The file is beside the test program and not in the
    /// temp folder, which can be on tmpfs.
    #[test]
    fn a_task_writes_and_reads_a_regular_file_on_its_worker() {
        let _watchdog = Watchdog::new("a_task_writes_and_reads_a_regular_file_on_its_worker");
        let beside = std::env::current_exe()
            .unwrap()
            .with_file_name(format!("vx-io-test-regular-{}", std::process::id()));
        let _ = std::fs::remove_file(&beside);
        let read_handoffs = if reads_with_no_wait(&beside) { 0 } else { 64 };
        let r = Regular {
            path: CString::new(beside.to_str().unwrap()).unwrap(),
            handed_writing: AtomicI64::new(-1),
            handed_reading: AtomicI64::new(-1),
            same: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(Scheduler::start(1, 1)));
        unsafe {
            vx_task_start(group, write_seek_and_read, env_with(&r as *const Regular));
            vx_tasks_end(group);
        }
        let _ = std::fs::remove_file(&beside);
        assert_eq!(
            r.same.load(Ordering::SeqCst),
            1,
            "a read did not give the bytes that the write wrote there"
        );
        let handed = r.handed_writing.load(Ordering::SeqCst);
        assert_eq!(
            handed, 0,
            "the task gave {handed} of 64 writes and a seek to a helper"
        );
        let handed = r.handed_reading.load(Ordering::SeqCst);
        assert_eq!(
            handed, read_handoffs,
            "the task gave {handed} of 64 reads to a helper"
        );
    }

    /// What a task saw when it wrote to /dev/null and read /dev/zero.
    struct Devices {
        /// The calls that the task gave to a helper thread.
        handed: AtomicI64,
        /// 1 when each read of /dev/zero gave a whole block of zeros.
        zeros: AtomicI64,
    }

    extern "C" fn write_null_and_read_zero(env: *mut u8) {
        let d = unsafe { &**(env as *const *const Devices) };
        let null = crate::io::vx_file_open(c"/dev/null".as_ptr(), 1);
        let zero = crate::io::vx_file_open(c"/dev/zero".as_ptr(), 0);
        assert!(!null.is_null() && !zero.is_null(), "a device did not open");
        let (mut count, mut code, mut has_code) = (0u64, 0i32, false);
        let before = handed_off();
        let mut zeros = true;
        for _ in 0..64 {
            let mut block = [1u8; BLOCK];
            let status = unsafe {
                crate::io::_vx_file_try_write(
                    null,
                    block.as_ptr(),
                    BLOCK as u64,
                    &mut count,
                    &mut code,
                    &mut has_code,
                )
            };
            assert_eq!(
                (status, count),
                (0, BLOCK as u64),
                "a write to /dev/null failed"
            );
            let status = unsafe {
                crate::io::_vx_file_try_read(
                    zero,
                    block.as_mut_ptr(),
                    BLOCK as u64,
                    &mut count,
                    &mut code,
                    &mut has_code,
                )
            };
            zeros &= status == 0 && count == BLOCK as u64 && block.iter().all(|&b| b == 0);
        }
        d.handed.store(handed_off() - before, Ordering::SeqCst);
        d.zeros.store(zeros as i64, Ordering::SeqCst);
        crate::io::vx_file_drop(null);
        crate::io::vx_file_drop(zero);
    }

    /// On one worker, a task writes 64 blocks to /dev/null and reads 64 blocks from /dev/zero.
    /// Neither device waits, so each call runs on the worker.
    #[test]
    fn a_task_writes_dev_null_and_reads_dev_zero_on_its_worker() {
        let _watchdog = Watchdog::new("a_task_writes_dev_null_and_reads_dev_zero_on_its_worker");
        let d = Devices {
            handed: AtomicI64::new(-1),
            zeros: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(Scheduler::start(1, 1)));
        unsafe {
            vx_task_start(
                group,
                write_null_and_read_zero,
                env_with(&d as *const Devices),
            );
            vx_tasks_end(group);
        }
        assert_eq!(
            d.zeros.load(Ordering::SeqCst),
            1,
            "a read of /dev/zero did not give a block of zeros"
        );
        let handed = d.handed.load(Ordering::SeqCst);
        assert_eq!(handed, 0, "the task gave {handed} of 128 calls to a helper");
    }

    /// A pseudo-terminal: the path of the side that a task reads, and the other side.
    #[cfg(target_os = "linux")]
    struct Terminal {
        path: CString,
        other_side: i32,
        /// 1 after the reader opened the terminal.
        opened: AtomicI64,
        got: AtomicI64,
    }

    #[cfg(target_os = "linux")]
    extern "C" fn read_the_terminal(env: *mut u8) {
        let t = unsafe { &**(env as *const *const Terminal) };
        let file = crate::io::vx_file_open(t.path.as_ptr(), 0);
        assert!(!file.is_null(), "the terminal did not open");
        t.opened.store(1, Ordering::SeqCst);
        unsafe { vx_wake_all(t.opened.as_ptr()) };
        let mut line = [0u8; 8];
        if crate::io::vx_file_read(file, line.as_mut_ptr(), line.len() as u64) >= 1 {
            t.got.store(line[0] as i64, Ordering::SeqCst);
        }
        crate::io::vx_file_drop(file);
    }

    #[cfg(target_os = "linux")]
    extern "C" fn write_the_terminal(env: *mut u8) {
        let t = unsafe { &**(env as *const *const Terminal) };
        // The write comes after the reader opened, so the read of the reader waits.
        while t.opened.load(Ordering::SeqCst) == 0 {
            unsafe { vx_wait_while(t.opened.as_ptr(), 0) };
        }
        assert_eq!(
            unsafe { libc::write(t.other_side, b"V\n".as_ptr().cast(), 2) },
            2
        );
    }

    /// On one worker, a task reads a terminal before the other task writes to it. A terminal is
    /// a device that can wait, so the read must not block the worker: else the writer never
    /// runs.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_task_that_waits_for_a_terminal_lets_another_task_run_on_its_worker() {
        let _watchdog =
            Watchdog::new("a_task_that_waits_for_a_terminal_lets_another_task_run_on_its_worker");
        let other_side = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
        assert!(other_side >= 0, "no pseudo-terminal");
        assert_eq!(unsafe { libc::grantpt(other_side) }, 0);
        assert_eq!(unsafe { libc::unlockpt(other_side) }, 0);
        let mut name = [0 as libc::c_char; 128];
        assert_eq!(
            unsafe { libc::ptsname_r(other_side, name.as_mut_ptr(), name.len()) },
            0
        );
        let t = Terminal {
            path: unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_owned(),
            other_side,
            opened: AtomicI64::new(0),
            got: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(Scheduler::start(1, 1)));
        unsafe {
            vx_task_start(group, read_the_terminal, env_with(&t as *const Terminal));
            vx_task_start(group, write_the_terminal, env_with(&t as *const Terminal));
            vx_tasks_end(group);
        }
        unsafe { libc::close(other_side) };
        assert_eq!(
            t.got.load(Ordering::SeqCst),
            b'V' as i64,
            "the reader did not get the byte"
        );
    }

    /// The address whose lookup is slow, and the words that the slow lookup uses.
    static SLOW: Mutex<Option<String>> = Mutex::new(None);
    static LOOKUP_STARTED: AtomicI64 = AtomicI64::new(0);
    static LOOKUP_MAY_END: AtomicI64 = AtomicI64::new(0);

    /// A lookup of the address in `SLOW` holds its OS thread until `LOOKUP_MAY_END` is set, as
    /// a slow DNS server does. It does not park. On a worker, it blocks each task of the worker.
    pub(super) fn before_a_lookup(addr: &str) {
        if SLOW.lock().unwrap_or_else(|e| e.into_inner()).as_deref() != Some(addr) {
            return;
        }
        LOOKUP_STARTED.store(1, Ordering::SeqCst);
        unsafe { vx_wake_all(LOOKUP_STARTED.as_ptr()) };
        while LOOKUP_MAY_END.load(Ordering::SeqCst) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Waits until the slow lookup started, and then lets it end.
    extern "C" fn let_the_lookup_end(_env: *mut u8) {
        while LOOKUP_STARTED.load(Ordering::SeqCst) == 0 {
            unsafe { vx_wait_while(LOOKUP_STARTED.as_ptr(), 0) };
        }
        LOOKUP_MAY_END.store(1, Ordering::SeqCst);
    }

    struct Lookup {
        address: CString,
        /// 1 when the call that looked up `address` worked.
        worked: AtomicI64,
    }

    fn lookup_of(env: *mut u8) -> &'static Lookup {
        unsafe { &**(env as *const *const Lookup) }
    }

    /// On one worker, a task calls `call`, which looks up `address`, and the lookup is slow.
    /// The lookup must not block the worker, so that the other task can let it end.
    fn a_slow_lookup_lets_another_task_run(
        test: &'static str,
        address: String,
        call: extern "C" fn(*mut u8),
    ) {
        let _watchdog = Watchdog::new(test);
        *SLOW.lock().unwrap() = Some(address.clone());
        LOOKUP_STARTED.store(0, Ordering::SeqCst);
        LOOKUP_MAY_END.store(0, Ordering::SeqCst);
        let l = Lookup {
            address: CString::new(address).unwrap(),
            worked: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(Scheduler::start(1, 1)));
        unsafe {
            vx_task_start(group, call, env_with(&l as *const Lookup));
            vx_task_start(group, let_the_lookup_end, std::ptr::null_mut());
            vx_tasks_end(group);
        }
        *SLOW.lock().unwrap() = None;
        assert_eq!(
            l.worked.load(Ordering::SeqCst),
            1,
            "the call after the slow lookup did not work"
        );
    }

    extern "C" fn connect_after_the_lookup(env: *mut u8) {
        let l = lookup_of(env);
        let (stream, status) = connect(&l.address);
        l.worked.store((status == 0) as i64, Ordering::SeqCst);
        vx_tcp_stream_drop(stream);
    }

    #[test]
    fn a_task_that_looks_up_a_host_to_connect_parks() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        a_slow_lookup_lets_another_task_run(
            "a_task_that_looks_up_a_host_to_connect_parks",
            listener.local_addr().unwrap().to_string(),
            connect_after_the_lookup,
        );
    }

    extern "C" fn listen_after_the_lookup(env: *mut u8) {
        let l = lookup_of(env);
        let (listener, status) = listen(&l.address);
        l.worked.store((status == 0) as i64, Ordering::SeqCst);
        vx_tcp_listener_drop(listener);
    }

    #[test]
    fn a_task_that_looks_up_a_host_to_listen_parks() {
        a_slow_lookup_lets_another_task_run(
            "a_task_that_looks_up_a_host_to_listen_parks",
            "127.0.0.1:0".to_string(),
            listen_after_the_lookup,
        );
    }

    extern "C" fn bind_a_udp_socket_after_the_lookup(env: *mut u8) {
        let l = lookup_of(env);
        let (socket, status) = bind_udp(&l.address);
        l.worked.store((status == 0) as i64, Ordering::SeqCst);
        vx_udp_socket_drop(socket);
    }

    #[test]
    fn a_task_that_looks_up_a_host_to_bind_a_udp_socket_parks() {
        a_slow_lookup_lets_another_task_run(
            "a_task_that_looks_up_a_host_to_bind_a_udp_socket_parks",
            "127.0.0.1:0".to_string(),
            bind_a_udp_socket_after_the_lookup,
        );
    }

    /// Sends one byte to the address. Only the send looks up a host.
    extern "C" fn send_after_the_lookup(env: *mut u8) {
        let l = lookup_of(env);
        let sender = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let socket = Box::into_raw(Box::new(sender)).cast();
        let byte = b'V';
        let mut sent = 0;
        let status = vx_udp_socket_send_to(socket, &byte, 1, l.address.as_ptr(), &mut sent);
        l.worked
            .store((status == 0 && sent == 1) as i64, Ordering::SeqCst);
        vx_udp_socket_drop(socket);
    }

    #[test]
    fn a_task_that_looks_up_a_host_to_send_parks() {
        let receiver = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        receiver
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        a_slow_lookup_lets_another_task_run(
            "a_task_that_looks_up_a_host_to_send_parks",
            receiver.local_addr().unwrap().to_string(),
            send_after_the_lookup,
        );
        let mut byte = 0u8;
        assert_eq!(receiver.recv(std::slice::from_mut(&mut byte)).unwrap(), 1);
        assert_eq!(byte, b'V', "the receiver did not get the byte");
    }

    /// A pair of connected Unix sockets. Both ends block, and a task reads one only when it is
    /// ready.
    fn unix_pair() -> (
        std::os::unix::net::UnixStream,
        std::os::unix::net::UnixStream,
    ) {
        std::os::unix::net::UnixStream::pair().unwrap()
    }

    fn fd_of(s: &std::os::unix::net::UnixStream) -> i32 {
        std::os::fd::AsRawFd::as_raw_fd(s)
    }

    fn send_byte(mut s: &std::os::unix::net::UnixStream) {
        std::io::Write::write_all(&mut s, &[1]).unwrap();
    }

    fn take_byte(mut s: &std::os::unix::net::UnixStream) {
        let mut byte = [0u8];
        std::io::Read::read_exact(&mut s, &mut byte).unwrap();
    }

    /// Waits until `what` is true, for at most 5 seconds. Gives true if a call of `what` gave true.
    fn eventually(what: impl Fn() -> bool) -> bool {
        let end = Instant::now() + Duration::from_secs(5);
        while !what() {
            if Instant::now() > end {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// Waits until `word` is `want`, for at most 5 seconds. Gives whether it was.
    fn wait_until(word: &AtomicI64, want: i64) -> bool {
        let deadline = crate::ffi::wait::vx_clock_ns() + 5_000_000_000;
        loop {
            let seen = word.load(Ordering::SeqCst);
            if seen == want {
                return true;
            }
            if crate::ffi::wait::vx_clock_ns() >= deadline {
                return false;
            }
            unsafe { crate::ffi::wait::vx_wait_while_until(word.as_ptr(), seen, deadline, 0) };
        }
    }

    /// Waits until `what` is true, for at most 5 seconds. Gives whether it was. It reads `what`
    /// again each time a poll waits or a worker goes to sleep.
    fn until_a_change_makes(what: impl Fn() -> bool) -> bool {
        let deadline = crate::ffi::wait::vx_clock_ns() + 5_000_000_000;
        loop {
            let seen = crate::ffi::sched::CHANGES.load(Ordering::SeqCst);
            if what() {
                return true;
            }
            if crate::ffi::wait::vx_clock_ns() >= deadline {
                return false;
            }
            let word = crate::ffi::sched::CHANGES.as_ptr();
            unsafe { crate::ffi::wait::vx_wait_while_until(word, seen, deadline, 0) };
        }
    }

    /// Whether a worker of `sched` polls now, and `entries` sockets are on its list.
    fn polls(sched: &'static Scheduler, entries: usize) -> bool {
        sched
            .poller_if_made()
            .is_some_and(|p| p.is_polling() && p.waiting().len() == entries)
    }

    /// One socket that a task waits for, and whether the wait ended.
    struct Waiter {
        socket: std::os::unix::net::UnixStream,
        woke: AtomicI64,
    }

    extern "C" fn wait_for_a_byte(env: *mut u8) {
        let w = unsafe { &**(env as *const *const Waiter) };
        assert!(super::wait_ready(fd_of(&w.socket), false));
        take_byte(&w.socket);
        w.woke.store(1, Ordering::SeqCst);
        unsafe { vx_wake_all(w.woke.as_ptr()) };
    }

    #[cfg(target_os = "linux")]
    struct Rally {
        client: std::os::unix::net::UnixStream,
        server: std::os::unix::net::UnixStream,
        rounds: usize,
        switches: AtomicI64,
    }

    /// The voluntary context switches of this thread so far.
    #[cfg(target_os = "linux")]
    fn switches_of_this_thread() -> i64 {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) },
            0
        );
        usage.ru_nvcsw
    }

    #[cfg(target_os = "linux")]
    extern "C" fn rally_client(env: *mut u8) {
        let r = unsafe { &**(env as *const *const Rally) };
        let before = switches_of_this_thread();
        for _ in 0..r.rounds {
            send_byte(&r.client);
            assert!(super::wait_ready(fd_of(&r.client), false));
            take_byte(&r.client);
        }
        r.switches
            .store(switches_of_this_thread() - before, Ordering::SeqCst);
    }

    #[cfg(target_os = "linux")]
    extern "C" fn rally_server(env: *mut u8) {
        let r = unsafe { &**(env as *const *const Rally) };
        for _ in 0..r.rounds {
            assert!(super::wait_ready(fd_of(&r.server), false));
            take_byte(&r.server);
            send_byte(&r.server);
        }
    }

    /// Two tasks on one worker pass a byte back and forth 1,000 times. Each wait finds the other
    /// task's byte at the next poll of the worker, so the worker thread does not sleep. With a
    /// poller thread, the worker slept about twice for each round.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_socket_wait_on_one_worker_does_not_sleep_the_worker() {
        let _watchdog = Watchdog::new("a_socket_wait_on_one_worker_does_not_sleep_the_worker");
        let (client, server) = unix_pair();
        let r = Rally {
            client,
            server,
            rounds: 1_000,
            switches: AtomicI64::new(-1),
        };
        let group = tasks_begin(Some(Scheduler::start(1, 1)));
        unsafe {
            vx_task_start(group, rally_server, env_with(&r as *const Rally));
            vx_task_start(group, rally_client, env_with(&r as *const Rally));
            vx_tasks_end(group);
        }
        let switches = r.switches.load(Ordering::SeqCst);
        assert!(
            (0..100).contains(&switches),
            "the worker slept {switches} times in 1,000 rounds"
        );
    }

    extern "C" fn send_to_the_waiter(env: *mut u8) {
        let peer = unsafe { &**(env as *const *const std::os::unix::net::UnixStream) };
        send_byte(peer);
    }

    /// One worker polls, because its only task waits for a byte. A task that this thread starts
    /// then must interrupt the poll and run. It sends the byte.
    #[test]
    fn a_new_task_interrupts_the_poll_of_the_worker() {
        let _watchdog = Watchdog::new("a_new_task_interrupts_the_poll_of_the_worker");
        let sched = Scheduler::start(1, 1);
        let (socket, peer) = unix_pair();
        let w = Waiter {
            socket,
            woke: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(sched));
        unsafe {
            vx_task_start(group, wait_for_a_byte, env_with(&w as *const Waiter));
            assert!(eventually(|| polls(sched, 1)), "the worker does not poll");
            vx_task_start(
                group,
                send_to_the_waiter,
                env_with(&peer as *const std::os::unix::net::UnixStream),
            );
            vx_tasks_end(group);
        }
        assert_eq!(w.woke.load(Ordering::SeqCst), 1);
    }

    /// Two workers. One task waits for a byte that comes only at the end, so a worker polls.
    /// A second task then waits on the other worker, for a byte that this thread sends. The new
    /// socket must interrupt the poll, so that the next poll sees it.
    #[test]
    fn a_new_socket_interrupts_the_poll_of_another_worker() {
        let _watchdog = Watchdog::new("a_new_socket_interrupts_the_poll_of_another_worker");
        let sched = Scheduler::start(2, 2);
        let (late, late_peer) = unix_pair();
        let (soon, soon_peer) = unix_pair();
        let first = Waiter {
            socket: late,
            woke: AtomicI64::new(0),
        };
        let second = Waiter {
            socket: soon,
            woke: AtomicI64::new(0),
        };
        let poller = sched.poller().unwrap();
        let group = tasks_begin(Some(sched));
        unsafe {
            vx_task_start(group, wait_for_a_byte, env_with(&first as *const Waiter));
            // The other worker must sleep, so that the push of the second task wakes it, and does
            // not interrupt the poll.
            let polling = until_a_change_makes(|| {
                poller.sockets_of_last_wait.load(Ordering::SeqCst) == 1 && sched.sleepers() == 1
            });
            vx_task_start(group, wait_for_a_byte, env_with(&second as *const Waiter));
            // `wait_ready` puts the socket on the list and does not read it first. So the byte
            // can come now: the task sees it only through a poll that has its socket.
            send_byte(&soon_peer);
            let woke = wait_until(&second.woke, 1);
            send_byte(&late_peer);
            vx_tasks_end(group);
            // A failed assert while a task waits drops its socket, and the task then aborts
            // the process. So the asserts come after the end of the tasks.
            assert!(polling, "no worker polls");
            assert!(woke, "the poll did not see the second socket");
        }
    }

    /// Whether the peer of `s` closed it, seen within 1 s: a read then gives the end of the
    /// stream.
    fn sees_the_close(s: &std::os::unix::net::UnixStream) -> bool {
        let mut p = libc::pollfd {
            fd: fd_of(s),
            events: libc::POLLIN,
            revents: 0,
        };
        let mut byte = [0u8];
        (unsafe { libc::poll(&mut p, 1, 1000) }) == 1
            && matches!(std::io::Read::read(&mut &*s, &mut byte), Ok(0))
    }

    /// The vx-io thread polls the socket with no time limit. `vx_unwatch_fd` then takes it off
    /// the list, and the socket is closed. The peer must see the close, though the poll did not
    /// end on its own.
    #[test]
    fn a_socket_closed_after_vx_unwatch_fd_is_closed_at_once() {
        let _watchdog = Watchdog::new("a_socket_closed_after_vx_unwatch_fd_is_closed_at_once");
        let (socket, peer) = unix_pair();
        let fd = std::os::fd::IntoRawFd::into_raw_fd(socket);
        let word = AtomicI64::new(0);
        unsafe { super::vx_watch_fd(fd, word.as_ptr()) };
        std::thread::sleep(Duration::from_millis(100));
        super::vx_unwatch_fd(fd, word.as_ptr());
        unsafe { libc::close(fd) };
        assert!(
            sees_the_close(&peer),
            "the peer did not see the close within 1 s"
        );
    }

    /// The same for `remove`, which a cancelled wait calls.
    #[test]
    fn a_socket_closed_after_its_wait_is_cancelled_is_closed_at_once() {
        let _watchdog =
            Watchdog::new("a_socket_closed_after_its_wait_is_cancelled_is_closed_at_once");
        let (socket, peer) = unix_pair();
        let fd = std::os::fd::IntoRawFd::into_raw_fd(socket);
        let word = AtomicI64::new(0);
        let p = super::poller();
        p.add(fd, libc::POLLIN, word.as_ptr() as usize);
        std::thread::sleep(Duration::from_millis(100));
        assert!(p.remove(&word), "the poller took the entry first");
        unsafe { libc::close(fd) };
        assert!(
            sees_the_close(&peer),
            "the peer did not see the close within 1 s"
        );
    }

    struct Closer {
        fd: i32,
        sched: &'static Scheduler,
    }

    /// Watches the socket until a worker polls it. The other worker polls, because this task
    /// holds its own worker. Then it takes the socket off the list and closes it.
    extern "C" fn watch_then_close(env: *mut u8) {
        let c = unsafe { &**(env as *const *const Closer) };
        let word = AtomicI64::new(0);
        unsafe { super::vx_watch_fd(c.fd, word.as_ptr()) };
        assert!(
            eventually(|| polls(c.sched, 2)),
            "no worker polls the socket"
        );
        std::thread::sleep(Duration::from_millis(100));
        super::vx_unwatch_fd(c.fd, word.as_ptr());
        unsafe { libc::close(c.fd) };
    }

    /// Two workers. A task waits for a byte that comes only at the end, so a worker polls with
    /// no time limit. A second task on the other worker watches a socket, then takes it off the
    /// list and closes it. The peer must see the close while the first task still waits.
    #[test]
    fn a_socket_closed_on_one_worker_while_another_polls_is_closed_at_once() {
        let _watchdog =
            Watchdog::new("a_socket_closed_on_one_worker_while_another_polls_is_closed_at_once");
        let sched = Scheduler::start(2, 2);
        let (late, late_peer) = unix_pair();
        let (socket, peer) = unix_pair();
        let first = Waiter {
            socket: late,
            woke: AtomicI64::new(0),
        };
        let c = Closer {
            fd: std::os::fd::IntoRawFd::into_raw_fd(socket),
            sched,
        };
        let group = tasks_begin(Some(sched));
        unsafe {
            vx_task_start(group, wait_for_a_byte, env_with(&first as *const Waiter));
            let polling = eventually(|| polls(sched, 1));
            vx_task_start(group, watch_then_close, env_with(&c as *const Closer));
            let closed = sees_the_close(&peer);
            send_byte(&late_peer);
            vx_tasks_end(group);
            // A failed assert while a task waits drops its socket, and the task then aborts the
            // process. So the asserts come after the end of the tasks.
            assert!(polling, "no worker polls");
            assert!(closed, "the peer did not see the close within 1 s");
        }
    }

    struct Handoff {
        first: Waiter,
        second: Waiter,
        /// 1 when the first task saw the second one wake while it held its worker.
        saw_the_second: AtomicI64,
    }

    /// Holds its worker until the second task woke, for at most 5 seconds.
    extern "C" fn wake_then_hold_the_worker(env: *mut u8) {
        let h = unsafe { &**(env as *const *const Handoff) };
        assert!(super::wait_ready(fd_of(&h.first.socket), false));
        take_byte(&h.first.socket);
        h.first.woke.store(1, Ordering::SeqCst);
        let end = Instant::now() + Duration::from_secs(5);
        while h.second.woke.load(Ordering::SeqCst) == 0 && Instant::now() < end {
            std::hint::spin_loop();
        }
        h.saw_the_second
            .store(h.second.woke.load(Ordering::SeqCst), Ordering::SeqCst);
    }

    extern "C" fn wait_for_the_second_byte(env: *mut u8) {
        let h = unsafe { &**(env as *const *const Handoff) };
        wait_for_a_byte(env_with(&h.second as *const Waiter));
    }

    /// Two workers, and two tasks that wait for a byte. One worker polls, and the other sleeps.
    /// The first byte wakes a task that then holds the worker that polled. The sleeping worker
    /// must then poll, so that the second byte wakes the second task.
    #[test]
    fn an_idle_worker_polls_when_the_poller_runs_a_task() {
        let _watchdog = Watchdog::new("an_idle_worker_polls_when_the_poller_runs_a_task");
        let sched = Scheduler::start(2, 2);
        let (first, first_peer) = unix_pair();
        let (second, second_peer) = unix_pair();
        let h = Handoff {
            first: Waiter {
                socket: first,
                woke: AtomicI64::new(0),
            },
            second: Waiter {
                socket: second,
                woke: AtomicI64::new(0),
            },
            saw_the_second: AtomicI64::new(-1),
        };
        let group = tasks_begin(Some(sched));
        unsafe {
            vx_task_start(
                group,
                wake_then_hold_the_worker,
                env_with(&h as *const Handoff),
            );
            vx_task_start(
                group,
                wait_for_the_second_byte,
                env_with(&h as *const Handoff),
            );
            assert!(eventually(|| polls(sched, 2)), "the tasks do not wait");
            send_byte(&first_peer);
            assert!(eventually(|| h.first.woke.load(Ordering::SeqCst) == 1));
            send_byte(&second_peer);
            vx_tasks_end(group);
        }
        assert_eq!(
            h.saw_the_second.load(Ordering::SeqCst),
            1,
            "no worker polled while the first task held its worker"
        );
    }

    struct Busy {
        waiter: Waiter,
        turn: AtomicI64,
        /// How many times a player passed the turn.
        passes: AtomicI64,
        /// 1 when a player stopped after 5 seconds, before the waiter woke.
        timed_out: AtomicI64,
    }

    /// Passes the turn to the other player and waits for it back, until the waiter woke or 5
    /// seconds passed. So one of the two players is always ready.
    fn play(b: &Busy, mine: i64) {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            while b.turn.load(Ordering::SeqCst) != mine {
                unsafe { vx_wait_while(b.turn.as_ptr(), 1 - mine) };
            }
            let late = b.waiter.woke.load(Ordering::SeqCst) == 0 && Instant::now() > end;
            if late {
                b.timed_out.store(1, Ordering::SeqCst);
            }
            let stop = late || b.waiter.woke.load(Ordering::SeqCst) == 1;
            b.turn.store(1 - mine, Ordering::SeqCst);
            b.passes.fetch_add(1, Ordering::SeqCst);
            unsafe { vx_wake_all(b.turn.as_ptr()) };
            if stop {
                return;
            }
        }
    }

    extern "C" fn play_first(env: *mut u8) {
        play(unsafe { &**(env as *const *const Busy) }, 0);
    }

    extern "C" fn play_second(env: *mut u8) {
        play(unsafe { &**(env as *const *const Busy) }, 1);
    }

    extern "C" fn wait_for_the_byte_of_busy(env: *mut u8) {
        let b = unsafe { &**(env as *const *const Busy) };
        wait_for_a_byte(env_with(&b.waiter as *const Waiter));
    }

    /// One worker, and two tasks that pass a turn back and forth, so a task is always ready. A
    /// third task waits for a byte. The worker never runs out of ready tasks, so only the poll
    /// once in a number of switches can see the byte.
    #[test]
    fn a_worker_with_ready_tasks_still_polls() {
        let _watchdog = Watchdog::new("a_worker_with_ready_tasks_still_polls");
        let sched = Scheduler::start(1, 1);
        let (socket, peer) = unix_pair();
        let b = Busy {
            waiter: Waiter {
                socket,
                woke: AtomicI64::new(0),
            },
            turn: AtomicI64::new(0),
            passes: AtomicI64::new(0),
            timed_out: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(sched));
        unsafe {
            vx_task_start(
                group,
                wait_for_the_byte_of_busy,
                env_with(&b as *const Busy),
            );
            assert!(eventually(|| polls(sched, 1)), "the task does not wait");
            vx_task_start(group, play_first, env_with(&b as *const Busy));
            vx_task_start(group, play_second, env_with(&b as *const Busy));
            // Both players run before the byte comes, so a task is ready at each switch.
            assert!(eventually(|| b.passes.load(Ordering::SeqCst) > 1_000));
            send_byte(&peer);
            vx_tasks_end(group);
        }
        assert_eq!(
            b.timed_out.load(Ordering::SeqCst),
            0,
            "the waiter did not wake while the two players ran"
        );
    }

    struct Stuck {
        waiter: Waiter,
        pipe: [libc::c_int; 2],
    }

    /// Blocks its worker in a read of a pipe.
    extern "C" fn read_the_pipe(env: *mut u8) {
        let s = unsafe { &**(env as *const *const Stuck) };
        let mut byte = 0u8;
        assert_eq!(
            unsafe { libc::read(s.pipe[0], (&raw mut byte).cast(), 1) },
            1
        );
    }

    /// Waits for a byte on its socket, and then writes to the pipe.
    extern "C" fn wait_then_write_the_pipe(env: *mut u8) {
        let s = unsafe { &**(env as *const *const Stuck) };
        wait_for_a_byte(env_with(&s.waiter as *const Waiter));
        let byte = 1u8;
        assert_eq!(
            unsafe { libc::write(s.pipe[1], (&raw const byte).cast(), 1) },
            1
        );
    }

    /// A task waits for a byte, and the only worker then blocks in a read of a pipe. No worker
    /// polls, so the monitor must. Then the waiter is ready, the monitor starts a second worker
    /// for it, and its write ends the read.
    #[test]
    fn the_monitor_polls_when_each_worker_is_blocked() {
        let _watchdog = Watchdog::new("the_monitor_polls_when_each_worker_is_blocked");
        let sched = Scheduler::start(1, 2);
        let (socket, peer) = unix_pair();
        let mut pipe = [0; 2];
        assert_eq!(unsafe { libc::pipe(pipe.as_mut_ptr()) }, 0);
        let s = Stuck {
            waiter: Waiter {
                socket,
                woke: AtomicI64::new(0),
            },
            pipe,
        };
        let group = tasks_begin(Some(sched));
        let (waits, stopped) = unsafe {
            vx_task_start(
                group,
                wait_then_write_the_pipe,
                env_with(&s as *const Stuck),
            );
            let waits = eventually(|| polls(sched, 1));
            vx_task_start(group, read_the_pipe, env_with(&s as *const Stuck));
            let stopped = eventually(|| sched.poller_if_made().is_some_and(|p| !p.is_polling()));
            send_byte(&peer);
            vx_tasks_end(group);
            libc::close(pipe[0]);
            libc::close(pipe[1]);
            (waits, stopped)
        };
        // A failed assert while a task waits drops its socket, and the task then aborts the
        // process. So the asserts come after the end of the tasks.
        assert!(waits, "the task does not wait");
        assert!(stopped, "the worker did not stop its poll");
        assert_eq!(s.waiter.woke.load(Ordering::SeqCst), 1);
    }

    struct Sleeper {
        go: AtomicI64,
        ran: AtomicI64,
    }

    extern "C" fn wait_to_go(env: *mut u8) {
        let s = unsafe { &**(env as *const *const Sleeper) };
        while s.go.load(Ordering::SeqCst) == 0 {
            unsafe { vx_wait_while(s.go.as_ptr(), 0) };
        }
        s.ran.store(1, Ordering::SeqCst);
    }

    /// A task waits on a word, and then a second task waits for a byte. Both workers sleep before
    /// each start, and a new task goes to the worker that slept last. So one worker runs both
    /// tasks. That worker then polls, and the other worker sleeps. A wake of the first task puts
    /// it on the queue of the worker that polls, so the wake must stop the poll. The worker that
    /// sleeps cannot take the task, because the worker that polls takes it next.
    #[test]
    fn a_wake_stops_the_poll_of_the_worker_that_ran_the_task_last() {
        let _watchdog = Watchdog::new("a_wake_stops_the_poll_of_the_worker_that_ran_the_task_last");
        let sched = Scheduler::start(2, 2);
        let (socket, peer) = unix_pair();
        let waiter = Waiter {
            socket,
            woke: AtomicI64::new(0),
        };
        let s = Sleeper {
            go: AtomicI64::new(0),
            ran: AtomicI64::new(0),
        };
        let group = tasks_begin(Some(sched));
        unsafe {
            assert!(
                eventually(|| sched.sleepers() == 2),
                "the workers do not sleep"
            );
            vx_task_start(group, wait_to_go, env_with(&s as *const Sleeper));
            let parked = eventually(|| sched.all_parked() && sched.sleepers() == 2);
            assert!(parked, "the first task does not wait");
            vx_task_start(group, wait_for_a_byte, env_with(&waiter as *const Waiter));
            assert!(
                eventually(|| polls(sched, 1)),
                "the second task does not wait"
            );
            s.go.store(1, Ordering::SeqCst);
            vx_wake_all(s.go.as_ptr());
            let ran = eventually(|| s.ran.load(Ordering::SeqCst) == 1);
            send_byte(&peer);
            vx_tasks_end(group);
            assert!(ran, "the task waited while its worker polled");
        }
    }
}
