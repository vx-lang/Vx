//===- folder.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! The Rust core behind `std::fs::Dir` and `std::fs::WritableDir`.
//!
//! Sources: POSIX.1-2024 (`openat`, `mkdirat`, `unlinkat`, `renameat`, `O_NOFOLLOW`,
//! `O_DIRECTORY`, `O_EXCL`, `O_CLOEXEC`) and `_vx_file_open_options` in `ffi/macros.rs`.
//!
//! A name in a folder is a relative path. Each part before the last opens with `openat`,
//! `O_DIRECTORY` and `O_NOFOLLOW`, from the folder, so a `..` part, an absolute path or a
//! symbolic link cannot lead out of it.

use super::{
    vx_file_store_error, VX_FILE_OPEN_ALL, VX_FILE_OPEN_APPEND, VX_FILE_OPEN_CREATE,
    VX_FILE_OPEN_CREATE_NEW, VX_FILE_OPEN_READ, VX_FILE_OPEN_TRUNCATE, VX_FILE_OPEN_WRITE,
    VX_FILE_STATUS_INVALID_ARGUMENT, VX_FILE_STATUS_OK,
};

/// The status of a name that does not name a file inside the folder: a name with no part, an
/// absolute path, a `..` part, or a part that is a symbolic link. The other statuses are those
/// of `_vx_file_try_read`.
pub const VX_FOLDER_STATUS_NOT_IN_FOLDER: i32 = 13;

/// Why a folder call failed.
#[derive(Debug)]
#[cfg_attr(not(unix), allow(dead_code))]
enum OpenError {
    NotInFolder,
    Io(std::io::Error),
}

#[cfg(unix)]
mod below {
    use super::{
        OpenError, VX_FILE_OPEN_APPEND, VX_FILE_OPEN_CREATE, VX_FILE_OPEN_CREATE_NEW,
        VX_FILE_OPEN_READ, VX_FILE_OPEN_TRUNCATE, VX_FILE_OPEN_WRITE,
    };
    use std::ffi::{CString, OsStr};
    use std::fs::File;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, Path};

    /// The open folder that holds the last part of a name, and that last part. `dir` is `None`
    /// when the name has one part, so the caller uses the root folder directly.
    pub(super) struct Parent {
        pub(super) dir: Option<OwnedFd>,
        pub(super) last: CString,
    }

    impl Parent {
        pub(super) fn fd(&self, root: &File) -> RawFd {
            self.dir
                .as_ref()
                .map_or(root.as_raw_fd(), |fd| fd.as_raw_fd())
        }
    }

    /// The parts of `name`, or `None` when a part is the root or `..`, or no part is left.
    pub(super) fn parts(name: &[u8]) -> Option<Vec<&OsStr>> {
        let mut parts = Vec::new();
        for component in Path::new(OsStr::from_bytes(name)).components() {
            match component {
                Component::Normal(part) => parts.push(part),
                Component::CurDir => {}
                Component::RootDir | Component::ParentDir | Component::Prefix(_) => return None,
            }
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts)
        }
    }

    /// True when `part` in the folder `at` is a symbolic link.
    fn is_a_link(at: RawFd, part: &CString) -> bool {
        let mut info = std::mem::MaybeUninit::<libc::stat>::uninit();
        let found = unsafe {
            libc::fstatat(
                at,
                part.as_ptr(),
                info.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        found == 0 && (unsafe { info.assume_init() }.st_mode & libc::S_IFMT) == libc::S_IFLNK
    }

    /// Walks each part of `parts` before the last, opening each as a folder without following
    /// symbolic links, and gives the folder that holds the last part and that last part.
    fn walk_parts(dir: &File, parts: &[&OsStr]) -> Result<Parent, OpenError> {
        let (last, parents) = parts.split_last().ok_or(OpenError::NotInFolder)?;
        // A part of a C string holds no NUL byte.
        let last = CString::new(last.as_bytes()).map_err(|_| OpenError::NotInFolder)?;
        let mut current: Option<OwnedFd> = None;
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        for part in parents {
            let part = CString::new(part.as_bytes()).map_err(|_| OpenError::NotInFolder)?;
            let at = current
                .as_ref()
                .map_or(dir.as_raw_fd(), |fd| fd.as_raw_fd());
            let fd = unsafe { libc::openat(at, part.as_ptr(), flags) };
            if fd < 0 {
                let error = std::io::Error::last_os_error();
                // `O_NOFOLLOW` refuses a link with ELOOP, or with ENOTDIR on Linux when
                // `O_DIRECTORY` is set too.
                if is_a_link(at, &part) {
                    return Err(OpenError::NotInFolder);
                }
                return Err(OpenError::Io(error));
            }
            current = Some(unsafe { OwnedFd::from_raw_fd(fd) });
        }
        Ok(Parent { dir: current, last })
    }

    /// Walks to the folder that holds the last part of `name`, and gives that folder and the last
    /// part.
    pub(super) fn parent(dir: &File, name: &[u8]) -> Result<Parent, OpenError> {
        let parts = parts(name).ok_or(OpenError::NotInFolder)?;
        walk_parts(dir, &parts)
    }

    /// True when `name` ends with `/` or `/.`. Such a name names a directory, so a call that acts
    /// on a file refuses it, as POSIX does. The `/` never reaches the system, because a trailing
    /// `/` makes the system follow a link in the last part.
    fn names_a_directory(name: &[u8]) -> bool {
        name.ends_with(b"/") || name.ends_with(b"/.")
    }

    /// The error of a call on a file for a name that names a directory.
    fn names_a_directory_error(errno: i32) -> OpenError {
        OpenError::Io(std::io::Error::from_raw_os_error(errno))
    }

    /// The `openat` flags of `options`, matching Rust's `std::fs::OpenOptions` on Unix.
    pub(super) fn open_flags(options: i32) -> std::io::Result<libc::c_int> {
        let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
        let read = options & VX_FILE_OPEN_READ != 0;
        let write = options & VX_FILE_OPEN_WRITE != 0;
        let append = options & VX_FILE_OPEN_APPEND != 0;
        let create = options & VX_FILE_OPEN_CREATE != 0;
        let truncate = options & VX_FILE_OPEN_TRUNCATE != 0;
        let create_new = options & VX_FILE_OPEN_CREATE_NEW != 0;
        let access = match (read, write, append) {
            (true, false, false) => libc::O_RDONLY,
            (false, true, false) => libc::O_WRONLY,
            (true, true, false) => libc::O_RDWR,
            (false, _, true) => libc::O_WRONLY | libc::O_APPEND,
            (true, _, true) => libc::O_RDWR | libc::O_APPEND,
            (false, false, false) => return Err(invalid()),
        };
        let creation = match (write || append, create, truncate, create_new) {
            (false, false, false, false) => 0,
            (false, _, _, _) => return Err(invalid()),
            (true, _, true, false) if append => return Err(invalid()),
            (true, false, false, false) => 0,
            (true, true, false, false) => libc::O_CREAT,
            (true, false, true, false) => libc::O_TRUNC,
            (true, true, true, false) => libc::O_CREAT | libc::O_TRUNC,
            (true, _, _, true) => libc::O_CREAT | libc::O_EXCL,
        };
        let mut flags = access | creation | libc::O_CLOEXEC;
        if !create_new {
            flags |= libc::O_NOFOLLOW;
        }
        Ok(flags)
    }

    /// Opens `name` below the folder `dir` for reading, a part at a time. Each part but the last
    /// must be a folder, and the last must be a folder too when `want_folder` is true.
    pub(super) fn open(dir: &File, name: &[u8], want_folder: bool) -> Result<File, OpenError> {
        let target = parent(dir, name)?;
        let at = target.fd(dir);
        let mut flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        if want_folder {
            flags |= libc::O_DIRECTORY;
        }
        let fd = unsafe { libc::openat(at, target.last.as_ptr(), flags) };
        if fd < 0 {
            let error = std::io::Error::last_os_error();
            // `O_NOFOLLOW` refuses a link with ELOOP, or with ENOTDIR on Linux when
            // `O_DIRECTORY` is set too.
            if is_a_link(at, &target.last) {
                return Err(OpenError::NotInFolder);
            }
            return Err(OpenError::Io(error));
        }
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    /// Opens `name` below the folder `dir` with the bits of `OpenOptions`.
    pub(super) fn open_with(dir: &File, name: &[u8], options: i32) -> Result<File, OpenError> {
        let flags = open_flags(options).map_err(OpenError::Io)?;
        let parts = parts(name).ok_or(OpenError::NotInFolder)?;
        if names_a_directory(name) {
            return Err(names_a_directory_error(libc::EISDIR));
        }
        let target = walk_parts(dir, &parts)?;
        let at = target.fd(dir);
        let fd = unsafe { libc::openat(at, target.last.as_ptr(), flags, 0o666 as libc::c_uint) };
        if fd < 0 {
            let error = std::io::Error::last_os_error();
            let create_new = options & VX_FILE_OPEN_CREATE_NEW != 0;
            if !create_new && is_a_link(at, &target.last) {
                return Err(OpenError::NotInFolder);
            }
            return Err(OpenError::Io(error));
        }
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    /// Makes one folder at `name` below `dir`, with mode 0750 before the umask.
    pub(super) fn create_folder(dir: &File, name: &[u8]) -> Result<(), OpenError> {
        let target = parent(dir, name)?;
        let created = unsafe { libc::mkdirat(target.fd(dir), target.last.as_ptr(), 0o750) };
        if created != 0 {
            return Err(OpenError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Removes the file or, when `is_folder` is true, the empty folder at `name` below `dir`.
    pub(super) fn remove(dir: &File, name: &[u8], is_folder: bool) -> Result<(), OpenError> {
        let parts = parts(name).ok_or(OpenError::NotInFolder)?;
        if !is_folder && names_a_directory(name) {
            return Err(names_a_directory_error(libc::ENOTDIR));
        }
        let target = walk_parts(dir, &parts)?;
        let flags = if is_folder { libc::AT_REMOVEDIR } else { 0 };
        let removed = unsafe { libc::unlinkat(target.fd(dir), target.last.as_ptr(), flags) };
        if removed != 0 {
            return Err(OpenError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Moves `from` to `to`, both inside `dir`.
    pub(super) fn rename(dir: &File, from: &[u8], to: &[u8]) -> Result<(), OpenError> {
        let from_parts = parts(from).ok_or(OpenError::NotInFolder)?;
        let to_parts = parts(to).ok_or(OpenError::NotInFolder)?;
        if names_a_directory(from) || names_a_directory(to) {
            return Err(names_a_directory_error(libc::ENOTDIR));
        }
        let source = walk_parts(dir, &from_parts)?;
        let dest = walk_parts(dir, &to_parts)?;
        let moved = unsafe {
            libc::renameat(
                source.fd(dir),
                source.last.as_ptr(),
                dest.fd(dir),
                dest.last.as_ptr(),
            )
        };
        if moved != 0 {
            return Err(OpenError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

#[cfg(not(unix))]
mod below {
    use super::OpenError;
    use std::fs::File;

    fn unsupported<T>() -> Result<T, OpenError> {
        Err(OpenError::Io(std::io::Error::from(
            std::io::ErrorKind::Unsupported,
        )))
    }

    pub(super) fn open(_dir: &File, _name: &[u8], _want_folder: bool) -> Result<File, OpenError> {
        unsupported()
    }
    pub(super) fn open_with(_dir: &File, _name: &[u8], _options: i32) -> Result<File, OpenError> {
        unsupported()
    }
    pub(super) fn create_folder(_dir: &File, _name: &[u8]) -> Result<(), OpenError> {
        unsupported()
    }
    pub(super) fn remove(_dir: &File, _name: &[u8], _is_folder: bool) -> Result<(), OpenError> {
        unsupported()
    }
    pub(super) fn rename(_dir: &File, _from: &[u8], _to: &[u8]) -> Result<(), OpenError> {
        unsupported()
    }
}

/// Clears every non-null output pointer.
///
/// # Safety
/// Each non-null pointer must be aligned and writable.
unsafe fn clear_outputs(out: *mut *mut std::ffi::c_void, native_code: *mut i32) {
    unsafe {
        if !out.is_null() {
            *out = std::ptr::null_mut();
        }
        if !native_code.is_null() {
            *native_code = 0;
        }
    }
}

/// Stores the system error number of `error` in `*native_code` and gives its status category.
///
/// # Safety
/// `native_code` must be non-null, aligned and writable.
unsafe fn store_io_error(error: &std::io::Error, native_code: *mut i32) -> i32 {
    let mut has_native_code = false;
    unsafe { vx_file_store_error(error, native_code, &mut has_native_code) }
}

/// Maps `error` to a status code and stores any system error number in `*native_code`.
///
/// # Safety
/// `native_code` must be non-null, aligned and writable.
unsafe fn store_open_error(error: OpenError, native_code: *mut i32) -> i32 {
    match error {
        OpenError::NotInFolder => VX_FOLDER_STATUS_NOT_IN_FOLDER,
        OpenError::Io(io_error) => unsafe { store_io_error(&io_error, native_code) },
    }
}

/// Opens the folder at `c_path`, for `Dir::open`. On success it gives 0 and stores the
/// folder in `*folder`. Else it stores null in `*folder`, gives the status of
/// `vx_file_try_open`, and stores the error number of the system in `*native_code`.
///
/// # Safety
/// A non-null `c_path` must point at a NUL-terminated string. `folder` and `native_code` must
/// be non-null, aligned and writable.
#[no_mangle]
pub unsafe extern "C" fn vx_folder_open(
    c_path: *const std::ffi::c_char,
    folder: *mut *mut std::ffi::c_void,
    native_code: *mut i32,
) -> i32 {
    unsafe {
        *folder = std::ptr::null_mut();
        *native_code = 0;
    }
    if c_path.is_null() {
        return VX_FILE_STATUS_INVALID_ARGUMENT;
    }
    let opened = open_a_folder(unsafe { std::ffi::CStr::from_ptr(c_path) }.to_bytes());
    match opened {
        Ok(dir) => {
            unsafe { *folder = Box::into_raw(Box::new(dir)).cast() };
            VX_FILE_STATUS_OK
        }
        Err(error) => {
            let mut has_native_code = false;
            unsafe { vx_file_store_error(&error, native_code, &mut has_native_code) }
        }
    }
}

#[cfg(unix)]
fn open_a_folder(path: &[u8]) -> std::io::Result<std::fs::File> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    let path = std::ffi::OsStr::from_bytes(path);
    crate::ffi::io::off_the_worker(|| {
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(path)
    })
}

#[cfg(not(unix))]
fn open_a_folder(_path: &[u8]) -> std::io::Result<std::fs::File> {
    Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
}

/// Opens `c_name` inside `folder` for reading, for `Dir::open_file` and, with `want_folder`
/// not 0, for `Dir::open_dir`. On success it gives 0 and stores the file or the folder in
/// `*out`. A name that does not name a file inside the folder gives
/// `VX_FOLDER_STATUS_NOT_IN_FOLDER`. Another failure gives the status of `vx_file_try_open`,
/// with the error number of the system in `*native_code`.
///
/// # Safety
/// A non-null `folder` must come from `vx_folder_open` or this function, and must still be
/// open. A non-null `c_name` must point at a NUL-terminated string. `out` and `native_code` must
/// be non-null, aligned and writable.
#[no_mangle]
pub unsafe extern "C" fn vx_folder_open_file(
    folder: *const std::ffi::c_void,
    c_name: *const std::ffi::c_char,
    want_folder: i32,
    out: *mut *mut std::ffi::c_void,
    native_code: *mut i32,
) -> i32 {
    unsafe {
        *out = std::ptr::null_mut();
        *native_code = 0;
    }
    if folder.is_null() || c_name.is_null() {
        return VX_FILE_STATUS_INVALID_ARGUMENT;
    }
    let dir = unsafe { &*(folder as *const std::fs::File) };
    let name = unsafe { std::ffi::CStr::from_ptr(c_name) }.to_bytes();
    let opened = crate::ffi::io::off_the_worker(|| below::open(dir, name, want_folder != 0));
    match opened {
        Ok(file) => {
            unsafe { *out = Box::into_raw(Box::new(file)).cast() };
            VX_FILE_STATUS_OK
        }
        Err(error) => unsafe { store_open_error(error, native_code) },
    }
}

/// Opens `c_name` inside `folder` with the bits of `OpenOptions`, for `WritableDir::open_with`.
/// On success it gives 0 and stores the file in `*out`. Unknown bits or a null pointer give
/// `VX_FILE_STATUS_INVALID_ARGUMENT`. A name outside the folder gives
/// `VX_FOLDER_STATUS_NOT_IN_FOLDER`. Another failure gives the status of `vx_file_try_open`, with
/// the error number of the system in `*native_code`.
///
/// # Safety
/// A non-null `folder` must come from `vx_folder_open`, `vx_folder_open_file` or
/// `vx_folder_duplicate`, and must still be open. A non-null `c_name` must point at a
/// NUL-terminated string. Each non-null output must be aligned, writable and disjoint from the
/// others.
#[no_mangle]
pub unsafe extern "C" fn vx_folder_open_with(
    folder: *const std::ffi::c_void,
    c_name: *const std::ffi::c_char,
    options: i32,
    out: *mut *mut std::ffi::c_void,
    native_code: *mut i32,
) -> i32 {
    unsafe { clear_outputs(out, native_code) };
    if folder.is_null()
        || c_name.is_null()
        || out.is_null()
        || native_code.is_null()
        || !(0..=VX_FILE_OPEN_ALL).contains(&options)
    {
        return VX_FILE_STATUS_INVALID_ARGUMENT;
    }
    let dir = unsafe { &*(folder as *const std::fs::File) };
    let name = unsafe { std::ffi::CStr::from_ptr(c_name) }.to_bytes();
    let opened = crate::ffi::io::off_the_worker(|| below::open_with(dir, name, options));
    match opened {
        Ok(file) => {
            unsafe { *out = Box::into_raw(Box::new(file)).cast() };
            VX_FILE_STATUS_OK
        }
        Err(error) => unsafe { store_open_error(error, native_code) },
    }
}

/// Creates one folder at `c_name` inside `folder`, for `WritableDir::create_dir`. On
/// success it gives 0. A null pointer gives `VX_FILE_STATUS_INVALID_ARGUMENT`. A name outside the
/// folder gives `VX_FOLDER_STATUS_NOT_IN_FOLDER`. Another failure gives the status of
/// `vx_file_try_open`, with the error number of the system in `*native_code`.
///
/// # Safety
/// A non-null `folder` must come from `vx_folder_open`, `vx_folder_open_file` or
/// `vx_folder_duplicate`, and must still be open. A non-null `c_name` must point at a
/// NUL-terminated string. A non-null `native_code` must be aligned and writable.
#[no_mangle]
pub unsafe extern "C" fn vx_folder_create_folder(
    folder: *const std::ffi::c_void,
    c_name: *const std::ffi::c_char,
    native_code: *mut i32,
) -> i32 {
    unsafe { clear_outputs(std::ptr::null_mut(), native_code) };
    if folder.is_null() || c_name.is_null() || native_code.is_null() {
        return VX_FILE_STATUS_INVALID_ARGUMENT;
    }
    let dir = unsafe { &*(folder as *const std::fs::File) };
    let name = unsafe { std::ffi::CStr::from_ptr(c_name) }.to_bytes();
    match crate::ffi::io::off_the_worker(|| below::create_folder(dir, name)) {
        Ok(()) => VX_FILE_STATUS_OK,
        Err(error) => unsafe { store_open_error(error, native_code) },
    }
}

/// Removes the file or, with `is_folder` not 0, the empty folder at `c_name` inside `folder`, for
/// `WritableDir::remove_file` and `WritableDir::remove_dir`. On success it gives 0. A
/// null pointer gives `VX_FILE_STATUS_INVALID_ARGUMENT`. A name outside the folder gives
/// `VX_FOLDER_STATUS_NOT_IN_FOLDER`. Another failure gives the status of `vx_file_try_open`, with
/// the error number of the system in `*native_code`.
///
/// # Safety
/// A non-null `folder` must come from `vx_folder_open`, `vx_folder_open_file` or
/// `vx_folder_duplicate`, and must still be open. A non-null `c_name` must point at a
/// NUL-terminated string. A non-null `native_code` must be aligned and writable.
#[no_mangle]
pub unsafe extern "C" fn vx_folder_remove(
    folder: *const std::ffi::c_void,
    c_name: *const std::ffi::c_char,
    is_folder: i32,
    native_code: *mut i32,
) -> i32 {
    unsafe { clear_outputs(std::ptr::null_mut(), native_code) };
    if folder.is_null() || c_name.is_null() || native_code.is_null() {
        return VX_FILE_STATUS_INVALID_ARGUMENT;
    }
    let dir = unsafe { &*(folder as *const std::fs::File) };
    let name = unsafe { std::ffi::CStr::from_ptr(c_name) }.to_bytes();
    match crate::ffi::io::off_the_worker(|| below::remove(dir, name, is_folder != 0)) {
        Ok(()) => VX_FILE_STATUS_OK,
        Err(error) => unsafe { store_open_error(error, native_code) },
    }
}

/// Moves `c_from` to `c_to` inside `folder`, for `WritableDir::rename`. On success it gives 0.
/// A null pointer gives `VX_FILE_STATUS_INVALID_ARGUMENT`. A name outside the folder gives
/// `VX_FOLDER_STATUS_NOT_IN_FOLDER`. Another failure gives the status of `vx_file_try_open`, with
/// the error number of the system in `*native_code`.
///
/// # Safety
/// A non-null `folder` must come from `vx_folder_open`, `vx_folder_open_file` or
/// `vx_folder_duplicate`, and must still be open. Non-null `c_from` and `c_to` must point at
/// NUL-terminated strings. A non-null `native_code` must be aligned and writable.
#[no_mangle]
pub unsafe extern "C" fn vx_folder_rename(
    folder: *const std::ffi::c_void,
    c_from: *const std::ffi::c_char,
    c_to: *const std::ffi::c_char,
    native_code: *mut i32,
) -> i32 {
    unsafe { clear_outputs(std::ptr::null_mut(), native_code) };
    if folder.is_null() || c_from.is_null() || c_to.is_null() || native_code.is_null() {
        return VX_FILE_STATUS_INVALID_ARGUMENT;
    }
    let dir = unsafe { &*(folder as *const std::fs::File) };
    let from = unsafe { std::ffi::CStr::from_ptr(c_from) }.to_bytes();
    let to = unsafe { std::ffi::CStr::from_ptr(c_to) }.to_bytes();
    match crate::ffi::io::off_the_worker(|| below::rename(dir, from, to)) {
        Ok(()) => VX_FILE_STATUS_OK,
        Err(error) => unsafe { store_open_error(error, native_code) },
    }
}

/// Duplicates the open folder `folder` into `*out`, for `WritableDir::read_only`. Dropping
/// either handle leaves the other open. On success it gives 0 and stores the new handle in
/// `*out`. A null pointer gives `VX_FILE_STATUS_INVALID_ARGUMENT`. Another failure gives the
/// status of `vx_file_try_open`, with the error number of the system in `*native_code`.
///
/// # Safety
/// A non-null `folder` must come from `vx_folder_open`, `vx_folder_open_file` or this function,
/// and must still be open. Each non-null output must be aligned, writable and disjoint from the
/// others.
#[no_mangle]
pub unsafe extern "C" fn vx_folder_duplicate(
    folder: *const std::ffi::c_void,
    out: *mut *mut std::ffi::c_void,
    native_code: *mut i32,
) -> i32 {
    unsafe { clear_outputs(out, native_code) };
    if folder.is_null() || out.is_null() || native_code.is_null() {
        return VX_FILE_STATUS_INVALID_ARGUMENT;
    }
    let dir = unsafe { &*(folder as *const std::fs::File) };
    let cloned = crate::ffi::io::off_the_worker(|| dir.try_clone());
    match cloned {
        Ok(copy) => {
            unsafe { *out = Box::into_raw(Box::new(copy)).cast() };
            VX_FILE_STATUS_OK
        }
        Err(error) => unsafe { store_io_error(&error, native_code) },
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs;
    use std::io::{Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;
    use std::ptr;

    /// A new empty folder under the temporary folder of the system.
    fn new_folder(test: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("vx-folder-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("make the test folder");
        path
    }

    fn open_folder(path: &std::path::Path) -> *mut std::ffi::c_void {
        let c_path = CString::new(path.to_str().expect("a UTF-8 path")).expect("no NUL");
        let (mut folder, mut code) = (std::ptr::null_mut(), 0);
        let status = unsafe { vx_folder_open(c_path.as_ptr(), &mut folder, &mut code) };
        assert_eq!((status, code), (0, 0), "open the folder {path:?}");
        folder
    }

    /// The status, the error number, and the text of the file when it opened.
    fn open_in(folder: *mut std::ffi::c_void, name: &str, want_folder: bool) -> (i32, i32, String) {
        let c_name = CString::new(name).expect("no NUL");
        let (mut out, mut code) = (std::ptr::null_mut(), 99);
        let status = unsafe {
            vx_folder_open_file(
                folder,
                c_name.as_ptr(),
                want_folder as i32,
                &mut out,
                &mut code,
            )
        };
        let mut text = String::new();
        if status == 0 {
            let mut file = unsafe { Box::from_raw(out as *mut std::fs::File) };
            if !want_folder {
                file.read_to_string(&mut text).expect("read the file");
            }
        } else {
            assert!(out.is_null(), "a failed open of {name} stores null");
        }
        (status, code, text)
    }

    fn close(folder: *mut std::ffi::c_void) {
        drop(unsafe { Box::from_raw(folder as *mut std::fs::File) });
    }

    fn sorted_entries(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn has_cloexec(fd: std::os::fd::RawFd) -> bool {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        assert!(flags >= 0, "fcntl(F_GETFD) failed");
        (flags & libc::FD_CLOEXEC) != 0
    }

    fn open_with_in(
        folder: *mut std::ffi::c_void,
        name: &str,
        options: i32,
    ) -> (i32, i32, Option<std::fs::File>) {
        let c_name = CString::new(name).unwrap();
        let (mut out, mut code) = (std::ptr::dangling_mut::<std::ffi::c_void>(), 99);
        let st =
            unsafe { vx_folder_open_with(folder, c_name.as_ptr(), options, &mut out, &mut code) };
        if st == 0 {
            let file = *unsafe { Box::from_raw(out as *mut std::fs::File) };
            (st, code, Some(file))
        } else {
            assert!(out.is_null(), "failed open_with {name} stores null");
            (st, code, None)
        }
    }

    fn mkdir_in(folder: *mut std::ffi::c_void, name: &str) -> (i32, i32) {
        let c_name = CString::new(name).unwrap();
        let mut code = 99;
        let st = unsafe { vx_folder_create_folder(folder, c_name.as_ptr(), &mut code) };
        (st, code)
    }

    fn remove_in(folder: *mut std::ffi::c_void, name: &str, is_folder: i32) -> (i32, i32) {
        let c_name = CString::new(name).unwrap();
        let mut code = 99;
        let st = unsafe { vx_folder_remove(folder, c_name.as_ptr(), is_folder, &mut code) };
        (st, code)
    }

    fn rename_in(folder: *mut std::ffi::c_void, from: &str, to: &str) -> (i32, i32) {
        let (c_from, c_to) = (CString::new(from).unwrap(), CString::new(to).unwrap());
        let mut code = 99;
        let st = unsafe { vx_folder_rename(folder, c_from.as_ptr(), c_to.as_ptr(), &mut code) };
        (st, code)
    }

    #[test]
    fn a_folder_opens_the_files_inside_it() {
        let root = new_folder("inside");
        std::fs::create_dir(root.join("sub")).unwrap();
        std::fs::write(root.join("a.txt"), "abc").unwrap();
        std::fs::write(root.join("sub/b.txt"), "xy").unwrap();
        let folder = open_folder(&root);
        assert_eq!(open_in(folder, "a.txt", false), (0, 0, "abc".to_string()));
        assert_eq!(
            open_in(folder, "sub/b.txt", false),
            (0, 0, "xy".to_string())
        );
        assert_eq!(
            open_in(folder, "./sub//b.txt", false),
            (0, 0, "xy".to_string())
        );
        assert_eq!(open_in(folder, "sub", true).0, 0);
        // A file is not a folder: ENOTDIR has no category of its own.
        assert_eq!(open_in(folder, "a.txt", true).0, 12);
        let missing = std::fs::File::open(root.join("missing.txt")).unwrap_err();
        assert_eq!(open_in(folder, "missing.txt", false).0, 1);
        assert_eq!(
            Some(open_in(folder, "missing.txt", false).1),
            missing.raw_os_error()
        );
        close(folder);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_name_cannot_lead_out_of_the_folder() {
        let root = new_folder("outside");
        let inner = root.join("inner");
        std::fs::create_dir_all(inner.join("sub")).unwrap();
        std::fs::write(root.join("secret.txt"), "secret").unwrap();
        std::fs::write(inner.join("sub/c.txt"), "c").unwrap();
        std::os::unix::fs::symlink("../secret.txt", inner.join("link.txt")).unwrap();
        std::os::unix::fs::symlink("sub", inner.join("linked_sub")).unwrap();
        let folder = open_folder(&inner);
        let not_in_folder = (VX_FOLDER_STATUS_NOT_IN_FOLDER, 0, String::new());
        let absolute = root.join("secret.txt");
        for name in [
            "../secret.txt",
            "sub/../../secret.txt",
            absolute.to_str().unwrap(),
            "",
            ".",
            "link.txt",
            "linked_sub/c.txt",
        ] {
            assert_eq!(
                open_in(folder, name, false),
                not_in_folder,
                "the name {name:?}"
            );
        }
        assert_eq!(open_in(folder, "linked_sub", true), not_in_folder);
        close(folder);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn open_with_matches_open_options_for_all_64_values() {
        let root = new_folder("open-options-parity");
        let (dir_a, dir_b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        let folder_a = open_folder(&dir_a);
        let (path_a, path_b) = (dir_a.join("f"), dir_b.join("f"));
        let c_path_b = CString::new(path_b.to_str().unwrap()).unwrap();
        let mask = libc::O_ACCMODE | libc::O_APPEND;

        for exists in [false, true] {
            for options in 0..=VX_FILE_OPEN_ALL {
                let _ = fs::remove_file(&path_a);
                let _ = fs::remove_file(&path_b);
                if exists {
                    fs::write(&path_a, "old").unwrap();
                    fs::write(&path_b, "old").unwrap();
                }
                let (status_a, _, file_a) = open_with_in(folder_a, "f", options);
                let (mut out_b, mut code_b, mut has_b) = (ptr::null_mut(), 99, true);
                let status_b = unsafe {
                    crate::io::_vx_file_open_options(
                        c_path_b.as_ptr(),
                        options,
                        &mut out_b,
                        &mut code_b,
                        &mut has_b,
                    )
                };
                assert_eq!(
                    status_a, status_b,
                    "status options={options} exists={exists}"
                );
                if status_a == 0 {
                    let fa = file_a.unwrap();
                    let fb = unsafe { Box::from_raw(out_b as *mut fs::File) };
                    let fl_a = unsafe { libc::fcntl(fa.as_raw_fd(), libc::F_GETFL) } & mask;
                    let fl_b = unsafe { libc::fcntl(fb.as_raw_fd(), libc::F_GETFL) } & mask;
                    assert_eq!(fl_a, fl_b, "F_GETFL options={options} exists={exists}");
                } else {
                    assert!(out_b.is_null(), "out_b options={options} exists={exists}");
                }
                assert_eq!(path_a.exists(), path_b.exists(), "exists options={options}");
                if path_a.exists() {
                    let la = fs::metadata(&path_a).unwrap().len();
                    let lb = fs::metadata(&path_b).unwrap().len();
                    assert_eq!(la, lb, "len options={options} exists={exists}");
                }
            }
        }
        for bad in [-1, 64] {
            let (st, code, file) = open_with_in(folder_a, "f", bad);
            assert_eq!(
                (st, code, file.is_none()),
                (VX_FILE_STATUS_INVALID_ARGUMENT, 0, true)
            );
        }
        assert_eq!(open_with_in(folder_a, "missing_dir/f", 0).0, 4);
        close(folder_a);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn every_opened_descriptor_sets_close_on_exec() {
        let root = new_folder("cloexec");
        fs::create_dir(root.join("sub")).unwrap();
        fs::write(root.join("a.txt"), "hi").unwrap();
        std::os::unix::fs::symlink("sub", root.join("link_sub")).unwrap();
        let folder = open_folder(&root);
        let dir_ref = unsafe { &*(folder as *const fs::File) };

        for (name, opts) in [
            ("a.txt", VX_FILE_OPEN_READ),
            ("created.txt", VX_FILE_OPEN_WRITE | VX_FILE_OPEN_CREATE_NEW),
        ] {
            let (st, code, file) = open_with_in(folder, name, opts);
            assert_eq!((st, code), (0, 0), "open_with {name}");
            assert!(has_cloexec(file.unwrap().as_raw_fd()), "open_with {name}");
        }
        for (name, want_folder) in [("a.txt", 0), ("sub", 1)] {
            let c_name = CString::new(name).unwrap();
            let (mut out, mut code) = (ptr::null_mut(), 0);
            let st = unsafe {
                vx_folder_open_file(folder, c_name.as_ptr(), want_folder, &mut out, &mut code)
            };
            assert_eq!((st, code), (0, 0), "open_file {name}");
            let file = unsafe { Box::from_raw(out as *mut fs::File) };
            assert!(has_cloexec(file.as_raw_fd()), "open_file {name}");
        }
        let (mut dup, mut code) = (ptr::null_mut(), 0);
        assert_eq!(
            unsafe { vx_folder_duplicate(folder, &mut dup, &mut code) },
            0
        );
        let dup_file = unsafe { Box::from_raw(dup as *mut fs::File) };
        assert!(has_cloexec(dup_file.as_raw_fd()), "duplicate FD_CLOEXEC");
        drop(dup_file);

        let parent = below::parent(dir_ref, b"sub/child").expect("walk to sub");
        assert!(has_cloexec(parent.dir.as_ref().unwrap().as_raw_fd()));
        assert!(matches!(
            below::parent(dir_ref, b"a.txt/child"),
            Err(OpenError::Io(_))
        ));
        assert!(matches!(
            below::parent(dir_ref, b"link_sub/child"),
            Err(OpenError::NotInFolder)
        ));
        close(folder);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn names_outside_the_folder_fail_without_changing_outside() {
        let root = new_folder("outside-write");
        let (inner, outside) = (root.join("inner"), root.join("outside"));
        fs::create_dir_all(&inner).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("keep.txt"), "keep").unwrap();
        fs::write(inner.join("existing.txt"), "in").unwrap();
        std::os::unix::fs::symlink(&outside, inner.join("link")).unwrap();
        let before = sorted_entries(&outside);
        let (root_before, inner_before) = (sorted_entries(&root), sorted_entries(&inner));
        let folder = open_folder(&inner);
        let abs = outside.join("x").to_str().unwrap().to_string();
        let wc = VX_FILE_OPEN_WRITE | VX_FILE_OPEN_CREATE;
        let nif = (VX_FOLDER_STATUS_NOT_IN_FOLDER, 0);

        for name in ["", ".", "../x", abs.as_str(), "link/x"] {
            let (st, code, file) = open_with_in(folder, name, wc);
            assert_eq!(
                (st, code, file.is_none()),
                (nif.0, 0, true),
                "open {name:?}"
            );
            assert_eq!(mkdir_in(folder, name), nif, "mkdir {name:?}");
            assert_eq!(remove_in(folder, name, 0), nif, "rm file {name:?}");
            assert_eq!(remove_in(folder, name, 1), nif, "rm dir {name:?}");
            assert_eq!(rename_in(folder, name, "dest.txt"), nif, "mv from {name:?}");
            assert_eq!(
                rename_in(folder, "existing.txt", name),
                nif,
                "mv to {name:?}"
            );
            if name != "link/x" {
                assert_eq!(
                    rename_in(folder, "no_dir/a", name),
                    nif,
                    "mv early {name:?}"
                );
            }
        }
        assert_eq!(sorted_entries(&outside), before);
        // `../x` would land in `root`, and `""` or `.` would act on `inner` itself.
        assert_eq!(sorted_entries(&root), root_before);
        assert_eq!(sorted_entries(&inner), inner_before);
        assert_eq!(
            fs::read_to_string(outside.join("keep.txt")).unwrap(),
            "keep"
        );
        close(folder);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_link_as_the_last_part_never_changes_its_target() {
        let root = new_folder("last-link");
        let inner = root.join("inner");
        fs::create_dir_all(&inner).unwrap();
        let outside_file = root.join("outside.txt");
        fs::write(&outside_file, "outside").unwrap();
        std::os::unix::fs::symlink(&outside_file, inner.join("link")).unwrap();
        let folder = open_folder(&inner);
        let outside_text = || fs::read_to_string(&outside_file).unwrap();

        let wt = VX_FILE_OPEN_WRITE | VX_FILE_OPEN_TRUNCATE;
        let wn = VX_FILE_OPEN_WRITE | VX_FILE_OPEN_CREATE_NEW;
        assert_eq!(
            open_with_in(folder, "link", wt).0,
            VX_FOLDER_STATUS_NOT_IN_FOLDER
        );
        assert_eq!(outside_text(), "outside");
        assert_eq!(open_with_in(folder, "link", wn).0, 3);
        assert_eq!(outside_text(), "outside");
        // A link to a file that does not exist: write with create must not make the target.
        let missing = root.join("made-through-a-link.txt");
        std::os::unix::fs::symlink(&missing, inner.join("dangling")).unwrap();
        let wc = VX_FILE_OPEN_WRITE | VX_FILE_OPEN_CREATE;
        assert_eq!(
            open_with_in(folder, "dangling", wc).0,
            VX_FOLDER_STATUS_NOT_IN_FOLDER
        );
        assert_eq!(open_with_in(folder, "dangling", wn).0, 3);
        assert!(!missing.exists());
        assert_eq!(mkdir_in(folder, "link").0, 3);
        assert_eq!(outside_text(), "outside");
        assert_ne!(remove_in(folder, "link", 1).0, 0);
        assert!(fs::symlink_metadata(inner.join("link")).is_ok());

        assert_eq!(rename_in(folder, "link", "moved"), (0, 0));
        assert!(fs::symlink_metadata(inner.join("link")).is_err());
        let moved = fs::symlink_metadata(inner.join("moved")).unwrap();
        assert!(moved.file_type().is_symlink());
        assert_eq!(outside_text(), "outside");

        assert_eq!(remove_in(folder, "moved", 0), (0, 0));
        assert!(fs::symlink_metadata(inner.join("moved")).is_err());
        assert_eq!(outside_text(), "outside");
        close(folder);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn writable_folder_operations_work_inside_the_folder() {
        let root = new_folder("ops");
        let folder = open_folder(&root);
        let wn = VX_FILE_OPEN_WRITE | VX_FILE_OPEN_CREATE_NEW;
        let (st, code, file) = open_with_in(folder, "note.txt", wn);
        assert_eq!((st, code), (0, 0));
        file.unwrap().write_all(b"hello").unwrap();
        assert_eq!(open_in(folder, "note.txt", false), (0, 0, "hello".into()));
        // A new file can be read and written by its owner, and nobody can run it.
        let mode = fs::metadata(root.join("note.txt"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!((mode & 0o600, mode & 0o111), (0o600, 0));

        assert_eq!(mkdir_in(folder, "a"), (0, 0));
        let mode = fs::metadata(root.join("a")).unwrap().permissions().mode();
        assert_eq!((mode & 0o700, mode & 0o027), (0o700, 0));
        assert_eq!(mkdir_in(folder, "a/b"), (0, 0));

        let (st, code) = remove_in(folder, "a", 1);
        assert!(st != 0 && code == libc::ENOTEMPTY);
        assert_eq!(remove_in(folder, "a/b", 1), (0, 0));
        assert_eq!(remove_in(folder, "a", 1), (0, 0));

        fs::write(root.join("target.txt"), "old").unwrap();
        assert_eq!(rename_in(folder, "note.txt", "target.txt"), (0, 0));
        assert_eq!(open_in(folder, "target.txt", false), (0, 0, "hello".into()));
        assert!(!root.join("note.txt").exists());
        assert_eq!(rename_in(folder, "missing.txt", "target.txt").0, 1);
        // A name that ends with `/` names a directory. A call on a file refuses it.
        let wc = VX_FILE_OPEN_WRITE | VX_FILE_OPEN_CREATE;
        assert_eq!(open_with_in(folder, "new/", wc).1, libc::EISDIR);
        assert!(!root.join("new").exists());
        assert_eq!(remove_in(folder, "target.txt/", 0).1, libc::ENOTDIR);
        assert_eq!(remove_in(folder, "target.txt/.", 0).1, libc::ENOTDIR);
        assert_eq!(
            rename_in(folder, "target.txt/", "other.txt").1,
            libc::ENOTDIR
        );
        assert_eq!(
            rename_in(folder, "target.txt", "other.txt/").1,
            libc::ENOTDIR
        );
        assert!(root.join("target.txt").exists() && !root.join("other.txt").exists());
        assert_eq!(mkdir_in(folder, "made/"), (0, 0));
        assert_eq!(remove_in(folder, "made/", 1), (0, 0));
        // A move from one directory to another walks to the parent of each name.
        fs::create_dir_all(root.join("from/deep")).unwrap();
        fs::create_dir(root.join("to")).unwrap();
        fs::write(root.join("from/deep/x.txt"), "x").unwrap();
        assert_eq!(rename_in(folder, "from/deep/x.txt", "to/y.txt"), (0, 0));
        assert_eq!(fs::read_to_string(root.join("to/y.txt")).unwrap(), "x");
        assert!(!root.join("from/deep/x.txt").exists() && !root.join("from/deep/y.txt").exists());
        close(folder);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn duplicate_keeps_the_folder_open_after_dropping_the_original() {
        let root = new_folder("duplicate");
        fs::write(root.join("a.txt"), "still open").unwrap();
        let folder = open_folder(&root);
        let (mut copy, mut code) = (ptr::null_mut(), 99);
        assert_eq!(
            unsafe { vx_folder_duplicate(folder, &mut copy, &mut code) },
            0
        );
        close(folder);
        assert_eq!(open_in(copy, "a.txt", false), (0, 0, "still open".into()));
        close(copy);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn null_pointers_give_invalid_argument_and_clear_outputs() {
        let root = new_folder("null-args");
        let folder = open_folder(&root);
        let (c_a, c_b) = (CString::new("a").unwrap(), CString::new("b").unwrap());
        let (f, a, b) = (folder as *const _, c_a.as_ptr(), c_b.as_ptr());
        let (nf, ns) = (ptr::null(), ptr::null());
        let bad = VX_FILE_STATUS_INVALID_ARGUMENT;

        let check_out =
            |uo: bool, uc: bool, call: &dyn Fn(*mut *mut std::ffi::c_void, *mut i32) -> i32| {
                let (mut out, mut code) = (ptr::dangling_mut::<std::ffi::c_void>(), 55);
                let op = if uo { &mut out } else { ptr::null_mut() };
                let cp = if uc { &mut code } else { ptr::null_mut() };
                assert_eq!(call(op, cp), bad);
                assert!((!uo || out.is_null()) && (!uc || code == 0));
            };
        let check_code = |uc: bool, call: &dyn Fn(*mut i32) -> i32| {
            let mut code = 55;
            let cp = if uc { &mut code } else { ptr::null_mut() };
            assert_eq!(call(cp), bad);
            assert!(!uc || code == 0);
        };

        for (fp, np, uo, uc) in [
            (nf, a, true, true),
            (f, ns, true, true),
            (f, a, false, true),
            (f, a, true, false),
        ] {
            check_out(uo, uc, &|op, cp| unsafe {
                vx_folder_open_with(fp, np, 1, op, cp)
            });
        }
        for (fp, np, uc) in [(nf, a, true), (f, ns, true), (f, a, false)] {
            check_code(uc, &|cp| unsafe { vx_folder_create_folder(fp, np, cp) });
            check_code(uc, &|cp| unsafe { vx_folder_remove(fp, np, 0, cp) });
        }
        for (fp, ap, bp, uc) in [
            (nf, a, b, true),
            (f, ns, b, true),
            (f, a, ns, true),
            (f, a, b, false),
        ] {
            check_code(uc, &|cp| unsafe { vx_folder_rename(fp, ap, bp, cp) });
        }
        for (fp, uo, uc) in [(nf, true, true), (f, false, true), (f, true, false)] {
            check_out(uo, uc, &|op, cp| unsafe { vx_folder_duplicate(fp, op, cp) });
        }
        close(folder);
        fs::remove_dir_all(&root).unwrap();
    }
}
