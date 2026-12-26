//===- macros.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides macros used to simplify FFI definitions.
// It contains helper macros that automatically generate the boilerplate required
// to safely expose Rust functions to the Vx compiler's MLIR execution engine.
//
//===----------------------------------------------------------------------===//
/// Macro to instantiate C-ABI compatible FFI wrappers for `Option<T>`.
#[macro_export]
macro_rules! instantiate_option_ffi {
    ($type_name:ident, $type:ty) => {
        pastey::paste! {
            #[no_mangle]
            pub extern "C" fn [<vx_option_new_some_ $type_name>](val: $type) -> *mut std::ffi::c_void {
                let opt: Box<Option<$type>> = Box::new(Some(val));
                Box::into_raw(opt) as *mut std::ffi::c_void
            }

            #[no_mangle]
            pub extern "C" fn [<vx_option_new_none_ $type_name>]() -> *mut std::ffi::c_void {
                let opt: Box<Option<$type>> = Box::new(None);
                Box::into_raw(opt) as *mut std::ffi::c_void
            }

            #[no_mangle]
            pub extern "C" fn [<vx_option_is_some_ $type_name>](ptr: *mut std::ffi::c_void) -> bool {
                if ptr.is_null() { return false; }
                let opt = unsafe { &*(ptr as *mut Option<$type>) };
                opt.is_some()
            }

            #[no_mangle]
            pub extern "C" fn [<vx_option_is_none_ $type_name>](ptr: *mut std::ffi::c_void) -> bool {
                if ptr.is_null() { return true; }
                let opt = unsafe { &*(ptr as *mut Option<$type>) };
                opt.is_none()
            }

            #[no_mangle]
            pub extern "C" fn [<vx_option_unwrap_ $type_name>](ptr: *mut std::ffi::c_void) -> $type {
                let opt = unsafe { &*(ptr as *mut Option<$type>) };
                opt.clone().unwrap()
            }

            #[no_mangle]
            pub extern "C" fn [<vx_option_drop_ $type_name>](ptr: *mut std::ffi::c_void) {
                if !ptr.is_null() {
                    let _ = unsafe { Box::from_raw(ptr as *mut Option<$type>) };
                }
            }
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for `HashMap<K, V>`.
#[macro_export]
macro_rules! instantiate_hash_map_ffi {
    ($name:ident, $k:ty, $v:ty) => {
        pastey::paste! {
            #[no_mangle]
            pub extern "C" fn [<vx_hash_map_new_ $name>]() -> *mut std::ffi::c_void {
                let map: Box<std::collections::HashMap<$k, $v>> = Box::new(std::collections::HashMap::new());
                Box::into_raw(map) as *mut std::ffi::c_void
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_map_insert_ $name>](ptr: *mut std::ffi::c_void, key: $k, val: $v) {
                if !ptr.is_null() {
                    let map = unsafe { &mut *(ptr as *mut std::collections::HashMap<$k, $v>) };
                    map.insert(key, val);
                }
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_map_get_ $name>](ptr: *mut std::ffi::c_void, key: $k) -> *mut std::ffi::c_void {
                if ptr.is_null() { return std::ptr::null_mut(); }
                let map = unsafe { &*(ptr as *mut std::collections::HashMap<$k, $v>) };
                let opt: Box<Option<$v>> = Box::new(map.get(&key).copied());
                Box::into_raw(opt) as *mut std::ffi::c_void
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_map_contains_key_ $name>](ptr: *mut std::ffi::c_void, key: $k) -> bool {
                if ptr.is_null() { return false; }
                let map = unsafe { &*(ptr as *mut std::collections::HashMap<$k, $v>) };
                map.contains_key(&key)
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_map_len_ $name>](ptr: *mut std::ffi::c_void) -> usize {
                if ptr.is_null() { return 0; }
                let map = unsafe { &*(ptr as *mut std::collections::HashMap<$k, $v>) };
                map.len()
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_map_drop_ $name>](ptr: *mut std::ffi::c_void) {
                if !ptr.is_null() {
                    let _ = unsafe { Box::from_raw(ptr as *mut std::collections::HashMap<$k, $v>) };
                }
            }
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for `HashSet<T>`.
#[macro_export]
macro_rules! instantiate_hash_set_ffi {
    ($name:ident, $t:ty) => {
        pastey::paste! {
            #[no_mangle]
            pub extern "C" fn [<vx_hash_set_new_ $name>]() -> *mut std::ffi::c_void {
                let set: Box<std::collections::HashSet<$t>> = Box::new(std::collections::HashSet::new());
                Box::into_raw(set) as *mut std::ffi::c_void
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_set_insert_ $name>](ptr: *mut std::ffi::c_void, val: $t) {
                if !ptr.is_null() {
                    let set = unsafe { &mut *(ptr as *mut std::collections::HashSet<$t>) };
                    set.insert(val);
                }
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_set_contains_ $name>](ptr: *mut std::ffi::c_void, val: $t) -> bool {
                if ptr.is_null() { return false; }
                let set = unsafe { &*(ptr as *mut std::collections::HashSet<$t>) };
                set.contains(&val)
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_set_len_ $name>](ptr: *mut std::ffi::c_void) -> usize {
                if ptr.is_null() { return 0; }
                let set = unsafe { &*(ptr as *mut std::collections::HashSet<$t>) };
                set.len()
            }

            #[no_mangle]
            pub extern "C" fn [<vx_hash_set_drop_ $name>](ptr: *mut std::ffi::c_void) {
                if !ptr.is_null() {
                    let _ = unsafe { Box::from_raw(ptr as *mut std::collections::HashSet<$t>) };
                }
            }
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for `String`.
#[macro_export]
macro_rules! instantiate_string_ffi {
    () => {
        #[no_mangle]
        pub extern "C" fn vx_string_new() -> *mut std::ffi::c_void {
            let s: Box<String> = Box::new(String::new());
            Box::into_raw(s) as *mut std::ffi::c_void
        }

        /// A string of `len` NUL bytes, for the caller to overwrite through
        /// `vx_string_as_mut_ptr` with the same number of ASCII bytes.
        #[no_mangle]
        pub extern "C" fn vx_string_with_len(len: i64) -> *mut std::ffi::c_void {
            assert!(len >= 0, "vx_string_with_len: negative length {len}");
            // NUL bytes are valid UTF-8, so the unchecked conversion holds.
            let s: Box<String> =
                Box::new(unsafe { String::from_utf8_unchecked(vec![0u8; len as usize]) });
            Box::into_raw(s) as *mut std::ffi::c_void
        }

        /// Adds `n` NUL bytes to the end of the string, and gives the address of the first
        /// of them, for the caller to overwrite with `n` ASCII bytes. The address holds until
        /// the string changes again.
        #[no_mangle]
        pub extern "C" fn vx_string_extend_zeroed(ptr: *mut std::ffi::c_void, n: i64) -> *mut u8 {
            assert!(!ptr.is_null(), "vx_string_extend_zeroed: null string");
            assert!(n >= 0, "vx_string_extend_zeroed: negative length {n}");
            let s = unsafe { &mut *(ptr as *mut String) };
            // NUL bytes are valid UTF-8, so the string stays valid until the caller writes.
            let bytes = unsafe { s.as_mut_vec() };
            let at = bytes.len();
            bytes.resize(at + n as usize, 0);
            unsafe { bytes.as_mut_ptr().add(at) }
        }

        /// The string's bytes, writable. Writing anything but ASCII breaks the UTF-8
        /// invariant, which is why no Vx caller outside `std::string` should see this.
        #[no_mangle]
        pub extern "C" fn vx_string_as_mut_ptr(ptr: *mut std::ffi::c_void) -> *mut u8 {
            assert!(!ptr.is_null(), "vx_string_as_mut_ptr: null string");
            let s = unsafe { &mut *(ptr as *mut String) };
            unsafe { s.as_mut_vec().as_mut_ptr() }
        }

        /// The string's bytes, for reading only.
        #[no_mangle]
        pub extern "C" fn vx_string_bytes(ptr: *const std::ffi::c_void) -> *const u8 {
            assert!(!ptr.is_null(), "vx_string_bytes: null string");
            unsafe { (*(ptr as *const String)).as_ptr() }
        }

        #[no_mangle]
        pub extern "C" fn vx_string_from_c_str(
            c_str: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_void {
            if c_str.is_null() {
                return vx_string_new();
            }
            let c_str = unsafe { std::ffi::CStr::from_ptr(c_str) };
            let s: Box<String> = Box::new(c_str.to_string_lossy().into_owned());
            Box::into_raw(s) as *mut std::ffi::c_void
        }

        /// A copy of a NUL-terminated C string, or null when its bytes are not UTF-8.
        /// `vx_string_from_c_str` replaces such bytes instead.
        #[no_mangle]
        pub extern "C" fn vx_string_try_from_c_str(
            c_str: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_void {
            if c_str.is_null() {
                return vx_string_new();
            }
            let c_str = unsafe { std::ffi::CStr::from_ptr(c_str) };
            match c_str.to_str() {
                Ok(text) => Box::into_raw(Box::new(text.to_owned())) as *mut std::ffi::c_void,
                Err(_) => std::ptr::null_mut(),
            }
        }

        /// A copy of the `len` bytes at `ptr`, or null when they are not UTF-8. It copies a
        /// 0 byte like any other byte.
        #[no_mangle]
        pub extern "C" fn vx_string_try_from_bytes(
            ptr: *const u8,
            len: i64,
        ) -> *mut std::ffi::c_void {
            assert!(
                !ptr.is_null() && len >= 0,
                "vx_string_try_from_bytes: bad buffer"
            );
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            match std::str::from_utf8(bytes) {
                Ok(text) => Box::into_raw(Box::new(text.to_owned())) as *mut std::ffi::c_void,
                Err(_) => std::ptr::null_mut(),
            }
        }

        /// How many of the `len` bytes at `ptr` are UTF-8 before the first byte that is not.
        #[no_mangle]
        pub extern "C" fn vx_utf8_valid_up_to(ptr: *const u8, len: i64) -> i64 {
            assert!(
                !ptr.is_null() && len >= 0,
                "vx_utf8_valid_up_to: bad buffer"
            );
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            match std::str::from_utf8(bytes) {
                Ok(_) => len,
                Err(e) => e.valid_up_to() as i64,
            }
        }

        /// Read the `len` bytes at `ptr` as a float, as Rust's `str::parse` does, and write it
        /// to `out`. Gives 0 for a number, 1 for no bytes and 2 for text that is not a number.
        fn vx_parse_float<T: std::str::FromStr>(ptr: *const u8, len: i64, out: *mut T) -> i32 {
            if len == 0 {
                return 1;
            }
            assert!(
                !ptr.is_null() && len > 0 && !out.is_null(),
                "vx_parse_float: bad buffer"
            );
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            match std::str::from_utf8(bytes).map(str::parse::<T>) {
                Ok(Ok(value)) => {
                    unsafe { out.write(value) };
                    0
                }
                _ => 2,
            }
        }

        /// `vx_parse_float` for an `f64`.
        #[no_mangle]
        pub extern "C" fn vx_parse_f64(ptr: *const u8, len: i64, out: *mut f64) -> i32 {
            vx_parse_float(ptr, len, out)
        }

        /// `vx_parse_float` for an `f32`. It rounds the text to `f32` once, not to `f64` first.
        #[no_mangle]
        pub extern "C" fn vx_parse_f32(ptr: *const u8, len: i64, out: *mut f32) -> i32 {
            vx_parse_float(ptr, len, out)
        }

        #[no_mangle]
        pub extern "C" fn vx_string_push_c_str(
            ptr: *mut std::ffi::c_void,
            c_str: *const std::ffi::c_char,
        ) {
            if ptr.is_null() || c_str.is_null() {
                return;
            }
            let s = unsafe { &mut *(ptr as *mut String) };
            let c_str = unsafe { std::ffi::CStr::from_ptr(c_str) };
            s.push_str(&c_str.to_string_lossy());
        }

        /// Append the bytes of `other` to `ptr`. The two may be the same string.
        #[no_mangle]
        pub extern "C" fn vx_string_push_str(
            ptr: *mut std::ffi::c_void,
            other: *const std::ffi::c_void,
        ) {
            assert!(
                !ptr.is_null() && !other.is_null(),
                "vx_string_push_str: null string"
            );
            if std::ptr::eq(ptr, other) {
                let s = unsafe { &mut *(ptr as *mut String) };
                let copy = s.clone();
                s.push_str(&copy);
                return;
            }
            let s = unsafe { &mut *(ptr as *mut String) };
            let other = unsafe { &*(other as *const String) };
            s.push_str(other);
        }

        #[no_mangle]
        pub extern "C" fn vx_string_len(ptr: *const std::ffi::c_void) -> usize {
            if ptr.is_null() {
                return 0;
            }
            let s = unsafe { &*(ptr as *const String) };
            s.len()
        }

        /// 1 when the two strings hold the same bytes, else 0. A null string is empty.
        #[no_mangle]
        pub extern "C" fn vx_string_eq(
            a: *const std::ffi::c_void,
            b: *const std::ffi::c_void,
        ) -> i32 {
            let bytes = |p: *const std::ffi::c_void| {
                if p.is_null() {
                    ""
                } else {
                    unsafe { (*(p as *const String)).as_str() }
                }
            };
            (bytes(a) == bytes(b)) as i32
        }

        #[no_mangle]
        pub extern "C" fn vx_string_as_c_str(
            ptr: *const std::ffi::c_void,
        ) -> *const std::ffi::c_char {
            if ptr.is_null() {
                return std::ptr::null();
            }
            // The copy belongs to the caller, who releases it with `vx_string_free_c_str`. A
            // pointer into the string itself would dangle once the string drops or grows.
            let s = unsafe { &*(ptr as *mut String) };
            let c_string = std::ffi::CString::new(s.clone()).unwrap();
            c_string.into_raw()
        }

        /// `vx_string_as_c_str`, but null when the string holds a NUL byte, because a C string
        /// ends at its first NUL. A panic here would stop the whole process.
        #[no_mangle]
        pub extern "C" fn vx_string_try_as_c_str(
            ptr: *const std::ffi::c_void,
        ) -> *const std::ffi::c_char {
            if ptr.is_null() {
                return std::ptr::null();
            }
            let s = unsafe { &*(ptr as *mut String) };
            match std::ffi::CString::new(s.clone()) {
                Ok(c_string) => c_string.into_raw(),
                Err(_) => std::ptr::null(),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_string_free_c_str(c_str: *mut std::ffi::c_char) -> i32 {
            if !c_str.is_null() {
                let _ = unsafe { std::ffi::CString::from_raw(c_str) };
            }
            0
        }

        #[no_mangle]
        pub extern "C" fn vx_string_drop(ptr: *mut std::ffi::c_void) {
            if !ptr.is_null() {
                let _ = unsafe { Box::from_raw(ptr as *mut String) };
            }
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for `std::fs::File`.
///
/// A file call runs where a wait for the disk does not block other tasks (`ffi/io.rs`). An open
/// runs through `$off_the_worker(call)`. A write or a seek runs through
/// `$on_the_worker_unless_it_can_wait(file, call)`, and a read through
/// `$read_file(file, buffer, len, read)`.
#[macro_export]
macro_rules! instantiate_file_ffi {
    ($off_the_worker:path, $on_the_worker_unless_it_can_wait:path, $read_file:path) => {
        use std::io::{Read, Seek, SeekFrom, Write};

        // Private to the bridge, but part of its i32 ABI. Keep these values in sync with
        // the table in docs/implementation_plans/io_error_contract.md.
        const VX_FILE_STATUS_OK: i32 = 0;
        const VX_FILE_STATUS_INVALID_ARGUMENT: i32 = -1;
        const VX_FILE_ERROR_NOT_FOUND: i32 = 1;
        const VX_FILE_ERROR_PERMISSION_DENIED: i32 = 2;
        const VX_FILE_ERROR_ALREADY_EXISTS: i32 = 3;
        const VX_FILE_ERROR_INVALID_INPUT: i32 = 4;
        const VX_FILE_ERROR_INTERRUPTED: i32 = 5;
        const VX_FILE_ERROR_WOULD_BLOCK: i32 = 6;
        const VX_FILE_ERROR_UNEXPECTED_EOF: i32 = 7;
        const VX_FILE_ERROR_WRITE_ZERO: i32 = 8;
        const VX_FILE_ERROR_OUT_OF_MEMORY: i32 = 9;
        const VX_FILE_ERROR_LIMIT_EXCEEDED: i32 = 10;
        const VX_FILE_ERROR_UNSUPPORTED: i32 = 11;
        const VX_FILE_ERROR_OTHER: i32 = 12;

        // The bits of `_vx_file_open_options`. Keep them in sync with `OpenOptions` in
        // stdlib/std/fs.vx.
        const VX_FILE_OPEN_READ: i32 = 1;
        const VX_FILE_OPEN_WRITE: i32 = 2;
        const VX_FILE_OPEN_APPEND: i32 = 4;
        const VX_FILE_OPEN_CREATE: i32 = 8;
        const VX_FILE_OPEN_TRUNCATE: i32 = 16;
        const VX_FILE_OPEN_CREATE_NEW: i32 = 32;
        const VX_FILE_OPEN_ALL: i32 = 63;

        fn vx_file_error_kind(kind: std::io::ErrorKind) -> i32 {
            match kind {
                std::io::ErrorKind::NotFound => VX_FILE_ERROR_NOT_FOUND,
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem => {
                    VX_FILE_ERROR_PERMISSION_DENIED
                }
                std::io::ErrorKind::AlreadyExists => VX_FILE_ERROR_ALREADY_EXISTS,
                std::io::ErrorKind::InvalidInput => VX_FILE_ERROR_INVALID_INPUT,
                std::io::ErrorKind::Interrupted => VX_FILE_ERROR_INTERRUPTED,
                std::io::ErrorKind::WouldBlock => VX_FILE_ERROR_WOULD_BLOCK,
                std::io::ErrorKind::UnexpectedEof => VX_FILE_ERROR_UNEXPECTED_EOF,
                std::io::ErrorKind::WriteZero => VX_FILE_ERROR_WRITE_ZERO,
                std::io::ErrorKind::OutOfMemory => VX_FILE_ERROR_OUT_OF_MEMORY,
                std::io::ErrorKind::StorageFull
                | std::io::ErrorKind::QuotaExceeded
                | std::io::ErrorKind::FileTooLarge => VX_FILE_ERROR_LIMIT_EXCEEDED,
                std::io::ErrorKind::Unsupported => VX_FILE_ERROR_UNSUPPORTED,
                _ => VX_FILE_ERROR_OTHER,
            }
        }

        /// # Safety
        /// Every non-null output must be aligned, writable, and disjoint from the others.
        unsafe fn vx_file_clear_transfer_outputs(
            count: *mut u64,
            native_code: *mut i32,
            has_native_code: *mut bool,
        ) {
            // Clear every provided output even when another output pointer is null.
            unsafe {
                if !count.is_null() {
                    *count = 0;
                }
                if !native_code.is_null() {
                    *native_code = 0;
                }
                if !has_native_code.is_null() {
                    *has_native_code = false;
                }
            }
        }

        /// # Safety
        /// Both output pointers must be non-null, aligned, writable, and disjoint.
        unsafe fn vx_file_store_error(
            error: &std::io::Error,
            native_code: *mut i32,
            has_native_code: *mut bool,
        ) -> i32 {
            let captured_code = error.raw_os_error();
            unsafe {
                *has_native_code = captured_code.is_some();
                *native_code = captured_code.unwrap_or(0);
            }
            vx_file_error_kind(error.kind())
        }

        /// # Safety
        /// The handle, buffer, and output pointers must meet the calling function's
        /// safety requirements. `transfer` may use the buffer only during this call.
        unsafe fn vx_file_try_transfer(
            ptr: *mut std::ffi::c_void,
            buffer: *const u8,
            len: u64,
            count: *mut u64,
            native_code: *mut i32,
            has_native_code: *mut bool,
            transfer: impl FnOnce(&mut std::fs::File) -> std::io::Result<usize>,
        ) -> i32 {
            unsafe { vx_file_clear_transfer_outputs(count, native_code, has_native_code) };
            if count.is_null() || native_code.is_null() || has_native_code.is_null() {
                return VX_FILE_STATUS_INVALID_ARGUMENT;
            }
            if ptr.is_null() || len > isize::MAX as u64 || (len != 0 && buffer.is_null()) {
                return VX_FILE_STATUS_INVALID_ARGUMENT;
            }
            if len == 0 {
                return VX_FILE_STATUS_OK;
            }
            let file = unsafe { &mut *(ptr as *mut std::fs::File) };
            match transfer(file) {
                Ok(transferred) => {
                    unsafe { *count = transferred as u64 };
                    VX_FILE_STATUS_OK
                }
                Err(error) => unsafe { vx_file_store_error(&error, native_code, has_native_code) },
            }
        }

        /// The options of a mode of the Vx `OpenMode`: 0 reads, 1 writes, 2 reads, writes and
        /// creates. An unknown mode aborts, before the path is read.
        fn vx_file_open_options(mode: i32) -> std::fs::OpenOptions {
            let mut opts = std::fs::OpenOptions::new();
            match mode {
                0 => {
                    opts.read(true);
                }
                1 => {
                    opts.write(true).create(true).truncate(true);
                }
                2 => {
                    opts.read(true).write(true).create(true);
                }
                _ => {
                    eprintln!("vx_file_open received unknown mode {mode}");
                    std::process::abort();
                }
            }
            opts
        }

        /// Opens a NUL-terminated path. A null path, or off Unix a path that is not UTF-8,
        /// gives `InvalidInput`.
        ///
        /// # Safety
        /// A non-null `c_path` must point at a NUL-terminated string.
        unsafe fn vx_file_open_path(
            c_path: *const std::ffi::c_char,
            opts: &std::fs::OpenOptions,
        ) -> std::io::Result<std::fs::File> {
            unsafe { vx_file_with_path(c_path, |path| opts.open(path)) }
        }

        /// Runs `call` with the path of the NUL-terminated `c_path`, as a fiber runs a file call.
        /// A null path, or off Unix a path that is not UTF-8, gives `InvalidInput`.
        ///
        /// # Safety
        /// A non-null `c_path` must point at a NUL-terminated string.
        unsafe fn vx_file_with_path<T>(
            c_path: *const std::ffi::c_char,
            call: impl FnOnce(&std::path::Path) -> std::io::Result<T>,
        ) -> std::io::Result<T> {
            let bad_path = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
            if c_path.is_null() {
                return Err(bad_path());
            }
            let c_path = unsafe { std::ffi::CStr::from_ptr(c_path) };
            #[cfg(unix)]
            let path = {
                use std::os::unix::ffi::OsStrExt;
                std::ffi::OsStr::from_bytes(c_path.to_bytes())
            };
            #[cfg(not(unix))]
            let path = c_path.to_str().map_err(|_| bad_path())?;
            $off_the_worker(|| call(std::path::Path::new(path)))
        }

        /// Remove the file at `c_path`, for `std::fs::remove_file`. The status is as for
        /// `vx_file_try_open`.
        ///
        /// # Safety
        /// `c_path` is as for `vx_file_try_open`, and `native_code` must be writable.
        #[no_mangle]
        pub unsafe extern "C" fn vx_file_try_remove(
            c_path: *const std::ffi::c_char,
            native_code: *mut i32,
        ) -> i32 {
            unsafe { *native_code = 0 };
            match unsafe { vx_file_with_path(c_path, |path| std::fs::remove_file(path)) } {
                Ok(()) => VX_FILE_STATUS_OK,
                Err(error) => {
                    let mut has_native_code = false;
                    unsafe { vx_file_store_error(&error, native_code, &mut has_native_code) }
                }
            }
        }

        /// The kind of the file at `c_path`, following symbolic links as `stat` does: 1 for a
        /// regular file, 2 for a folder and 3 for anything else, in `*kind`. The status is as
        /// for `vx_file_try_open`.
        ///
        /// # Safety
        /// `c_path` is as for `vx_file_try_open`, and `kind` and `native_code` must be writable.
        #[no_mangle]
        pub unsafe extern "C" fn vx_file_try_kind(
            c_path: *const std::ffi::c_char,
            kind: *mut i32,
            native_code: *mut i32,
        ) -> i32 {
            unsafe {
                *kind = 0;
                *native_code = 0;
            }
            match unsafe { vx_file_with_path(c_path, |path| std::fs::metadata(path)) } {
                Ok(meta) => {
                    let found = if meta.is_file() {
                        1
                    } else if meta.is_dir() {
                        2
                    } else {
                        3
                    };
                    unsafe { *kind = found };
                    VX_FILE_STATUS_OK
                }
                Err(error) => {
                    let mut has_native_code = false;
                    unsafe { vx_file_store_error(&error, native_code, &mut has_native_code) }
                }
            }
        }

        /// The time when the file at `c_path` last changed, in seconds since 1970, in `*seconds`.
        /// It follows symbolic links as `stat` does. A time before 1970 is negative. The status
        /// is as for `vx_file_try_open`.
        ///
        /// # Safety
        /// `c_path` is as for `vx_file_try_open`, and `seconds` and `native_code` must be
        /// writable.
        #[no_mangle]
        pub unsafe extern "C" fn vx_file_try_modified_time(
            c_path: *const std::ffi::c_char,
            seconds: *mut i64,
            native_code: *mut i32,
        ) -> i32 {
            unsafe {
                *seconds = 0;
                *native_code = 0;
            }
            let modified = |path: &std::path::Path| std::fs::metadata(path)?.modified();
            match unsafe { vx_file_with_path(c_path, modified) } {
                Ok(time) => {
                    let found = match time.duration_since(std::time::UNIX_EPOCH) {
                        Ok(after) => after.as_secs() as i64,
                        Err(before) => -(before.duration().as_secs() as i64),
                    };
                    unsafe { *seconds = found };
                    VX_FILE_STATUS_OK
                }
                Err(error) => {
                    let mut has_native_code = false;
                    unsafe { vx_file_store_error(&error, native_code, &mut has_native_code) }
                }
            }
        }

        /// Set the modified time and the access time of the file at `c_path` to `seconds` since
        /// 1970. It follows symbolic links. The status is as for `vx_file_try_open`.
        ///
        /// # Safety
        /// `c_path` is as for `vx_file_try_open`, and `native_code` must be writable.
        #[no_mangle]
        pub unsafe extern "C" fn vx_file_try_set_modified_time(
            c_path: *const std::ffi::c_char,
            seconds: i64,
            native_code: *mut i32,
        ) -> i32 {
            unsafe { *native_code = 0 };
            let offset = std::time::Duration::from_secs(seconds.unsigned_abs());
            let time = if seconds >= 0 {
                std::time::UNIX_EPOCH + offset
            } else {
                std::time::UNIX_EPOCH - offset
            };
            // Only the times change, so a file that the program cannot write still gets them
            // when the program owns it, as with `touch`.
            let set = |path: &std::path::Path| {
                let times = std::fs::FileTimes::new()
                    .set_accessed(time)
                    .set_modified(time);
                std::fs::File::open(path)?.set_times(times)
            };
            match unsafe { vx_file_with_path(c_path, set) } {
                Ok(()) => VX_FILE_STATUS_OK,
                Err(error) => {
                    let mut has_native_code = false;
                    unsafe { vx_file_store_error(&error, native_code, &mut has_native_code) }
                }
            }
        }

        /// Make one folder at `c_path`, with mode 0750 on Unix. The folders above it must exist.
        /// A path that names a file or a folder gives the status of `AlreadyExists`. The status is
        /// as for `vx_file_try_open`.
        ///
        /// # Safety
        /// `c_path` is as for `vx_file_try_open`, and `native_code` must be writable.
        #[no_mangle]
        pub unsafe extern "C" fn vx_file_try_create_folder(
            c_path: *const std::ffi::c_char,
            native_code: *mut i32,
        ) -> i32 {
            unsafe { *native_code = 0 };
            let create = |path: &std::path::Path| {
                let mut builder = std::fs::DirBuilder::new();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    builder.mode(0o750);
                }
                builder.create(path)
            };
            match unsafe { vx_file_with_path(c_path, create) } {
                Ok(()) => VX_FILE_STATUS_OK,
                Err(error) => {
                    let mut has_native_code = false;
                    unsafe { vx_file_store_error(&error, native_code, &mut has_native_code) }
                }
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_file_open(
            c_path: *const std::ffi::c_char,
            mode: i32,
        ) -> *mut std::ffi::c_void {
            let opts = vx_file_open_options(mode);
            match unsafe { vx_file_open_path(c_path, &opts) } {
                Ok(file) => Box::into_raw(Box::new(file)) as *mut std::ffi::c_void,
                Err(_) => std::ptr::null_mut(),
            }
        }

        /// Opens `c_path` as `vx_file_open` does. On success it gives 0 and stores the file in
        /// `*file`. Else it stores null in `*file` and gives the error category of
        /// `_vx_file_try_read`. It stores the error number of the system in `*native_code`, or 0
        /// when there is none.
        ///
        /// # Safety
        /// A non-null `c_path` must point at a NUL-terminated string. `file` and `native_code`
        /// must be non-null, aligned and writable.
        #[no_mangle]
        pub unsafe extern "C" fn vx_file_try_open(
            c_path: *const std::ffi::c_char,
            mode: i32,
            file: *mut *mut std::ffi::c_void,
            native_code: *mut i32,
        ) -> i32 {
            let opts = vx_file_open_options(mode);
            unsafe {
                *file = std::ptr::null_mut();
                *native_code = 0;
            }
            match unsafe { vx_file_open_path(c_path, &opts) } {
                Ok(opened) => {
                    unsafe { *file = Box::into_raw(Box::new(opened)) as *mut std::ffi::c_void };
                    VX_FILE_STATUS_OK
                }
                Err(error) => {
                    let mut has_native_code = false;
                    unsafe { vx_file_store_error(&error, native_code, &mut has_native_code) }
                }
            }
        }

        /// Opens `c_path` with the bits of `OpenOptions`. On success it gives 0 and stores the
        /// file in `*out`. Else it gives the error category of `_vx_file_try_read`, and stores
        /// the error number of the system in `*native_code`. Unknown bits or a null pointer give
        /// -1. The function clears every non-null output before it checks the arguments.
        ///
        /// # Safety
        /// A non-null path must name a live NUL-terminated string. Each non-null output
        /// must be aligned, writable, and disjoint from the path and all other outputs.
        /// Success transfers one bridge-owned File to `out`, released by `vx_file_drop`.
        #[no_mangle]
        pub unsafe extern "C" fn _vx_file_open_options(
            c_path: *const std::ffi::c_char,
            options: i32,
            out: *mut *mut std::ffi::c_void,
            native_code: *mut i32,
            has_native_code: *mut bool,
        ) -> i32 {
            unsafe {
                if !out.is_null() {
                    *out = std::ptr::null_mut();
                }
                if !native_code.is_null() {
                    *native_code = 0;
                }
                if !has_native_code.is_null() {
                    *has_native_code = false;
                }
            }
            if c_path.is_null()
                || out.is_null()
                || native_code.is_null()
                || has_native_code.is_null()
            {
                return VX_FILE_STATUS_INVALID_ARGUMENT;
            }
            if !(0..=VX_FILE_OPEN_ALL).contains(&options) {
                return VX_FILE_STATUS_INVALID_ARGUMENT;
            }
            let mut opts = std::fs::OpenOptions::new();
            opts.read(options & VX_FILE_OPEN_READ != 0)
                .write(options & VX_FILE_OPEN_WRITE != 0)
                .append(options & VX_FILE_OPEN_APPEND != 0)
                .create(options & VX_FILE_OPEN_CREATE != 0)
                .truncate(options & VX_FILE_OPEN_TRUNCATE != 0)
                .create_new(options & VX_FILE_OPEN_CREATE_NEW != 0);
            match unsafe { vx_file_open_path(c_path, &opts) } {
                Ok(file) => {
                    unsafe {
                        *out = Box::into_raw(Box::new(file)).cast();
                    }
                    VX_FILE_STATUS_OK
                }
                Err(error) => unsafe { vx_file_store_error(&error, native_code, has_native_code) },
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_file_read(
            ptr: *mut std::ffi::c_void,
            buffer: *mut u8,
            len: u64,
        ) -> u64 {
            if ptr.is_null() || buffer.is_null() || len == 0 || len > isize::MAX as u64 {
                return 0;
            }
            let file = unsafe { &mut *(ptr as *mut std::fs::File) };
            unsafe {
                $read_file(file, buffer, len as usize, |file| {
                    file.read(std::slice::from_raw_parts_mut(buffer, len as usize))
                })
            }
            .unwrap_or(0) as u64
        }

        #[no_mangle]
        pub extern "C" fn vx_file_write(
            ptr: *mut std::ffi::c_void,
            buffer: *const u8,
            len: u64,
        ) -> u64 {
            if ptr.is_null() || buffer.is_null() || len == 0 || len > isize::MAX as u64 {
                return 0;
            }
            let file = unsafe { &mut *(ptr as *mut std::fs::File) };
            let buf_slice = unsafe { std::slice::from_raw_parts(buffer, len as usize) };
            $on_the_worker_unless_it_can_wait(file, |file| file.write(buf_slice)).unwrap_or(0)
                as u64
        }

        /// Zero is success, -1 is invalid arguments, and 1..=12 is a portable
        /// OS error category. Every non-null output is initialized on every path:
        /// count is zero except on success; native_code is meaningful only when
        /// has_native_code is true. See io_error_contract.md for the ABI table.
        /// The native code is copied before classification or other work.
        /// On success, only the first `count` buffer bytes contain data read from
        /// the file. Bytes in `buffer[count..len]` may also change, including at
        /// EOF; callers must not rely on their previous contents being preserved.
        ///
        /// # Safety
        /// A null `ptr` or `buffer` is accepted and reports invalid arguments. A
        /// non-null `ptr` must point to a live bridge-owned `std::fs::File`, with no
        /// concurrent access or drop. When `ptr` and `buffer` are non-null and
        /// `0 < len <= isize::MAX`, `buffer` must point to `len` writable
        /// bytes. They need not be initialized. Every non-null output pointer
        /// must be aligned and writable, even if another argument is invalid.
        /// The file, buffer, and outputs must not overlap during the call.
        #[no_mangle]
        pub unsafe extern "C" fn _vx_file_try_read(
            ptr: *mut std::ffi::c_void,
            buffer: *mut u8,
            len: u64,
            count: *mut u64,
            native_code: *mut i32,
            has_native_code: *mut bool,
        ) -> i32 {
            unsafe {
                vx_file_try_transfer(
                    ptr,
                    buffer,
                    len,
                    count,
                    native_code,
                    has_native_code,
                    |file| {
                        $read_file(file, buffer, len as usize, |file| {
                            #[cfg(unix)]
                            {
                                use std::os::fd::AsRawFd;
                                unsafe extern "C" {
                                    fn read(
                                        fd: std::ffi::c_int,
                                        buffer: *mut std::ffi::c_void,
                                        len: usize,
                                    ) -> isize;
                                }
                                // macOS refuses a read of more than i32::MAX bytes, so ask for
                                // less there, as Rust's File::read does. A short read is normal.
                                #[cfg(target_vendor = "apple")]
                                let limit = std::ffi::c_int::MAX as usize - 1;
                                #[cfg(not(target_vendor = "apple"))]
                                let limit = isize::MAX as usize;
                                // POSIX read initializes only the bytes it returns.
                                let count = read(
                                    file.as_raw_fd(),
                                    buffer.cast(),
                                    (len as usize).min(limit),
                                );
                                if count < 0 {
                                    Err(std::io::Error::last_os_error())
                                } else {
                                    Ok(count as usize)
                                }
                            }
                            #[cfg(not(unix))]
                            {
                                // Read::read requires initialized memory on other hosts.
                                std::ptr::write_bytes(buffer, 0, len as usize);
                                let bytes = std::slice::from_raw_parts_mut(buffer, len as usize);
                                file.read(bytes)
                            }
                        })
                    },
                )
            }
        }

        /// Uses the same status and output contract as `_vx_file_try_read`.
        ///
        /// # Safety
        /// The handle, outputs, null arguments, and non-overlap rules are the same
        /// as for `_vx_file_try_read`. For a valid positive length, `buffer` must
        /// point to `len` initialized, readable bytes instead of writable bytes.
        #[no_mangle]
        pub unsafe extern "C" fn _vx_file_try_write(
            ptr: *mut std::ffi::c_void,
            buffer: *const u8,
            len: u64,
            count: *mut u64,
            native_code: *mut i32,
            has_native_code: *mut bool,
        ) -> i32 {
            unsafe {
                vx_file_try_transfer(
                    ptr,
                    buffer,
                    len,
                    count,
                    native_code,
                    has_native_code,
                    |file| {
                        let bytes = std::slice::from_raw_parts(buffer, len as usize);
                        $on_the_worker_unless_it_can_wait(file, |file| file.write(bytes))
                    },
                )
            }
        }

        /// Seek with the file error status encoding. Start offsets use all 64 bits.
        /// Every provided output is cleared before validating arguments.
        ///
        /// # Safety
        /// A non-null handle must be a live, exclusively accessed bridge-owned File.
        /// Every non-null output must be aligned, writable, and disjoint from the others and the file.
        #[no_mangle]
        pub unsafe extern "C" fn _vx_file_try_seek(
            ptr: *mut std::ffi::c_void,
            offset: i64,
            whence: i32,
            position: *mut u64,
            native_code: *mut i32,
            has_native_code: *mut bool,
        ) -> i32 {
            unsafe { vx_file_clear_transfer_outputs(position, native_code, has_native_code) };
            if ptr.is_null()
                || position.is_null()
                || native_code.is_null()
                || has_native_code.is_null()
            {
                return VX_FILE_STATUS_INVALID_ARGUMENT;
            }
            let from = match whence {
                0 => SeekFrom::Start(offset as u64),
                1 => SeekFrom::Current(offset),
                2 => SeekFrom::End(offset),
                _ => return VX_FILE_STATUS_INVALID_ARGUMENT,
            };
            let file = unsafe { &mut *ptr.cast::<std::fs::File>() };
            $on_the_worker_unless_it_can_wait(file, |file| match file.seek(from) {
                Ok(value) => {
                    unsafe {
                        *position = value;
                    }
                    VX_FILE_STATUS_OK
                }
                Err(error) => unsafe { vx_file_store_error(&error, native_code, has_native_code) },
            })
        }

        #[no_mangle]
        pub extern "C" fn vx_file_seek(
            ptr: *mut std::ffi::c_void,
            offset: i64,
            whence: i32,
        ) -> i64 {
            if ptr.is_null() {
                return -1;
            }
            let file = unsafe { &mut *(ptr as *mut std::fs::File) };
            let seek_from = match whence {
                0 => SeekFrom::Start(offset as u64),
                1 => SeekFrom::Current(offset),
                2 => SeekFrom::End(offset),
                _ => return -1,
            };
            file.seek(seek_from).map(|pos| pos as i64).unwrap_or(-1)
        }

        #[no_mangle]
        pub extern "C" fn vx_get_temp_file(
            c_filename: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_char {
            let filename = unsafe { std::ffi::CStr::from_ptr(c_filename) }.to_string_lossy();
            let mut path = std::env::temp_dir();
            path.push(filename.as_ref());
            let path_str = path.to_string_lossy().into_owned();
            let c_string = std::ffi::CString::new(path_str).unwrap();
            c_string.into_raw()
        }

        #[no_mangle]
        pub extern "C" fn vx_free_temp_file(ptr: *mut std::ffi::c_char) -> i32 {
            if !ptr.is_null() {
                let _ = unsafe { std::ffi::CString::from_raw(ptr) };
            }
            0
        }

        #[no_mangle]
        pub extern "C" fn vx_file_drop(ptr: *mut std::ffi::c_void) {
            if !ptr.is_null() {
                let _ = unsafe { Box::from_raw(ptr as *mut std::fs::File) };
            }
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for `std::net::TcpStream`.
///
/// Each socket is non-blocking. A call that would block runs again through `$when_ready`, as
/// `$when_ready(fd, write, call)`, which waits until the socket is ready (`ffi/io.rs`).
/// `$connect(addr)` gives a connected non-blocking `std::net::TcpStream`, and
/// `$connect_from(addr, local)` gives one bound to `local`. `$bind_error(&error)` gives the error
/// number of a failed bind.
///
/// Each call gives a status: 0 when it worked, and else `$status(&error)`, which `std/net.vx`
/// reads as a `NetError`. A call that worked writes its value through its last pointer. A null
/// pointer or a length that is not a size is the system's `EINVAL`, 22 on Linux and on macOS.
#[macro_export]
macro_rules! instantiate_tcp_stream_ffi {
    (
        $when_ready:path,
        $connect:path,
        $connect_from:path,
        $connect_on:path,
        $bind_error:path,
        $status:path
    ) => {
        use std::io::{Read, Write};
        use std::os::fd::AsRawFd;

        /// Connects from `c_local` to `c_addr`. After a failed bind, it writes the error number
        /// of the system to `bind_errno`.
        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_connect_from(
            c_addr: *const std::ffi::c_char,
            c_local: *const std::ffi::c_char,
            out: *mut *mut std::ffi::c_void,
            bind_errno: *mut i32,
        ) -> i32 {
            if c_addr.is_null() || c_local.is_null() || out.is_null() || bind_errno.is_null() {
                return 22;
            }
            let addr_str = unsafe { std::ffi::CStr::from_ptr(c_addr) }.to_string_lossy();
            let local_str = unsafe { std::ffi::CStr::from_ptr(c_local) }.to_string_lossy();
            match $connect_from(addr_str.as_ref(), local_str.as_ref(), &mut None) {
                Ok(stream) => {
                    unsafe { *out = Box::into_raw(Box::new(stream)) as *mut std::ffi::c_void };
                    0
                }
                Err(e) => {
                    unsafe { *bind_errno = $bind_error(&e).unwrap_or(0) };
                    $status(&e)
                }
            }
        }

        /// Connects to `c_addr`, from `c_local` when it is not null. After a failure, it writes
        /// the local address of the last try into the `cap` bytes at `local_out`, as
        /// `vx_tcp_stream_local_addr` does, and its length to `local_len`. The length is 0 when
        /// that try had no local address. After a failed bind, it writes the error number of
        /// the system to `bind_errno`.
        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_try_connect(
            c_addr: *const std::ffi::c_char,
            c_local: *const std::ffi::c_char,
            out: *mut *mut std::ffi::c_void,
            bind_errno: *mut i32,
            local_out: *mut u8,
            cap: u64,
            local_len: *mut u64,
        ) -> i32 {
            if c_addr.is_null() || out.is_null() || bind_errno.is_null() || local_len.is_null() {
                return 22;
            }
            unsafe { *local_len = 0 };
            let addr_str = unsafe { std::ffi::CStr::from_ptr(c_addr) }.to_string_lossy();
            let mut failed_from = None;
            let result = if c_local.is_null() {
                $connect(addr_str.as_ref(), &mut failed_from)
            } else {
                let local_str = unsafe { std::ffi::CStr::from_ptr(c_local) }.to_string_lossy();
                $connect_from(addr_str.as_ref(), local_str.as_ref(), &mut failed_from)
            };
            vx_give_try_connect(
                result,
                failed_from,
                out,
                bind_errno,
                local_out,
                cap,
                local_len,
            )
        }

        /// Connects to `c_addr` as `vx_tcp_stream_try_connect` does, with each socket bound to
        /// the network device `c_device` first. A failed device bind gives -8, and writes the
        /// error number of the system to `bind_errno`.
        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_try_connect_on(
            c_addr: *const std::ffi::c_char,
            c_device: *const std::ffi::c_char,
            c_local: *const std::ffi::c_char,
            out: *mut *mut std::ffi::c_void,
            bind_errno: *mut i32,
            local_out: *mut u8,
            cap: u64,
            local_len: *mut u64,
        ) -> i32 {
            if c_addr.is_null()
                || c_device.is_null()
                || out.is_null()
                || bind_errno.is_null()
                || local_len.is_null()
            {
                return 22;
            }
            unsafe { *local_len = 0 };
            let addr_str = unsafe { std::ffi::CStr::from_ptr(c_addr) }.to_string_lossy();
            let device = unsafe { std::ffi::CStr::from_ptr(c_device) };
            let local_str = (!c_local.is_null())
                .then(|| unsafe { std::ffi::CStr::from_ptr(c_local) }.to_string_lossy());
            let mut failed_from = None;
            let result = $connect_on(
                addr_str.as_ref(),
                device,
                local_str.as_deref(),
                &mut failed_from,
            );
            vx_give_try_connect(
                result,
                failed_from,
                out,
                bind_errno,
                local_out,
                cap,
                local_len,
            )
        }

        /// Gives the result of a try connect to C: the stream in `out`, or the status of the
        /// error with its bind error number and the local address of the last try.
        fn vx_give_try_connect(
            result: std::io::Result<std::net::TcpStream>,
            failed_from: Option<std::net::SocketAddr>,
            out: *mut *mut std::ffi::c_void,
            bind_errno: *mut i32,
            local_out: *mut u8,
            cap: u64,
            local_len: *mut u64,
        ) -> i32 {
            match result {
                Ok(stream) => {
                    unsafe { *out = Box::into_raw(Box::new(stream)) as *mut std::ffi::c_void };
                    0
                }
                Err(e) => {
                    unsafe { *bind_errno = $bind_error(&e).unwrap_or(0) };
                    if let Some(local) = failed_from {
                        let written = vx_write_socket_address(Ok(local), local_out, cap, local_len);
                        if written != 0 {
                            return written;
                        }
                    }
                    $status(&e)
                }
            }
        }

        /// Writes `addr` as text, such as `127.0.0.1:80` or `[::1]:80`, into the `cap` bytes at
        /// `out`, and its length to `len`.
        fn vx_write_socket_address(
            addr: std::io::Result<std::net::SocketAddr>,
            out: *mut u8,
            cap: u64,
            len: *mut u64,
        ) -> i32 {
            if out.is_null() || len.is_null() {
                return 22;
            }
            let text = match addr {
                Ok(a) => a.to_string(),
                Err(e) => return $status(&e),
            };
            assert!(
                text.len() as u64 <= cap,
                "a socket address longer than its buffer"
            );
            unsafe {
                std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len());
                *len = text.len() as u64;
            }
            0
        }

        /// The local address of the socket, as `getsockname` gives it.
        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_local_addr(
            ptr: *const std::ffi::c_void,
            out: *mut u8,
            cap: u64,
            len: *mut u64,
        ) -> i32 {
            assert!(!ptr.is_null(), "the address of a socket that is gone");
            let stream = unsafe { &*(ptr as *const std::net::TcpStream) };
            vx_write_socket_address(stream.local_addr(), out, cap, len)
        }

        /// The address of the peer of the socket, as `getpeername` gives it.
        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_peer_addr(
            ptr: *const std::ffi::c_void,
            out: *mut u8,
            cap: u64,
            len: *mut u64,
        ) -> i32 {
            assert!(!ptr.is_null(), "the address of a socket that is gone");
            let stream = unsafe { &*(ptr as *const std::net::TcpStream) };
            vx_write_socket_address(stream.peer_addr(), out, cap, len)
        }

        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_connect(
            c_addr: *const std::ffi::c_char,
            out: *mut *mut std::ffi::c_void,
        ) -> i32 {
            if c_addr.is_null() || out.is_null() {
                return 22;
            }
            let addr_str = unsafe { std::ffi::CStr::from_ptr(c_addr) }.to_string_lossy();
            match $connect(addr_str.as_ref(), &mut None) {
                Ok(stream) => {
                    unsafe { *out = Box::into_raw(Box::new(stream)) as *mut std::ffi::c_void };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_read(
            ptr: *mut std::ffi::c_void,
            buffer: *mut u8,
            len: u64,
            out: *mut u64,
        ) -> i32 {
            if ptr.is_null() || buffer.is_null() || out.is_null() || len > isize::MAX as u64 {
                return 22;
            }
            unsafe { *out = 0 };
            if len == 0 {
                return 0;
            }
            let stream = unsafe { &mut *(ptr as *mut std::net::TcpStream) };
            let buf_slice = unsafe { std::slice::from_raw_parts_mut(buffer, len as usize) };
            let fd = stream.as_raw_fd();
            match $when_ready(fd, false, || stream.read(buf_slice)) {
                Ok(n) => {
                    unsafe { *out = n as u64 };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_write(
            ptr: *mut std::ffi::c_void,
            buffer: *const u8,
            len: u64,
            out: *mut u64,
        ) -> i32 {
            if ptr.is_null() || buffer.is_null() || out.is_null() || len > isize::MAX as u64 {
                return 22;
            }
            unsafe { *out = 0 };
            if len == 0 {
                return 0;
            }
            let stream = unsafe { &mut *(ptr as *mut std::net::TcpStream) };
            let buf_slice = unsafe { std::slice::from_raw_parts(buffer, len as usize) };
            let fd = stream.as_raw_fd();
            match $when_ready(fd, true, || stream.write(buf_slice)) {
                Ok(n) => {
                    unsafe { *out = n as u64 };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_drop(ptr: *mut std::ffi::c_void) {
            if !ptr.is_null() {
                let _ = unsafe { Box::from_raw(ptr as *mut std::net::TcpStream) };
            }
        }

        /// The file descriptor of the socket, for a `select` to watch.
        #[no_mangle]
        pub extern "C" fn vx_tcp_stream_fd(ptr: *const std::ffi::c_void) -> i32 {
            assert!(!ptr.is_null(), "a select on a socket that is gone");
            std::os::fd::AsRawFd::as_raw_fd(unsafe { &*(ptr as *const std::net::TcpStream) })
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for `std::net::UdpSocket`.
///
/// `$when_ready` and `$status` are as for `instantiate_tcp_stream_ffi`. `$lookup(addr)` gives
/// the addresses of `addr`.
#[macro_export]
macro_rules! instantiate_udp_socket_ffi {
    ($when_ready:path, $lookup:path, $status:path) => {
        #[no_mangle]
        pub extern "C" fn vx_udp_socket_bind(
            c_addr: *const std::ffi::c_char,
            out: *mut *mut std::ffi::c_void,
        ) -> i32 {
            if c_addr.is_null() || out.is_null() {
                return 22;
            }
            let addr_str = unsafe { std::ffi::CStr::from_ptr(c_addr) }.to_string_lossy();
            match $lookup(addr_str.as_ref())
                .and_then(|a| std::net::UdpSocket::bind(&a[..]))
                .and_then(|s| s.set_nonblocking(true).map(|()| s))
            {
                Ok(socket) => {
                    unsafe { *out = Box::into_raw(Box::new(socket)) as *mut std::ffi::c_void };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_udp_socket_recv(
            ptr: *mut std::ffi::c_void,
            buffer: *mut u8,
            len: u64,
            out: *mut u64,
        ) -> i32 {
            if ptr.is_null() || buffer.is_null() || out.is_null() || len > isize::MAX as u64 {
                return 22;
            }
            unsafe { *out = 0 };
            if len == 0 {
                return 0;
            }
            let socket = unsafe { &mut *(ptr as *mut std::net::UdpSocket) };
            let buf_slice = unsafe { std::slice::from_raw_parts_mut(buffer, len as usize) };
            let fd = std::os::fd::AsRawFd::as_raw_fd(socket);
            // The address of the peer is not given back.
            match $when_ready(fd, false, || socket.recv(buf_slice)) {
                Ok(n) => {
                    unsafe { *out = n as u64 };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_udp_socket_send_to(
            ptr: *mut std::ffi::c_void,
            buffer: *const u8,
            len: u64,
            c_addr: *const std::ffi::c_char,
            out: *mut u64,
        ) -> i32 {
            if ptr.is_null()
                || buffer.is_null()
                || c_addr.is_null()
                || out.is_null()
                || len > isize::MAX as u64
            {
                return 22;
            }
            unsafe { *out = 0 };
            if len == 0 {
                return 0;
            }
            let socket = unsafe { &mut *(ptr as *mut std::net::UdpSocket) };
            let buf_slice = unsafe { std::slice::from_raw_parts(buffer, len as usize) };
            let addr_str = unsafe { std::ffi::CStr::from_ptr(c_addr) }.to_string_lossy();
            let fd = std::os::fd::AsRawFd::as_raw_fd(socket);
            let to = match $lookup(addr_str.as_ref()) {
                Ok(to) => to,
                Err(e) => return $status(&e),
            };
            match $when_ready(fd, true, || socket.send_to(buf_slice, &to[..])) {
                Ok(n) => {
                    unsafe { *out = n as u64 };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_udp_socket_drop(ptr: *mut std::ffi::c_void) {
            if !ptr.is_null() {
                let _ = unsafe { Box::from_raw(ptr as *mut std::net::UdpSocket) };
            }
        }

        /// The file descriptor of the socket, for a `select` to watch.
        #[no_mangle]
        pub extern "C" fn vx_udp_socket_fd(ptr: *const std::ffi::c_void) -> i32 {
            assert!(!ptr.is_null(), "a select on a socket that is gone");
            std::os::fd::AsRawFd::as_raw_fd(unsafe { &*(ptr as *const std::net::UdpSocket) })
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for `std::net::TcpListener`.
///
/// `$when_ready`, `$lookup` and `$status` are as for `instantiate_udp_socket_ffi`.
#[macro_export]
macro_rules! instantiate_tcp_listener_ffi {
    ($when_ready:path, $lookup:path, $status:path) => {
        #[no_mangle]
        pub extern "C" fn vx_tcp_listener_bind(
            c_addr: *const std::ffi::c_char,
            out: *mut *mut std::ffi::c_void,
        ) -> i32 {
            if c_addr.is_null() || out.is_null() {
                return 22;
            }
            let addr_str = unsafe { std::ffi::CStr::from_ptr(c_addr) }.to_string_lossy();
            match $lookup(addr_str.as_ref())
                .and_then(|a| std::net::TcpListener::bind(&a[..]))
                .and_then(|l| l.set_nonblocking(true).map(|()| l))
            {
                Ok(listener) => {
                    unsafe { *out = Box::into_raw(Box::new(listener)) as *mut std::ffi::c_void };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_tcp_listener_accept(
            ptr: *mut std::ffi::c_void,
            out: *mut *mut std::ffi::c_void,
        ) -> i32 {
            if ptr.is_null() || out.is_null() {
                return 22;
            }
            let listener = unsafe { &mut *(ptr as *mut std::net::TcpListener) };
            let fd = std::os::fd::AsRawFd::as_raw_fd(listener);
            // On Linux, a stream from `accept` does not keep the flag of the listener.
            match $when_ready(fd, false, || listener.accept())
                .and_then(|(s, _)| s.set_nonblocking(true).map(|()| s))
            {
                Ok(stream) => {
                    unsafe { *out = Box::into_raw(Box::new(stream)) as *mut std::ffi::c_void };
                    0
                }
                Err(e) => $status(&e),
            }
        }

        #[no_mangle]
        pub extern "C" fn vx_tcp_listener_drop(ptr: *mut std::ffi::c_void) {
            if !ptr.is_null() {
                let _ = unsafe { Box::from_raw(ptr as *mut std::net::TcpListener) };
            }
        }

        /// The file descriptor of the socket, for a `select` to watch.
        #[no_mangle]
        pub extern "C" fn vx_tcp_listener_fd(ptr: *const std::ffi::c_void) -> i32 {
            assert!(!ptr.is_null(), "a select on a socket that is gone");
            std::os::fd::AsRawFd::as_raw_fd(unsafe { &*(ptr as *const std::net::TcpListener) })
        }
    };
}

/// Macro to instantiate C-ABI compatible FFI wrappers for Standard I/O Streams.
#[macro_export]
macro_rules! instantiate_stdio_ffi {
    () => {
        #[no_mangle]
        pub extern "C" fn vx_stdout_write(buffer: *const u8, len: u64) -> u64 {
            if buffer.is_null() || len == 0 || len > isize::MAX as u64 {
                return 0;
            }
            let buf_slice = unsafe { std::slice::from_raw_parts(buffer, len as usize) };
            let mut out = std::io::stdout().lock();
            let taken = std::io::Write::write(&mut out, buf_slice).unwrap_or(0) as u64;
            // `print!` flushes after each write too. Nothing flushes this buffer when a Vx
            // program ends, so the bytes after the last newline would be lost.
            let _ = std::io::Write::flush(&mut out);
            taken
        }

        #[no_mangle]
        pub extern "C" fn vx_stderr_write(buffer: *const u8, len: u64) -> u64 {
            if buffer.is_null() || len == 0 || len > isize::MAX as u64 {
                return 0;
            }
            let buf_slice = unsafe { std::slice::from_raw_parts(buffer, len as usize) };
            std::io::Write::write(&mut std::io::stderr(), buf_slice).unwrap_or(0) as u64
        }

        #[no_mangle]
        pub extern "C" fn vx_stdin_read(buffer: *mut u8, len: u64) -> u64 {
            if buffer.is_null() || len == 0 || len > isize::MAX as u64 {
                return 0;
            }
            let buf_slice = unsafe { std::slice::from_raw_parts_mut(buffer, len as usize) };
            std::io::Read::read(&mut std::io::stdin(), buf_slice).unwrap_or(0) as u64
        }
    };
}
