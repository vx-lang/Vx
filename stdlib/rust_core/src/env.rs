/// The value of the environment variable whose name is the `name_len` bytes at `name`, for
/// `Environment::var`. 0 and a new C string in `*value`, with its length in `*value_len`, 1 when
/// the environment has no such variable, 2 when the value is not UTF-8. A name that is empty or
/// holds `=` or NUL names no variable, so it gives 1. The caller releases `*value` with
/// `vx_env_free_value`.
#[no_mangle]
pub extern "C" fn vx_env_try_var(
    name: *const u8,
    name_len: i64,
    value: *mut *mut std::ffi::c_char,
    value_len: *mut i64,
) -> i32 {
    assert!(!value.is_null() && !value_len.is_null() && name_len >= 0);
    unsafe { *value_len = 0 };
    if name_len == 0 {
        return 1;
    }
    assert!(!name.is_null());
    let bytes = unsafe { std::slice::from_raw_parts(name, name_len as usize) };
    let Ok(name) = std::str::from_utf8(bytes) else {
        return 1;
    };
    if name.contains(['=', '\0']) {
        return 1;
    }
    match std::env::var_os(name) {
        None => 1,
        Some(os) => match os.into_string() {
            // A value in the environment holds no NUL byte, because C ends it at the first one.
            Ok(text) => {
                let c = std::ffi::CString::new(text).expect("an environment value holds no NUL");
                unsafe {
                    *value_len = c.as_bytes().len() as i64;
                    *value = c.into_raw();
                }
                0
            }
            Err(_) => 2,
        },
    }
}

/// Release a value that `vx_env_try_var` gave.
#[no_mangle]
pub extern "C" fn vx_env_free_value(value: *mut std::ffi::c_char) {
    if !value.is_null() {
        drop(unsafe { std::ffi::CString::from_raw(value) });
    }
}
