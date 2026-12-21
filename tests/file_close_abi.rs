// This test expands the same raw-pointer FFI macro as the production library.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

// The Vx declaration of file close, which dropping a `File` calls, must agree with the Rust
// function's C ABI.
include!("../stdlib/rust_core/src/ffi/macros.rs");
// These tests run no tasks, so a call runs where it is.
fn run_here<T>(call: impl FnOnce() -> T) -> T {
    call()
}

fn run_here_on<T>(file: &mut std::fs::File, call: impl FnOnce(&mut std::fs::File) -> T) -> T {
    call(file)
}
unsafe fn read_here(
    file: &mut std::fs::File,
    _buffer: *mut u8,
    _len: usize,
    read: impl FnOnce(&mut std::fs::File) -> std::io::Result<usize>,
) -> std::io::Result<usize> {
    read(file)
}

instantiate_file_ffi!(run_here, run_here_on, read_here);

#[test]
fn file_close_has_no_return_value_on_both_sides_of_the_ffi() -> Result<(), String> {
    let _: extern "C" fn(*mut std::ffi::c_void) = vx_file_drop;

    let dir = tempfile::tempdir().map_err(|error| format!("create test directory: {error}"))?;
    let program = dir.path().join("close.vx");
    std::fs::write(
        &program,
        "import std::fs;\n\
         fn main() -> i32 {\n\
           unsafe {\n\
             let file = File::open_c_str(\"/tmp/vx-close-abi\", OpenMode::Read());\n\
           }\n\
           return 0;\n\
         }\n",
    )
    .map_err(|error| format!("write Vx program: {error}"))?;

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg(&program)
        .args(["--action", "emit-mlir"])
        .output()
        .map_err(|error| format!("run Vx compiler: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "Vx program did not compile:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let mlir = String::from_utf8_lossy(&output.stdout);
    let declaration = mlir
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("func.func private @vx_file_drop("));
    let expected = Some("func.func private @vx_file_drop(!llvm.ptr) attributes {vx.c_abi}");
    if declaration != expected {
        return Err(format!(
            "Vx's file-close declaration must match Rust's void return: \
             expected {expected:?}, got {declaration:?}"
        ));
    }
    Ok(())
}
