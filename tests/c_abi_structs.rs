// A struct passed by value to a C function, or returned by one, must follow the C ABI of the
// machine: the C side reads each field where its C compiler puts it. Each case below is one rule
// of that ABI. The same rules hold when C calls an `extern fn` of the program (the `vx_` lines).
// The program is built with both code generators and linked with C code from clang.

use std::path::{Path, PathBuf};
use std::process::Command;

const PROGRAM: &str = r#"
pub struct Two { a : u64, b : u64, }
pub struct Three { a : u64, b : u64, c : u64, }
pub struct Handle { w0 : u64, w1 : u64, w2 : u64, w3 : u64, w4 : u64, w5 : u64, w6 : u64, w7 : u64, }
pub struct Ints { a : i32, b : i32, }
pub struct Floats { x : f32, y : f32, }
pub struct Doubles { x : f64, y : f64, }
pub struct Mixed { n : i64, x : f64, }
pub struct ThreeFloats { x : f32, y : f32, z : f32, }
pub struct FourFloats { a : f32, b : f32, c : f32, d : f32, }
pub struct Small { a : u8, b : u16, c : u32, }
pub struct Flag { set : bool, n : i32, }
pub struct Bytes3 { a : u8, b : u8, c : u8, }
impl Copy for Two {}
impl Copy for Three {}
impl Copy for Handle {}
impl Copy for Ints {}
impl Copy for Floats {}
impl Copy for Doubles {}
impl Copy for Mixed {}
impl Copy for ThreeFloats {}
impl Copy for FourFloats {}
impl Copy for Small {}
impl Copy for Flag {}
impl Copy for Bytes3 {}
extern "C" {
  fn take_two(s : Two, flags : u32) -> void;
  fn take_three(s : Three, flags : u32) -> void;
  fn take_handle(out : u32, h : Handle, flags : u32) -> void;
  fn take_ints(s : Ints, t : Ints, flags : u32) -> void;
  fn take_floats(s : Floats, x : f32, d : Doubles, flags : u32) -> void;
  fn take_mixed(m : Mixed, t : ThreeFloats, q : FourFloats, flags : u32) -> void;
  fn take_small(s : Small, f : Flag, b : Bytes3, flags : u32) -> void;
  fn take_after_five(a : u64, b : u64, c : u64, d : u64, e : u64, s : Two, flags : u32) -> void;
  fn make_ints(a : i32, b : i32) -> Ints;
  fn make_floats(x : f32, y : f32) -> Floats;
  fn make_mixed(n : i64, x : f64) -> Mixed;
  fn make_three(a : u64) -> Three;
  fn make_four(a : f32) -> FourFloats;
  fn make_small(a : u8) -> Small;
  fn call_vx() -> void;
}
extern fn vx_take_three(s : Three, flags : u32) -> void {
  println!("vx_take_three: {} {} {} {}", s.a, s.b, s.c, flags);
}
extern fn vx_take_handle(out : u32, h : Handle, flags : u32) -> void {
  println!("vx_take_handle: {} {} {} {} {} {} {} {} {} {}", out, h.w0, h.w1, h.w2, h.w3, h.w4, h.w5, h.w6, h.w7, flags);
}
extern fn vx_take_ints(s : Ints, t : Ints, flags : u32) -> void {
  println!("vx_take_ints: {} {} {} {} {}", s.a, s.b, t.a, t.b, flags);
}
extern fn vx_take_floats(s : Floats, x : f32, d : Doubles, flags : u32) -> void {
  println!("vx_take_floats: {} {} {} {} {} {}", s.x, s.y, x, d.x, d.y, flags);
}
extern fn vx_take_mixed(m : Mixed, t : ThreeFloats, q : FourFloats, flags : u32) -> void {
  println!("vx_take_mixed: {} {} {} {} {} {} {} {} {} {}", m.n, m.x, t.x, t.y, t.z, q.a, q.b, q.c, q.d, flags);
}
extern fn vx_take_small(s : Small, f : Flag, b : Bytes3, flags : u32) -> void {
  println!("vx_take_small: {} {} {} {} {} {} {} {} {}", s.a, s.b, s.c, f.set, f.n, b.a, b.b, b.c, flags);
}
extern fn vx_take_after_five(a : u64, b : u64, c : u64, d : u64, e : u64, s : Two, flags : u32) -> void {
  println!("vx_take_after_five: {} {} {} {} {} {} {} {}", a, b, c, d, e, s.a, s.b, flags);
}
extern fn vx_make_ints(a : i32, b : i32) -> Ints {
  return Ints { a : a, b : b };
}
extern fn vx_make_floats(x : f32, y : f32) -> Floats {
  return Floats { x : x, y : y };
}
extern fn vx_make_mixed(n : i64, x : f64) -> Mixed {
  return Mixed { n : n, x : x };
}
extern fn vx_make_three(a : u64) -> Three {
  return Three { a : a, b : a + 1u64, c : a + 2u64 };
}
extern fn vx_make_four(a : f32) -> FourFloats {
  return FourFloats { a : a, b : a * 2.0f32, c : a * 3.0f32, d : a * 4.0f32 };
}
extern fn vx_make_small(a : u8) -> Small {
  return Small { a : a, b : (a as u16) * 1000u16, c : (a as u32) * 100000u32 };
}
fn main() -> i32 {
  let h = Handle { w0 : 10u64, w1 : 11u64, w2 : 12u64, w3 : 13u64, w4 : 14u64, w5 : 15u64, w6 : 16u64, w7 : 17u64 };
  unsafe {
    take_two(Two { a : 1u64, b : 2u64 }, 9u32);
    take_three(Three { a : 1u64, b : 2u64, c : 3u64 }, 9u32);
    take_handle(7u32, h, 9u32);
    take_ints(Ints { a : -1, b : 2 }, Ints { a : 3, b : -4 }, 9u32);
    take_floats(Floats { x : 1.5f32, y : 2.5f32 }, 3.5f32, Doubles { x : 4.5, y : 5.5 }, 9u32);
    take_mixed(Mixed { n : -6i64, x : 6.5 }, ThreeFloats { x : 7.5f32, y : 8.5f32, z : 9.5f32 }, FourFloats { a : 1.0f32, b : 2.0f32, c : 3.0f32, d : 4.0f32 }, 9u32);
    take_small(Small { a : 200u8, b : 60000u16, c : 4000000000u32 }, Flag { set : true, n : -5 }, Bytes3 { a : 1u8, b : 2u8, c : 3u8 }, 9u32);
    take_after_five(1u64, 2u64, 3u64, 4u64, 5u64, Two { a : 6u64, b : 7u64 }, 9u32);
    let i = make_ints(-8, 9);
    println!("make_ints: {} {}", i.a, i.b);
    let f = make_floats(1.25f32, 2.75f32);
    println!("make_floats: {} {}", f.x, f.y);
    let m = make_mixed(-10i64, 10.5);
    println!("make_mixed: {} {}", m.n, m.x);
    let t = make_three(11u64);
    println!("make_three: {} {} {}", t.a, t.b, t.c);
    let q = make_four(0.5f32);
    println!("make_four: {} {} {} {}", q.a, q.b, q.c, q.d);
    let s = make_small(12u8);
    println!("make_small: {} {} {}", s.a, s.b, s.c);
    call_vx();
  }
  vx_take_ints(Ints { a : 5, b : -6 }, Ints { a : -7, b : 8 }, 1u32);
  let v = vx_make_three(31u64);
  println!("vx_make_three from Vx: {} {} {}", v.a, v.b, v.c);
  return 0;
}
"#;

const C_FUNCTIONS: &str = r#"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef unsigned long long ull;
typedef struct { uint64_t a, b; } Two;
typedef struct { uint64_t a, b, c; } Three;
typedef struct { uint64_t w[8]; } Handle;
typedef struct { int32_t a, b; } Ints;
typedef struct { float x, y; } Floats;
typedef struct { double x, y; } Doubles;
typedef struct { int64_t n; double x; } Mixed;
typedef struct { float x, y, z; } ThreeFloats;
typedef struct { float a, b, c, d; } FourFloats;
typedef struct { uint8_t a; uint16_t b; uint32_t c; } Small;
typedef struct { bool set; int32_t n; } Flag;
typedef struct { uint8_t a, b, c; } Bytes3;
void take_two(Two s, uint32_t flags) {
  printf("take_two: %llu %llu %u\n", (ull)s.a, (ull)s.b, flags);
  fflush(stdout);
}
void take_three(Three s, uint32_t flags) {
  printf("take_three: %llu %llu %llu %u\n", (ull)s.a, (ull)s.b, (ull)s.c, flags);
  fflush(stdout);
}
void take_handle(uint32_t out, Handle h, uint32_t flags) {
  printf("take_handle: %u", out);
  for (int i = 0; i < 8; i++)
    printf(" %llu", (ull)h.w[i]);
  printf(" %u\n", flags);
  fflush(stdout);
}
void take_ints(Ints s, Ints t, uint32_t flags) {
  printf("take_ints: %d %d %d %d %u\n", s.a, s.b, t.a, t.b, flags);
  fflush(stdout);
}
void take_floats(Floats s, float x, Doubles d, uint32_t flags) {
  printf("take_floats: %g %g %g %g %g %u\n", s.x, s.y, x, d.x, d.y, flags);
  fflush(stdout);
}
void take_mixed(Mixed m, ThreeFloats t, FourFloats q, uint32_t flags) {
  printf("take_mixed: %lld %g %g %g %g %g %g %g %g %u\n", (long long)m.n, m.x, t.x, t.y, t.z,
         q.a, q.b, q.c, q.d, flags);
  fflush(stdout);
}
void take_small(Small s, Flag f, Bytes3 b, uint32_t flags) {
  printf("take_small: %u %u %u %d %d %u %u %u %u\n", s.a, s.b, s.c, f.set, f.n, b.a, b.b, b.c,
         flags);
  fflush(stdout);
}
void take_after_five(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, Two s,
                     uint32_t flags) {
  printf("take_after_five: %llu %llu %llu %llu %llu %llu %llu %u\n", (ull)a, (ull)b, (ull)c,
         (ull)d, (ull)e, (ull)s.a, (ull)s.b, flags);
  fflush(stdout);
}
Ints make_ints(int32_t a, int32_t b) { Ints r = {a, b}; return r; }
Floats make_floats(float x, float y) { Floats r = {x, y}; return r; }
Mixed make_mixed(int64_t n, double x) { Mixed r = {n, x}; return r; }
Three make_three(uint64_t a) { Three r = {a, a + 1, a + 2}; return r; }
FourFloats make_four(float a) { FourFloats r = {a, a * 2, a * 3, a * 4}; return r; }
Small make_small(uint8_t a) { Small r = {a, (uint16_t)(a * 1000), (uint32_t)a * 100000u}; return r; }
void vx_take_three(Three s, uint32_t flags);
void vx_take_handle(uint32_t out, Handle h, uint32_t flags);
void vx_take_ints(Ints s, Ints t, uint32_t flags);
void vx_take_floats(Floats s, float x, Doubles d, uint32_t flags);
void vx_take_mixed(Mixed m, ThreeFloats t, FourFloats q, uint32_t flags);
void vx_take_small(Small s, Flag f, Bytes3 b, uint32_t flags);
void vx_take_after_five(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, Two s,
                        uint32_t flags);
Ints vx_make_ints(int32_t a, int32_t b);
Floats vx_make_floats(float x, float y);
Mixed vx_make_mixed(int64_t n, double x);
Three vx_make_three(uint64_t a);
FourFloats vx_make_four(float a);
Small vx_make_small(uint8_t a);
void call_vx(void) {
  Handle h = {{20, 21, 22, 23, 24, 25, 26, 27}};
  vx_take_three((Three){1, 2, 3}, 9);
  vx_take_handle(7, h, 9);
  vx_take_ints((Ints){-1, 2}, (Ints){3, -4}, 9);
  vx_take_floats((Floats){1.5f, 2.5f}, 3.5f, (Doubles){4.5, 5.5}, 9);
  vx_take_mixed((Mixed){-6, 6.5}, (ThreeFloats){7.5f, 8.5f, 9.5f}, (FourFloats){1, 2, 3, 4}, 9);
  vx_take_small((Small){200, 60000, 4000000000u}, (Flag){true, -5}, (Bytes3){1, 2, 3}, 9);
  vx_take_after_five(1, 2, 3, 4, 5, (Two){6, 7}, 9);
  Ints i = vx_make_ints(-8, 9);
  printf("vx_make_ints: %d %d\n", i.a, i.b);
  Floats f = vx_make_floats(1.25f, 2.75f);
  printf("vx_make_floats: %g %g\n", f.x, f.y);
  Mixed m = vx_make_mixed(-10, 10.5);
  printf("vx_make_mixed: %lld %g\n", (long long)m.n, m.x);
  Three t = vx_make_three(11);
  printf("vx_make_three: %llu %llu %llu\n", (ull)t.a, (ull)t.b, (ull)t.c);
  FourFloats q = vx_make_four(0.5f);
  printf("vx_make_four: %g %g %g %g\n", q.a, q.b, q.c, q.d);
  Small s = vx_make_small(12);
  printf("vx_make_small: %u %u %u\n", s.a, s.b, s.c);
  fflush(stdout);
}
"#;

// Each line that the program must print, and the rule of the C ABI that it checks.
const EXPECTED: &[(&str, &str)] = &[
    // LLVM's own split of a struct gives the same two registers, so this line is a control.
    (
        "take_two: 1 2 9",
        "16 bytes of integers go in two registers",
    ),
    (
        "take_three: 1 2 3 9",
        "a struct of more than 16 bytes goes in memory",
    ),
    (
        "take_handle: 7 10 11 12 13 14 15 16 17 9",
        "a 64-byte struct goes in memory, between two numbers",
    ),
    (
        "take_ints: -1 2 3 -4 9",
        "two i32 fields share one register",
    ),
    (
        "take_floats: 1.5 2.5 3.5 4.5 5.5 9",
        "two f32 fields share one float register, and two f64 fields take two",
    ),
    (
        "take_mixed: -6 6.5 7.5 8.5 9.5 1 2 3 4 9",
        "an integer and a float, and structs of three and four f32 fields",
    ),
    (
        "take_small: 200 60000 4000000000 1 -5 1 2 3 9",
        "small fields, a bool field and a 3-byte struct share registers",
    ),
    (
        "take_after_five: 1 2 3 4 5 6 7 9",
        "a struct goes in memory when too few registers are left for it",
    ),
    (
        "make_ints: -8 9",
        "a result of two i32 fields comes back in one register",
    ),
    (
        "make_floats: 1.25 2.75",
        "a result of two f32 fields comes back in one register",
    ),
    ("make_mixed: -10 10.5", "a result of an integer and a float"),
    (
        "make_three: 11 12 13",
        "a result of more than 16 bytes comes back in memory that the caller gives",
    ),
    ("make_four: 0.5 1 1.5 2", "a result of four f32 fields"),
    ("make_small: 12 12000 1200000", "a result of small fields"),
    (
        "vx_take_three: 1 2 3 9",
        "C calls Vx: a struct of more than 16 bytes comes in memory",
    ),
    (
        "vx_take_handle: 7 20 21 22 23 24 25 26 27 9",
        "C calls Vx: a 64-byte struct comes in memory, between two numbers",
    ),
    (
        "vx_take_ints: -1 2 3 -4 9",
        "C calls Vx: two i32 fields share one register",
    ),
    (
        "vx_take_floats: 1.5 2.5 3.5 4.5 5.5 9",
        "C calls Vx: two f32 fields share one float register, and two f64 fields take two",
    ),
    (
        "vx_take_mixed: -6 6.5 7.5 8.5 9.5 1 2 3 4 9",
        "C calls Vx: an integer and a float, and structs of three and four f32 fields",
    ),
    (
        "vx_take_small: 200 60000 4000000000 true -5 1 2 3 9",
        "C calls Vx: small fields, a bool field and a 3-byte struct share registers",
    ),
    (
        "vx_take_after_five: 1 2 3 4 5 6 7 9",
        "C calls Vx: a struct comes in memory when too few registers are left for it",
    ),
    (
        "vx_make_ints: -8 9",
        "C calls Vx: a result of two i32 fields goes back in one register",
    ),
    (
        "vx_make_floats: 1.25 2.75",
        "C calls Vx: a result of two f32 fields goes back in one register",
    ),
    // LLVM's own split of this result gives the same two registers, so this line is a control.
    (
        "vx_make_mixed: -10 10.5",
        "C calls Vx: a result of an integer and a float",
    ),
    (
        "vx_make_three: 11 12 13",
        "C calls Vx: a result of more than 16 bytes goes in memory that C gives",
    ),
    (
        "vx_make_four: 0.5 1 1.5 2",
        "C calls Vx: a result of four f32 fields",
    ),
    (
        "vx_make_small: 12 12000 1200000",
        "C calls Vx: a result of small fields",
    ),
    (
        "vx_take_ints: 5 -6 -7 8 1",
        "Vx calls an extern fn of its own with structs",
    ),
    (
        "vx_make_three from Vx: 31 32 33",
        "Vx gets a struct result from an extern fn of its own",
    ),
];

fn run(command: &mut Command, what: &str) -> Result<String, String> {
    let output = command
        .output()
        .map_err(|error| format!("could not run {what}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{what} failed ({}):\n{}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn runtime_library(vxc: &Path) -> Result<PathBuf, String> {
    let file = format!(
        "{}vx_std_core{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let dir = std::env::var_os("VX_RUNTIME_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| vxc.parent().unwrap().to_path_buf());
    let path = dir.join(&file);
    if path.exists() {
        Ok(path)
    } else {
        Err(format!(
            "{} is missing. Build it with cargo build.",
            path.display()
        ))
    }
}

// Builds `program` with `vxc_flags`, links it with `c_functions`, and runs it.
fn build_and_run(
    dir: &Path,
    program: &str,
    c_functions: &str,
    vxc_flags: &[&str],
) -> Result<String, String> {
    let vxc = Path::new(env!("CARGO_BIN_EXE_vxc"));
    let source = dir.join("structs.vx");
    let c_file = dir.join("functions.c");
    std::fs::write(&source, program).map_err(|e| format!("write the program: {e}"))?;
    std::fs::write(&c_file, c_functions).map_err(|e| format!("write the C file: {e}"))?;
    let program_obj = dir.join("structs.o");
    let c_obj = dir.join("functions.o");
    let exe = dir.join("structs");
    run(
        Command::new(vxc)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .arg(&source)
            .args(["--action", "emit-obj", "-o"])
            .arg(&program_obj)
            .args(vxc_flags),
        "vxc",
    )?;
    let clang = std::env::var("CLANG_PATH").unwrap_or_else(|_| "clang".to_string());
    run(
        Command::new(&clang)
            .arg("-c")
            .arg(&c_file)
            .arg("-o")
            .arg(&c_obj),
        "clang -c",
    )?;
    let llvm_config =
        std::env::var("LLVM_CONFIG_PATH").unwrap_or_else(|_| "llvm-config".to_string());
    let libdir = run(Command::new(&llvm_config).arg("--libdir"), "llvm-config")?
        .trim()
        .to_string();
    let runtime = runtime_library(vxc)?;
    let suffix = std::env::consts::DLL_SUFFIX;
    let mut link = Command::new(&clang);
    link.arg(&program_obj)
        .arg(&c_obj)
        .arg("-o")
        .arg(&exe)
        .arg(format!("{libdir}/libmlir_c_runner_utils{suffix}"))
        .arg(format!("{libdir}/libmlir_runner_utils{suffix}"))
        .arg(&runtime)
        .arg(format!("-Wl,-rpath,{libdir}"))
        .arg(format!(
            "-Wl,-rpath,{}",
            runtime.parent().unwrap().display()
        ))
        .arg("-lm");
    if cfg!(target_os = "linux") {
        link.arg("-Wl,--allow-shlib-undefined");
    }
    run(&mut link, "clang (link)")?;
    run(&mut Command::new(&exe), "the program")
}

fn check(output: &str, expected: &[(&str, &str)], vxc_flags: &[&str]) -> Result<(), String> {
    let wrong: Vec<String> = expected
        .iter()
        .filter(|(line, _)| !output.lines().any(|l| l == *line))
        .map(|(line, rule)| format!("  expected `{line}`: {rule}"))
        .collect();
    if wrong.is_empty() {
        return Ok(());
    }
    Err(format!(
        "with vxc {vxc_flags:?}, these lines are missing:\n{}\nThe program printed:\n{output}",
        wrong.join("\n")
    ))
}

fn check_program(vxc_flags: &[&str]) -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| format!("create a test directory: {e}"))?;
    let output = build_and_run(dir.path(), PROGRAM, C_FUNCTIONS, vxc_flags)?;
    check(&output, EXPECTED, vxc_flags)
}

#[test]
fn structs_pass_to_and_from_c_as_the_c_abi_says() -> Result<(), String> {
    check_program(&[])
}

#[test]
fn structs_pass_to_and_from_c_as_the_c_abi_says_with_the_legacy_generator() -> Result<(), String> {
    check_program(&["--legacy-codegen"])
}

// A program that links a library through its interface (a `.vxlib`) builds its own copy of each
// library function that it calls. A copy of an `extern fn` keeps the C name, so C code in the
// program calls the copy, and the copy must follow the C ABI too.
const LIBRARY: &str = r#"
pub struct Ints { pub a : i32, pub b : i32, }
pub struct Three { pub a : u64, pub b : u64, pub c : u64, }
impl Copy for Ints {}
impl Copy for Three {}
pub extern fn vx_lib_make_ints(a : i32, b : i32) -> Ints {
  return Ints { a : a, b : b };
}
pub extern fn vx_lib_make_three(a : u64) -> Three {
  return Three { a : a, b : a + 1u64, c : a + 2u64 };
}
pub extern fn vx_lib_sum(i : Ints, t : Three) -> i64 {
  return (i.a as i64) * 1000 + (i.b as i64) * 100 + ((t.a + t.b + t.c) as i64);
}
pub extern fn vx_lib_only_c_calls(a : i64) -> i64 {
  return a * 2;
}
"#;

const LIBRARY_USER: &str = r#"
extern "C" {
  fn call_library() -> void;
}
fn main() -> i32 {
  let i = vx_lib_make_ints(1, 2);
  let t = vx_lib_make_three(3u64);
  println!("Vx: {} {} {} {} {} {}", i.a, i.b, t.a, t.b, t.c, vx_lib_sum(i, t));
  unsafe {
    call_library();
  }
  return 0;
}
"#;

const LIBRARY_C_FUNCTIONS: &str = r#"
#include <stdint.h>
#include <stdio.h>
typedef struct { int32_t a, b; } Ints;
typedef struct { uint64_t a, b, c; } Three;
Ints vx_lib_make_ints(int32_t a, int32_t b);
Three vx_lib_make_three(uint64_t a);
int64_t vx_lib_sum(Ints i, Three t);
int64_t vx_lib_only_c_calls(int64_t a);
void call_library(void) {
  Ints i = vx_lib_make_ints(-4, 5);
  printf("vx_lib_make_ints: %d %d\n", i.a, i.b);
  Three t = vx_lib_make_three(20);
  printf("vx_lib_make_three: %llu %llu %llu\n", (unsigned long long)t.a,
         (unsigned long long)t.b, (unsigned long long)t.c);
  Ints j = {6, 7};
  Three u = {1, 2, 3};
  printf("vx_lib_sum: %lld\n", (long long)vx_lib_sum(j, u));
  printf("vx_lib_only_c_calls: %lld\n", (long long)vx_lib_only_c_calls(21));
}
"#;

const LIBRARY_EXPECTED: &[(&str, &str)] = &[
    ("Vx: 1 2 3 4 5 1212", "Vx calls the library with structs"),
    (
        "vx_lib_make_ints: -4 5",
        "C calls the library: a result of two i32 fields goes back in one register",
    ),
    (
        "vx_lib_make_three: 20 21 22",
        "C calls the library: a result of more than 16 bytes goes in memory that C gives",
    ),
    (
        "vx_lib_sum: 6706",
        "C calls the library: a struct of more than 16 bytes goes in memory",
    ),
    (
        "vx_lib_only_c_calls: 42",
        "the program has an extern fn of the library that only C calls",
    ),
];

#[test]
fn structs_pass_to_and_from_c_through_a_library_interface() -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| format!("create a test directory: {e}"))?;
    let library = dir.path().join("library.vx");
    let interface = dir.path().join("library.vxlib");
    std::fs::write(&library, LIBRARY).map_err(|e| format!("write the library: {e}"))?;
    run(
        Command::new(env!("CARGO_BIN_EXE_vxc"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .arg(&library)
            .args(["--action", "emit-interface", "-o"])
            .arg(&interface),
        "vxc --emit-interface",
    )?;
    let flags = ["--link-interface", interface.to_str().unwrap()];
    let output = build_and_run(dir.path(), LIBRARY_USER, LIBRARY_C_FUNCTIONS, &flags)?;
    check(&output, LIBRARY_EXPECTED, &flags)
}

// A library imported from source gives the program its `extern fn`s too, also the one that only C
// calls.
fn check_library_imported_from_source(vxc_flags: &[&str]) -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| format!("create a test directory: {e}"))?;
    std::fs::write(dir.path().join("library.vx"), LIBRARY)
        .map_err(|e| format!("write the library: {e}"))?;
    let program = format!("import library;\n{LIBRARY_USER}");
    let output = build_and_run(dir.path(), &program, LIBRARY_C_FUNCTIONS, vxc_flags)?;
    check(&output, LIBRARY_EXPECTED, vxc_flags)
}

#[test]
fn structs_pass_to_and_from_c_through_a_library_imported_from_source() -> Result<(), String> {
    check_library_imported_from_source(&[])
}

#[test]
fn structs_pass_to_and_from_c_through_a_library_imported_from_source_with_the_legacy_generator(
) -> Result<(), String> {
    check_library_imported_from_source(&["--legacy-codegen"])
}
