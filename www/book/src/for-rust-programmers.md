# Vx for Rust programmers

Vx looks like Rust, so Rust that almost compiles is the first Vx most people write. This chapter
lists what to change. Each item shows the Rust form and the Vx form.

## Modules and items

- **`import`, not `use`.** `use core::option;` is `import core::option;`. An import brings in
  everything the module declares.
- **`extern fn` exports a symbol.** An `extern fn` is exported from the object file, so C can call
  it. `pub` does not export.
- **An item without `pub` is private to its file**, as in Rust. Write `pub fn`, `pub struct`,
  `pub enum`, `pub trait` or `pub const` for an item that another file names. A method of a trait
  impl takes no `pub`: it has the level of its trait. `pkg` makes an item visible to each file of
  the same package, such as `std`, as `pub(crate)` is in Rust. Vx has no `pub(..)`. A `pub { }` or
  `pkg { }` block gives its level to each item in it, at the top of a file or in an `impl`.
  A field without `pub` is private to its file too. `pub get len : u64` lets each file read
  `len`, and only its own file change it. `pub get pkg set len` lets each file of the package
  change it. Each file can use a `pub sealed trait`, and only its own package can implement it.
  Rust gets the same effect from a private supertrait. Rust has no level for an impl. In Vx,
  only the package of a `pkg impl Debug for Plan` can use it.
- **No attributes.** There is no `#[derive(..)]`, `#[test]` or `#[inline]`.

## Functions and methods

- **The return type is always written.** `fn log(x : i32)` is `fn log(x : i32) -> void`, and
  `main` returns `i32`: `fn main() -> i32 { .. return 0; }`.
- **`main` gets the rights of the program.** Vx has no `std::env::args()`, and `File::open` takes
  a `&Files`. A `main` written `fn main(root : Root, args : Vec<String>) -> i32` gets the
  command line in `args`. It passes `&root.files` to the code that opens files.
  [Your first program](first-program.md#what-main-can-take) lists the three forms of `main`.
- **`self` has a type.** `fn get(&self)` is `fn get(self : &Self)`, `&mut self` is
  `self : &mut Self`, and `self` is `self : Self`. The type's own name works too:
  `self : &Point`.
- **No lifetime markers.** `fn first<'a>(v: &'a Vec<i64>) -> &'a i64` is
  `fn first(v : &Vec<i64>) -> &i64`, and `struct Cursor<'a>` is `struct Cursor`. The compiler
  finds what a result borrows in the body of the function.
  [Borrow checking in Vx](borrow-checking.md) explains how.
- **`#[track_caller]` is a parameter.** End the parameters with `at : Caller`
  (`import core::panic;`). A call that leaves the argument out passes its own place, in
  `at.location`: a `Location` with `file`, `line` and `column`. To report the place of your own
  caller, give your `at` to the call. `Location::here()` is Rust's `Location::caller()` and
  `file!()`, `line!()` and `column!()` in one.
- **Closure parameters have types.** `|x| x + 1` is `| x : i64 | x + 1`.
- **No `async`, and no tokio.** A `tasks` block and `spawn` start tasks, and a function that waits
  is a normal function. [Writing parallel code](writing-parallel-code.md) maps tokio to Vx.
- **A `Mutex` has no poisoning.** `m.lock().unwrap()` is `m.lock()`. A `panic` stops the program
  and does not unwind, so no task sees a value that a panic left half changed. There is no
  `catch_unwind`. [A panic does not unwind](errors.md#a-panic-does-not-unwind) says why.
- **No `impl Trait` parameters.** `fn show(g : &impl Area)` is `fn show<T : Area>(g : &T)`.
- **An impl is for the type itself.** `impl Area for &Rect` and `impl Area for *const Rect` are
  errors. Write `impl Area for Rect`.

## Types and values

- **No turbofish.** `Vec::<i32>::new()` is `Vec<i32>::new()`. After the name of a variable or a
  parameter, `<` is a comparison, so `f(a < b, c > (d))` passes two `bool`s. After any other name,
  `<` starts the type arguments.
- **An enum variant is written with its type.** `Some(3)` is `Option<i64>::Some(3)`, and `None` is
  `Option<i64>::None()`. `Option` comes from `import core::option;`.
- **An integer variable with no written type is `i32`.** Rust reads `let mut total = 0;` as an
  `i64` when `i64`s are added to it later. Vx does not, so write `let mut total : i64 = 0;`.
- **Arrays are tensors.** `[i32; 4]` is `Tensor<i32, [4]>`. The shape is part of the type, and a
  `?` marks a size known only at run time: `Tensor<f32, [?, ?]>`.
- **`&v[a..b]` is `v.slice(a, b)`.** It gives a `Slice<T>` (`import core::slice;`), which borrows
  `v` as a `&[T]` does. `s[i]`, `s.len()`, `==` and hashing work on it, so it can be a `HashMap`
  key. Vx has no `&[T]` type yet, and an assignment moves a `Slice` instead of copying it.
- **The atomic orders are `AtomicOrdering`**, because `Ordering` is the result of a comparison.
  A `Relaxed` read is compiled as an `Acquire` read, so no value comes out of thin air.
  `-fweak-relaxed-atomics` gives Rust's `Relaxed`. See
  [Memory orders](tasks.md#memory-orders).
- **Float math is correctly rounded on the CPU and on NVIDIA GPUs.** `x.exp()` and the other float
  methods are written in Vx, and the `f32` ones are correctly rounded. An Intel GPU uses its own
  functions instead. Rust's `f32::exp` calls the platform's C library, as Vx's `x.fast_exp()` does.
  See [Exact and fast math](exact-and-fast-math.md).
- **Uninitialized storage is `unsafe`.** `MaybeUninit` has no equivalent. Write
  `unsafe { Tensor<f32, [4]>::uninit() }` and set every element before reading it, or use
  `Tensor<f32, [4]>::new()`, which is zeroed.

## Ownership and borrowing

- **Vx copies a field that holds only `Copy` values.** In Rust, `let a = s.l; let b = s.l;` is
  E0382 when the type of `l` is not `Copy`. Vx copies a field whose type holds only numbers and
  other `Copy` values, also when that type is not `Copy`. So both lines compile. A field with
  something to drop, such as a `Vec`, moves as in Rust.
- **A field cannot move out of a value with no name.** Rust accepts `let x = make().a;`. Vx gives
  E4013, because the value drops all of its fields at the end of the statement. Write
  `let m = make();` and then `let x = m.a;`.
- **A `&` borrow reaches through raw pointer fields.** In Rust, a `*mut T` field read through a
  `&S` is still a `*mut T`. In Vx it reads as `*const T`, so a `&S` also keeps the memory that the
  field points to unchanged. Put memory that a method on `&self` changes in a `SharedCell`, the Vx
  form of `UnsafeCell`. A `*mut SharedCell<T>` field stays `*mut`.
- **A cast from `*const T` to `*mut T` needs `unsafe`.** Rust allows `p as *mut T` in safe code,
  and only the write through it needs `unsafe`. Vx gives E5002 for the cast outside an `unsafe`
  block, because a `*const T` can point to memory that a `&` borrow keeps unchanged.
- **A closure or a task holds the whole variable.** Rust 2021 captures only the fields that a
  closure uses. In Vx, a closure or a task that changes `s.v` holds all of `s`, until the last use
  of the closure or the join of the task. Borrow the field first: `let v = &mut s.v;`.
  [One field of a struct](tasks.md#one-field-of-a-struct) shows a program.

## Control flow

- **A `match` arm's body is a block.** `0 => 7,` is `0 => { 7 },`.
- **No `if let` or `while let`.** Use `match`.
- **`?` does not convert the error.** `x?` passes the `Err` up unchanged, so its type must be
  the error type of the function. Use `.map_err(..)` to convert it. `?` takes only a `Result`.
- **`?` in a `tasks` block fails the block**, not the function. The block gives that `Err`, and it
  cancels its tasks. In a task, `?` ends the task, and the task fails. In a closure, `?` needs
  the closure's type written: `|x : i32| -> Result<i32, E> { .. }`.

## Printing

- `print(x)` prints one value with no newline.
- `print!("text")` prints text. `println!("{} and {}", a, b)` puts each value in place of a `{}`
  and ends the line. `eprint!` and `eprintln!` do the same on standard error.
- There is no function called `println`: `println(x)` is an error. Write `println!("{}", x)`.

## What Rust does not have

Rust has one kind of memory. Vx describes several, and checks where data lives:

- A tensor's third type argument is the memory it lives in:
  `Tensor<f32, [4, 4], Memory::NPU_HBM>`.
- `transfer(t, Memory::NPU_HBM)` moves data to another memory. It is required even when the move
  costs nothing on the hardware.
- `spawn on(Topology::NPU[0]) { .. }` runs a block on a device. Everything the block uses must
  already be in memory that device can reach.
- `unsafe` allows raw pointers and calls to `unsafe fn`, as in Rust. It does not allow reading
  device memory from the host: that stays a compile error.

[Topologies and memory](heterogeneous.md) explains these.

## A complete program

Most of the differences above, in one program:

<!-- vx-doctest: run -->

```rust
import core::iter;
import core::option;

trait Area {
    fn area(self : &Self) -> i64;
}

struct Rect {
    w : i64,
    h : i64,
}

impl Rect {
    fn grow(self : &mut Rect, by : i64) -> void {
        self.w = self.w + by;
        self.h = self.h + by;
    }
}

impl Area for Rect {
    fn area(self : &Rect) -> i64 {
        return self.w * self.h;
    }
}

fn total<T : Area>(a : &T, b : &T) -> i64 {
    return a.area() + b.area();
}

fn half(n : i64) -> Option<i64> {
    if n % 2 == 0 {
        return Option<i64>::Some(n / 2);
    }
    return Option<i64>::None();
}

// Rust would write `half(half(n)?)`.
fn quarter(n : i64) -> Option<i64> {
    match half(n) {
        Option<i64>::Some(h) => { return half(h); },
        Option<i64>::None() => { return Option<i64>::None(); }
    }
}

fn main() -> i32 {
    let mut r = Rect { w : 2, h : 3 };
    r.grow(1);
    let s = Rect { w : 1, h : 1 };
    println!("area {}", total(&r, &s));

    let squares = range(1i64, 4i64).map(| x : i64 | x * x).sum();
    println!("squares {}", squares);

    match quarter(12) {
        Option<i64>::Some(q) => { println!("quarter {}", q); },
        Option<i64>::None() => { println!("no quarter"); }
    }

    let mut t : Tensor<f32, [3]> = unsafe { Tensor<f32, [3]>::uninit() };
    for i in 0..3 {
        t[i] = 0.5 * (i as f32);
    }
    println!("last {}", t[2]);
    return 0;
}
```

It prints:

```text
area 13
squares 14
quarter 3
last 1
```
