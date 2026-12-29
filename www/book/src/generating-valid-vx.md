# Printing valid Vx

Vx looks like Rust, so a code generator often emits Rust syntax that `vxc` rejects or misreads.
This chapter lists the syntax rules, literal formats, and semantic differences that cause most
bugs in generated code.

## Signatures, types, and imports

Follow five strict type rules in every generated file:

- **Write every parameter type and every return type.** A function that returns nothing writes
  `-> void`. A function that never returns writes `-> !`. `main` returns `i32`.
- **Write the type on every `let` binding.** An untyped integer variable defaults to `i32`, even
  if later code adds an `i64` to it. Always emit `let x : i64 = 0i64;`.
- **Write every conversion with `as`.** Vx never widens or narrows an integer or float implicitly.
- **Omit turbofish (`::<`).** Write `Vec<i64>::new()` and `Option<i64>::Some(3i64)`, not
  `Vec::<i64>::new()`. Always write the full enum type on each variant, including `Option<i64>::None()`.
- **Emit every import that your tree needs.** Track features as you print:
  - `import core::num;` for `f32::from_bits`, `f64::from_bits`, and numeric methods.
  - `import core::marker;` for `impl Copy for MyType {}`.
  - `import core::option;` for `Option`.
  - `import core::mem;` for `core::mem::drop`.

## Lexer and syntax pitfalls

### Reserved words

Reject every Vx keyword, built-in type name, and `_` in your identifier constructor. Mangle
source names with a fixed prefix such as `v_` or `fn_` so a user variable named `Memory`,
`Topology`, `Verified`, `across`, `requires`, or `void` never collides with the lexer.

Check your reserved-word list against `KEYWORDS` in `src/lexer.rs` in your test suite. The
walkthrough in [Walkthrough: a small compiler to Vx](walkthrough-mini-compiler.md) includes this
check.

### Minimum signed integers (`i64::MIN` and `i32::MIN`)

In an expression, `-9223372036854775808i64` does not parse as a single literal. The parser reads
`9223372036854775808i64` first, which overflows `i64`. Print the smallest signed value as the
negated maximum minus one:

```text
(-9223372036854775807i64 - 1i64)
(-2147483647i32 - 1i32)
```

In a `match` pattern, the rule flips. A pattern cannot hold parentheses or arithmetic, and the
pattern parser reads `-` and the digits together. So `-9223372036854775808i64` is valid in a
pattern, while `(-9223372036854775807i64 - 1i64)` is not.

### Bit-exact floats

Do not print float constants in decimal. Decimal formatting can round values, drop the sign of
`-0.0`, or fail on `NaN` and infinity. Print the IEEE 754 bit pattern with `from_bits` instead:

<!-- vx-doctest: run -->

```rust
import core::num;

fn main() -> i32 {
    let min_i64 : i64 = (-9223372036854775807i64 - 1i64);
    let pi : f64 = f64::from_bits(4614256656552045848u64);
    let neg_zero : f32 = f32::from_bits(2147483648u32);
    println!("min_i64 = {}", min_i64);
    println!("pi bits = {}", pi.to_bits());
    println!("neg_zero bits = {}", neg_zero.to_bits());
    return 0i32;
}
```

It prints:

```text
min_i64 = -9223372036854775808
pi bits = 4614256656552045848
neg_zero bits = 2147483648
```

### Parentheses around tuple fields and struct literals

Two grammar traps catch generated expressions:

1. **Chained tuple fields.** The lexer reads `0.1` as a float literal, so `t.0.1` and `t.0.x` do
   not parse. Wrap any tuple projection in parentheses before another projection or method call:
   `(t.0).1` and `(t.0).x`.
1. **Struct literals before blocks.** A struct literal directly inside `if` or `while` can look
   like a name followed by a block. Always wrap struct literals in parentheses:
   `(Point { x : 1i64, y : 2i64 })`.

### Tuples, patterns, and string escapes

- **Tuple size.** Vx tuples hold 2 to 6 elements. Emit a struct for 0, 1, or 7 or more fields.
- **`match` arms.** Every arm body must be a `{ ... }` block: `0i32 => { return 1i32; },`.
- **Patterns.** Patterns have no `mut` binding and no float literals. Bind an immutable name and
  copy it into `let mut x = b;` inside the arm. Compare floats with `if x == ...`.
- **String literals and `print!`.** Vx string literals allow `\n`, `\t`, `\r`, `\"`, and `\\`.
  Reject any other control character in your `Text` constructor. Inside `print!`, `println!`,
  `eprint!`, and `eprintln!`, escape literal braces as `{{` and `}}`.

## Semantic mismatches to wrap in your runtime

Some operations parse and type-check in Vx, but behave differently from your source language.
Put safe helper functions in your `<lang>_core` package so generated code stays uniform.

| Operation | Vx behavior | Safe helper pattern |
| --- | --- | --- |
| `a / 0` or `a % 0` | Stops the program | Check `b == 0` first and return your language's answer or `Result::Err` |
| `MIN / -1` or `MIN % -1` (signed) | Stops the program | Check `a == MIN && b == -1` before dividing |
| `x << k` or `x >> k` with `k >= width` | LLVM poison (undefined value) | Mask or check `k` before shifting (for example `k & 63u64`) |
| Float-to-integer `as` out of range or `NaN` | LLVM poison | Check `x != x` (`NaN`) and clamp to `[lo, hi]` before `as` |
| `usize` overflow | Stops the program | Use `u64` for wrapping word-size math. Range-check when indexing |
| `Vec`, `String`, or slice index | Index and length are `i32` | Convert `u64` indices to `i32` with a range check |
| `panic(...)` | Aborts the process without unwinding | Lower exceptions or recoverable panics to `Result` or explicit values |

Here is a small `prim`-style helper pair for total unsigned division, total remainder, and
masked shift:

<!-- vx-doctest: run -->

```rust
fn safe_u64_div(a : u64, b : u64) -> u64 {
    if b == 0u64 {
        return 0u64;
    }
    return a / b;
}

fn safe_u64_rem(a : u64, b : u64) -> u64 {
    if b == 0u64 {
        return a;
    }
    return a % b;
}

fn safe_u64_shl(a : u64, shift : u64) -> u64 {
    return a << (shift & 63u64);
}

fn main() -> i32 {
    println!("div0 = {}, rem0 = {}, shl65 = {}",
        safe_u64_div(7u64, 0u64),
        safe_u64_rem(7u64, 0u64),
        safe_u64_shl(1u64, 65u64));
    return 0i32;
}
```

It prints:

```text
div0 = 0, rem0 = 7, shl65 = 2
```

## Copy, cloning, and traits on library types

- **Structs and enums move by default.** If a generated struct or enum holds only `Copy` fields,
  emit `impl Copy for MyType {}` (with `import core::marker;`).
- **No `#[derive(Clone)]`.** `Vec`, `String`, and `Box` do not implement `Clone`. Generate an
  explicit `clone_MyType(v : &MyType) -> MyType` function for each type that your language copies.
- **Avoid `extern impl` on `core` or `std` types.** Implementing a trait on a type from `core` or
  `std` requires `extern impl` (`E3066`), and `vxc --audit` flags it as trusted code. Use free
  functions or a small wrapper struct in your own package instead.
- **Sort emitted declarations.** Sort imports, structs, enums, and functions by their mangled
  names. That makes diffs readable and keeps generated files reproducible across runs.
