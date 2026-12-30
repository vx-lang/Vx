# Walkthrough: a small compiler to Vx

This chapter walks through a complete, runnable Python compiler in
`examples/mini_dsl_to_vx/mini_vx.py`. It lowers two tiny programs into Vx:

1. A tail-recursive scalar sum lowered into a constant-stack `loop`.
1. A 2D elementwise array kernel lowered into `Tensor`, `transfer`, `spawn on`, and `across`
   loops.

The script uses only the Python standard library. You can copy it as a starting point for your
own language or DSL.

`mini_vx.py` is part of Vx, under the Apache License 2.0 with LLVM Exceptions. If you copy or
change it and give your copy to others, keep its license header and include Vx's LICENSE and
NOTICE files. A program that `vxc` compiles does not have to include them. If your language or
compiler uses ideas from Vx, the authors ask you to credit the Vx Project, as
[Using ideas from Vx](https://github.com/vx-lang/Vx#using-ideas-from-vx) describes.

To write a generated program to a folder, run `emit --out-dir DIR --author NAME --license NAME`.
The script writes `DIR/main.vx`, and `DIR/LICENCE` from `LICENCE.template`. That file names the
author and the license of the generated code, and it credits the Vx Project.

## Step 1: Checked values and reserved words

Start with four small checked classes: `Ident`, `IntLit`, `FloatLit`, and `Text`. They catch
reserved words, integer overflows, imprecise float decimals, and bad string escapes before you
print any text.

```python
{{#include ../../../examples/mini_dsl_to_vx/mini_vx.py:checked_values}}
```

Notice two habits from `vxlc`:

- `RESERVED_WORDS` lists every keyword in `src/lexer.rs`, plus built-in type names and `_`.
- `FloatLit` packs each float into its IEEE 754 bits using `struct.pack`, so `f32::from_bits`
  and `f64::from_bits` reproduce the exact value.

## Step 2: A closed target AST

Define dataclasses for the exact Vx constructs your language emits. Omitting `static`, `goto`,
and `unsafe` from the AST prevents your compiler from ever generating them.

```python
{{#include ../../../examples/mini_dsl_to_vx/mini_vx.py:ast_nodes}}
```

## Step 3: Printing valid, deterministic Vx

The printer puts parentheses around every binary expression and cast so operator precedence
cannot change meaning. It prints signed minimum integers as `(-MAX - 1)`, adds `import core::num;`
automatically whenever a float appears, and sorts imports and functions by name.

```python
{{#include ../../../examples/mini_dsl_to_vx/mini_vx.py:printer}}
```

## Step 4: Lowering source programs to the AST

Here are two small lowering functions. `lower_tail_sum` turns tail recursion into a `loop` that
evaluates all next arguments before assigning them. `lower_scale_kernel` builds a 2D GPU kernel
using `across blocks` and `across lanes(256)`.

```python
{{#include ../../../examples/mini_dsl_to_vx/mini_vx.py:dsl_lowering}}
```

Run `emit` to inspect the generated Vx:

```bash
python3 examples/mini_dsl_to_vx/mini_vx.py emit --n 100
```

It prints this valid Vx program:

<!-- vx-doctest: run -->

```rust
fn main() -> i32 {
  println!("sum = {}", sum_to(100i64, 0i64));
  return 0i32;
}

fn sum_to(n : i64, acc : i64) -> i64 {
  let mut cur_n : i64 = n;
  let mut cur_acc : i64 = acc;
  loop {
    if (cur_n <= 0i64) {
      return cur_acc;
    }
    let next_n : i64 = (cur_n - 1i64);
    let next_acc : i64 = (cur_acc + cur_n);
    cur_n = next_n;
    cur_acc = next_acc;
    continue;
  }
}
```

When compiled and executed, it prints:

```text
sum = 5050
```

Run `emit --gpu` to inspect the generated 2D kernel:

```bash
python3 examples/mini_dsl_to_vx/mini_vx.py emit --gpu
```

## Step 5: Formatting and compiling with `vxc`

The driver writes the printed module to a temporary directory, formats it with `vx-format`, and
compiles it with `vxc --action emit-exe -O2`. If `vxc` fails, the driver keeps the temporary
directory and prints its path so you can read the exact generated `.vx` file.

```python
{{#include ../../../examples/mini_dsl_to_vx/mini_vx.py:driver}}
```

Build and run either example in one command:

```bash
python3 examples/mini_dsl_to_vx/mini_vx.py build -o /tmp/mini_sum
/tmp/mini_sum

python3 examples/mini_dsl_to_vx/mini_vx.py build --gpu --machine fleet/h100-sxm.vx -o /tmp/mini_gpu
/tmp/mini_gpu
```

On a machine without an NVIDIA GPU, `/tmp/mini_gpu` runs the kernel on CPU threads and prints
`first = 3, last = 66`.

## Step 6: Three tests every Vx code generator needs

Every frontend that targets Vx should run three automated checks in CI (the same three checks
that `frontends/lean/tests/` runs for `vxlc`):

1. **Grammar drift check (`check-syntax`).** Emit one sample module that exercises every
   constructor of your target AST and pass it to `vxc --action parse-only`. Also check that your
   `RESERVED_WORDS` set covers every keyword in `src/lexer.rs`.
1. **Differential test (`test`).** Compile each test program with `vxc --action emit-exe -O2` and
   compare stdout, stderr, and exit code against a reference interpreter or existing backend.
   - Build an executable with `--action emit-exe` rather than calling `vxc --run`. `vxc --run`
     turns every non-zero program return value into exit status 1, which hides exit-code bugs.
   - Pass `-O2` so deep loops and recursion do not run out of stack space at `-O0`.
1. **Trust audit (`vxc --audit` and `--no-trusted-code`).** Run `vxc --audit` on the generated
   output and assert that it prints nothing. If you ship a safe runtime package, pass
   `--no-trusted-code <pkg>` on every build.

```python
{{#include ../../../examples/mini_dsl_to_vx/mini_vx.py:tests}}
```

Run the full test suite:

```bash
python3 examples/mini_dsl_to_vx/mini_vx.py test
```

It prints:

```text
PASS syntax sample parses and RESERVED_WORDS covers all Vx keywords
PASS differential tests, GPU kernel check, and audit succeeded
PASS emit --out-dir writes main.vx and a filled-in LICENCE
```

## Where to go next

- Read `frontends/lean/` (`vxlc`) for a full-scale frontend covering monomorphization, closure
  enums, copy-on-write buffers, and safe reference-counted runtime packages.
- Read [The compiler](tooling.md) for `--package`, `--no-trusted-code`, `--audit`, and
  `--diagnostics-json`.
- Read [Linking an object file into an executable](linking.md) if your compiler links into a
  shared library for Python or C.
