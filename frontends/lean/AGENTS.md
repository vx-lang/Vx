## The Lean frontend of Vx

`vxlc` translates a Lean 4 program into Vx, and `vxc` compiles the Vx. The tracking issue is
#4505. Part 4 of `docs/discussions/lean_4_to_vx_transpiler_full_discussion_and_master_plan.md` is
the specification. Read it and the issue of your step. Parts 1 to 3 of that file are history.

`agents/AGENTS.md` still applies. This file adds the rules of this frontend only.

## Build and test

Run these from the root of the repository:

```bash
(cd frontends/lean && lake build --wfail)                  # vxlc and the test programs
source config.local && cargo build --release               # vxc, vx-format and libvx_std_core
venv/bin/python3 frontends/lean/tests/syntax_check.py       # the printed Vx parses
venv/bin/python3 frontends/lean/tests/diff_runner.py        # the test runner
venv/bin/python3 frontends/lean/tests/runtime_runner.py     # the runtime packages
```

- Run `lake` in `frontends/lean`. There, elan uses the version that `lean-toolchain` pins. From
  the root, `lake -d frontends/lean` uses the default version of elan.
- Build all of the workspace. `--bin vxc` does not build `libvx_std_core`, which each program
  links.
- Run the runners in the same shell as `source config.local`. They need `llvm-config` and
  `clang` from it.

When you add a constructor to `Vxlc/IR/VxAST.lean`, add a sample of it to
`Vxlc/SyntaxSamples.lean`. `syntax_check.py` fails until you do.

## Rules for vxlc

1. **Build Vx only through the syntax tree.** `Vxlc/Emit/PrintVx.lean` prints
   `Vxlc/IR/VxAST.lean`. Never join strings to make Vx. Then `vxlc` cannot generate syntax that
   Vx does not have. A name, an integer literal and printed text go through their checked
   constructors (`Ident.ofString?`, `IntLit.of?`, `Text.ofString?`).
1. **Trusted code only in `lean_trusted`.** `runtime/lean_trusted/` is the only Vx package that
   may hold `unsafe` code. `vxlc` compiles `lean_core` with `--no-trusted-code`. The generated
   code never holds `unsafe` code, `assume` or a call of an `unsafe fn`.
1. **Lean's answers, not Vx traps.**
   - `USize` is `u64`. An index converts to `i32` with a range check.
   - `x / 0 == 0` and `x % 0 == x`, through two separate helpers.
   - A `UInt*` shift takes the amount modulo the width (`1 <<< 65 == 2`).
   - Signed division gives `MIN / -1 == MIN` and `MIN % -1 == 0`.
   - `Int` `/` and `%` are Euclidean.
   - Float-to-integer conversions saturate, and NaN gives 0.
   - `Nat` subtraction stops at zero (`3 - 5 == 0`).
   - `panic!` prints a message and returns the default value, and the program goes on. Never
     lower it to a Vx `panic`.
1. **Check `u128` before you use it.** #4514 checks the product of two large `u64` values against
   Lean before `nat.vx` uses `u128`.
1. **The test runner decides.** A step is complete when `tests/diff_runner.py` passes on the
   corpus of its milestone. The runner builds each test with Lean's C backend (`lean -c`, then
   `leanc -O3 -DNDEBUG`) and with `vxlc -O2`, and compares stdout, stderr and the exit code.
   `lean --run` is Lean's interpreter, so it is not the reference.
1. **The same input gives the same output.** Sort the generated declarations, closure variants
   and `LeanGlobals` fields by the mangled Lean name. `vx-format` lays out the source.
1. **Do not commit generated Vx.** The runner writes it to `tests/out/`, which git ignores.

## Rules for the Vx that vxlc generates

Vx looks like Rust, and the differences are where generated code goes wrong:

1. No `static` items, no `union`, no inline assembly and no `#[...]` attributes. A `const` holds
   only a number, a `bool` or a table of number literals. Vx has no lifetimes.
1. Every function writes the types of its parameters and its return type (`-> void`, or `-> !`).
1. No implicit conversions. Every conversion uses `as`, or a helper where `as` gives poison.
1. No `goto`, no labelled loops or blocks, no `break` with a value and no guaranteed tail calls.
   A plain `break` or `continue` acts on the innermost loop only.
1. A Vx closure that captures a variable cannot leave its function (#847), and Vx has no trait
   objects. So Lean closures become enums.
1. A Vx task handle cannot be stored, returned or passed (E3057). So each Lean task runs as a Vx
   task that a spawner in `main` starts.
1. The generated Vx has no type parameters: `vxlc` makes the program monomorphic.
1. `Vec`, `String`, `Box` and `HashMap` have no `Clone`, and Vx has no derive. `vxlc` generates
   each clone.
1. I/O needs a right from `root : Root` (`stdlib/std/root.vx`). The clock, `spawn` and
   `println!` need none.
