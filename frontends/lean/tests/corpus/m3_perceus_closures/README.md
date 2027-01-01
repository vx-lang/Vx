# Tests of closures, reference counts and in-place reuse

Each test is a Lean program. `../../diff_runner.py` builds it with Lean's C backend and with
`vxlc`, runs both programs, and compares what they print. The rules of `../m1_scalars/README.md`
apply: each function that a test checks is `@[noinline]`, and `main` prints numbers.

- vxlc turns each Lean function type, such as `UInt64 → UInt64`, into a Vx enum. Each variant
  names one Lean function and holds the arguments that the closure has so far.
- Lean removes many closures by itself. It copies `List.map` for each lambda that the program
  gives it, and it gives a function that returns a lambda the lambda's parameters. So in these
  tests, each closure goes through a `@[noinline]` function that takes it as a parameter.
- Lean turns a constructor with too few arguments into a lambda, so no test has one.
- The chain of 100,000 composed functions runs at `-O2` only. Its 100,000 nested calls are not
  tail calls, in Lean or in Vx. At `-O0`, each frame is larger, and they overflow the 8 MB stack
  of macOS. With `ulimit -s 65520`, the `-O0` program prints the same as Lean's.
- The tests of reference counts check how many cells of `Shared` the Vx program allocates, with
  a `-- vxlc-allocations: N` line (`../../diff_runner.py`). A function that takes a cell apart
  and builds a cell of the same constructor and type reuses the old block when no other code
  uses the old value. Then the count shows no new cell. The runner also checks that no cell is
  left at the end of `main`, so a value that vxlc frees later than Lean does shows too.
- Lean's own program allocates more: it boxes each `UInt64` in a list. So the counts are those
  of vxlc only.
