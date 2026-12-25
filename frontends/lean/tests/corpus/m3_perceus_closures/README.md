# Tests of closures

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
