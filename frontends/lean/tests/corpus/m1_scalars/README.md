# Tests of integers, floats, `Bool`, structures and enums

Each test is a Lean program. `../../diff_runner.py` builds it with Lean's C backend and with
`vxlc`, runs both programs, and compares what they print.

- Each function that a test checks is `@[noinline]`. Without it, Lean can copy a small function
  into `main` and compute its answer while it compiles. Then the Vx program only prints a number,
  and the test checks nothing.
- `main` only calls the functions with literal arguments and prints the results with
  `IO.println`. vxlc can print a number or a `Bool` only, so a test prints `Float.toBits` of a
  float.
