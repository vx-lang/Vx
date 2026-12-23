# Tests of `Nat` and `Int` of any size

Each test is a Lean program. `../../diff_runner.py` builds it with Lean's C backend and with
`vxlc`, runs both programs, and compares what they print. `../m1_scalars/README.md` explains why
each function that a test checks is `@[noinline]`.

- The values are on each side of `2^63` and `2^64`. There a value of `lean_core` moves from
  `Small` to `Big`, or back.
- Lean computes a literal expression in `main`, such as `2 ^ 100`, while it compiles. So the Vx
  program gets it as a large literal. A test computes a value at run time in a function, such as
  `natPow`.
- Arrays and strings of milestone M4B (#4515) come later in this folder.
