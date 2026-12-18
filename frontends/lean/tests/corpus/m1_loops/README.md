# Tests of tail calls and loops

Lean writes a loop as a tail call: a call that is the last thing a function does. Vx does not
guarantee that a tail call reuses the stack frame. So `vxlc` turns tail calls into Vx loops.

- A test of a long loop runs 10^7 steps. Without the Vx loop, each step uses a stack frame, and
  the program overflows the stack.
- Such a test starts with `-- vxlc-opt: 0,2`, so the runner builds the Vx program at -O0 and at
  -O2. At -O2, LLVM can turn a tail call into a jump by itself, and the test would pass without
  the Vx loop.
- Each function that a test checks is `@[noinline]`, as in `../m1_scalars/`.
