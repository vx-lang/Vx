# `lean_core`

The runtime of the Lean frontend, in safe Vx. `vxlc` compiles it with `--no-trusted-code`, so it
cannot hold `unsafe` code. The steps of #4505 write it.

- `prim.vx`: division, remainder and shifts on Lean's fixed-width integers, with Lean's answers
  where Vx would stop the program. Each function has the name of the C function in Lean's
  `lean.h` that it replaces, such as `lean_uint64_div`.
- `slice_buf.vx`: `SliceBuf<T>`, the buffer of a Lean array, in a `Shared`. It copies the buffer
  before a change when other arrays share it, and reads an element without a bounds check for an
  index that Lean proved in range.

Later steps add `Nat` and `Int` of any size, arrays, strings, IO and tasks.
`frontends/lean/tests/runtime_runner.py` runs the tests in `../tests/`.
