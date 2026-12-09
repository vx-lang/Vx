# `lean_core`

The runtime of the Lean frontend, in safe Vx. `vxlc` compiles it with `--no-trusted-code`, so it
cannot hold `unsafe` code. The steps of #4505 write it.

- `prim.vx`: division, remainder, shifts and float conversions on Lean's fixed-width integers,
  with Lean's answers where Vx would stop the program or give an undefined value. Each function
  has the name of the C function in Lean's `lean.h` that it replaces, such as `lean_uint64_div`.
- `slice_buf.vx`: `SliceBuf<T>`, the buffer of a Lean array, in a `Shared`. It copies the buffer
  before a change when other arrays share it. It checks the bound of every index.

Later steps add `Nat` and `Int` of any size, arrays, strings, IO and tasks.
`frontends/lean/tests/runtime_runner.py` runs the tests in `../tests/`.
