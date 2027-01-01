# `lean_core`

The runtime of the Lean frontend, in safe Vx. `vxlc` compiles it with `--no-trusted-code`, so it
cannot hold `unsafe` code. The steps of #4505 write it.

- `nat.vx` and `int.vx`: Lean's `Nat` and `Int` of any size. A value that fits in a `u64` (for
  `Int`, an `i64`) is `Small`. A larger value is a `std::bigint` number in a `Shared`. Each
  function that Lean writes in C keeps its name in `lean.h`, such as `lean_nat_add`. Lean writes
  `Nat.repr` and `Int.repr` in Lean, so `nat_repr` and `int_repr` are the Vx functions that
  vxlc calls for them, like an `[implemented_by]` target. `nat_of_decimal` makes a `Nat` from a
  decimal `String`. vxlc builds a literal that does not fit in a `u64` from 64-bit parts.
- `prim.vx`: division, remainder, shifts and float conversions on Lean's fixed-width integers,
  with Lean's answers where Vx would stop the program or give an undefined value. Each function
  has the name of the C function in Lean's `lean.h` that it replaces, such as `lean_uint64_div`.
- `slice_buf.vx`: `SliceBuf<T>`, the buffer of a Lean array, in a `Shared`. It copies the buffer
  before a change when other arrays share it. It checks the bound of every index.
- `array.vx`: `CowArray<T>`, Lean's `Array`, on a `SliceBuf<T>`. A change copies the buffer only
  when other arrays share it. `a[i]!` and `a.set! i v` out of range print Lean's message and go
  on. An index that Lean proved in range is still checked, and a wrong one stops the program.
- `sarray.vx`: Lean's `ByteArray` and `FloatArray`, as a `CowArray<u8>` and a `CowArray<f64>`.
  `get!` and `set!` out of range print nothing, as in Lean. `lean_hash_bytes` is Lean's hash of
  bytes.
- `panic.vx`: Lean's `panic!`. It prints the message to standard error and gives the default
  value. The program goes on.

Later steps add strings, IO and tasks.
`frontends/lean/tests/runtime_runner.py` runs the tests in `../tests/`.
