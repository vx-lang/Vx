# Tests of recursive types and functions with type parameters

Each test is a Lean program. `../../diff_runner.py` builds it with Lean's C backend and with
`vxlc`, runs both programs, and compares what they print. The rules of `../m1_scalars/README.md`
apply: each function that a test checks is `@[noinline]`, and `main` prints numbers.

- A function with a type parameter, such as `rev {α}`, gets one Vx copy for each type that the
  program uses. A test that uses it at two types fails if the two copies are one.
- `main` builds some lists from literals. Lean shares one `[]` between lists of different types,
  so these tests also check that each list gets its own `[]`.
- A recursive type holds the fields of a recursive constructor on the heap. A long list overflows
  the stack when the program frees it (see `runtime/lean_trusted/shared.vx`), so the lists here
  are short.
- A value whose type depends on a value, such as `Tuple n`, is a `DynVal`. These tests pass such
  values between functions, and read numbers, pairs and lists from them.
