# `lean_trusted`

The only Vx package of the Lean frontend that may hold `unsafe` code. Section 5.2 of
`docs/discussions/lean_4_to_vx_transpiler_full_discussion_and_master_plan.md` describes it.

- `shared.vx`: `Shared<T>`, a value on the heap with an atomic count of its owners, as a Lean
  object is. `Unique<T>` is its value when the count is 1, so that the caller can change it in
  place.
- `cell.vx`: `LeanCell<T>`, the cell of a Lean `ST.Ref`. It changes its value through a `&`, and
  never gives a reference to the value. A `LeanCell` cannot go to another task.
- `stderr.vx`: writes the message of a Lean `panic!` to standard error. A Lean function that
  panics has no IO right, so safe Vx cannot write it.

`frontends/lean/tests/runtime_runner.py` runs the tests in `../tests/`.
