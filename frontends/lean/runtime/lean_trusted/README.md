# `lean_trusted`

The only Vx package of the Lean frontend that may hold `unsafe` code. Section 5.2 of
`docs/discussions/lean_4_to_vx_transpiler_full_discussion_and_master_plan.md` describes it.

- `shared.vx`: `Shared<T>`, a value on the heap with an atomic count of its owners, as a Lean
  object is. `Unique<T>` is its value when the count is 1, so that the caller can change it in
  place.

`frontends/lean/tests/runtime_runner.py` runs the tests in `../tests/`.
