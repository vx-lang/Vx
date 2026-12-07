# `lean_trusted`

The only Vx package of the Lean frontend that may hold `unsafe` code: the reference-counted
`Shared<T>`, its allocation token, and the buffer of arrays. #4510 writes it. Section 5.2 of
`docs/discussions/lean_4_to_vx_transpiler_full_discussion_and_master_plan.md` describes it.
