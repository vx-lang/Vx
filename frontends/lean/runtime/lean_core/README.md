# `lean_core`

The runtime of the Lean frontend, in safe Vx: Lean's rules for division and shifts, `Nat` and
`Int` of any size, arrays, strings, IO and tasks. `vxlc` compiles it with `--no-trusted-code`,
so it cannot hold `unsafe` code. The steps of #4505 write it.
