--===- fib.lean - Vx Lean frontend -----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-fixture: fib
-- An iterative Fibonacci on UInt64. vxlc does not translate Lean code yet, so the Vx side is the
-- syntax tree `fib` of Vxlc/Fixtures.lean, written by hand. `fib 100` does not fit in a UInt64,
-- so it checks that both programs wrap in the same way.

def fib (n : UInt64) : UInt64 := Id.run do
  let mut a : UInt64 := 0
  let mut b : UInt64 := 1
  for _ in [0:n.toNat] do
    (a, b) := (b, a + b)
  return a

def main : IO UInt32 := do
  IO.println (fib 10)
  IO.println (fib 90)
  IO.println (fib 100)
  IO.eprintln "done"
  return 3
