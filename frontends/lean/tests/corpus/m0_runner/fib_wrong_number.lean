--===- fib_wrong_number.lean - Vx Lean frontend ----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-fixture: fib_wrong_number
-- vxlc-expect: differ
-- The same program as fib.lean. The Vx side prints `fib 91` where this program prints `fib 90`,
-- so the runner must report a difference.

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
