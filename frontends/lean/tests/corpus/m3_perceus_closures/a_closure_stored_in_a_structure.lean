--===- a_closure_stored_in_a_structure.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A `Counter` holds a closure in its field `step`. `run` reads the field and calls it.

structure Counter where
  step : UInt64 → UInt64
  start : UInt64

@[noinline] def run (c : Counter) : Nat → UInt64
  | 0 => c.start
  | n + 1 => c.step (run c n)

@[noinline] def addStep (k : UInt64) : Counter := { step := (· + k), start := 0 }

def main : IO Unit := do
  IO.println (run { step := (· * 2), start := 1 } 10)
  IO.println (run (addStep 7) 6)
