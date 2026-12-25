--===- a_chain_of_partial_applications_of_one_function.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `digits` takes three arguments. `main` gives it one argument at a time, through functions that
-- Lean does not inline. So each step is a closure that holds one more argument than the last.

@[noinline] def digits (a b c : UInt64) : UInt64 := a * 100 + b * 10 + c

@[noinline] def giveOne (f : UInt64 → UInt64 → UInt64) (b : UInt64) : UInt64 → UInt64 := f b

@[noinline] def giveLast (f : UInt64 → UInt64) (c : UInt64) : UInt64 := f c

def main : IO Unit := do
  let one := digits 1
  let two := giveOne one 2
  IO.println (giveLast two 3)
  IO.println (giveLast (giveOne (digits 4) 5) 6)
  IO.println (giveLast (giveOne one 7) 8)
