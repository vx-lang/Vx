--===- a_function_that_returns_a_closure.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `adder` returns a closure of type `UInt64 → UInt64 → UInt64`. Lean gives `adder` all three
-- parameters, so `adder 20` is a closure that needs two more. `callWith` gives both: the first
-- `apply` returns a closure that holds two arguments, and the second calls `adder`.

@[noinline] def adder (a : UInt64) : UInt64 → UInt64 → UInt64 :=
  if a > 10 then fun b c => a + b + c else fun b c => a * b * c

@[noinline] def callWith (f : UInt64 → UInt64 → UInt64) (b c : UInt64) : UInt64 := f b c

def main : IO Unit := do
  IO.println (callWith (adder 20) 1 2)
  IO.println (callWith (adder 2) 3 4)
