--===- a_closure_that_takes_unit.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A closure of type `Unit → UInt64` takes no data. Its `apply` function takes only the closure.

@[noinline] def force (f : Unit → UInt64) : UInt64 := f () + f ()

@[noinline] def later (x : UInt64) : Unit → UInt64 := fun _ => x * x

def main : IO Unit := do
  IO.println (force (later 9))
