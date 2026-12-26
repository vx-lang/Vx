--===- a_partial_application_of_an_operation_that_lean_writes_in_c.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `UInt64.add 5` is an operation with one of its two arguments. Lean writes `UInt64.add` in C, so
-- it has no Lean code. vxlc makes a function that calls it with both arguments.

@[noinline] def useOp (f : UInt64 → UInt64) (x : UInt64) : UInt64 := f x

def main : IO Unit := do
  IO.println (useOp (UInt64.add 5) 6)
  IO.println (useOp (UInt64.mul 3) 7)
