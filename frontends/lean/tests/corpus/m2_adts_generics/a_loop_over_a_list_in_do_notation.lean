--===- a_loop_over_a_list_in_do_notation.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Id.run do` with a `for` loop over a list and a mutable sum. Lean turns the loop into a function
-- of its own, which vxlc translates like any other.

@[noinline] def sumAbove (k : UInt64) (xs : List UInt64) : UInt64 := Id.run do
  let mut s := 0
  for x in xs do
    if x > k then s := s + x
  return s

def main : IO Unit := do
  IO.println (sumAbove 2 [1, 2, 3, 4, 5])
  IO.println (sumAbove 9 [1, 2, 3])
