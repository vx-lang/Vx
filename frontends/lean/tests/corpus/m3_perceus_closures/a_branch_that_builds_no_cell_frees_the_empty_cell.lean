--===- a_branch_that_builds_no_cell_frees_the_empty_cell.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 1000
-- `keepBig` takes each cell apart. The branch that keeps the element reuses the cell, and the
-- branch that skips it frees the empty block. At the end of `main`, no cell is left.

@[noinline] partial def build (n : UInt64) (acc : List UInt64) : List UInt64 :=
  if n == 0 then acc else build (n - 1) (n :: acc)

@[noinline] def sum : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => sum xs (acc + x)

@[noinline] def keepBig : List UInt64 → List UInt64
  | [] => []
  | x :: xs => if x > 500 then x :: keepBig xs else keepBig xs

def main : IO Unit := do
  IO.println (sum (keepBig (build 1000 [])) 0)
