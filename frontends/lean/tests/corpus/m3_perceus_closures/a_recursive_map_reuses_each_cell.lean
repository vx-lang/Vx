--===- a_recursive_map_reuses_each_cell.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 10000
-- `incr` is not a loop: it builds the new cell after the recursive call returns. vxlc moves the
-- fields out of the old cell before the call. So the tail has one owner during the call, and
-- every cell of the list is reused, not only the first one.

@[noinline] partial def build (n : UInt64) (acc : List UInt64) : List UInt64 :=
  if n == 0 then acc else build (n - 1) (n :: acc)

@[noinline] def sum : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => sum xs (acc + x)

@[noinline] def incr : List UInt64 → List UInt64
  | [] => []
  | x :: xs => (x + 1) :: incr xs

def main : IO Unit := do
  IO.println (sum (incr (build 10000 [])) 0)
