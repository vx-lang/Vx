--===- list_map_on_a_list_with_one_reference_allocates_no_new_cells.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 100000
-- Lean runs `List.map` as `List.mapTR`: a loop that takes each cell apart and builds a new one,
-- then a reverse. No other code uses the list, so vxlc puts each new cell in the old cell's
-- block. The program allocates only the 100,000 cells of `build`.

@[noinline] partial def build (n : UInt64) (acc : List UInt64) : List UInt64 :=
  if n == 0 then acc else build (n - 1) (n :: acc)

@[noinline] def sum : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => sum xs (acc + x)

@[noinline] def addOne (xs : List UInt64) : List UInt64 := xs.map (fun x => x + 1)

def main : IO Unit := do
  IO.println (sum (addOne (build 100000 [])) 0)
