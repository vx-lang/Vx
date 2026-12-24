--===- list_map_on_a_list_with_two_references_copies_it.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 2000
-- `main` uses `xs` again after `List.map`, so `List.map` cannot change the cells of `xs`. It
-- copies each cell, and `xs` keeps its values. The reverse inside `List.map` reuses the cells
-- of the copy.

@[noinline] partial def build (n : UInt64) (acc : List UInt64) : List UInt64 :=
  if n == 0 then acc else build (n - 1) (n :: acc)

@[noinline] def sum : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => sum xs (acc + x)

@[noinline] def addOne (xs : List UInt64) : List UInt64 := xs.map (fun x => x + 1)

def main : IO Unit := do
  let xs := build 1000 []
  let ys := addOne xs
  IO.println (sum ys 0)
  IO.println (sum xs 0)
