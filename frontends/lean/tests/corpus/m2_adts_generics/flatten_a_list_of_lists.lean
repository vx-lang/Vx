--===- flatten_a_list_of_lists.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A list of lists of `UInt64`. `flatten` appends the inner lists, so vxlc needs two list enums:
-- one for `List UInt64` and one for `List (List UInt64)`.

@[noinline] def append {α : Type} : List α → List α → List α
  | [], ys => ys
  | x :: xs, ys => x :: append xs ys

@[noinline] def flatten {α : Type} : List (List α) → List α
  | [] => []
  | xs :: xss => append xs (flatten xss)

@[noinline] def total : List UInt64 → UInt64
  | [] => 0
  | x :: xs => x + total xs

@[noinline] def count {α : Type} : List α → Nat
  | [] => 0
  | _ :: xs => 1 + count xs

def main : IO Unit := do
  let xss : List (List UInt64) := [[1, 2], [], [3], [4, 5, 6]]
  IO.println (total (flatten xss))
  IO.println (count (flatten xss))
  IO.println (count xss)
