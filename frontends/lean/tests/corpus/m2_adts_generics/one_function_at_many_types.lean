--===- one_function_at_many_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `pick` and `dup` have type parameters. `main` calls them at `UInt64`, `Bool`, `Nat`, a pair and a
-- list, so vxlc makes one copy for each of the five types.

@[noinline] def pick {α : Type} (b : Bool) (x y : α) : α := if b then x else y

@[noinline] def dup {α : Type} (x : α) : α × α := (x, x)

@[noinline] def len {α : Type} : List α → UInt64
  | [] => 0
  | _ :: xs => 1 + len xs

def main : IO Unit := do
  IO.println (pick true (1 : UInt64) 2)
  IO.println (pick false true false)
  IO.println (pick false (1 : Nat) 100000000000000000000)
  IO.println (pick true (dup (3 : UInt64)) (4, 5)).2
  IO.println (len (pick false [1, 2] ([3, 4, 5] : List UInt64)))
