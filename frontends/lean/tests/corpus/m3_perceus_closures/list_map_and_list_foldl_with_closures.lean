--===- list_map_and_list_foldl_with_closures.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `mapAll` and `foldAll` get their closure as a parameter, so Lean's copy of `List.map` and of
-- `List.foldl` calls a closure for each element.

@[noinline] def mapAll (f : UInt64 → UInt64) (xs : List UInt64) : List UInt64 := xs.map f

@[noinline] def foldAll (f : UInt64 → UInt64 → UInt64) (xs : List UInt64) : UInt64 :=
  xs.foldl f 0

@[noinline] def weigh (w acc x : UInt64) : UInt64 := acc * w + x

def main : IO Unit := do
  let xs : List UInt64 := [1, 2, 3, 4]
  IO.println (foldAll (· + ·) (mapAll (· * 3) xs))
  IO.println (foldAll (weigh 10) (mapAll (· + 1) xs))
  IO.println (foldAll (weigh 2) [])
