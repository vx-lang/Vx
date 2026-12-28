--===- find_in_a_list_and_return_an_option.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `find?` returns an `Option`. `firstAbove` and `firstEven` use it at two element types.

@[noinline] def firstAbove (n : UInt64) : List UInt64 → Option UInt64
  | [] => none
  | x :: xs => if x > n then some x else firstAbove n xs

@[noinline] def firstEven : List Nat → Option Nat
  | [] => none
  | x :: xs => if x % 2 == 0 then some x else firstEven xs

@[noinline] def orZero {α : Type} [OfNat α 0] : Option α → α
  | some x => x
  | none => 0

def main : IO Unit := do
  IO.println (orZero (firstAbove 4 [1, 5, 9]))
  IO.println (orZero (firstAbove 10 [1, 5, 9]))
  IO.println (orZero (firstEven [3, 5, 100000000000000000000, 8]))
  IO.println (orZero (firstEven [3, 5]))
