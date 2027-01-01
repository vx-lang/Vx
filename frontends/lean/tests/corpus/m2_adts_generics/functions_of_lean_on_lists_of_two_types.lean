--===- functions_of_lean_on_lists_of_two_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Functions of Lean's library on `List UInt64` and `List Bool`: `drop`, `getLast?`, `head?` and
-- `isEmpty`. vxlc makes a copy of each one for each element type.

@[noinline] def sumU : List UInt64 → UInt64
  | [] => 0
  | x :: xs => x + sumU xs

@[noinline] def trues : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + trues bs

@[noinline] def lastOr (d : UInt64) (xs : List UInt64) : UInt64 := (xs.getLast?).getD d

@[noinline] def firstOr (d : Bool) (xs : List Bool) : Bool := (xs.head?).getD d

def main : IO Unit := do
  let us : List UInt64 := [1, 2, 3, 4, 5, 6]
  let bs : List Bool := [true, false, true, true]
  IO.println (sumU (us.drop 4))
  IO.println (trues (bs.drop 1))
  IO.println (lastOr 0 us)
  IO.println (firstOr false bs)
  IO.println (us.isEmpty)
