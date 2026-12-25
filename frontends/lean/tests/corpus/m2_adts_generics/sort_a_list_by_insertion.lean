--===- sort_a_list_by_insertion.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Insertion sort of a list of `UInt64`, and of a list of `Nat`. Each sort has its own comparison,
-- so no function value is needed.

@[noinline] def insertU (x : UInt64) : List UInt64 → List UInt64
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertU x ys

@[noinline] def sortU : List UInt64 → List UInt64
  | [] => []
  | x :: xs => insertU x (sortU xs)

@[noinline] def insertN (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertN x ys

@[noinline] def sortN : List Nat → List Nat
  | [] => []
  | x :: xs => insertN x (sortN xs)

@[noinline] def digitsU : List UInt64 → UInt64
  | [] => 0
  | x :: xs => x + 10 * digitsU xs

@[noinline] def digitsN : List Nat → Nat
  | [] => 0
  | x :: xs => x + 10 * digitsN xs

def main : IO Unit := do
  IO.println (digitsU (sortU [3, 1, 4, 1, 5, 9, 2, 6]))
  IO.println (digitsN (sortN [5, 3, 8, 1]))
