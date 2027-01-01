--===- merge_sort_a_list.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Merge sort of a list of `UInt64`. `split` deals the values into two lists, and `merge` joins
-- two sorted lists. `fuel` bounds the recursion, so that Lean accepts the definition.

@[noinline] def split : List UInt64 → List UInt64 × List UInt64
  | [] => ([], [])
  | [x] => ([x], [])
  | x :: y :: rest => let (a, b) := split rest; (x :: a, y :: b)

@[noinline] def merge : List UInt64 → List UInt64 → List UInt64
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => if x ≤ y then x :: merge xs (y :: ys) else y :: merge (x :: xs) ys

@[noinline] def msort (fuel : Nat) (xs : List UInt64) : List UInt64 :=
  match fuel, xs with
  | 0, xs => xs
  | _, [] => []
  | _, [x] => [x]
  | fuel + 1, xs => let (a, b) := split xs; merge (msort fuel a) (msort fuel b)

@[noinline] def sorted : List UInt64 → Bool
  | x :: y :: rest => x ≤ y && sorted (y :: rest)
  | _ => true

@[noinline] def total : List UInt64 → UInt64
  | [] => 0
  | x :: xs => x + total xs

def main : IO Unit := do
  let xs : List UInt64 := [9, 3, 7, 1, 8, 2, 6, 4, 5, 0]
  IO.println (sorted xs)
  IO.println (sorted (msort 20 xs))
  IO.println (total (msort 20 xs))
