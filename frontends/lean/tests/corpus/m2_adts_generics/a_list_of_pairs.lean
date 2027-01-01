--===- a_list_of_pairs.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A list of `UInt64 × Bool`. `countTrue` and `sumTrue` read both parts of each pair, and `unzip`
-- builds a pair of lists.

@[noinline] def countTrue : List (UInt64 × Bool) → Nat
  | [] => 0
  | (_, b) :: xs => (if b then 1 else 0) + countTrue xs

@[noinline] def sumTrue : List (UInt64 × Bool) → UInt64
  | [] => 0
  | (n, b) :: xs => (if b then n else 0) + sumTrue xs

@[noinline] def unzipPairs {α β : Type} : List (α × β) → List α × List β
  | [] => ([], [])
  | (a, b) :: xs => let r := unzipPairs xs; (a :: r.1, b :: r.2)

@[noinline] def lengthU {α : Type} : List α → UInt64
  | [] => 0
  | _ :: xs => 1 + lengthU xs

def main : IO Unit := do
  let xs : List (UInt64 × Bool) := [(1, true), (2, false), (3, true), (4, true)]
  IO.println (countTrue xs)
  IO.println (sumTrue xs)
  let (a, b) := unzipPairs xs
  IO.println (lengthU a + lengthU b)
