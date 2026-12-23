--===- a_leftist_heap.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A leftist heap of `UInt64`. `merge` keeps the smallest value at the root, so `popAll` returns the
-- values in order.

inductive Heap where
  | empty
  | node (rank : UInt64) (x : UInt64) (l r : Heap)

@[noinline] def rank : Heap → UInt64
  | .empty => 0
  | .node r _ _ _ => r

@[noinline] def mk (x : UInt64) (a b : Heap) : Heap :=
  if rank a ≥ rank b then .node (rank b + 1) x a b else .node (rank a + 1) x b a

@[noinline] def merge (fuel : Nat) (a b : Heap) : Heap :=
  match fuel, a, b with
  | 0, a, _ => a
  | _, .empty, b => b
  | _, a, .empty => a
  | fuel + 1, .node _ x l r, .node _ y l' r' =>
    if x ≤ y then mk x l (merge fuel r (.node 0 y l' r')) else mk y l' (merge fuel (.node 0 x l r) r')

@[noinline] def popAll : Nat → Heap → UInt64 → UInt64
  | 0, _, acc => acc
  | _, .empty, acc => acc
  | k + 1, .node _ x l r, acc => popAll k (merge 100 l r) (acc * 10 + x)

@[noinline] def ofList : List UInt64 → Heap → Heap
  | [], h => h
  | x :: xs, h => ofList xs (merge 100 (.node 1 x .empty .empty) h)

def main : IO Unit := do
  IO.println (popAll 20 (ofList [5, 2, 8, 1, 9, 3] .empty) 0)
