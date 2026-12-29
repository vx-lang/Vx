--===- insert_into_a_binary_search_tree.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A binary search tree of `UInt64`. `insert` keeps the order, and `member` and `sum` read it.

inductive Tree where
  | leaf
  | node (l : Tree) (key : UInt64) (r : Tree)

@[noinline] def insert (t : Tree) (k : UInt64) : Tree :=
  match t with
  | .leaf => .node .leaf k .leaf
  | .node l x r => if k < x then .node (insert l k) x r else if x < k then .node l x (insert r k) else t

@[noinline] def member (t : Tree) (k : UInt64) : Bool :=
  match t with
  | .leaf => false
  | .node l x r => if k < x then member l k else if x < k then member r k else true

@[noinline] def sum : Tree → UInt64
  | .leaf => 0
  | .node l x r => sum l + x + sum r

@[noinline] def fromList : List UInt64 → Tree → Tree
  | [], t => t
  | x :: xs, t => fromList xs (insert t x)

def main : IO Unit := do
  let t := fromList [5, 3, 8, 1, 4, 7, 9, 3, 5] .leaf
  IO.println (sum t)
  IO.println (member t 4)
  IO.println (member t 6)
