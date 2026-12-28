--===- insert_into_a_red_black_tree.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Insertion into a red-black tree with `UInt64` keys. The tree is recursive, so each `node`
-- holds its fields on the heap. `balance` rebuilds nodes from the fields of other nodes. The
-- keys come out in order, and the depth shows that the tree stays balanced.

inductive Color where
  | red
  | black

inductive Tree where
  | leaf
  | node (c : Color) (l : Tree) (k : UInt64) (r : Tree)

@[noinline] def balance : Color → Tree → UInt64 → Tree → Tree
  | .black, .node .red (.node .red a x b) y c, z, d
  | .black, .node .red a x (.node .red b y c), z, d
  | .black, a, x, .node .red (.node .red b y c) z d
  | .black, a, x, .node .red b y (.node .red c z d) =>
    .node .red (.node .black a x b) y (.node .black c z d)
  | c, l, k, r => .node c l k r

@[noinline] def ins (t : Tree) (k : UInt64) : Tree :=
  match t with
  | .leaf => .node .red .leaf k .leaf
  | .node c l x r =>
    if k < x then balance c (ins l k) x r
    else if x < k then balance c l x (ins r k)
    else t

@[noinline] def insert (t : Tree) (k : UInt64) : Tree :=
  match ins t k with
  | .node _ l x r => .node .black l x r
  | .leaf => .leaf

@[noinline] def insertAll : Nat → UInt64 → Tree → Tree
  | 0, _, t => t
  | n + 1, k, t => insertAll n ((k * 7 + 3) % 1000) (insert t k)

@[noinline] def size : Tree → UInt64
  | .leaf => 0
  | .node _ l _ r => size l + 1 + size r

@[noinline] def depth : Tree → UInt64
  | .leaf => 0
  | .node _ l _ r => 1 + max (depth l) (depth r)

-- The keys in order, folded into one number. Keys out of order give another number.
@[noinline] def fold : Tree → UInt64 → UInt64
  | .leaf, acc => acc
  | .node _ l k r, acc => fold r (fold l acc * 31 + k)

def main : IO Unit := do
  let t := insertAll 200 1 .leaf
  IO.println (size t)
  IO.println (depth t)
  IO.println (fold t 0)
  IO.println (size (insert t 5))
