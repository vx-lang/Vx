--===- functions_that_only_read_a_tree_borrow_it.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 63
-- `size`, `depth` and `rootValue` only read the tree, so they borrow it: they take `&Tree` and
-- add no reference. `right` returns the tree itself for a leaf, so it owns its parameter. For a
-- node, it returns a part of the tree with a new reference, and drops the tree.

inductive Tree where
  | leaf
  | node (left : Tree) (value : UInt64) (right : Tree)
  deriving Inhabited

@[noinline] partial def full (d v : UInt64) : Tree :=
  if d == 0 then .leaf else .node (full (d - 1) (2 * v)) v (full (d - 1) (2 * v + 1))

@[noinline] def size : Tree → UInt64
  | .leaf => 0
  | .node l _ r => size l + 1 + size r

@[noinline] def depth : Tree → UInt64
  | .leaf => 0
  | .node l _ r => max (depth l) (depth r) + 1

@[noinline] def right : Tree → Tree
  | .leaf => .leaf
  | .node _ _ r => r

@[noinline] def rootValue : Tree → UInt64
  | .leaf => 0
  | .node _ v _ => v

def main : IO Unit := do
  let t := full 6 1
  IO.println (size t)
  IO.println (depth t)
  IO.println (rootValue (right t))
  IO.println (size t + depth t)
