--===- a_tree_with_a_type_parameter_at_two_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Tree α` holds a value of `α` in each node. The program uses it at `UInt64` and at `Nat`, so
-- vxlc makes two enums and two copies of `size` and `mirror`.

inductive Tree (α : Type) where
  | leaf
  | node (l : Tree α) (x : α) (r : Tree α)

@[noinline] def size {α : Type} : Tree α → Nat
  | .leaf => 0
  | .node l _ r => size l + 1 + size r

@[noinline] def mirror {α : Type} : Tree α → Tree α
  | .leaf => .leaf
  | .node l x r => .node (mirror r) x (mirror l)

@[noinline] def leftmost {α : Type} (d : α) : Tree α → α
  | .leaf => d
  | .node .leaf x _ => x
  | .node l _ _ => leftmost d l

def main : IO Unit := do
  let a : Tree UInt64 := .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)
  let b : Tree Nat := .node .leaf 100000000000000000000 (.node .leaf 7 .leaf)
  IO.println (size a)
  IO.println (size b)
  IO.println (leftmost 0 (mirror a))
  IO.println (leftmost 0 (mirror b))
