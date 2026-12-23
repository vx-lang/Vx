--===- two_types_with_a_type_parameter_that_hold_each_other.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Tree α` holds a `Forest α`, and `Forest α` holds trees. The program uses both at `UInt64` and
-- at `Bool`, so vxlc makes two copies of each type and each function.

mutual
inductive Tree (α : Type) where
  | node (x : α) (kids : Forest α)
inductive Forest (α : Type) where
  | nil
  | cons (t : Tree α) (rest : Forest α)
end

mutual
@[noinline] def countTree {α : Type} : Tree α → Nat
  | .node _ kids => 1 + countForest kids
@[noinline] def countForest {α : Type} : Forest α → Nat
  | .nil => 0
  | .cons t rest => countTree t + countForest rest
end

@[noinline] def rootOf {α : Type} : Tree α → α
  | .node x _ => x

def main : IO Unit := do
  let a : Tree UInt64 := .node 7 (.cons (.node 1 .nil) (.cons (.node 2 .nil) .nil))
  let b : Tree Bool := .node true (.cons (.node false .nil) .nil)
  IO.println (countTree a)
  IO.println (countTree b)
  IO.println (rootOf a)
  IO.println (rootOf b)
