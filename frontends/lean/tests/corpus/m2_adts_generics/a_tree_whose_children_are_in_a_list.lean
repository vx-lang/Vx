--===- a_tree_whose_children_are_in_a_list.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A rose tree: each node holds a number and a list of children. `Rose` and `List Rose` hold each
-- other, so both are recursive.

inductive Rose where
  | node (n : UInt64) (kids : List Rose)

mutual
@[noinline] def sumRose : Rose → UInt64
  | .node n kids => n + sumKids kids
@[noinline] def sumKids : List Rose → UInt64
  | [] => 0
  | k :: ks => sumRose k + sumKids ks
end

mutual
@[noinline] def depth : Rose → Nat
  | .node _ kids => 1 + depthKids kids
@[noinline] def depthKids : List Rose → Nat
  | [] => 0
  | k :: ks => max (depth k) (depthKids ks)
end

def main : IO Unit := do
  let t := Rose.node 1 [.node 2 [], .node 3 [.node 4 [], .node 5 [.node 6 []]]]
  IO.println (sumRose t)
  IO.println (depth t)
