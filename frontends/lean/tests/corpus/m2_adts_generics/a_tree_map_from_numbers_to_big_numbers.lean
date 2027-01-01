--===- a_tree_map_from_numbers_to_big_numbers.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A search tree that maps a `UInt64` key to a `Nat` value. `insert` replaces the value of a key
-- that is already there, and `lookup` returns an `Option Nat`.

inductive Map where
  | leaf
  | node (l : Map) (k : UInt64) (v : Nat) (r : Map)

@[noinline] def insert (m : Map) (k : UInt64) (v : Nat) : Map :=
  match m with
  | .leaf => .node .leaf k v .leaf
  | .node l k' v' r =>
    if k < k' then .node (insert l k v) k' v' r
    else if k' < k then .node l k' v' (insert r k v)
    else .node l k v r

@[noinline] def lookup (m : Map) (k : UInt64) : Option Nat :=
  match m with
  | .leaf => none
  | .node l k' v r => if k < k' then lookup l k else if k' < k then lookup r k else some v

@[noinline] def valueOr (o : Option Nat) : Nat :=
  match o with
  | some v => v
  | none => 0

def main : IO Unit := do
  let m := insert (insert (insert .leaf 5 100000000000000000000) 2 7) 9 3
  let m := insert m 2 8
  IO.println (valueOr (lookup m 5))
  IO.println (valueOr (lookup m 2))
  IO.println (valueOr (lookup m 4))
