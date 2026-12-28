--===- a_structure_that_holds_a_list.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Bag α` holds a list of `α` and its length. It is not recursive, so it stays a struct. Lean
-- shares one empty bag between a `Bag UInt64` and a `Bag Bool`, so vxlc gives each its own.

structure Bag (α : Type) where
  items : List α
  count : Nat

@[noinline] def add {α : Type} (b : Bag α) (x : α) : Bag α := { items := x :: b.items, count := b.count + 1 }

@[noinline] def sumBag : List UInt64 → UInt64
  | [] => 0
  | x :: xs => x + sumBag xs

@[noinline] def anyTrue : List Bool → Bool
  | [] => false
  | b :: bs => b || anyTrue bs

def main : IO Unit := do
  let a := add (add (add ({ items := [], count := 0 } : Bag UInt64) 4) 5) 6
  let b := add (add ({ items := [], count := 0 } : Bag Bool) false) false
  IO.println a.count
  IO.println (sumBag a.items)
  IO.println b.count
  IO.println (anyTrue b.items)
