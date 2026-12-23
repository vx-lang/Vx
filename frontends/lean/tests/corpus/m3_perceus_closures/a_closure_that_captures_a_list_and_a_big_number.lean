--===- a_closure_that_captures_a_list_and_a_big_number.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `addAll xs` is a closure that holds the list `xs`, and `addBig n` one that holds a `Nat` above
-- 2^64. Both live on the heap. `twice` calls each closure two times, so each call must leave the
-- captured value as it was.

@[noinline] def addAll (xs : List Nat) (k : Nat) : Nat := xs.foldl (· + ·) k

@[noinline] def addBig (n : Nat) (k : Nat) : Nat := n + k

@[noinline] def twice (f : Nat → Nat) (x : Nat) : Nat := f (f x)

def main : IO Unit := do
  IO.println (twice (addAll [1, 2, 3]) 100)
  IO.println (twice (addBig (2 ^ 70)) 5)
