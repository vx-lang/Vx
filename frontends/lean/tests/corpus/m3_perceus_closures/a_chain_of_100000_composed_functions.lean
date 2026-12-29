--===- a_chain_of_100000_composed_functions.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `compose f g` is a closure that holds two closures of its own type. `build` composes 100,000 of
-- them into one chain, so the closure enum must hold its values on the heap.

@[noinline] def compose (f g : UInt64 → UInt64) : UInt64 → UInt64 := fun x => f (g x)

@[noinline] def build : Nat → (UInt64 → UInt64) → (UInt64 → UInt64)
  | 0, f => f
  | n + 1, f => build n (compose (· + 1) f)

def main : IO Unit := do
  IO.println ((build 100000 id) 0)
  IO.println ((build 3 (· * 2)) 10)
