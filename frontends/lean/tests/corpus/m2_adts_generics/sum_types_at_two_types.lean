--===- sum_types_at_two_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Sum α β` holds one of two values. The program uses `UInt64 ⊕ Bool` and `Nat ⊕ UInt64`, and a
-- function with type parameters that swaps the sides.

@[noinline] def swapSum {α β : Type} : α ⊕ β → β ⊕ α
  | .inl a => .inr a
  | .inr b => .inl b

@[noinline] def value1 : Bool ⊕ UInt64 → UInt64
  | .inl b => if b then 1 else 0
  | .inr n => n

@[noinline] def value2 : UInt64 ⊕ Nat → Nat
  | .inl n => n.toNat
  | .inr n => n

def main : IO Unit := do
  IO.println (value1 (swapSum (.inl 42 : UInt64 ⊕ Bool)))
  IO.println (value1 (swapSum (.inr true : UInt64 ⊕ Bool)))
  IO.println (value2 (swapSum (.inl 100000000000000000000 : Nat ⊕ UInt64)))
  IO.println (value2 (swapSum (.inr 5 : Nat ⊕ UInt64)))
