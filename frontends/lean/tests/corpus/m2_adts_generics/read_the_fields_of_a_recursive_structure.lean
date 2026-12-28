--===- read_the_fields_of_a_recursive_structure.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Chain` holds itself inside an `Option`, so vxlc makes it an enum with one constructor.
-- `second` reads its fields with `.value` and `.next`. Lean turns each read into a `match`.

structure Chain where
  value : UInt64
  next : Option Chain

@[noinline] def chain : Nat → Chain
  | 0 => { value := 0, next := none }
  | n + 1 => { value := n.toUInt64 + 1, next := some (chain n) }

@[noinline] def sum : Chain → UInt64
  | ⟨v, some n⟩ => v + sum n
  | ⟨v, none⟩ => v

@[noinline] def second (c : Chain) : UInt64 :=
  match c.next with
  | some n => n.value
  | none => 99

def main : IO Unit := do
  IO.println (sum (chain 10))
  IO.println (second (chain 5))
  IO.println (second (chain 0))
