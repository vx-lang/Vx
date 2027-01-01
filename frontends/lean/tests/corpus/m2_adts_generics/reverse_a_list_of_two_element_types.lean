--===- reverse_a_list_of_two_element_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- One polymorphic function, `rev`, on a list of `UInt64` and on a list of `Bool`. vxlc makes a
-- copy of `rev` for each element type, and an enum for each list type. A list is recursive, so
-- each `cons` holds its fields on the heap.

inductive MyList (α : Type) where
  | nil
  | cons (head : α) (tail : MyList α)

@[noinline] def revOnto {α : Type} : MyList α → MyList α → MyList α
  | .nil, acc => acc
  | .cons x xs, acc => revOnto xs (.cons x acc)

@[noinline] def rev {α : Type} (xs : MyList α) : MyList α := revOnto xs .nil

@[noinline] def upTo : Nat → MyList UInt64 → MyList UInt64
  | 0, acc => acc
  | n + 1, acc => upTo n (.cons (n + 1).toUInt64 acc)

-- Reads the digits in order, so a list in the wrong order gives another number.
@[noinline] def digits : MyList UInt64 → UInt64 → UInt64
  | .nil, acc => acc
  | .cons x xs, acc => digits xs (acc * 10 + x)

@[noinline] def bits : MyList Bool → UInt64 → UInt64
  | .nil, acc => acc
  | .cons b bs, acc => bits bs (acc * 2 + (if b then 1 else 0))

def main : IO Unit := do
  IO.println (digits (upTo 5 .nil) 0)
  IO.println (digits (rev (upTo 5 .nil)) 0)
  IO.println (bits (.cons true (.cons false (.cons false .nil))) 0)
  IO.println (bits (rev (.cons true (.cons false (.cons false .nil)))) 0)
