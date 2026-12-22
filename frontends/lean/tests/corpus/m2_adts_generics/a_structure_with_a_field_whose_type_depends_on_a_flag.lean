--===- a_structure_with_a_field_whose_type_depends_on_a_flag.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- In `Cell`, the type of `value` depends on the field `isNum`: a `UInt64` or a `Bool`. So `value`
-- is a `DynVal`, and `read` takes the right type out of it.

@[reducible] def Payload : Bool → Type
  | true => UInt64
  | false => Bool

structure Cell where
  isNum : Bool
  value : Payload isNum

@[noinline] def read (c : Cell) : UInt64 :=
  match c with
  | ⟨true, n⟩ => n
  | ⟨false, b⟩ => if b then 1 else 0

@[noinline] def mkNum (n : UInt64) : Cell := ⟨true, n⟩

@[noinline] def mkFlag (b : Bool) : Cell := ⟨false, b⟩

@[noinline] def sumCells : List Cell → UInt64
  | [] => 0
  | c :: cs => read c + sumCells cs

def main : IO Unit := do
  IO.println (sumCells [mkNum 5, mkFlag true, mkNum 7, mkFlag false])
