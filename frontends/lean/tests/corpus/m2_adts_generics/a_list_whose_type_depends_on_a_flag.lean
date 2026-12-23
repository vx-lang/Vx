--===- a_list_whose_type_depends_on_a_flag.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Shape true` is a list and `Shape false` is a number, so a value of `Shape b` is a `DynVal`.
-- vxlc converts the list of `make true` into a list of `DynVal`s, and `size` converts it back.

@[reducible] def Shape : Bool → Type
  | true => List UInt64
  | false => UInt64

@[noinline] def sumList : List UInt64 → UInt64
  | [] => 0
  | x :: xs => x + sumList xs

@[noinline] def make : (b : Bool) → Shape b
  | true => [1, 2, 3, 4]
  | false => (7 : UInt64)

@[noinline] def size : (b : Bool) → Shape b → UInt64
  | true, l => sumList l
  | false, n => n

def main : IO Unit := do
  IO.println (size true (make true))
  IO.println (size false (make false))
