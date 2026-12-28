--===- a_list_of_values_of_a_universe_of_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Each element of the list holds a code and a value of the type that the code names. vxlc keeps
-- each value as a `DynVal`, and `weight` reads it at the type of its code.

inductive Code where
  | num
  | flag
  | pair (a b : Code)

@[reducible] def Code.denote : Code → Type
  | .num => UInt64
  | .flag => Bool
  | .pair a b => a.denote × b.denote

@[noinline] def weight : (c : Code) → c.denote → UInt64
  | .num, n => n
  | .flag, b => if b then 1 else 0
  | .pair a b, (x, y) => weight a x + weight b y

@[noinline] def total : List ((c : Code) × c.denote) → UInt64
  | [] => 0
  | ⟨c, v⟩ :: rest => weight c v + total rest

def main : IO Unit := do
  let xs : List ((c : Code) × c.denote) :=
    [⟨.num, (4 : UInt64)⟩, ⟨.flag, true⟩, ⟨.pair .num .flag, ((10 : UInt64), false)⟩]
  IO.println (total xs)
