--===- an_interpreter_over_a_universe_of_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Code.denote c` is the type that the code `c` names. The type of the second argument of
-- `weight` depends on its first argument, so that argument is a `DynVal`.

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

def main : IO Unit := do
  IO.println (weight (.pair .num (.pair .flag .num)) ((5 : UInt64), (true, (7 : UInt64))))
  IO.println (weight .flag false)
