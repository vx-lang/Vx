--===- an_option_inside_an_option.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Option (Option UInt64)` has three kinds of value: `none`, `some none` and `some (some n)`.
-- `join` turns it into an `Option UInt64`.

@[noinline] def join {α : Type} : Option (Option α) → Option α
  | some (some x) => some x
  | _ => none

@[noinline] def kind : Option (Option UInt64) → UInt64
  | none => 0
  | some none => 1
  | some (some n) => 10 + n

@[noinline] def get (o : Option UInt64) : UInt64 :=
  match o with
  | some n => n
  | none => 77

def main : IO Unit := do
  IO.println (kind none)
  IO.println (kind (some none))
  IO.println (kind (some (some 5)))
  IO.println (get (join (some (some 5))))
  IO.println (get (join (some none : Option (Option UInt64))))
