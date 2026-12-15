--===- nested_join_points.lean - Vx Lean frontend --------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Nested `if`s where several branches continue with the same code. Some branches return early.

@[noinline] def classify (a b : UInt8) : UInt8 :=
  let x := if a < b then
      if a == 0 then 100 else a
    else
      if b == 0 then 200 else b
  let y := if x > 50 then x - 50 else x + 50
  if y == 0 then 1 else y

@[noinline] def logic (a b : Bool) : Bool := a && !b || (a != b)

def main : IO Unit := do
  IO.println (classify 0 5)
  IO.println (classify 3 5)
  IO.println (classify 9 0)
  IO.println (classify 9 7)
  IO.println (classify 0 50)
  IO.println (logic true false)
  IO.println (logic false true)
  IO.println (logic true true)
  IO.println (logic false false)
