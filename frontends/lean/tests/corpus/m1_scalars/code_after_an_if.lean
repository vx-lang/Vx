--===- code_after_an_if.lean - Vx Lean frontend ----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- An `if` whose value the function uses after it. Lean continues both branches in one join
-- point, which vxlc turns into a helper function.

@[noinline] def afterIf (a : UInt64) : UInt64 :=
  let y := if a > 10 then a - 10 else a + 10
  y * y + a

-- The join point takes two values.
@[noinline] def twoValues (a : UInt32) : UInt32 :=
  let (p, q) := if a % 2 == 0 then (a / 2, 1) else (3 * a + 1, 2)
  p * 10 + q

def main : IO Unit := do
  IO.println (afterIf 4)
  IO.println (afterIf 40)
  IO.println (twoValues 6)
  IO.println (twoValues 7)
