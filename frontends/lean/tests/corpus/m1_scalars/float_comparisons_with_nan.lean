--===- float_comparisons_with_nan.lean - Vx Lean frontend ------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Comparisons with NaN are false, and `0.0 == -0.0` is true. `x != x` is how the test finds a
-- NaN: the bits of a NaN can differ between machines.

@[noinline] def lt (a b : Float) : Bool := a < b
@[noinline] def le (a b : Float) : Bool := a ≤ b
@[noinline] def eq (a b : Float) : Bool := a == b
@[noinline] def isNan (a : Float) : Bool := a != a
@[noinline] def nan (a : Float) : Float := a / a

def main : IO Unit := do
  IO.println (lt (nan 0.0) 1.0)
  IO.println (le (nan 0.0) (nan 0.0))
  IO.println (eq (nan 0.0) (nan 0.0))
  IO.println (isNan (nan 0.0))
  IO.println (isNan 1.5)
  IO.println (eq 0.0 (-0.0))
  IO.println (lt (-0.0) 0.0)
  IO.println (le 1.0 1.0)
