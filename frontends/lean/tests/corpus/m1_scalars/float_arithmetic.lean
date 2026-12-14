--===- float_arithmetic.lean - Vx Lean frontend ----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `+`, `-`, `*`, `/`, negation and `Float.sqrt` on Float. The tests print `Float.toBits`, because
-- Lean prints a Float in a format of its own.

@[noinline] def add (a b : Float) : UInt64 := (a + b).toBits
@[noinline] def sub (a b : Float) : UInt64 := (a - b).toBits
@[noinline] def mul (a b : Float) : UInt64 := (a * b).toBits
@[noinline] def div (a b : Float) : UInt64 := (a / b).toBits
@[noinline] def neg (a : Float) : UInt64 := (-a).toBits
@[noinline] def sqrt (a : Float) : UInt64 := a.sqrt.toBits

def main : IO Unit := do
  IO.println (add 0.1 0.2)
  IO.println (sub 1.0 1e-17)
  IO.println (mul 1e308 10.0)
  IO.println (div 1.0 3.0)
  IO.println (div 1.0 0.0)
  IO.println (div (-1.0) 0.0)
  IO.println (neg 0.0)
  IO.println (sqrt 2.0)
