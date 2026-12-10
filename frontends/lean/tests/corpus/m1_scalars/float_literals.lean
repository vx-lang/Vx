--===- float_literals.lean - Vx Lean frontend ------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean writes a float literal as a decimal number. vxlc computes its bits while it translates, so
-- each literal must give the same bits as in Lean's program.

@[noinline] def bits (a : Float) : UInt64 := a.toBits
@[noinline] def scaled (a : Float) : UInt64 := (a * 0.001 + 123456789.123456789).toBits

def main : IO Unit := do
  IO.println (bits 0.1)
  IO.println (bits 1e300)
  IO.println (bits 5e-324)
  IO.println (bits 2.2250738585072014e-308)
  IO.println (bits 1.7976931348623157e308)
  IO.println (bits (-3.25))
  IO.println (bits 0.0)
  IO.println (scaled 1.0)
