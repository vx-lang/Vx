--===- float32.lean - Vx Lean frontend -------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Float32 arithmetic and literals, and conversions between Float32 and Float.

@[noinline] def mul (a b : Float32) : UInt32 := (a * b).toBits
@[noinline] def third (a : Float32) : UInt32 := (a / 3.0).toBits
@[noinline] def toByte (a : Float32) : UInt8 := a.toUInt8
@[noinline] def narrow (a : Float) : UInt32 := a.toFloat32.toBits
@[noinline] def widen (a : Float32) : UInt64 := a.toFloat.toBits
@[noinline] def lt (a b : Float32) : Bool := a < b

def main : IO Unit := do
  IO.println (mul 0.1 0.2)
  IO.println (third 1.0)
  IO.println (toByte 300.0)
  IO.println (toByte 12.75)
  IO.println (narrow 0.1)
  IO.println (narrow 1e300)
  IO.println (widen 0.1)
  IO.println (lt 1.5 2.5)
