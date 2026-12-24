--===- enum_with_fields.lean - Vx Lean frontend ----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Constructors with fields become Vx enum variants with values. A function builds one from its
-- arguments, and another matches on it.

inductive Shape where
  | circle (r : Float)
  | rect (w h : Float)
  | dot

@[noinline] def area (s : Shape) : UInt64 := (match s with
  | .circle r => 3.0 * r * r
  | .rect w h => w * h
  | .dot => 0.0).toBits

@[noinline] def pick (n : UInt8) (a : Float) : Shape :=
  if n == 0 then .circle a else if n == 1 then .rect a (a + 1.0) else .dot

inductive Reading where
  | ok (value : UInt32) (scale : UInt8)
  | missing (code : UInt16)

@[noinline] def value (r : Reading) : UInt32 := match r with
  | .ok v s => v * s.toUInt32
  | .missing c => c.toUInt32 + 1000000

def main : IO Unit := do
  IO.println (area (pick 0 2.0))
  IO.println (area (pick 1 2.0))
  IO.println (area (pick 2 2.0))
  IO.println (value (.ok 4000000000 3))
  IO.println (value (.missing 7))
