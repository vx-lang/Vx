--===- nested_structures.lean - Vx Lean frontend ---------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A structure with fields that are structures, and a structure with a Float and a Bool.

structure Point where
  x : UInt64
  y : UInt64

structure Rect where
  low : Point
  high : Point

structure Sample where
  weight : Float
  valid : Bool
  id : UInt16

@[noinline] def area (r : Rect) : UInt64 := (r.high.x - r.low.x) * (r.high.y - r.low.y)
@[noinline] def grow (r : Rect) (d : UInt64) : Rect :=
  { r with high := { x := r.high.x + d, y := r.high.y + d } }
@[noinline] def score (s : Sample) : UInt64 := if s.valid then (s.weight * 2.0).toBits else 0

def main : IO Unit := do
  IO.println (area ⟨⟨1, 2⟩, ⟨11, 7⟩⟩)
  IO.println (area (grow ⟨⟨1, 2⟩, ⟨11, 7⟩⟩ 3))
  IO.println (area ⟨⟨5, 5⟩, ⟨2, 2⟩⟩)
  IO.println (score ⟨1.25, true, 3⟩)
  IO.println (score ⟨1.25, false, 3⟩)
