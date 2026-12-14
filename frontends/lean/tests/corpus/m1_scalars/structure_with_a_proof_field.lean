--===- structure_with_a_proof_field.lean - Vx Lean frontend ----*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A proof in a structure has no data at run time. The Vx struct leaves it out.

structure Small where
  val : UInt8
  small : val < 100
  scale : UInt16

@[noinline] def make (a : UInt8) (s : UInt16) : Small :=
  if h : a < 100 then ⟨a, h, s⟩ else ⟨0, by decide, s⟩

@[noinline] def total (s : Small) : UInt16 := s.val.toUInt16 * s.scale

def main : IO Unit := do
  IO.println (total (make 42 1000))
  IO.println (total (make 200 1000))
