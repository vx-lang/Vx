--===- structure_with_one_field.lean - Vx Lean frontend --------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean stores a structure with one field as the field itself. So `Meters` is a UInt64 in Lean's
-- compiled code. The test checks that the sum of two `Meters` wraps as a UInt64 does.

structure Meters where
  val : UInt64

@[noinline] def add (a b : Meters) : Meters := ⟨a.val + b.val⟩
@[noinline] def value (m : Meters) : UInt64 := m.val

def main : IO Unit := do
  IO.println (value (add ⟨18446744073709551615⟩ ⟨5⟩))
