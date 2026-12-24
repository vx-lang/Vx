--===- bool_operations.lean - Vx Lean frontend -----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `&&`, `||`, `!`, `==` and `!=` on Bool, for each pair of values.

@[noinline] def andB (a b : Bool) : Bool := a && b
@[noinline] def orB (a b : Bool) : Bool := a || b
@[noinline] def notB (a : Bool) : Bool := !a
@[noinline] def eqB (a b : Bool) : Bool := a == b
@[noinline] def neB (a b : Bool) : Bool := a != b
@[noinline] def xorB (a b : Bool) : Bool := xor a b

def main : IO Unit := do
  IO.println (andB true false)
  IO.println (andB true true)
  IO.println (orB false false)
  IO.println (orB false true)
  IO.println (notB true)
  IO.println (eqB false false)
  IO.println (eqB true false)
  IO.println (neB true false)
  IO.println (xorB true true)
  IO.println (xorB false true)
