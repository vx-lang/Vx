--===- match_with_a_default_branch.lean - Vx Lean frontend -----*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A `match` with a `_` branch that covers the rest of the constructors.

inductive Op where
  | add | sub | mul | nop | halt

@[noinline] def apply (op : Op) (a b : UInt16) : UInt16 := match op with
  | .add => a + b
  | .mul => a * b
  | _ => a

@[noinline] def isArith (op : Op) : Bool := match op with
  | .add | .sub | .mul => true
  | _ => false

def main : IO Unit := do
  IO.println (apply .add 65535 2)
  IO.println (apply .mul 256 256)
  IO.println (apply .halt 9 1)
  IO.println (isArith .sub)
  IO.println (isArith .nop)
