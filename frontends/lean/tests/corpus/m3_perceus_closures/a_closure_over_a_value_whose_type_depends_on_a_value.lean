--===- a_closure_over_a_value_whose_type_depends_on_a_value.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Payload b` is `UInt64` or `Bool`, so its type depends on the value `b`. vxlc keeps such a value
-- as a `DynVal`. `mapPayload` takes a closure on `Payload b`, so the closure takes a `DynVal`.

def Payload : Bool → Type
  | true => UInt64
  | false => Bool

@[noinline] def mapPayload (b : Bool) (f : Payload b → Payload b) (x : Payload b) : Payload b :=
  f (f x)

@[noinline] def bump : (b : Bool) → Payload b → Payload b
  | true, x => show UInt64 from (show UInt64 from x) + 1
  | false, x => show Bool from !(show Bool from x)

def main : IO Unit := do
  IO.println (show UInt64 from mapPayload true (bump true) (show UInt64 from 5))
  IO.println (show Bool from mapPayload false (bump false) (show Bool from true))
