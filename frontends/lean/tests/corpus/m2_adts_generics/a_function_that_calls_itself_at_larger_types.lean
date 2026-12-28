--===- a_function_that_calls_itself_at_larger_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `depth` calls itself with a pair of its argument, so each call has a larger type: `UInt64`,
-- then `UInt64 × UInt64`, and so on. vxlc makes a copy for each type up to a limit. Past the
-- limit, the argument is a `DynVal`, and one more copy takes it.

@[noinline] def depth {α : Type} : Nat → α → Nat
  | 0, _ => 0
  | n + 1, x => depth n (x, x) + 1

def main : IO Unit := do
  IO.println (depth 3 (7 : UInt64))
  IO.println (depth 20 (7 : UInt64))
