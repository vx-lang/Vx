--===- a_lambda_that_captures_local_variables.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean moves each `fun` to a new top-level function (`_lam_N`) and passes the variables that the
-- `fun` uses as its first arguments. So the closure holds those variables.

@[noinline] def applyTo (f : UInt64 → UInt64) (x : UInt64) : UInt64 := f x

@[noinline] def mix (a b : UInt64) : UInt64 :=
  applyTo (fun x => x * a + b) 10 + applyTo (fun x => x - a) b

def main : IO Unit := do
  IO.println (mix 3 4)
  IO.println (mix 100 7)
