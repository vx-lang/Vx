--===- except_values_at_two_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Except ε α` at `Except UInt64 Nat` and at `Except Bool UInt64`. `check` and `safeSub` return an
-- error or a value, and `main` reads both. `main` calls the generic `code` at both types.

@[noinline] def safeSub (a b : UInt64) : Except Bool UInt64 :=
  if b > a then .error true else .ok (a - b)

@[noinline] def check (n : Nat) : Except UInt64 Nat :=
  if n > 100 then .error 1 else .ok (n * 2)

@[noinline] def code {ε α : Type} (e : Except ε α) : UInt64 :=
  match e with
  | .ok _ => 0
  | .error _ => 1

@[noinline] def score1 (e : Except Bool UInt64) : UInt64 :=
  match e with
  | .ok x => x
  | .error b => if b then 999 else 998

@[noinline] def score2 (e : Except UInt64 Nat) : Nat :=
  match e with
  | .ok x => x
  | .error c => c.toNat + 1000

def main : IO Unit := do
  IO.println (score1 (safeSub 10 3))
  IO.println (score1 (safeSub 3 10))
  IO.println (score2 (check 7))
  IO.println (score2 (check 700))
  IO.println (code (safeSub 10 3))
  IO.println (code (safeSub 3 10))
  IO.println (code (check 7))
  IO.println (code (check 700))
