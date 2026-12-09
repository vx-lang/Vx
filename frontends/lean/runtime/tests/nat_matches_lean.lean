--===- nat_matches_lean.lean - Vx Lean frontend -----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's answers for `Nat`. nat_matches_lean.vx prints the same lines with the functions of
-- lean_core/nat.vx, and the runner compares the two outputs. Each `check` is `@[noinline]`, so
-- Lean computes the answers when the program runs, not while it compiles.

@[noinline] def checkPair (a b : Nat) : IO Unit :=
  IO.println s!"{a} {b}: {a + b} {a - b} {a * b} {a / b} {a % b} {decide (a < b)} {decide (a ≤ b)} {decide (a = b)} {a &&& b} {a ||| b} {a ^^^ b} {Nat.gcd a b}"

@[noinline] def checkOne (a : Nat) : IO Unit :=
  IO.println s!"{a}: {a.succ} {a.pred} {Nat.log2 a} {a.toUInt8} {a.toUInt16} {a.toUInt32} {a.toUInt64} {a.toUSize} {Int8.ofNat a} {Int16.ofNat a} {Int32.ofNat a} {Int64.ofNat a} {ISize.ofNat a}"

@[noinline] def checkShift (a s : Nat) : IO Unit :=
  IO.println s!"{a} {s}: {a <<< s} {a >>> s}"

-- A left shift by 2^64 stops the program, so this checks only the right shift.
@[noinline] def checkShiftRight (a s : Nat) : IO Unit :=
  IO.println s!"{a} >>> {s}: {a >>> s}"

@[noinline] def checkPow (a e : Nat) : IO Unit :=
  IO.println s!"{a} ^ {e}: {a ^ e}"

@[noinline] def checkPowMod (b e m : Nat) : IO Unit :=
  IO.println s!"{b} ^ {e} % {m}: {Nat.powMod b e m}"

def values : List Nat :=
  [0, 1, 2, 7, 4294967295, 4294967296, 18446744073709551615, 18446744073709551616,
   18446744073709551617, 340282366920938463463374607431768211455,
   1267650600228229401496703205376, 717897987691852588770249,
   170141183460469231731687303715884105727]

def main : IO Unit := do
  for a in values do
    checkOne a
  for a in values do
    for b in values do
      checkPair a b
  for a in values do
    for s in [0, 1, 31, 32, 63, 64, 65, 100, 200] do
      checkShift a s
  checkShift 0 18446744073709551616
  checkShiftRight 1267650600228229401496703205376 18446744073709551616
  for a in [0, 1, 2, 3, 7, 18446744073709551616, 717897987691852588770249] do
    for e in [0, 1, 2, 3, 10, 64, 100] do
      checkPow a e
  checkPow 0 18446744073709551616
  checkPow 1 18446744073709551616
  checkPowMod 3 1606938044258990275541962092341162602522202993782792835301376 1000007
  checkPowMod 1267650600228229401496703205376 717897987691852588770249 170141183460469231731687303715884105727
  checkPowMod 2 18446744073709551616 18446744073709551617
  checkPowMod 5 0 1
  checkPowMod 5 0 7
  checkPowMod 0 0 7
  checkPowMod 7 10 0
  checkPowMod 18446744073709551616 3 0
