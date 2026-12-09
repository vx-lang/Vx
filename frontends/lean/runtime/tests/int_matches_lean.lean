--===- int_matches_lean.lean - Vx Lean frontend -----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's answers for `Int`. int_matches_lean.vx prints the same lines with the functions of
-- lean_core/int.vx, and the runner compares the two outputs. `Int.tdiv` and `Int.tmod` round
-- toward zero, and `/` and `%` are `Int.ediv` and `Int.emod`. Each `check` is `@[noinline]`, so
-- Lean computes the answers when the program runs, not while it compiles.

@[noinline] def checkPair (a b : Int) : IO Unit :=
  IO.println s!"{a} {b}: {a + b} {a - b} {a * b} {Int.tdiv a b} {Int.tmod a b} {a / b} {a % b} {decide (a < b)} {decide (a ≤ b)} {decide (a = b)}"

@[noinline] def checkOne (a : Int) : IO Unit :=
  IO.println s!"{a}: {-a} {Int.natAbs a} {decide (0 ≤ a)} {Int8.ofInt a} {Int16.ofInt a} {Int32.ofInt a} {Int64.ofInt a} {ISize.ofInt a}"

@[noinline] def checkNat (n : Nat) : IO Unit :=
  IO.println s!"{n}: {Int.ofNat n} {Int.negSucc n}"

@[noinline] def checkFixed (a : Int8) (b : Int16) (c : Int32) (d : Int64) : IO Unit :=
  IO.println s!"{a.toInt} {b.toInt} {c.toInt} {d.toInt}"

def values : List Int :=
  [0, 1, -1, 2, -2, 7, -7, 9223372036854775807, -9223372036854775808, 9223372036854775808,
   -9223372036854775809, 1267650600228229401496703205376, -1267650600228229401496703205376,
   717897987691852588770249, -717897987691852588770248]

def main : IO Unit := do
  for a in values do
    checkOne a
  for a in values do
    for b in values do
      checkPair a b
  for n in [0, 5, 9223372036854775807, 9223372036854775808, 18446744073709551616,
            1267650600228229401496703205376] do
    checkNat n
  checkFixed (-128) (-32768) (-2147483648) (-9223372036854775808)
  checkFixed 127 32767 2147483647 9223372036854775807
