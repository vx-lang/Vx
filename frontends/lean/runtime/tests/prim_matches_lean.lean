--===- prim_matches_lean.lean - Vx Lean frontend ---------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's answers for division, remainder and shifts. prim_matches_lean.vx prints the same lines
-- with the functions of lean_core/prim.vx, and the runner compares the two outputs.
-- Each `check` is `@[noinline]`, so Lean computes the answers when the program runs, not while
-- it compiles.

@[noinline] def checkU8 (a b : UInt8) : IO Unit :=
  IO.println s!"u8 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"
@[noinline] def checkU16 (a b : UInt16) : IO Unit :=
  IO.println s!"u16 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"
@[noinline] def checkU32 (a b : UInt32) : IO Unit :=
  IO.println s!"u32 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"
@[noinline] def checkU64 (a b : UInt64) : IO Unit :=
  IO.println s!"u64 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"
@[noinline] def checkI8 (a b : Int8) : IO Unit :=
  IO.println s!"i8 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"
@[noinline] def checkI16 (a b : Int16) : IO Unit :=
  IO.println s!"i16 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"
@[noinline] def checkI32 (a b : Int32) : IO Unit :=
  IO.println s!"i32 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"
@[noinline] def checkI64 (a b : Int64) : IO Unit :=
  IO.println s!"i64 {a} {b}: {a / b} {a % b} {a <<< b} {a >>> b}"

def main : IO Unit := do
  checkU8 7 0
  checkU8 0 0
  checkU8 7 2
  checkU8 255 16
  checkU8 1 8
  checkU8 1 9
  checkU8 200 255
  checkU16 65535 0
  checkU16 1 16
  checkU16 3 17
  checkU32 4294967295 0
  checkU32 1 32
  checkU32 1 33
  checkU64 7 0
  checkU64 18446744073709551615 10
  checkU64 1 64
  checkU64 1 65
  checkU64 3 127
  checkU64 5 18446744073709551615
  checkI8 (-128) (-1)
  checkI8 (-128) 0
  checkI8 (-7) 2
  checkI8 7 (-2)
  checkI8 (-7) (-2)
  checkI8 1 7
  checkI8 1 8
  checkI8 1 (-1)
  checkI8 (-128) 1
  checkI8 (-1) 9
  checkI8 100 (-3)
  checkI16 (-32768) (-1)
  checkI16 (-32768) 0
  checkI16 1 17
  checkI16 (-2) (-15)
  checkI32 (-2147483648) (-1)
  checkI32 (-2147483648) 0
  checkI32 1 (-33)
  checkI64 (-9223372036854775808) (-1)
  checkI64 (-9223372036854775808) 0
  checkI64 (-7) 2
  checkI64 7 (-2)
  checkI64 1 63
  checkI64 1 64
  checkI64 1 (-1)
  checkI64 (-9223372036854775808) 63
  checkI64 (-1) 65
