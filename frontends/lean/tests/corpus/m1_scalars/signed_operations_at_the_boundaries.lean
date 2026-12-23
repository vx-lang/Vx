--===- signed_operations_at_the_boundaries.lean - Vx Lean frontend *- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Each operation of each signed type, on every pair of values near the minimum, 0, the shift
-- width and the maximum of the type. The second value is also the shift amount, so some amounts
-- are negative.
--
-- vxlc does not translate IO outside `main` yet, so `main` cannot loop. Instead, `table` mixes the
-- results of one operation on all pairs into one hash, and `main` prints one line for each
-- operation of each type. The operations are, in order:
-- + - * / % &&& ||| ^^^ <<< >>> < <= == -a ~~~a.

@[noinline] def mix (h r : UInt64) : UInt64 := (h ^^^ r) * 1099511628211

def ofBool (b : Bool) : UInt64 := if b then 1 else 2

@[noinline] def op8 (k : Nat) (a b : Int8) : UInt64 :=
  let r : Int8 := match k with
    | 0 => a + b | 1 => a - b | 2 => a * b | 3 => a / b | 4 => a % b | 5 => a &&& b
    | 6 => a ||| b | 7 => a ^^^ b | 8 => a <<< b | 9 => a >>> b | 13 => -a | _ => ~~~a
  match k with
  | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b) | 12 => ofBool (a == b)
  | _ => r.toInt64.toUInt64

@[noinline] def row8 (k : Nat) (a : Int8) : List Int8 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row8 k a bs (mix h (op8 k a b))

@[noinline] def table8 (k : Nat) (vs : List Int8) : List Int8 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table8 k vs as (row8 k a vs h)

@[noinline] def op16 (k : Nat) (a b : Int16) : UInt64 :=
  let r : Int16 := match k with
    | 0 => a + b | 1 => a - b | 2 => a * b | 3 => a / b | 4 => a % b | 5 => a &&& b
    | 6 => a ||| b | 7 => a ^^^ b | 8 => a <<< b | 9 => a >>> b | 13 => -a | _ => ~~~a
  match k with
  | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b) | 12 => ofBool (a == b)
  | _ => r.toInt64.toUInt64

@[noinline] def row16 (k : Nat) (a : Int16) : List Int16 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row16 k a bs (mix h (op16 k a b))

@[noinline] def table16 (k : Nat) (vs : List Int16) : List Int16 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table16 k vs as (row16 k a vs h)

@[noinline] def op32 (k : Nat) (a b : Int32) : UInt64 :=
  let r : Int32 := match k with
    | 0 => a + b | 1 => a - b | 2 => a * b | 3 => a / b | 4 => a % b | 5 => a &&& b
    | 6 => a ||| b | 7 => a ^^^ b | 8 => a <<< b | 9 => a >>> b | 13 => -a | _ => ~~~a
  match k with
  | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b) | 12 => ofBool (a == b)
  | _ => r.toInt64.toUInt64

@[noinline] def row32 (k : Nat) (a : Int32) : List Int32 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row32 k a bs (mix h (op32 k a b))

@[noinline] def table32 (k : Nat) (vs : List Int32) : List Int32 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table32 k vs as (row32 k a vs h)

@[noinline] def op64 (k : Nat) (a b : Int64) : UInt64 :=
  let r : Int64 := match k with
    | 0 => a + b | 1 => a - b | 2 => a * b | 3 => a / b | 4 => a % b | 5 => a &&& b
    | 6 => a ||| b | 7 => a ^^^ b | 8 => a <<< b | 9 => a >>> b | 13 => -a | _ => ~~~a
  match k with
  | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b) | 12 => ofBool (a == b)
  | _ => r.toUInt64

@[noinline] def row64 (k : Nat) (a : Int64) : List Int64 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row64 k a bs (mix h (op64 k a b))

@[noinline] def table64 (k : Nat) (vs : List Int64) : List Int64 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table64 k vs as (row64 k a vs h)

@[noinline] def opSize (k : Nat) (a b : ISize) : UInt64 :=
  let r : ISize := match k with
    | 0 => a + b | 1 => a - b | 2 => a * b | 3 => a / b | 4 => a % b | 5 => a &&& b
    | 6 => a ||| b | 7 => a ^^^ b | 8 => a <<< b | 9 => a >>> b | 13 => -a | _ => ~~~a
  match k with
  | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b) | 12 => ofBool (a == b)
  | _ => r.toInt64.toUInt64

@[noinline] def rowSize (k : Nat) (a : ISize) : List ISize → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => rowSize k a bs (mix h (opSize k a b))

@[noinline] def tableSize (k : Nat) (vs : List ISize) : List ISize → UInt64 → UInt64
  | [], h => h
  | a :: as, h => tableSize k vs as (rowSize k a vs h)

def start : UInt64 := 14695981039346656037

def main : IO Unit := do
  let v8 : List Int8 := [-128, -127, -9, -8, -1, 0, 1, 2, 7, 8, 126, 127]
  IO.println (table8 0 v8 v8 start); IO.println (table8 1 v8 v8 start)
  IO.println (table8 2 v8 v8 start); IO.println (table8 3 v8 v8 start)
  IO.println (table8 4 v8 v8 start); IO.println (table8 5 v8 v8 start)
  IO.println (table8 6 v8 v8 start); IO.println (table8 7 v8 v8 start)
  IO.println (table8 8 v8 v8 start); IO.println (table8 9 v8 v8 start)
  IO.println (table8 10 v8 v8 start); IO.println (table8 11 v8 v8 start)
  IO.println (table8 12 v8 v8 start); IO.println (table8 13 v8 v8 start)
  IO.println (table8 14 v8 v8 start)
  let v16 : List Int16 := [-32768, -32767, -17, -16, -1, 0, 1, 2, 15, 16, 32766, 32767]
  IO.println (table16 0 v16 v16 start); IO.println (table16 1 v16 v16 start)
  IO.println (table16 2 v16 v16 start); IO.println (table16 3 v16 v16 start)
  IO.println (table16 4 v16 v16 start); IO.println (table16 5 v16 v16 start)
  IO.println (table16 6 v16 v16 start); IO.println (table16 7 v16 v16 start)
  IO.println (table16 8 v16 v16 start); IO.println (table16 9 v16 v16 start)
  IO.println (table16 10 v16 v16 start); IO.println (table16 11 v16 v16 start)
  IO.println (table16 12 v16 v16 start); IO.println (table16 13 v16 v16 start)
  IO.println (table16 14 v16 v16 start)
  let v32 : List Int32 := [-2147483648, -2147483647, -33, -32, -1, 0, 1, 2, 31, 32, 2147483646,
    2147483647]
  IO.println (table32 0 v32 v32 start); IO.println (table32 1 v32 v32 start)
  IO.println (table32 2 v32 v32 start); IO.println (table32 3 v32 v32 start)
  IO.println (table32 4 v32 v32 start); IO.println (table32 5 v32 v32 start)
  IO.println (table32 6 v32 v32 start); IO.println (table32 7 v32 v32 start)
  IO.println (table32 8 v32 v32 start); IO.println (table32 9 v32 v32 start)
  IO.println (table32 10 v32 v32 start); IO.println (table32 11 v32 v32 start)
  IO.println (table32 12 v32 v32 start); IO.println (table32 13 v32 v32 start)
  IO.println (table32 14 v32 v32 start)
  let v64 : List Int64 := [-9223372036854775808, -9223372036854775807, -65, -64, -1, 0, 1, 2, 63,
    64, 9223372036854775806, 9223372036854775807]
  IO.println (table64 0 v64 v64 start); IO.println (table64 1 v64 v64 start)
  IO.println (table64 2 v64 v64 start); IO.println (table64 3 v64 v64 start)
  IO.println (table64 4 v64 v64 start); IO.println (table64 5 v64 v64 start)
  IO.println (table64 6 v64 v64 start); IO.println (table64 7 v64 v64 start)
  IO.println (table64 8 v64 v64 start); IO.println (table64 9 v64 v64 start)
  IO.println (table64 10 v64 v64 start); IO.println (table64 11 v64 v64 start)
  IO.println (table64 12 v64 v64 start); IO.println (table64 13 v64 v64 start)
  IO.println (table64 14 v64 v64 start)
  let vSize : List ISize := [-9223372036854775808, -9223372036854775807, -65, -64, -1, 0, 1, 2, 63,
    64, 9223372036854775806, 9223372036854775807]
  IO.println (tableSize 0 vSize vSize start); IO.println (tableSize 1 vSize vSize start)
  IO.println (tableSize 2 vSize vSize start); IO.println (tableSize 3 vSize vSize start)
  IO.println (tableSize 4 vSize vSize start); IO.println (tableSize 5 vSize vSize start)
  IO.println (tableSize 6 vSize vSize start); IO.println (tableSize 7 vSize vSize start)
  IO.println (tableSize 8 vSize vSize start); IO.println (tableSize 9 vSize vSize start)
  IO.println (tableSize 10 vSize vSize start); IO.println (tableSize 11 vSize vSize start)
  IO.println (tableSize 12 vSize vSize start); IO.println (tableSize 13 vSize vSize start)
  IO.println (tableSize 14 vSize vSize start)
