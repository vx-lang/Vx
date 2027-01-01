--===- unsigned_operations_at_the_boundaries.lean - Vx Lean frontend *- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Each binary operation of each unsigned type, on every pair of values near 0, the shift width,
-- the middle and the maximum of the type. The second value is also the shift amount.
--
-- vxlc does not translate IO outside `main` yet, so `main` cannot loop. Instead, `table` mixes the
-- results of one operation on all pairs into one hash, and `main` prints one line for each
-- operation of each type. The operations are, in order: + - * / % &&& ||| ^^^ <<< >>> < <= ==.

@[noinline] def mix (h r : UInt64) : UInt64 := (h ^^^ r) * 1099511628211

def ofBool (b : Bool) : UInt64 := if b then 1 else 2

@[noinline] def op8 (k : Nat) (a b : UInt8) : UInt64 :=
  match k with
  | 0 => (a + b).toUInt64 | 1 => (a - b).toUInt64 | 2 => (a * b).toUInt64
  | 3 => (a / b).toUInt64 | 4 => (a % b).toUInt64 | 5 => (a &&& b).toUInt64
  | 6 => (a ||| b).toUInt64 | 7 => (a ^^^ b).toUInt64 | 8 => (a <<< b).toUInt64
  | 9 => (a >>> b).toUInt64 | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b)
  | _ => ofBool (a == b)

@[noinline] def row8 (k : Nat) (a : UInt8) : List UInt8 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row8 k a bs (mix h (op8 k a b))

@[noinline] def table8 (k : Nat) (vs : List UInt8) : List UInt8 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table8 k vs as (row8 k a vs h)

@[noinline] def op16 (k : Nat) (a b : UInt16) : UInt64 :=
  match k with
  | 0 => (a + b).toUInt64 | 1 => (a - b).toUInt64 | 2 => (a * b).toUInt64
  | 3 => (a / b).toUInt64 | 4 => (a % b).toUInt64 | 5 => (a &&& b).toUInt64
  | 6 => (a ||| b).toUInt64 | 7 => (a ^^^ b).toUInt64 | 8 => (a <<< b).toUInt64
  | 9 => (a >>> b).toUInt64 | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b)
  | _ => ofBool (a == b)

@[noinline] def row16 (k : Nat) (a : UInt16) : List UInt16 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row16 k a bs (mix h (op16 k a b))

@[noinline] def table16 (k : Nat) (vs : List UInt16) : List UInt16 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table16 k vs as (row16 k a vs h)

@[noinline] def op32 (k : Nat) (a b : UInt32) : UInt64 :=
  match k with
  | 0 => (a + b).toUInt64 | 1 => (a - b).toUInt64 | 2 => (a * b).toUInt64
  | 3 => (a / b).toUInt64 | 4 => (a % b).toUInt64 | 5 => (a &&& b).toUInt64
  | 6 => (a ||| b).toUInt64 | 7 => (a ^^^ b).toUInt64 | 8 => (a <<< b).toUInt64
  | 9 => (a >>> b).toUInt64 | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b)
  | _ => ofBool (a == b)

@[noinline] def row32 (k : Nat) (a : UInt32) : List UInt32 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row32 k a bs (mix h (op32 k a b))

@[noinline] def table32 (k : Nat) (vs : List UInt32) : List UInt32 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table32 k vs as (row32 k a vs h)

@[noinline] def op64 (k : Nat) (a b : UInt64) : UInt64 :=
  match k with
  | 0 => a + b | 1 => a - b | 2 => a * b | 3 => a / b | 4 => a % b | 5 => a &&& b
  | 6 => a ||| b | 7 => a ^^^ b | 8 => a <<< b | 9 => a >>> b
  | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b) | _ => ofBool (a == b)

@[noinline] def row64 (k : Nat) (a : UInt64) : List UInt64 → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => row64 k a bs (mix h (op64 k a b))

@[noinline] def table64 (k : Nat) (vs : List UInt64) : List UInt64 → UInt64 → UInt64
  | [], h => h
  | a :: as, h => table64 k vs as (row64 k a vs h)

@[noinline] def opSize (k : Nat) (a b : USize) : UInt64 :=
  match k with
  | 0 => (a + b).toUInt64 | 1 => (a - b).toUInt64 | 2 => (a * b).toUInt64
  | 3 => (a / b).toUInt64 | 4 => (a % b).toUInt64 | 5 => (a &&& b).toUInt64
  | 6 => (a ||| b).toUInt64 | 7 => (a ^^^ b).toUInt64 | 8 => (a <<< b).toUInt64
  | 9 => (a >>> b).toUInt64 | 10 => ofBool (a < b) | 11 => ofBool (a ≤ b)
  | _ => ofBool (a == b)

@[noinline] def rowSize (k : Nat) (a : USize) : List USize → UInt64 → UInt64
  | [], h => h
  | b :: bs, h => rowSize k a bs (mix h (opSize k a b))

@[noinline] def tableSize (k : Nat) (vs : List USize) : List USize → UInt64 → UInt64
  | [], h => h
  | a :: as, h => tableSize k vs as (rowSize k a vs h)

def start : UInt64 := 14695981039346656037

def main : IO Unit := do
  let v8 : List UInt8 := [0, 1, 2, 7, 8, 127, 128, 254, 255]
  IO.println (table8 0 v8 v8 start); IO.println (table8 1 v8 v8 start)
  IO.println (table8 2 v8 v8 start); IO.println (table8 3 v8 v8 start)
  IO.println (table8 4 v8 v8 start); IO.println (table8 5 v8 v8 start)
  IO.println (table8 6 v8 v8 start); IO.println (table8 7 v8 v8 start)
  IO.println (table8 8 v8 v8 start); IO.println (table8 9 v8 v8 start)
  IO.println (table8 10 v8 v8 start); IO.println (table8 11 v8 v8 start)
  IO.println (table8 12 v8 v8 start)
  let v16 : List UInt16 := [0, 1, 2, 15, 16, 32767, 32768, 65534, 65535]
  IO.println (table16 0 v16 v16 start); IO.println (table16 1 v16 v16 start)
  IO.println (table16 2 v16 v16 start); IO.println (table16 3 v16 v16 start)
  IO.println (table16 4 v16 v16 start); IO.println (table16 5 v16 v16 start)
  IO.println (table16 6 v16 v16 start); IO.println (table16 7 v16 v16 start)
  IO.println (table16 8 v16 v16 start); IO.println (table16 9 v16 v16 start)
  IO.println (table16 10 v16 v16 start); IO.println (table16 11 v16 v16 start)
  IO.println (table16 12 v16 v16 start)
  let v32 : List UInt32 := [0, 1, 2, 31, 32, 2147483647, 2147483648, 4294967294, 4294967295]
  IO.println (table32 0 v32 v32 start); IO.println (table32 1 v32 v32 start)
  IO.println (table32 2 v32 v32 start); IO.println (table32 3 v32 v32 start)
  IO.println (table32 4 v32 v32 start); IO.println (table32 5 v32 v32 start)
  IO.println (table32 6 v32 v32 start); IO.println (table32 7 v32 v32 start)
  IO.println (table32 8 v32 v32 start); IO.println (table32 9 v32 v32 start)
  IO.println (table32 10 v32 v32 start); IO.println (table32 11 v32 v32 start)
  IO.println (table32 12 v32 v32 start)
  let v64 : List UInt64 := [0, 1, 2, 63, 64, 9223372036854775807, 9223372036854775808,
    18446744073709551614, 18446744073709551615]
  IO.println (table64 0 v64 v64 start); IO.println (table64 1 v64 v64 start)
  IO.println (table64 2 v64 v64 start); IO.println (table64 3 v64 v64 start)
  IO.println (table64 4 v64 v64 start); IO.println (table64 5 v64 v64 start)
  IO.println (table64 6 v64 v64 start); IO.println (table64 7 v64 v64 start)
  IO.println (table64 8 v64 v64 start); IO.println (table64 9 v64 v64 start)
  IO.println (table64 10 v64 v64 start); IO.println (table64 11 v64 v64 start)
  IO.println (table64 12 v64 v64 start)
  let vSize : List USize := [0, 1, 2, 63, 64, 9223372036854775807, 9223372036854775808,
    18446744073709551614, 18446744073709551615]
  IO.println (tableSize 0 vSize vSize start); IO.println (tableSize 1 vSize vSize start)
  IO.println (tableSize 2 vSize vSize start); IO.println (tableSize 3 vSize vSize start)
  IO.println (tableSize 4 vSize vSize start); IO.println (tableSize 5 vSize vSize start)
  IO.println (tableSize 6 vSize vSize start); IO.println (tableSize 7 vSize vSize start)
  IO.println (tableSize 8 vSize vSize start); IO.println (tableSize 9 vSize vSize start)
  IO.println (tableSize 10 vSize vSize start); IO.println (tableSize 11 vSize vSize start)
  IO.println (tableSize 12 vSize vSize start)
