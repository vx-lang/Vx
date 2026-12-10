--===- usize_hash_overflows.lean - Vx Lean frontend ------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- USize arithmetic wraps, as in a hash function. vxlc gives USize the Vx type u64: a Vx usize
-- stops the program on overflow.

@[noinline] def step (h : USize) (b : UInt8) : USize := (h ^^^ b.toUSize) * 1099511628211

-- FNV-1a over four bytes.
@[noinline] def fnv (a b c d : UInt8) : USize :=
  step (step (step (step 14695981039346656037 a) b) c) d

@[noinline] def mix (h : USize) : USize := (h <<< 5) + h + (h >>> 2)

def main : IO Unit := do
  IO.println (fnv 1 2 3 4)
  IO.println (fnv 255 255 255 255)
  IO.println (mix 18446744073709551615)
  IO.println (mix 12345678901234567890)
