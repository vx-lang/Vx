--===- a_list_of_closures.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A `List (UInt64 → UInt64)` holds closures as its elements. `runAll` calls them one after the
-- other.

@[noinline] def runAll : List (UInt64 → UInt64) → UInt64 → UInt64
  | [], x => x
  | f :: fs, x => runAll fs (f x)

@[noinline] def steps (k : UInt64) : List (UInt64 → UInt64) := [(· + k), (· * k), (· - 1)]

def main : IO Unit := do
  IO.println (runAll (steps 3) 4)
  IO.println (runAll [] 9)
