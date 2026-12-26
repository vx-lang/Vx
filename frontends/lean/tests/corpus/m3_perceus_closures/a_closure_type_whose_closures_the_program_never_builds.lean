--===- a_closure_type_whose_closures_the_program_never_builds.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `runAll` takes a list of closures, but the program only gives it an empty list. So the closure
-- enum of `UInt64 → UInt64` has no function to name. Its `apply` function still needs a `match`
-- arm, so vxlc gives the enum one variant that nothing builds.

@[noinline] def runAll : List (UInt64 → UInt64) → UInt64 → UInt64
  | [], x => x
  | f :: fs, x => runAll fs (f x)

def main : IO Unit := do
  IO.println (runAll [] 9)
