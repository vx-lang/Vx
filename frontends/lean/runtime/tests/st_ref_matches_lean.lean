--===- st_ref_matches_lean.lean - Vx Lean frontend -------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's answers for `IO.Ref`. st_ref_matches_lean.vx prints the same lines with
-- lean_core/st.vx, and the runner compares the two outputs. `r2` is a copy of `r`, so a change
-- through one shows through the other. `modify` and `modifyGet` are `take`, then `put`.

@[noinline] def bump (r : IO.Ref Nat) : IO Unit := r.modify (· + 1)

def main : IO Unit := do
  let r ← IO.mkRef (5 : Nat)
  let r2 := r
  r.set 7
  IO.println s!"get {← r.get} {← r2.get}"
  let old ← r.swap 9
  IO.println s!"swap {old} {← r.get} {← r2.get}"
  bump r
  bump r2
  IO.println s!"modify {← r.get}"
  let n ← r.modifyGet (fun x => (x * 2, x + 100))
  IO.println s!"modifyGet {n} {← r2.get}"
  let s ← IO.mkRef (111 : Nat)
  IO.println s!"ptrEq {← r.ptrEq r2} {← r.ptrEq s}"
  let arr ← IO.mkRef #[1, 2, 3]
  arr.modify (·.push 4)
  let got ← arr.get
  arr.set (got.set! 0 10)
  IO.println s!"array {got} {← arr.get}"
