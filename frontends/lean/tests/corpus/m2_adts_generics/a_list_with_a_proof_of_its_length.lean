--===- a_list_with_a_proof_of_its_length.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A subtype `{ xs : List α // xs.length = n }` holds a list and a proof. The proof has no data at
-- run time, so the value is just the list.

def Vec (α : Type) (n : Nat) := { xs : List α // xs.length = n }

@[noinline] def vcons {α : Type} {n : Nat} (x : α) (v : Vec α n) : Vec α (n + 1) :=
  ⟨x :: v.1, by simp [v.2]⟩

@[noinline] def vnil {α : Type} : Vec α 0 := ⟨[], rfl⟩

@[noinline] def vsum {n : Nat} (v : Vec UInt64 n) : UInt64 :=
  let rec go : List UInt64 → UInt64
    | [] => 0
    | x :: xs => x + go xs
  go v.1

@[noinline] def vhead {α : Type} {n : Nat} (v : Vec α (n + 1)) : α :=
  match v with
  | ⟨x :: _, _⟩ => x

def main : IO Unit := do
  let v : Vec UInt64 3 := vcons 1 (vcons 2 (vcons 3 vnil))
  IO.println (vsum v)
  IO.println (vhead v)
  IO.println (vhead (vcons true (vcons false vnil)))
