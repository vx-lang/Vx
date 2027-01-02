--===- array_matches_lean.lean - Vx Lean frontend --------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's answers for the functions on `Array`. array_matches_lean.vx prints the same lines with
-- lean_core/array.vx, and the runner compares the two outputs, standard error too.
-- Each function is `@[noinline]`, so Lean runs it when the program runs. The comment on each one
-- names the C function that Lean calls for it.

-- lean_array_get_borrowed. Out of range, it prints a message and gives 0.
@[noinline] def getBang (a : Array Nat) (i : Nat) : Nat := a[i]!
-- lean_array_set. Out of range, it prints a message and gives `a`.
@[noinline] def setBang (a : Array Nat) (i : Nat) (v : Nat) : Array Nat := a.set! i v
-- lean_array_fget_borrowed and lean_array_fset.
@[noinline] def getFin (a : Array Nat) (i : Fin a.size) : Nat := a[i]
@[noinline] def setFin (a : Array Nat) (i : Fin a.size) (v : Nat) : Array Nat := a.set i v
-- lean_array_uget_borrowed and lean_array_uset.
@[noinline] def ugetIt (a : Array Nat) (i : USize) (h : i.toNat < a.size) : Nat := a.uget i h
@[noinline] def usetIt (a : Array Nat) (i : USize) (v : Nat) (h : i.toNat < a.size) :
    Array Nat := a.uset i v h
-- lean_array_push and lean_array_pop.
@[noinline] def pushIt (a : Array Nat) (v : Nat) : Array Nat := a.push v
@[noinline] def popIt (a : Array Nat) : Array Nat := a.pop
-- lean_array_swap. Out of range, it gives `a` and prints nothing.
@[noinline] def swapIf (a : Array Nat) (i j : Nat) : Array Nat := a.swapIfInBounds i j
-- lean_array_fswap.
@[noinline] def swapFin (a : Array Nat) (i j : Fin a.size) : Array Nat := a.swap i j
-- lean_mk_array, lean_array_get_size, lean_array_size and lean_mk_empty_array_with_capacity.
@[noinline] def repl (n : Nat) (v : Nat) : Array Nat := Array.replicate n v
@[noinline] def sizeIt (a : Array Nat) : Nat := a.size
@[noinline] def usizeIt (a : Array Nat) : USize := a.usize
@[noinline] def emptyCap (n : Nat) : Array Nat := Array.emptyWithCapacity n
-- lean_array_mark_linear and lean_array_propagate_mark. Both give their array unchanged.
@[noinline] def markIt (a : Array Nat) : Array Nat := a.markLinear
@[noinline] def propagateIt (a : Array Nat) (b : Array UInt64) : Array UInt64 := a.propagateMark b

def main : IO Unit := do
  let a : Array Nat := #[10, 20, 30]
  let big : Nat := 2 ^ 70
  IO.println s!"get {getBang a 0} {getBang a 2} {getBang a 3} {getBang a big}"
  IO.println s!"set {setBang a 1 99} {setBang a 3 7} {setBang a big 7} {a}"
  let fin := if h : 2 < a.size then getFin a ⟨2, h⟩ else 0
  let finSet := if h : 0 < a.size then setFin a ⟨0, h⟩ 11 else a
  IO.println s!"fin {fin} {finSet} {a}"
  let u := if h : (1 : USize).toNat < a.size then ugetIt a 1 h else 0
  let uSet := if h : (2 : USize).toNat < a.size then usetIt a 2 33 h else a
  IO.println s!"usize {u} {uSet} {a}"
  IO.println s!"push {pushIt a 40} {pushIt #[] 1} {a}"
  IO.println s!"pop {popIt a} {popIt #[5]} {popIt #[]} {a}"
  IO.println s!"swap {swapIf a 0 2} {swapIf a 1 1} {swapIf a 0 3} {swapIf a big 0} {a}"
  let sw := if h : 0 < a.size ∧ 2 < a.size then swapFin a ⟨0, h.1⟩ ⟨2, h.2⟩ else a
  IO.println s!"swap fin {sw} {a}"
  IO.println s!"replicate {repl 3 7} {repl 0 7} {repl 2 big}"
  IO.println s!"size {sizeIt a} {usizeIt a} {sizeIt #[]} {emptyCap 100} {pushIt (emptyCap 5) 1}"
  let b : Array Nat := #[big, 1]
  IO.println s!"big {getBang b 0} {setBang b 1 big} {b}"
  -- array_matches_lean.vx calls lean_array_get, lean_array_fget and lean_array_uget here.
  IO.println s!"get owned {getBang a 1} {getBang a 5} {fin} {u}"
  IO.println s!"mark {markIt a} {propagateIt a #[1, 2]} {a}"
