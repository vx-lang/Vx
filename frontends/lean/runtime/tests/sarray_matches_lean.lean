--===- sarray_matches_lean.lean - Vx Lean frontend -------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's answers for the functions on `ByteArray` and `FloatArray`. sarray_matches_lean.vx prints
-- the same lines with lean_core/sarray.vx, and the runner compares the two outputs. Each function
-- is `@[noinline]`, so Lean runs it when the program runs. A `FloatArray` prints each value times
-- 100 as a `UInt64`, because the text of a `Float` comes in a later step.

@[noinline] def bGet (a : ByteArray) (i : Nat) : UInt8 := a.get! i
@[noinline] def bSet (a : ByteArray) (i : Nat) (v : UInt8) : ByteArray := a.set! i v
@[noinline] def bFget (a : ByteArray) (i : Fin a.size) : UInt8 := a.get i
@[noinline] def bFset (a : ByteArray) (i : Fin a.size) (v : UInt8) : ByteArray := a.set i v
@[noinline] def bPush (a : ByteArray) (v : UInt8) : ByteArray := a.push v
@[noinline] def bSize (a : ByteArray) : Nat := a.size
@[noinline] def bUsize (a : ByteArray) : USize := a.usize
@[noinline] def bCopy (src : ByteArray) (srcOff : Nat) (dst : ByteArray) (dstOff len : Nat) :
    ByteArray := src.copySlice srcOff dst dstOff len
@[noinline] def bAppend (a b : ByteArray) : ByteArray := a ++ b
@[noinline] def bHash (a : ByteArray) : UInt64 := hash a
@[noinline] def bEq (a b : ByteArray) : Bool := a == b
@[noinline] def bMk (a : Array UInt8) : ByteArray := ByteArray.mk a
@[noinline] def bData (a : ByteArray) : Array UInt8 := a.data
@[noinline] def bMarkLinear (a : ByteArray) : ByteArray := a.markLinear
@[noinline] def bPropagateMark (a : ByteArray) (b : ByteArray) : ByteArray := a.propagateMark b
@[noinline] def bUset (a : ByteArray) (i : USize) (v : UInt8) (h : i.toNat < a.size) : ByteArray :=
  a.uset i v h

@[noinline] def fGet (a : FloatArray) (i : Nat) : Float := a.get! i
@[noinline] def fSet (a : FloatArray) (i : Nat) (v : Float) : FloatArray := a.set! i v
@[noinline] def fFget (a : FloatArray) (i : Fin a.size) : Float := a.get i
@[noinline] def fPush (a : FloatArray) (v : Float) : FloatArray := a.push v
@[noinline] def fSize (a : FloatArray) : Nat := a.size
@[noinline] def fEmpty (c : Nat) : FloatArray := FloatArray.emptyWithCapacity c
@[noinline] def fData (a : FloatArray) : Array Float := a.data
@[noinline] def fUset (a : FloatArray) (i : USize) (v : Float) (h : i.toNat < a.size) : FloatArray :=
  a.uset i v h
@[noinline] def fFset (a : FloatArray) (i : Fin a.size) (v : Float) : FloatArray := a.set i v

def showB (a : ByteArray) : String := toString a.data
def cents (x : Float) : UInt64 := (x * 100).toUInt64
def showF (a : FloatArray) : String := toString (a.data.map cents)
def showFA (a : Array Float) : String := toString (a.map cents)

def main : IO Unit := do
  let a := bMk #[1, 2, 3, 4, 5]
  let big : Nat := 2 ^ 70
  IO.println s!"get {bGet a 0} {bGet a 4} {bGet a 5} {bGet a big}"
  IO.println s!"set {showB (bSet a 1 20)} {showB (bSet a 5 9)} {showB (bSet a big 9)} {showB a}"
  let fin := if h : 2 < a.size then bFget a ⟨2, h⟩ else 0
  let finSet := if h : 0 < a.size then showB (bFset a ⟨0, h⟩ 10) else ""
  IO.println s!"fin {fin} {finSet} {showB a}"
  IO.println s!"push {showB (bPush a 6)} {showB (bPush ByteArray.empty 7)} {bSize a} {bUsize a}"
  let b := bMk #[7, 8, 9]
  IO.println s!"copy {showB (bCopy b 0 a 1 2)} {showB (bCopy b 1 a 4 5)} {showB (bCopy b 0 a 9 3)}"
  IO.println s!"copy {showB (bCopy b 3 a 0 2)} {showB (bCopy b 9 a 0 2)} {showB a}"
  IO.println s!"copy len {showB (bCopy b 0 a 0 (2 ^ 63))} {showB (bCopy b 0 a 0 (2 ^ 64 - 1))}"
  IO.println s!"copy src {showB (bCopy b (2 ^ 63) a 0 2)} {showB (bCopy b (2 ^ 64 - 1) a 0 2)}"
  IO.println s!"copy dest {showB (bCopy b 0 a (2 ^ 63) 2)} {showB (bCopy b 0 a (2 ^ 64 - 1) 2)}"
  IO.println s!"copy past {showB (bCopy b 4 a big big)}"
  IO.println s!"extract {showB (a.extract 1 3)} {showB (a.extract 3 1)} {showB (a.extract 2 99)}"
  IO.println s!"append {showB (bAppend a b)} {showB (bAppend ByteArray.empty b)} {showB a}"
  let long := bMk ((List.range 23).map (fun i => (i * 37 + 5).toUInt8)).toArray
  IO.println s!"hash {bHash ByteArray.empty} {bHash (bMk #[1])} {bHash b} {bHash long}"
  IO.println s!"hash {bHash (long.extract 0 8)} {bHash (long.extract 0 16)} {bHash (long.extract 3 20)}"
  IO.println s!"eq {bEq a a} {bEq a b} {bEq b (bMk #[7, 8, 9])} {bEq b (bMk #[7, 8])} {bEq b (bMk #[7, 8, 10])}"
  let uset := if h : (4 : USize).toNat < a.size then showB (bUset a 4 50 h) else ""
  IO.println s!"mark {showB (bMarkLinear a)} {showB (bPropagateMark b a)} {bData a} {uset} {showB a}"
  let f := FloatArray.mk #[1.5, 2.25, 3.0]
  IO.println s!"float {cents (fGet f 1)} {cents (fGet f 3)} {showF (fSet f 0 4.5)} {showF (fSet f 3 1.0)}"
  let ffin := if h : 2 < f.size then cents (fFget f ⟨2, h⟩) else 0
  IO.println s!"float {ffin} {showF (fPush f 0.75)} {fSize f} {showF f}"
  let e := (fEmpty 4).push 0.5 |>.push 1.25
  let fuset := if h : (1 : USize).toNat < f.size then showF (fUset f 1 6.5 h) else ""
  let ffset := if h : 2 < f.size then showF (fFset f ⟨2, h⟩ 7.25) else ""
  IO.println s!"float {showF e} {showFA (fData f)} {fuset} {ffset} {cents (fGet f big)} {showF f}"
