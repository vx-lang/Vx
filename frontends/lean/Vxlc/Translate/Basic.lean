--===- Basic.lean - Vx Lean frontend ---------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The state of a translation from Lean's compiled code to Vx, and the names that vxlc gives.

vxlc reads each Lean function in the form that Lean's compiler has after its `mono` phase
(`Lean.Compiler.LCNF`). In that form, type classes are gone, proofs are erased, and the code is
made of `let`, `cases`, `return`, join points (`jp`) and jumps to them (`jmp`).

Names:
- A Lean function, structure or inductive type gets Lean's own C name (`Name.mangle`), such as
  `l_check__add`. Every such name starts with `l_`.
- A join point that becomes a helper function, or a state of a loop, gets a name that starts with
  `jp_`. It never equals a name that starts with `l_`.
- The state enum of a loop is `state_<f>`, and the function that merges a tail-call group is
  `loop_<f>`, where `<f>` is the Vx name of the first function of the group.
- The enum of a Lean function type is `clo_<type>`, such as `clo_UInt64_to_UInt64`. Its
  functions are `apply_<enum>` and `make_<enum>_<variant>` (`Closures.lean`).
- A local variable is `x<n>`. Lean's local names do not matter for the meaning.
- A field or a constructor keeps its last Lean name when Vx accepts it. Otherwise it gets a `_` in
  front. Lean's mangling writes a `_` as `__`, so a mangled name never starts with one `_`.
-/
import Lean
import Vxlc.IR.VxAST
import Vxlc.Specialize.Pass

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.IR hiding Expr Ident Param

/-- The names of the Vx syntax tree that Lean also uses. -/
abbrev VxExpr := Vxlc.IR.Expr
abbrev VxIdent := Vxlc.IR.Ident
abbrev VxParam := Vxlc.IR.Param

/-- A constructor of a type that vxlc declares as an enum. -/
structure CtorLayout where
  ctor : Name
  variant : VxIdent
  /-- One entry for each field of the constructor, in order. A field that Lean erased, such as a
  proof, has `none`. -/
  fields : Array (Option Ty)
  /-- For a recursive type: the struct that holds the fields on the heap, inside a `Shared`, and
  the name of each field in it. A constructor with no data has none. -/
  boxed : Option (VxIdent × Array (Option VxIdent)) := none

/-- A struct or an enum that vxlc declares for a Lean structure or inductive type. -/
inductive TypeDecl where
  /-- A type with one constructor and no recursion. `fields` has one entry for each field of the
  constructor, in order. A field that Lean erased, such as a proof, has `none`. -/
  | struct (name : VxIdent) (ctor : Name) (fields : Array (Option (VxIdent × Ty)))
  /-- A type with several constructors, or a recursive type. -/
  | enum (name : VxIdent) (ctors : Array CtorLayout)

def TypeDecl.name : TypeDecl → VxIdent
  | .struct n .. | .enum n .. => n

/-- A variant of a closure enum: the Lean function that it calls, and how many of the function's
arguments it holds. -/
structure ClosureVariant where
  target : Name
  captured : Nat
  deriving Inhabited

/-- The enum of one Lean function type `dom → cod`, such as `UInt64 → UInt64`. -/
structure ClosureType where
  name : VxIdent
  dom : Expr
  cod : Expr
  variants : Array ClosureVariant := #[]

structure State where
  /-- The declared types, by their Lean type, such as `List UInt64`. -/
  types : Std.HashMap Expr TypeDecl := {}
  /-- The declared types that implement `Clone` and not `Copy`, by Vx name. -/
  cloneTypes : Std.HashSet String := {}
  /-- The copies of the functions that pass 2 made, and the copies that it could not make. -/
  copies : NameMap (Decl .pure) := {}
  failedCopies : NameMap String := {}
  /-- The Vx items, each with the key that sorts it: types first, then functions, each by name. -/
  items : Array ((Nat × String) × Item) := #[]
  /-- The Lean functions that are translated, or wait in `queue`. -/
  seen : NameSet := {}
  queue : Array Name := #[]
  /-- The Lean functions that vxlc translated. vxlc translates a tail-call group at once, so a
  function in `queue` can already be here. -/
  lowered : NameSet := {}
  /-- The functions that each function calls in tail position (`Loops.lean`). -/
  tailCallees : NameMap (Array Name) := {}
  /-- The modules of `lean_core` that the code uses, such as `prim` and `nat`. -/
  runtime : NameSet := {}
  /-- The modules of `lean_trusted` that the code uses, such as `shared`. -/
  trusted : NameSet := {}
  /-- True when the code uses `DynVal`. Then vxlc declares it at the end, with one variant for
  each erased form in `dynVariants`, in order. -/
  dynUsed : Bool := false
  dynVariants : Array (VxIdent × Option Ty) := #[]
  /-- The variant of `DynVal` for each erased form, by its Lean type. -/
  dynVariantOf : Std.HashMap Expr (VxIdent × Option Ty) := {}
  /-- The conversion functions that vxlc generated, by name. -/
  converters : Std.HashSet String := {}
  /-- The enum of each function type that the code uses, by its Lean type (`normType`). vxlc
  declares them at the end, when it knows every variant. -/
  closureTypes : Std.HashMap Expr ClosureType := {}
  /-- For each parameter of each function, true when the function only borrows it
  (`Borrow.lean`). -/
  borrowed : NameMap (Array Bool) := {}
  /-- The functions whose borrowed parameters `Borrow.lean` is finding now. -/
  borrowsInProgress : NameSet := {}
  /-- True when `main` prints the number of allocated cells at its end (`--count-allocations`). -/
  countAllocations : Bool := false
  /-- True when the code calls `core::mem::drop`. -/
  dropUsed : Bool := false

abbrev TransM := StateRefT State CoreM

/-- Stop the translation with a message that names the Lean function. -/
def fail (fn : Name) (msg : String) : TransM α :=
  throwError s!"vxlc: cannot translate the Lean function {fn}: {msg}"

/-- The Vx name `s`, or an error. A name that vxlc builds is always valid, so an error here is a
bug in vxlc. -/
def ident (s : String) : TransM VxIdent :=
  match Vxlc.IR.Ident.ofString? s with
  | some i => pure i
  | none => throwError s!"vxlc: '{s}' is not a Vx name. This is a bug in vxlc."

/-- The Vx name of a Lean function or type. -/
def globalName (n : Name) : TransM VxIdent :=
  ident (n.mangle)

/-- The Vx name of a field or a constructor: its last Lean name, with `_` in front when Vx would
not accept it as it is. -/
def memberName (n : Name) : TransM VxIdent := do
  let last := match n with
    | .str _ s => Name.mkSimple s
    | _ => n
  let plain := last.mangle ""
  match Vxlc.IR.Ident.ofString? plain with
  | some i => pure i
  | none => ident ("_" ++ plain)

/-- Ask for the Lean function `n` to be translated, once. -/
def enqueue (n : Name) : TransM Unit := do
  unless (← get).seen.contains n do
    modify fun s => { s with seen := s.seen.insert n, queue := s.queue.push n }

/-- Import the module `m` of `lean_core`, such as `nat`. -/
def useRuntime (m : String) : TransM Unit :=
  modify fun s => { s with runtime := s.runtime.insert (Name.mkSimple m) }

/-- Import the module `m` of `lean_trusted`, such as `shared`. -/
def useTrusted (m : String) : TransM Unit :=
  modify fun s => { s with trusted := s.trusted.insert (Name.mkSimple m) }

/-- The Lean code of the function `n`: its copy from pass 2, or Lean's own form for a function
that Lean writes in C. -/
def getDecl? (n : Name) : TransM (Option (Decl .pure)) := do
  if let some d := (← get).copies.find? n then return some d
  if let some msg := (← get).failedCopies.find? n then
    throwError s!"vxlc: cannot translate the Lean function {n}: {msg}"
  getMonoDecl? n

/-- `getDecl? n` without the error: `none` for a copy that pass 2 could not make. -/
def peekDecl? (n : Name) : TransM (Option (Decl .pure)) := do
  if let some d := (← get).copies.find? n then return some d
  if (← get).failedCopies.contains n then return none
  getMonoDecl? n

/-- `t` with the same name on every binder of a function type, so that two equal function types
are equal `Expr`s. -/
partial def normType (t : Expr) : Expr :=
  t.replace fun
    | .forallE _ d b _ => some (.forallE `a (normType d) (normType b) .default)
    | .mdata _ e => some (normType e)
    | _ => none

def addItem (sortKey : Nat × String) (item : Item) : TransM Unit :=
  modify fun s => { s with items := s.items.push (sortKey, item) }

end Vxlc.Translate
