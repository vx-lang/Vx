--===- Types.lean - Vx Lean frontend ---------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The Vx type of a Lean type, as Lean's compiler writes the type after its `mono` phase.

- `UInt8` to `UInt64` are `u8` to `u64`. `USize` is `u64`, because a Lean `USize` wraps on
  overflow and a Vx `usize` stops the program.
- In this form, `Int8` to `Int64` are already `UInt8` to `UInt64`, and `Char` is `UInt32`. The
  operations say when a value is signed.
- `Float` and `Float32` are `f64` and `f32`. `Bool` is `bool`.
- `Nat` and `Int` are `Nat` and `Int` of `lean_core`. A copy of a large value shares its digits,
  so these types implement `Clone`, not `Copy`. vxlc clones such a value at each use.
- A structure or an inductive type without parameters and without recursion becomes a struct (one
  constructor) or an enum (several). Each one implements `Copy`, because all its fields are
  numbers or other such types.
- A proof, a type, `Unit` and the IO world have no data at run time. They have no Vx type.
-/
import Vxlc.Translate.Basic

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.IR hiding Expr Ident Param

/-- The Vx type of a Lean type with built-in support, such as `UInt8`. The outer `none` means
that `n` has no built-in support. The inner `none` means that the type has no data at run
time. -/
def builtinType? (n : Name) : Option (Option Ty) :=
  match n with
  | ``UInt8 => some (some (.int .u8))
  | ``UInt16 => some (some (.int .u16))
  | ``UInt32 => some (some (.int .u32))
  | ``UInt64 => some (some (.int .u64))
  | ``USize => some (some (.int .u64))
  | ``Float => some (some (.float .f64))
  | ``Float32 => some (some (.float .f32))
  | ``Bool => some (some .bool)
  | ``lcErased | ``lcVoid | ``PUnit | ``Unit => some none
  | _ => none

/-- The `lean_core` module and type of Lean's `Nat` and `Int`. -/
def runtimeType? (n : Name) : Option (String × String) :=
  match n with
  | ``Nat => some ("nat", "Nat")
  | ``Int => some ("int", "Int")
  | _ => none

/-- True for `Nat` and `Int`: a copy of a value needs `clone()`. A type that vxlc declares starts
with `l_`, so it never has one of these names. -/
def isShared : Ty → Bool
  | .named n [] => n.name == "Nat" || n.name == "Int"
  | _ => false

/-- True when a field of the type `decl` is a `Nat` or an `Int`. -/
def holdsShared : TypeDecl → Bool
  | .struct _ _ fields => fields.any fun
    | some (_, ty) => isShared ty
    | none => false
  | .enum _ ctors => ctors.any fun (_, _, tys) => tys.any fun
    | some ty => isShared ty
    | none => false

/-- The types of the fields of constructor `ctor`, from Lean's `mono` form of its type. -/
private def fieldTypes (ctor : Name) : TransM (Array Expr) := do
  return getParamTypes (← getOtherDeclMonoType ctor)

mutual

/-- The Vx type of the Lean type `t`, or `none` when a value of `t` has no data at run time.
`fn` is the Lean function that needs the type, for the error message. -/
partial def lowerType (fn : Name) (t : Expr) : TransM (Option Ty) := do
  match t with
  | .const n _ =>
    if let some (module, name) := runtimeType? n then
      useRuntime module
      return some (.named (← ident name) [])
    match builtinType? n with
    | some ty => return ty
    | none => return some (← declareType fn n)
  -- Lean marks a borrowed parameter of a C function this way.
  | .mdata _ inner => lowerType fn inner
  | .forallE .. => fail fn s!"it uses a function value of type {t}. Closures come later."
  | _ =>
    if t.isAppOf ``EST.Out then
      fail fn "it uses IO outside main. IO comes later."
    fail fn s!"it uses the type {t}. Types with parameters, such as Option, come later."

/-- The struct or the enum of the Lean type `n`. Declares it the first time. -/
partial def declareType (fn : Name) (n : Name) : TransM Ty := do
  if let some decl := (← get).types.find? n then
    return .named (match decl with | .struct name .. | .enum name .. => name) []
  let some (.inductInfo info) := (← getEnv).find? n
    | fail fn s!"it uses the type {n}, which vxlc cannot translate yet."
  if info.numParams != 0 || info.numIndices != 0 then
    fail fn s!"it uses the type {n}, which has parameters. Types with parameters come later."
  if info.isRec || info.all.length > 1 then
    fail fn s!"it uses the recursive type {n}. Recursive types come later."
  let name ← globalName n
  let decl ← match info.ctors with
    | [ctor] =>
      let names := getStructureFields (← getEnv) n
      let types ← fieldTypes ctor
      let fields ← types.mapIdxM fun i ty => do
        let some vxTy ← lowerType fn ty | return none
        let field ← match names[i]? with
          | some f => memberName f
          | none => ident s!"f{i}"
        return some (field, vxTy)
      pure (TypeDecl.struct name ctor fields)
    | ctors =>
      let variants ← ctors.toArray.mapM fun ctor => do
        let types ← (← fieldTypes ctor).mapM (lowerType fn)
        return (ctor, ← memberName ctor, types)
      pure (TypeDecl.enum name variants)
  if holdsShared decl then
    fail fn s!"it uses the type {n}, which holds a Nat or an Int. Such types come later."
  modify fun s => { s with types := s.types.insert n decl }
  let item := match decl with
    | .struct name _ fields =>
      Item.struct { name, fields := fields.toList.filterMap id }
    | .enum name ctors =>
      let variants := ctors.toList.map fun (_, v, tys) => (v, tys.toList.filterMap id)
      Item.enum { name, variants }
  addItem (0, name.name) item
  addItem (0, name.name ++ " copy") (.implCopy name)
  return .named name []

end

/-- The declaration of the type `n`, which `declareType` made. -/
def typeDecl (fn : Name) (n : Name) : TransM TypeDecl := do
  discard <| declareType fn n
  let some decl := (← get).types.find? n
    | throwError s!"vxlc: the type {n} has no declaration. This is a bug in vxlc."
  return decl

end Vxlc.Translate
