--===- Types.lean - Vx Lean frontend ---------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The Vx type of a Lean type, as Lean's compiler writes the type after its `mono` phase. Pass 2
made every type concrete, so a type such as `List UInt64` has no variable.

- `UInt8` to `UInt64` are `u8` to `u64`. `USize` is `u64`, because a Lean `USize` wraps on
  overflow and a Vx `usize` stops the program.
- In this form, `Int8` to `Int64` are already `UInt8` to `UInt64`, and `Char` is `UInt32`. The
  operations say when a value is signed.
- `Float` and `Float32` are `f64` and `f32`. `Bool` is `bool`.
- `Nat` and `Int` are `Nat` and `Int` of `lean_core`. A copy of a large value shares its digits,
  so these types implement `Clone`, not `Copy`.
- A structure or an inductive type becomes a struct (one constructor) or an enum (several), one
  for each list of type arguments: `List UInt64` and `List Nat` are two enums.
- A recursive type, such as `List` or a tree, is an enum. Each constructor with a field that can
  hold the type again holds its fields in a struct inside a `Shared` of `lean_trusted`, so that
  the enum has a finite size. Another constructor, such as `List.nil`, allocates nothing.
- A type implements `Copy` when all its fields do. Otherwise vxlc generates its `Clone`, and
  `Code.lean` decides where the code moves, clones and drops a value. A clone of a `Shared`
  shares the value. The struct in a `Shared` implements `Clone` too, for `take_or_clone`.
- A proof, a type, `Unit` and the IO world have no data at run time. They have no Vx type.
- A function type, such as `UInt64 → UInt64`, is a closure enum (`Closures.lean`).
-/
import Vxlc.Translate.Basic

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.Specialize (dynValName dynValExpr isDynVal)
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

/-- True for `Nat` and `Int`. A type that vxlc declares starts with `l_`, so it never has one of
these names. -/
def isShared : Ty → Bool
  | .named n [] => n.name == "Nat" || n.name == "Int"
  | _ => false

/-- True when a copy of a value of type `ty` needs `clone()`. -/
def needsClone (ty : Ty) : TransM Bool := do
  match ty with
  | .named n [] => return isShared ty || (← get).cloneTypes.contains n.name
  -- `Shared<T>`.
  | .named _ _ => return true
  | _ => return false

/-- The Lean types of the fields of the constructor `ctor`, for the type arguments `args`. A field
whose type depends on an earlier field gets `lcAny`, as `toMonoType` does. -/
def ctorFieldTypes (ctor : ConstructorVal) (args : Array Expr) : CoreM (Array Expr) := do
  -- `toMonoType` looks up each type constant, and `DynVal` is not one of Lean. It keeps `lcAny`.
  -- A field of a type that vxlc does not know is a `DynVal`.
  let args := args.map (·.replace fun e => if isDynVal e then some anyExpr else none)
  let mut ty ← getOtherDeclBaseType ctor.name []
  for i in [:ctor.numParams] do
    let .forallE _ d b _ := ty.headBeta
      | throwError s!"vxlc: {ctor.name} has fewer parameters than its type. This is a bug in vxlc."
    -- Lean erases a parameter that is a function on types, such as `β : α → Type` of `Sigma`. A
    -- field of type `β fst` depends on a value, so it is a `DynVal`.
    let arg := args.getD i erasedExpr
    let arg := if arg.isErased && d.headBeta.isForall then anyExpr else arg
    ty := b.instantiate1 arg
  let mut out := #[]
  for _ in [:ctor.numFields] do
    let .forallE _ d b _ := ty.headBeta
      | throwError s!"vxlc: {ctor.name} has fewer fields than its type. This is a bug in vxlc."
    let field ← toMonoType d
    out := out.push (field.replace fun e => if e.isConstOf ``lcAny then some dynValExpr else none)
    ty := b.instantiate1 anyExpr
  return out

/-- The inductive type that `t` names, with its arguments, or `none` for a type with built-in
support, such as `UInt64` or `Nat`. -/
def inductiveOf? (t : Expr) : CoreM (Option (InductiveVal × Array Expr)) := do
  let .const n _ := t.getAppFn | return none
  if (builtinType? n).isSome || (runtimeType? n).isSome then return none
  let some (.inductInfo info) := (← getEnv).find? n | return none
  return some (info, t.getAppArgs)

/-- The types of the fields of every constructor of `t`. -/
def fieldTypesOf (t : Expr) : CoreM (Array Expr) := do
  let some (info, args) ← inductiveOf? t | return #[]
  let mut out := #[]
  for ctor in info.ctors do
    let some (.ctorInfo c) := (← getEnv).find? ctor | continue
    out := out ++ (← ctorFieldTypes c args)
  return out

/-- True when a value of type `u` can hold a value of type `t`, or is one. -/
partial def reaches (u t : Expr) : CoreM Bool := do
  let rec go (todo : List Expr) (seen : Std.HashSet Expr) : CoreM Bool := do
    match todo with
    | [] => return false
    | u :: rest =>
      if u == t then return true
      if seen.contains u then return ← go rest seen
      go ((← fieldTypesOf u).toList ++ rest) (seen.insert u)
  go [u] {}

/-- True when a value of type `t` can hold another value of type `t`, so that `t` is recursive.
Two types that hold each other are both recursive. -/
def isRecursive (t : Expr) : CoreM Bool := do
  (← fieldTypesOf t).anyM (reaches · t)

/-- The text of a type in the name of a Vx type, such as `UInt64` for `List UInt64`. -/
partial def typeText (t : Expr) : String :=
  match t.getAppFn with
  | .forallE _ d b _ => s!"({typeText d}->{typeText b})"
  | .const n _ =>
    let args := t.getAppArgs
    if n == dynValName then "DynVal" else
    if args.isEmpty then n.toString else s!"{n}({",".intercalate (args.toList.map typeText)})"
  | _ => "_"

/-- The text of a type in the name of a closure enum, such as `UInt64_UInt64_to_Nat` for
`UInt64 → UInt64 → Nat`. A function type inside another type is `fn_..._end`. -/
partial def closureText (t : Expr) : String :=
  match t with
  | .forallE .. =>
    let rec go (t : Expr) (doms : Array String) : String :=
      match t with
      | .forallE _ d b _ => go b (doms.push (inner d))
      | t => s!"{"_".intercalate doms.toList}_to_{inner t}"
    go t #[]
  | t => inner t
where
  inner (t : Expr) : String :=
    match t.getAppFn with
    | .forallE .. => s!"fn_{closureText t}_end"
    | .const n _ =>
      let n := if n == dynValName then "DynVal" else n.mangle ""
      "_".intercalate (n :: t.getAppArgs.toList.map inner)
    | _ => "erased"

/-- The name of the closure enum of the function type `t` (from `normType`), with argument type
`dom` and result type `cod`. Registers the enum the first time. Every closure enum implements
`Clone`, because vxlc learns its variants only at the end. -/
def closureType (t dom cod : Expr) : TransM VxIdent := do
  if let some c := (← get).closureTypes[t]? then return c.name
  let name ← ident s!"clo_{closureText t}"
  modify fun s => { s with
    closureTypes := s.closureTypes.insert t { name, dom := normType dom, cod := normType cod }
    cloneTypes := s.cloneTypes.insert name.name }
  return name

mutual

/-- The Vx type of the Lean type `t`, or `none` when a value of `t` has no data at run time.
`fn` is the Lean function that needs the type, for the error message. -/
partial def lowerType (fn : Name) (t : Expr) : TransM (Option Ty) := do
  match t with
  | .const n _ =>
    if n == dynValName then
      modify fun s => { s with dynUsed := true, cloneTypes := s.cloneTypes.insert "DynVal" }
      return some (.named (← ident "DynVal") [])
    if let some (module, name) := runtimeType? n then
      useRuntime module
      return some (.named (← ident name) [])
    match builtinType? n with
    | some ty => return ty
    | none => return some (← declareType fn t)
  -- Lean marks a borrowed parameter of a C function this way.
  | .mdata _ inner => lowerType fn inner
  | .forallE _ d b _ =>
    if b.hasLooseBVars then
      fail fn s!"it uses the function type {t}, whose result type depends on the argument."
    return some (.named (← closureType (normType t) d b) [])
  | .app .. =>
    if t.isAppOf ``EST.Out then
      fail fn "it uses IO outside main. IO comes later."
    if t.getAppFn.isConst then return some (← declareType fn t)
    fail fn s!"it uses the type {t}, which vxlc cannot translate yet."
  | _ => fail fn s!"it uses the type {t}, which vxlc cannot translate yet."

/-- The struct or the enum of the Lean type `t`, such as `List UInt64`. Declares it the first
time. -/
partial def declareType (fn : Name) (t : Expr) : TransM Ty := do
  if let some decl := (← get).types[t]? then return .named decl.name []
  let .const n _ := t.getAppFn
    | fail fn s!"it uses the type {t}, which vxlc cannot translate yet."
  let args := t.getAppArgs
  let some (.inductInfo info) := (← getEnv).find? n
    | fail fn s!"it uses the type {t}, which vxlc cannot translate yet."
  if info.numIndices != 0 then
    fail fn s!"it uses the type {n}, which has indices. Types with indices come later."
  if args.any fun a => a.isConstOf ``lcAny then
    throwError s!"vxlc: {fn} uses the type {t}, whose type argument is not known. Pass 2 gives \
      each such type DynVal, so this is a bug in vxlc."
  let name ← if args.isEmpty then globalName n
    else ident (Name.str n s!"_vx_{",".intercalate (args.toList.map typeText)}").mangle
  let recursive ← isRecursive t
  if recursive then
    -- Before the fields, which can name this type again.
    modify fun s => { s with types := s.types.insert t (.enum name #[]),
                             cloneTypes := s.cloneTypes.insert name.name }
    useTrusted "shared"
  let ctorInfos ← info.ctors.toArray.mapM fun ctor => do
    let some (.ctorInfo c) := (← getEnv).find? ctor
      | throwError s!"vxlc: {ctor} is not a constructor. This is a bug in vxlc."
    return c
  let fieldName (i : Nat) : TransM VxIdent := do
    let env ← getEnv
    let names := if isStructure env n then getStructureFields env n else #[]
    match names[i]? with
    | some f => if info.ctors.length == 1 then memberName f else ident s!"f{i}"
    | none => ident s!"f{i}"
  let decl ← match recursive, ctorInfos with
    | false, #[ctor] =>
      let types ← ctorFieldTypes ctor args
      let fields ← types.mapIdxM fun i ty => do
        let some vxTy ← lowerType fn ty | return none
        return some (← fieldName i, vxTy)
      pure (TypeDecl.struct name ctor.name fields)
    | _, ctors =>
      let layouts ← ctors.mapM fun ctor => do
        let leanTypes ← ctorFieldTypes ctor args
        let types ← leanTypes.mapM (lowerType fn)
        let variant ← memberName ctor.name
        -- Only a constructor with a field that can hold this type again goes on the heap.
        let cyclic ← leanTypes.anyM (reaches · t)
        if !recursive || !cyclic then
          return { ctor := ctor.name, variant, fields := types : CtorLayout }
        let boxName ← ident s!"{name.name}_{variant.name}"
        let names ← types.mapIdxM fun i ty => do
          if ty.isSome then return some (← fieldName i) else return none
        let fields := (names.zip types).toList.filterMap fun
          | (some f, some ty) => some (f, ty)
          | _ => none
        addItem (0, boxName.name) (.struct { name := boxName, fields })
        -- `take_or_clone` clones the struct when other owners share the cell.
        declareClone (.struct boxName ctor.name (fields.toArray.map some))
        return { ctor := ctor.name, variant, fields := types, boxed := some (boxName, names) }
      pure (TypeDecl.enum name layouts)
  modify fun s => { s with types := s.types.insert t decl }
  let fieldTys : List Ty := match decl with
    | .struct _ _ fields => fields.toList.filterMap (·.map (·.2))
    | .enum _ ctors => ctors.toList.flatMap fun c => c.fields.toList.filterMap id
  let clone := recursive || (← fieldTys.anyM needsClone)
  if clone then modify fun s => { s with cloneTypes := s.cloneTypes.insert name.name }
  let sharedName ← ident "Shared"
  let item := match decl with
    | .struct name _ fields =>
      Item.struct { name, fields := fields.toList.filterMap id }
    | .enum name ctors =>
      let variants := ctors.toList.map fun c => match c.boxed with
        | some (box, _) => (c.variant, [Ty.named sharedName [.named box []]])
        | none => (c.variant, c.fields.toList.filterMap id)
      Item.enum { name, variants }
  addItem (0, name.name) item
  if clone then declareClone decl
  else addItem (0, name.name ++ " copy") (.implCopy name)
  return .named name []

/-- `impl Clone` for the type `decl`, and its helper function `clone_<name>`. A field that is
`Copy` is copied, and any other field is cloned. -/
partial def declareClone (decl : TypeDecl) : TransM Unit := do
  let name := decl.name
  let helper ← ident s!"clone_{name.name}"
  let v ← ident "v"
  let copyOf (e : VxExpr) (ty : Ty) : TransM VxExpr := do
    if ← needsClone ty then return .methodCall e (← ident "clone") [] else return e
  let body ← match decl with
    | .struct _ _ fields => do
      let mut values := #[]
      for field in fields do
        if let some (f, ty) := field then
          values := values.push (f, ← copyOf (.field (.var v) f) ty)
      pure [Stmt.ret (some (.structLit name values.toList))]
    | .enum _ ctors => do
      let mut arms := #[]
      let sharedName ← ident "Shared"
      for c in ctors do
        let tys : Array Ty := match c.boxed with
          | some (box, _) => #[.named sharedName [.named box []]]
          | none => c.fields.filterMap id
        let binds ← tys.mapIdxM fun i _ => ident s!"a{i}"
        let mut values := #[]
        for (b, ty) in binds.zip tys do
          -- The match is on a reference, so each field is a reference.
          values := values.push (← if ← needsClone ty then copyOf (.var b) ty
            else pure (.deref (.var b)))
        arms := arms.push (Pattern.variant name [] c.variant (binds.toList.map .bind),
          [Stmt.ret (some (.variant name [] c.variant values.toList))])
      pure [Stmt.matchOn (.var v) arms.toList]
  addItem (1, helper.name)
    (.fn { name := helper, params := [{ name := v, ty := .ref false (.named name []) }],
           ret := .value (.named name []), body })
  addItem (0, name.name ++ " clone") (.implClone name helper)

end

/-- The declaration of the type `t`, which `declareType` made. -/
def typeDecl (fn : Name) (t : Expr) : TransM TypeDecl := do
  discard <| declareType fn t
  let some decl := (← get).types[t]?
    | throwError s!"vxlc: the type {t} has no declaration. This is a bug in vxlc."
  return decl

end Vxlc.Translate
