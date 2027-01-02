--===- Dyn.lean - Vx Lean frontend -----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
`DynVal`: a value whose type vxlc does not know (section 3.4 of the plan).

- The erased form of an inductive type `I` is `I` with `DynVal` for each type parameter, such as
  `List DynVal`. A scalar, a `Nat` and a type without parameters are their own erased form.
- `DynVal` is a generated enum with one variant for each erased form that the program uses, and
  `Erased` for a value with no data. A variant holds a struct or an enum in a `Shared`, so that
  `DynVal` can hold a type that holds `DynVal`.
- vxlc converts a value where its type and the type of the place that it goes to differ: an
  argument, a field, a result. `convert` makes a conversion function for each pair of types.
  - To `DynVal`: convert to the erased form, and put it in its variant.
  - From `DynVal`: take the erased form out of its variant, then convert it. Another variant is a
    bug in vxlc, and the program stops there.
  - Between two forms of one type, such as `List UInt64` and `List DynVal`: rebuild the value,
    and convert each field.
-/
import Vxlc.Translate.Types

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.Specialize (dynValName dynValExpr isDynVal)
open Vxlc.IR hiding Expr Ident Param

def hasDynVal (t : Expr) : Bool := (t.find? isDynVal).isSome

/-- The erased form of the inductive type `n`: `DynVal` for each type parameter. -/
def erasedOfInductive (n : Name) : TransM Expr := do
  let some (.inductInfo info) := (← getEnv).find? n | return mkConst n
  if (builtinType? n).isSome || (runtimeType? n).isSome then return mkConst n
  let mut ty ← getOtherDeclBaseType n []
  let mut args := #[]
  for _ in [:info.numParams] do
    let .forallE _ d b _ := ty.headBeta | break
    args := args.push (if d.isErased || d.isSort then dynValExpr else erasedExpr)
    ty := b.instantiate1 args.back!
  return mkAppN (mkConst n) args

/-- The erased form of the Lean type `t`. -/
def erasedForm (t : Expr) : TransM Expr := do
  if isDynVal t then return t
  let some (info, _) ← inductiveOf? t | return t
  erasedOfInductive info.name

private def dynName : TransM VxIdent := ident "DynVal"

/-- `DynVal::Erased`. -/
def dynErased (fn : Name) : TransM VxExpr := do
  discard <| lowerType fn dynValExpr
  return .variant (← dynName) [] (← ident "Erased") []

private def isSharedTy : Ty → Bool
  | .named n [_] => n.name == "Shared"
  | _ => false

/-- The variant of `DynVal` that holds the erased form `ef`, and what it holds. -/
def dynVariant (fn : Name) (ef : Expr) : TransM (VxIdent × Option Ty) := do
  if let some v := (← get).dynVariantOf[ef]? then return v
  discard <| lowerType fn dynValExpr
  let v ← match ← lowerType fn ef with
    | none => pure (← ident "Erased", none)
    | some ty =>
      let (text, boxed) ← match ty with
        | .int t => pure (t.name, false)
        | .bool => pure ("bool", false)
        | .float .f32 => pure ("f32", false)
        | .float .f64 => pure ("f64", false)
        | .named n [] => pure (n.name, !isShared ty)
        | _ => throwError s!"vxlc: a DynVal cannot hold a value of {ef} yet. This is a bug in vxlc."
      if boxed then useTrusted "shared"
      let shared ← ident "Shared"
      let payload := if boxed then Ty.named shared [ty] else ty
      pure (← ident s!"v_{text}", some payload)
  modify fun s => { s with
    dynVariantOf := s.dynVariantOf.insert ef v
    dynVariants := if v.2.isNone || s.dynVariants.any (·.1.name == v.1.name) then s.dynVariants
      else s.dynVariants.push v }
  return v

/-- `e` of type `ty` as a value of its own: a clone when the type is not `Copy`. -/
private def copied (e : VxExpr) (ty : Ty) : TransM VxExpr := do
  if ← needsClone ty then return .methodCall e (← ident "clone") [] else return e

/-- The function `name`, unless vxlc made it already. Returns true when the caller must make it. -/
private def claimConverter (name : VxIdent) : TransM Bool := do
  if (← get).converters.contains name.name then return false
  modify fun s => { s with converters := s.converters.insert name.name }
  return true

private def vxName (fn : Name) (t : Expr) : TransM VxIdent := do
  match ← lowerType fn t with
  | some (.named n []) => pure n
  | some (.int t) => ident t.name
  | some .bool => ident "bool"
  | some (.float .f32) => ident "f32"
  | some (.float .f64) => ident "f64"
  | _ => throwError s!"vxlc: vxlc cannot convert a value of {t}. This is a bug in vxlc."

mutual

/-- `e`, a value of the Lean type `src`, as a value of the Lean type `dst`. -/
partial def convert (fn : Name) (e : VxExpr) (src dst : Expr) : TransM VxExpr := do
  if src == dst then return e
  if isDynVal dst then return ← toDyn fn e src
  if isDynVal src then return ← fromDyn fn e dst
  -- Before `DynVal`, two types that differ needed no conversion, such as `Bool` and `Decidable p`.
  if !hasDynVal src && !hasDynVal dst then return e
  if src.isForall || dst.isForall then
    fail fn s!"it uses a closure of type {src} as a closure of type {dst}. vxlc cannot convert \
      a closure to another function type yet."
  let (some (si, sargs), some (di, dargs)) := (← inductiveOf? src, ← inductiveOf? dst)
    | throwError s!"vxlc: {fn} uses a value of {src} as a value of {dst}. This is a bug in vxlc."
  unless si.name == di.name do
    throwError s!"vxlc: {fn} uses a value of {src} as a value of {dst}. This is a bug in vxlc."
  let some srcTy ← lowerType fn src | return e
  let some dstTy ← lowerType fn dst
    | throwError s!"vxlc: {dst} has no data, but {src} has. This is a bug in vxlc."
  let helper ← ident s!"conv_{(← vxName fn src).name}_to_{(← vxName fn dst).name}"
  if ← claimConverter helper then
    let v ← ident "v"
    let body ← match ← typeDecl fn src, ← typeDecl fn dst with
      | .struct _ ctor sf, .struct dn _ df => do
        let some (.ctorInfo c) := (← getEnv).find? ctor
          | throwError s!"vxlc: {ctor} is not a constructor. This is a bug in vxlc."
        let st ← ctorFieldTypes c sargs
        let dt ← ctorFieldTypes c dargs
        let mut values := #[]
        for i in [:df.size] do
          let some (g, _) := df[i]! | continue
          let value ← match sf[i]! with
            | some (f, fty) => convert fn (← copied (.field (.var v) f) fty) st[i]! dt[i]!
            | none => dynErased fn
          values := values.push (g, value)
        pure [Stmt.ret (some (.structLit dn values.toList))]
      | .enum sn sc, .enum dn dc => do
        let mut arms := #[]
        for (s, d) in sc.zip dc do
          let some (.ctorInfo c) := (← getEnv).find? s.ctor
            | throwError s!"vxlc: {s.ctor} is not a constructor. This is a bug in vxlc."
          let st ← ctorFieldTypes c sargs
          let dt ← ctorFieldTypes c dargs
          -- The pattern, and the value of each field that has data.
          let mut pats := #[]
          let mut reads : Array (Option VxExpr) := #[]
          match s.boxed with
          | some (_, names) =>
            let cell ← ident "cell"
            pats := #[Pattern.bind cell]
            for (f, fty) in names.zip s.fields do
              match f, fty with
              | some f, some fty =>
                reads := reads.push (some (← copied
                  (.field (.methodCall (.var cell) (← ident "get") []) f) fty))
              | _, _ => reads := reads.push none
          | none =>
            for i in [:s.fields.size] do
              if s.fields[i]!.isSome then
                let a ← ident s!"a{i}"
                pats := pats.push (.bind a)
                reads := reads.push (some (.var a))
              else reads := reads.push none
          let mut values := #[]
          for i in [:d.fields.size] do
            if d.fields[i]!.isNone then
              values := values.push none
              continue
            let value ← match reads[i]! with
              | some r => convert fn r st[i]! dt[i]!
              | none => dynErased fn
            values := values.push (some value)
          let built ← match d.boxed with
            | some (box, names) =>
              let fields := (names.zip values).toList.filterMap fun
                | (some f, some x) => some (f, x)
                | _ => none
              let cell := Vxlc.IR.Expr.assocCall (.named (← ident "Shared") [.named box []])
                (← ident "new") [.structLit box fields]
              pure (Vxlc.IR.Expr.variant dn [] d.variant [cell])
            | none => pure (.variant dn [] d.variant (values.toList.filterMap id))
          arms := arms.push (Pattern.variant sn [] s.variant pats.toList, [Stmt.ret (some built)])
        pure [Stmt.matchOn (.var v) arms.toList]
      | _, _ => throwError s!"vxlc: {src} and {dst} have different layouts. This is a bug in vxlc."
    let params := [{ name := v, ty := srcTy : VxParam }]
    addItem (1, helper.name) (.fn { name := helper, params, ret := .value dstTy, body })
  return .call helper [e]

/-- `e`, a value of the Lean type `src`, in a `DynVal`. -/
partial def toDyn (fn : Name) (e : VxExpr) (src : Expr) : TransM VxExpr := do
  let ef ← erasedForm src
  let (variant, payload) ← dynVariant fn ef
  let some payload := payload | dynErased fn
  let inner ← convert fn e src ef
  let new ← ident "new"
  let inner := if isSharedTy payload then Vxlc.IR.Expr.assocCall payload new [inner] else inner
  return .variant (← dynName) [] variant [inner]

/-- `e`, a `DynVal`, as a value of the Lean type `dst`. -/
partial def fromDyn (fn : Name) (e : VxExpr) (dst : Expr) : TransM VxExpr := do
  let ef ← erasedForm dst
  let (variant, payload) ← dynVariant fn ef
  let some payload := payload
    | throwError s!"vxlc: {fn} reads a value of {dst} from a DynVal, but {dst} has no data. \
        This is a bug in vxlc."
  let some efTy ← lowerType fn ef
    | throwError s!"vxlc: {ef} has no Vx type. This is a bug in vxlc."
  let helper ← ident s!"from_dyn_{variant.name}"
  if ← claimConverter helper then
    let d ← ident "d"
    let a ← ident "a"
    -- `get` gives a reference: a `Copy` value is read through it, and any other is cloned.
    let get := Vxlc.IR.Expr.methodCall (.var a) (← ident "get") []
    let value ← if !isSharedTy payload then pure (Vxlc.IR.Expr.var a)
      else if ← needsClone efTy then pure (.methodCall get (← ident "clone") [])
      else pure (.deref get)
    useRuntime "prim"
    let wrong := [Stmt.ret (some (.call (← ident "lean_internal_panic_unreachable") []))]
    let dn ← dynName
    let body := [Stmt.matchOn (.var d)
      [(.variant dn [] variant [.bind a], [.ret (some value)]), (.wildcard, wrong)]]
    let params := [{ name := d, ty := .named dn [] : VxParam }]
    addItem (1, helper.name) (.fn { name := helper, params, ret := .value efTy, body })
  convert fn (.call helper [e]) ef dst

end

/-- Declare `DynVal`, its variants and its `Clone`, when the code uses it. -/
def declareDynVal : TransM Unit := do
  let st ← get
  unless st.dynUsed do return
  let name ← dynName
  let erased ← ident "Erased"
  let variants := (erased, []) :: st.dynVariants.toList.map fun (v, p) => (v, p.toList)
  addItem (0, name.name) (.enum { name, variants })
  let helper ← ident "clone_DynVal"
  let v ← ident "v"
  let a ← ident "a"
  let mut arms := #[(Pattern.variant name [] erased [], [Stmt.ret (some (.variant name [] erased []))])]
  for (variant, payload) in st.dynVariants do
    let some ty := payload | continue
    -- The match is on a reference, so `a` is a reference.
    let value ← if ← needsClone ty then pure (Vxlc.IR.Expr.methodCall (.var a) (← ident "clone") [])
      else pure (.deref (.var a))
    arms := arms.push (.variant name [] variant [.bind a],
      [.ret (some (.variant name [] variant [value]))])
  let params := [{ name := v, ty := .ref false (.named name []) : VxParam }]
  let body := [Stmt.matchOn (.var v) arms.toList]
  addItem (1, helper.name) (.fn { name := helper, params, ret := .value (.named name []), body })
  addItem (0, name.name ++ " clone") (.implClone name helper)

end Vxlc.Translate
