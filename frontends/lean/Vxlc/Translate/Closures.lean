--===- Closures.lean - Vx Lean frontend -------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Lean closures become values of generated enums (section 4.2 of the plan).

A Vx closure that captures a variable cannot leave its function, and Vx has no trait objects. So
each Lean function type `A → R` that the program uses gets an enum `clo_<type>`:

- Each variant names one Lean function `f`, and holds the first `k` arguments of `f`. A partial
  application `f a₁ ... aₖ` builds that variant with `make_<enum>_<variant>`.
- `apply_<enum>(c, a)` gives the closure `c` one more argument. When `f` then has all its
  arguments, `apply` calls `f`. Otherwise it builds the variant of `f` with `k + 1` arguments,
  in the enum of `R`.
- A variant whose arguments can hold a closure of its own enum, such as `compose f g`, holds them
  in a struct inside a `Shared`. Then the enum has a finite size.

The variants of an enum depend on the whole program, so vxlc declares the enums at the end. It
sorts the variants by the Lean name of the function. A partial application of an operation that Lean
writes in C, such as `UInt64.add 5`, goes through a generated function that calls it with all its
arguments (`wrapperFor`).
-/
import Vxlc.Translate.Dyn
import Vxlc.Translate.Ownership

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.Specialize (isDynVal)
open Vxlc.IR hiding Expr Ident Param

/-- The type that a function of type `t` with `n` parameters returns. -/
def resultAfter (t : Expr) : Nat → Expr
  | 0 => t
  | n + 1 => match t with
    | .forallE _ _ b _ => resultAfter b n
    | _ => t

/-- The function type of `decl` after its first `k` arguments. -/
def typeAfter (decl : Decl .pure) (k : Nat) : Expr :=
  let ret := resultAfter decl.type decl.params.size
  normType (decl.params[k:].foldr (fun p acc => .forallE `a p.type acc .default) ret)

/-- The function `make_<enum>_<variant>`, which builds a variant. -/
def makeName (enum variant : VxIdent) : TransM VxIdent :=
  ident s!"make_{enum.name}_{variant.name}"

/-- The function `apply_<enum>`, which gives a closure one more argument. -/
def applyName (enum : VxIdent) : TransM VxIdent :=
  ident s!"apply_{enum.name}"

/-- The closure enum of the function type `t`. -/
def closureOf (fn : Name) (t : Expr) : TransM ClosureType := do
  let t := normType t
  discard <| lowerType fn t
  let some c := (← get).closureTypes[t]?
    | throwError s!"vxlc: {fn} uses {t} as a function type. This is a bug in vxlc."
  return c

/-- Register the variants of `decl` that hold `k` or more of its arguments, and ask for `decl`
to be translated. `apply` on the variant with `k` arguments builds the one with `k + 1`. -/
def registerClosure (fn : Name) (decl : Decl .pure) (k : Nat) : TransM Unit := do
  for j in [k:decl.params.size] do
    let t := typeAfter decl j
    let c ← closureOf fn t
    unless c.variants.any (·.target == decl.name) do
      let c := { c with variants := c.variants.push { target := decl.name, captured := j } }
      modify fun s => { s with closureTypes := s.closureTypes.insert t c }
  enqueue decl.name

/-- A Lean function that calls `n` with all its arguments. Its parameters have the types
`argTypes`, and it returns `ret`. vxlc translates it like the copies of pass 2. -/
def wrapperFor (n : Name) (argTypes : Array Expr) (ret : Expr) : TransM (Decl .pure) := do
  let type := normType (argTypes.foldr (fun d acc => .forallE `a d acc .default) ret)
  let name := Name.str n s!"_vx_call_{closureText type}"
  if let some d := (← get).copies.find? name then return d
  let params := argTypes.mapIdx fun i t =>
    { fvarId := ⟨.num `_vxlc_wrap i⟩, binderName := .num `p i, type := t, borrow := false :
      Param .pure }
  let r : FVarId := ⟨`_vxlc_wrap_result⟩
  let call : LetDecl .pure :=
    { fvarId := r, binderName := `r, type := ret, value := .const n [] (params.map (.fvar ·.fvarId)) }
  let decl : Decl .pure :=
    { name, levelParams := [], type, params, value := .code (.let call (.return r)),
      inlineAttr? := none }
  modify fun s => { s with copies := s.copies.insert name decl }
  return decl

/-- The Lean types of the arguments that the variant `v` holds. -/
private def capturedTypes (v : ClosureVariant) : TransM (Array Expr) := do
  let some decl ← getDecl? v.target
    | throwError s!"vxlc: {v.target} has no compiled form. This is a bug in vxlc."
  return (decl.params.extract 0 v.captured).map (·.type)

/-- True when a value of one of the types `start` can hold a closure of the function type `t`. -/
private partial def canHold (t : Expr) (start : Array Expr) : TransM Bool := do
  let mut todo := start.toList
  let mut seen : Std.HashSet Expr := {}
  repeat
    let u :: rest := todo | break
    todo := rest
    let u := normType u
    if u == t then return true
    if seen.contains u || isDynVal u then continue
    seen := seen.insert u
    if u.isForall then
      if let some c := (← get).closureTypes[u]? then
        for v in c.variants do todo := (← capturedTypes v).toList ++ todo
    else
      todo := (← fieldTypesOf u).toList ++ todo
  return false

/-- One variant of a closure enum, as vxlc declares it. -/
private structure VariantLayout where
  variant : ClosureVariant
  decl : Decl .pure
  name : VxIdent
  /-- The Vx name and type of each argument that the variant holds and that has data. -/
  fields : Array (VxIdent × Ty)
  /-- The struct that holds the fields on the heap, when the variant can hold its own enum. -/
  box : Option VxIdent

private def layoutOf (t : Expr) (c : ClosureType) (v : ClosureVariant) : TransM VariantLayout := do
  let some decl ← getDecl? v.target
    | throwError s!"vxlc: {v.target} has no compiled form. This is a bug in vxlc."
  let name ← globalName v.target
  let mut fields := #[]
  for p in decl.params.extract 0 v.captured do
    if let some ty ← lowerType v.target p.type then
      fields := fields.push (← ident s!"c{fields.size}", ty)
  let boxed ← canHold t (decl.params.extract 0 v.captured |>.map (·.type))
  let box ← if boxed && !fields.isEmpty then
      useTrusted "shared"
      pure (some (← ident s!"{c.name.name}_{name.name}"))
    else pure none
  return { variant := v, decl, name, fields, box }

/-- `return value;`, or `value;` then `return;` for a function that returns no value. -/
private def retStmts (hasValue : Bool) (value : VxExpr) : List Stmt :=
  if hasValue then [.ret (some value)] else [.expr value, .ret none]

/-- The arm of `apply` for the variant `l`. `arg` is the argument that `apply` got, if it has
data. -/
private def applyArm (fn : Name) (c : ClosureType) (l : VariantLayout) (arg : Option VxExpr)
    (hasValue : Bool) : TransM (Pattern × List Stmt) := do
  let n := l.variant.captured
  let full := n + 1 == l.decl.params.size
  -- For a call of the function: true for each held value that the function borrows. `apply`
  -- then gives it a reference, and drops the value after the call.
  let borrows ← if full then borrowedParams l.variant.target else pure #[]
  let mut heldBorrows := #[]
  for (i, p) in (List.range n).zip (l.decl.params.extract 0 n).toList do
    if (← lowerType l.variant.target p.type).isSome then
      heldBorrows := heldBorrows.push (borrows.getD i false)
  let (pats, held) ← match l.box with
    | none =>
      let reads := (l.fields.zip heldBorrows).toList.map fun ((f, _), b) =>
        if b then Vxlc.IR.Expr.ref false (.var f) else .var f
      pure (l.fields.toList.map (Pattern.bind ·.1), reads)
    | some _ =>
      let cell ← ident "cell"
      let get := Vxlc.IR.Expr.methodCall (.var cell) (← ident "get") []
      let reads ← (l.fields.zip heldBorrows).toList.mapM fun ((f, ty), b) => do
        if b then return Vxlc.IR.Expr.ref false (.field get f)
        if ← needsClone ty then return Vxlc.IR.Expr.methodCall (.field get f) (← ident "clone") []
        else return .field get f
      pure ([Pattern.bind cell], reads)
  let some p := l.decl.params[n]?
    | throwError s!"vxlc: a closure of {l.variant.target} holds all its arguments. This is a bug \
        in vxlc."
  let arg ← arg.mapM fun a => convert fn a c.dom p.type
  let arg := arg.map fun a => if borrows.getD n false then Vxlc.IR.Expr.ref false a else a
  let values := held ++ arg.toList
  let body ← if full then do
      let ret := resultAfter l.decl.type l.decl.params.size
      let call := Vxlc.IR.Expr.call l.name values
      pure (retStmts hasValue (← if hasValue then convert fn call ret c.cod else pure call))
    else do
      let next ← closureOf fn c.cod
      pure (retStmts hasValue (.call (← makeName next.name l.name) values))
  return (.variant c.name [] l.name pats, body)

/-- Declare one closure enum, its variants, its `make` and `apply` functions and its `Clone`. -/
private def declareClosure (t : Expr) (c : ClosureType) : TransM Unit := do
  let fn := `closures
  let vs := c.variants.qsort (fun a b => a.target.toString < b.target.toString)
  let layouts ← vs.mapM (layoutOf t c)
  let shared ← ident "Shared"
  let new ← ident "new"
  let mut variants := #[]
  let mut cloneLayouts : Array CtorLayout := #[]
  for l in layouts do
    match l.box with
    | some box =>
      addItem (0, box.name) (.struct { name := box, fields := l.fields.toList })
      variants := variants.push (l.name, [Ty.named shared [.named box []]])
    | none => variants := variants.push (l.name, l.fields.toList.map (·.2))
    cloneLayouts := cloneLayouts.push
      { ctor := l.variant.target, variant := l.name, fields := l.fields.map (some ·.2),
        boxed := l.box.map fun b => (b, l.fields.map (some ·.1)) }
    -- `make_<enum>_<variant>`.
    let params := l.fields.toList.map fun (f, ty) => ({ name := f, ty } : VxParam)
    let values := l.fields.toList.map (Vxlc.IR.Expr.var ·.1)
    let built := match l.box with
      | some box => Vxlc.IR.Expr.variant c.name [] l.name
          [.assocCall (.named shared [.named box []]) new
            [.structLit box (l.fields.toList.map fun (f, _) => (f, .var f))]]
      | none => .variant c.name [] l.name values
    addItem (1, (← makeName c.name l.name).name)
      (.fn { name := ← makeName c.name l.name, params, ret := .value (.named c.name []),
             body := [.ret (some built)] })
  -- The code can name an enum whose values it never builds. Its `apply` and its `clone` still
  -- need a `match` arm, so the enum gets a variant that nothing builds.
  let unused ← ident "unused"
  if layouts.isEmpty then
    variants := variants.push (unused, [])
    cloneLayouts := cloneLayouts.push { ctor := .anonymous, variant := unused, fields := #[] }
  addItem (0, c.name.name) (.enum { name := c.name, variants := variants.toList })
  declareClone (.enum c.name cloneLayouts)
  -- `apply_<enum>`.
  let f ← ident "f"
  let a ← ident "a"
  let domTy ← lowerType fn c.dom
  let codTy ← lowerType fn c.cod
  let arg := domTy.map fun _ => Vxlc.IR.Expr.var a
  let mut arms := #[]
  for l in layouts do arms := arms.push (← applyArm fn c l arg codTy.isSome)
  if layouts.isEmpty then
    useRuntime "prim"
    arms := arms.push (.variant c.name [] unused [],
      retStmts codTy.isSome (.call (← ident "lean_internal_panic_unreachable") []))
  let params := ({ name := f, ty := .named c.name [] } : VxParam) ::
    (domTy.toList.map fun ty => ({ name := a, ty } : VxParam))
  let ret := match codTy with
    | some ty => RetTy.value ty
    | none => .void
  addItem (1, (← applyName c.name).name)
    (.fn { name := ← applyName c.name, params, ret, body := [.matchOn (.var f) arms.toList] })

/-- Declare every closure enum that the code uses. Declaring one can name a new function type,
so this repeats until no new one comes. -/
def declareClosures : TransM Unit := do
  let mut done : Std.HashSet Expr := {}
  repeat
    let todo := (← get).closureTypes.toArray.filter (!done.contains ·.1)
    if todo.isEmpty then break
    for (t, c) in todo.qsort (fun a b => a.2.name.name < b.2.name.name) do
      declareClosure t c
      done := done.insert t

end Vxlc.Translate
