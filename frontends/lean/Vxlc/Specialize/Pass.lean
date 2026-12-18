--===- Pass.lean - Vx Lean frontend ----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Pass 2 of vxlc: make the whole program monomorphic (section 3.3 of the plan).

The pass starts at `main`. For each function that the program calls, and each list of concrete
types for the type variables of its signature, it makes one copy of the function (a "copy"). In a
copy, every type is concrete, such as `List UInt64`, and every call names the copy of its callee.
So the translator sees no `lcAny`.

- A function without type variables, or whose types are all `lcErased`, keeps its name. A copy of a function with type variables is
  named after the function and its types, such as `List.reverse._vx_UInt64`.
- A type that nothing constrains, such as the element type of a `[]` that the code only measures,
  becomes `lcErased`. Such a value is never read.
- A copy that vxlc cannot make, such as one that needs a `DynVal`, does not stop the pass. The
  translator reports its error when it needs the copy. The translator itself handles some calls,
  such as `IO.println` in `main`, and never needs their copies.
-/
import Vxlc.Specialize.Infer

namespace Vxlc.Specialize
open Lean Lean.Compiler.LCNF

/-- How deep the types of a copy may nest, and how many copies one function may have. Past
either limit, the program uses polymorphic recursion, such as `f` at `List α` calling `f` at
`List (List α)`. -/
def maxTypeDepth : Nat := 8
def maxCopies : Nat := 64

structure PassState where
  /-- The copies, by name. -/
  decls : NameMap (Decl .pure) := {}
  /-- The copies that vxlc cannot make, with the reason. -/
  failed : NameMap String := {}
  /-- The copies that are made, or wait in `queue`. -/
  seen : NameSet := {}
  queue : Array (Name × Name × Array MTy) := #[]
  /-- The number of copies of each function. -/
  copies : NameMap Nat := {}

abbrev PassM := StateRefT PassState InferM

partial def MTy.depth : MTy → Nat
  | .con _ args | .app _ args => 1 + args.foldl (fun d a => max d a.depth) 0
  | .arrow d c => 1 + max d.depth c.depth
  | _ => 0

/-- The text of a concrete type in the name of a copy. -/
partial def MTy.nameText : MTy → String
  | .con n args =>
    if args.isEmpty then n.toString else
      s!"{n}({",".intercalate (args.toList.map MTy.nameText)})"
  | .arrow d c => s!"({d.nameText}->{c.nameText})"
  | .erased => "_"
  | t => t.format

/-- The name of the copy of `f` for the types `tys`. -/
def copyName (f : Name) (tys : Array MTy) : Name :=
  -- Such as the IO world of `IO.println`: no copy differs from it.
  if tys.all (· == .erased) then f else
    .str f s!"_vx_{"_".intercalate (tys.toList.map MTy.nameText)}"

/-- The concrete type of `t`: every solved variable replaced, and every variable that nothing
constrains replaced by `erased`. Fails for a type that is not concrete, such as `dyn`. -/
partial def ground (t : MTy) : UnifyM MTy := do
  match ← zonk t with
  | .var _ => return .erased
  | .con n args => return .con n (← args.mapM ground)
  | .arrow d c => return .arrow (← ground d) (← ground c)
  | .erased => return .erased
  | .dyn c => throwError s!"a value of this function has a type that vxlc does not know \
      ({c.name}). It needs a DynVal, which comes later."
  | t => throwError s!"a value of this function has the type {t}, which is not concrete. \
      This is a bug in vxlc."

/-- The Lean type of a concrete type, as Lean writes types at the mono phase. -/
partial def toExpr : MTy → Expr
  | .con n args => mkAppN (mkConst n) (args.map toExpr)
  | .arrow d c => .forallE `a (toExpr d) (toExpr c) .default
  | _ => mkConst ``lcErased

/-- True when the call of `c` goes to a copy: `c` is a function with Lean code. -/
def hasCode (c : Name) : CoreM Bool := do
  match ← getMonoDecl? c with
  | some { value := .code _, .. } => return true
  | _ => return false

/-- Ask for the copy of `f` for `tys`, and return its name. -/
def request (f : Name) (tys : Array MTy) : PassM Name := do
  let name := copyName f tys
  unless (← get).seen.contains name do
    let n := ((← get).copies.find? f).getD 0
    modify fun s => { s with seen := s.seen.insert name, copies := s.copies.insert f (n + 1) }
    if n ≥ maxCopies || tys.any (·.depth > maxTypeDepth) then
      modify fun s => { s with failed := s.failed.insert name s!"{f} calls itself at ever larger \
        types (polymorphic recursion). Such a call needs a DynVal, which comes later." }
    else
      modify fun s => { s with queue := s.queue.push (name, f, tys) }
  return name

/-- The body `c` of a copy: each variable with its concrete type, and each call naming the copy
of its callee. -/
partial def rewriteCode (types : Std.HashMap FVarId Expr) (callees : Std.HashMap FVarId Name)
    (c : Code .pure) : CoreM (Code .pure) := do
  let typeOf (x : FVarId) : Expr := types.getD x (mkConst ``lcErased)
  let param (p : Param .pure) : Param .pure := { p with type := typeOf p.fvarId }
  match c with
  | .let d k =>
    let value := match d.value, callees[d.fvarId]? with
      | .const _ us args, some callee => .const callee us args
      | v, _ => v
    return .let { d with type := typeOf d.fvarId, value } (← rewriteCode types callees k)
  | .jp d k =>
    let .mk fvarId binderName params type value := d
    let d := FunDecl.mk fvarId binderName (params.map param) type
      (← rewriteCode types callees value)
    return .jp d (← rewriteCode types callees k)
  | .cases cs =>
    let .mk typeName resultType discr alts := cs
    let alts ← alts.mapM fun
      | .alt ctor ps k h => return .alt ctor (ps.map param) (← rewriteCode types callees k) h
      | .default k => return .default (← rewriteCode types callees k)
      | alt => return alt
    return .cases (.mk typeName resultType discr alts)
  | c => return c

/-- The function that each `let` of `c` calls, by the variable of the `let`. -/
partial def collectCalls : Code .pure → Std.HashMap FVarId Name → Std.HashMap FVarId Name
  | .let d k, m => collectCalls k (match d.value with
      | .const c _ _ => m.insert d.fvarId c
      | _ => m)
  | .jp d k, m | .fun d k, m => collectCalls k (collectCalls d.value m)
  | .cases cs, m => cs.alts.foldl (fun m alt => collectCalls alt.getCode m) m
  | _, m => m

/-- Make the copy `name` of `f` for the types `tys`. -/
def makeCopy (name f : Name) (tys : Array MTy) : PassM Unit := do
  let some d ← getMonoDecl? f | throwError s!"{f} has no compiled form."
  let .code code := d.value | throwError s!"{f} has no Lean code."
  let some (s, _) ← getScheme f | throwError s!"vxlc finds no signature for {f}."
  -- A root, such as `main`, has no caller to give its flexible variables a type.
  if tys.size > s.numVars || (tys.size < s.numVars && !tys.isEmpty) then
    throwError s!"{f} has {s.numVars} type variables, but the copy has {tys.size} types. \
      This is a bug in vxlc."
  modifyThe InferState fun st => { st with callVars := {} }
  let (copy, requests, types) ← withFreshUnify do
    let mut tys := tys
    while tys.size < s.numVars do tys := tys.push (← freshVar)
    let params := s.params.map (·.instantiate tys)
    let ret := s.ret.instantiate tys
    let (env, _) ← inferBody d params ret
    let u ← getThe UnifyState
    if let some m := u.mismatches[0]? then
      throwError s!"its types do not agree: {m.site}: {← zonk m.left} and {← zonk m.right}. \
        This is a bug in vxlc."
    if u.conversions > 0 || u.higherKinded > 0 then
      throwError "a value of this function has a type that vxlc does not know. It needs a \
        DynVal, which comes later."
    let mut types : Std.HashMap FVarId Expr := {}
    for (x, t) in env.vars do types := types.insert x (toExpr (← ground t))
    let mut requests := #[]
    for (x, vars) in (← getThe InferState).callVars do
      requests := requests.push (x, ← vars.mapM fun v => ground v)
    let ret := toExpr (← ground ret)
    let params := d.params.map fun p => { p with type := types.getD p.fvarId (mkConst ``lcErased) }
    let type := params.foldr (fun p t => .forallE p.binderName p.type t .default) ret
    pure ({ d with name, levelParams := [], params, type }, requests, types)
  let calls := collectCalls code {}
  let mut callees : Std.HashMap FVarId Name := {}
  for (x, vars) in requests do
    let some c := calls[x]? | continue
    if ← hasCode c then callees := callees.insert x (← request c vars)
  let body ← rewriteCode types callees code
  modify fun st => { st with decls := st.decls.insert name { copy with value := .code body } }

/-- Run pass 2 from `main`. -/
def specializeProgram : CoreM PassState := do
  let act : PassM Unit := do
    discard <| request `main #[]
    repeat
      let st ← get
      let some (name, f, tys) := st.queue.back? | break
      set { st with queue := st.queue.pop }
      try makeCopy name f tys
      catch e =>
        let msg ← e.toMessageData.toString
        modify fun s => { s with failed := s.failed.insert name msg }
  let ((((), st), _), _) ← ((act.run {}).run {}).run {}
  return st

end Vxlc.Specialize
