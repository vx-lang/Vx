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
- A value whose type vxlc does not know, such as a value of `Tuple n` for `Tuple : Nat → Type`,
  has the type `DynVal`. The translator converts between `DynVal` and the known types.
- A copy that vxlc cannot make does not stop the pass. The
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
def maxTypeSize : Nat := 32
def maxCopies : Nat := 64

/-- The Lean type of a value whose type vxlc does not know. The translator makes it the
generated enum `DynVal` (section 3.4 of the plan). -/
def dynValName : Name := `_vxlc.DynVal

def dynValTy : MTy := .con dynValName #[]

def dynValExpr : Expr := mkConst dynValName

def isDynVal (t : Expr) : Bool := t.isConstOf dynValName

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
  /-- The functions that reached a limit. A type of their copies that holds `DynVal` is `DynVal`,
  so that their polymorphic recursion ends. -/
  limited : NameSet := {}

abbrev PassM := StateRefT PassState InferM

partial def MTy.depth : MTy → Nat
  | .con _ args | .app _ args => 1 + args.foldl (fun d a => max d a.depth) 0
  | .arrow d c => 1 + max d.depth c.depth
  | _ => 0

/-- The number of type constants in `t`. -/
partial def MTy.size : MTy → Nat
  | .con _ args | .app _ args => 1 + args.foldl (fun n a => n + a.size) 0
  | .arrow d c => 1 + d.size + c.size
  | _ => 0

partial def MTy.hasDynVal : MTy → Bool
  | .con n args => n == dynValName || args.any MTy.hasDynVal
  | .arrow d c => d.hasDynVal || c.hasDynVal
  | _ => false

/-- `t` with `DynVal` as `dyn` again, for the unification in a copy. -/
partial def MTy.unground : MTy → MTy
  | .con n args => if n == dynValName then .dyn .other else .con n (args.map MTy.unground)
  | .arrow d c => .arrow d.unground c.unground
  | t => t

/-- The text of a concrete type in the name of a copy. -/
partial def MTy.nameText : MTy → String
  | .con n args =>
    if n == dynValName then "DynVal" else
    if args.isEmpty then n.toString else
      s!"{n}({",".intercalate (args.toList.map MTy.nameText)})"
  | .arrow d c => s!"({d.nameText}->{c.nameText})"
  | .erased => "_"
  | t => t.format

/-- The text of a concrete type, as a person writes it, for messages. -/
partial def MTy.text : MTy → String
  | .con n args =>
    let n := if n == dynValName then "DynVal" else n.toString
    if args.isEmpty then n else s!"({n} {" ".intercalate (args.toList.map MTy.text)})"
  | t => t.nameText

/-- The name of the copy of `f` for the types `tys`. -/
def copyName (f : Name) (tys : Array MTy) : Name :=
  -- Such as the IO world of `IO.println`: no copy differs from it.
  if tys.all (· == .erased) then f else
    .str f s!"_vx_{"_".intercalate (tys.toList.map MTy.nameText)}"

/-- The concrete type of `t`: every solved variable replaced, every variable that nothing
constrains replaced by `erased`, and `dyn` replaced by `DynVal`. -/
partial def ground (t : MTy) : UnifyM MTy := do
  match ← zonk t with
  | .var _ => return .erased
  | .con n args => return .con n (← args.mapM ground)
  | .arrow d c => return .arrow (← ground d) (← ground c)
  | .erased => return .erased
  | .dyn _ => return dynValTy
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
  -- Past a limit, the program uses polymorphic recursion, such as `f` at `α` calling `f` at
  -- `α × α`. Such a type becomes `DynVal`, and the caller converts its value.
  let n := ((← get).copies.find? f).getD 0
  let big (t : MTy) := t.depth > maxTypeDepth || t.size > maxTypeSize
  if n ≥ maxCopies || tys.any big then
    modify fun s => { s with limited := s.limited.insert f }
  let limited := (← get).limited.contains f
  let tys := tys.map fun t =>
    if t == .erased then t
    else if n ≥ maxCopies || big t || (limited && t.hasDynVal) then dynValTy
    else t
  let name := copyName f tys
  unless (← get).seen.contains name do
    modify fun s => { s with seen := s.seen.insert name, copies := s.copies.insert f (n + 1),
                             queue := s.queue.push (name, f, tys) }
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

/-- A new variable for a copy that `unshareGeneric` makes. Not `mkFreshFVarId`: its names can
equal those of the code that Lean saved. -/
def copyVar : InferM FVarId := do
  let k := (← get).nextCopy
  modify fun st => { st with nextCopy := k + 1 }
  return ⟨.num `_vxlc_copy k⟩

/-- New `let`s that copy the generic value `x`, and the values it reads that are generic too.
Returns the `let`s in order, and the variable of the copy of `x`. -/
partial def copyGeneric (generic : Std.HashMap FVarId (LetDecl .pure)) (x : FVarId) :
    InferM (Array (LetDecl .pure) × FVarId) := do
  let some d := generic[x]? | return (#[], x)
  let .const n us args := d.value | return (#[], x)
  let mut lets := #[]
  let mut newArgs := #[]
  for a in args do
    match a with
    | .fvar y =>
      let (ls, y') ← copyGeneric generic y
      lets := lets ++ ls
      newArgs := newArgs.push (Arg.fvar y')
    | a => newArgs := newArgs.push a
  -- Its use decides its type, not the type that CSE kept.
  let y ← copyVar
  return (lets.push { d with fvarId := y, type := anyExpr, value := .const n us newArgs }, y)

/-- `c` with a new `let` for each use of a generic value, such as `[]`. CSE can share one such
value between uses at different types, such as a `List Nat` and a `List Bool`, and even between
two arguments of one call. After this, each use has its own value, with its own type. A
constructor that holds a generic value, such as `Bag.mk [] 0`, is generic too. The values that a
copy reads are still in scope at each use, because the copy comes after the original. -/
partial def unshareGeneric (c : Code .pure) (generic : Std.HashMap FVarId (LetDecl .pure) := {}) :
    InferM (Code .pure) := do
  -- New `let`s for the generic values that `xs` reads, and the new variable for each of `xs`.
  let copies (xs : Array FVarId) : InferM (Array (LetDecl .pure) × Array FVarId) := do
    let mut lets := #[]
    let mut out := #[]
    for x in xs do
      let (ls, y) ← copyGeneric generic x
      lets := lets ++ ls
      out := out.push y
    return (lets, out)
  let copyArgs (args : Array (Arg .pure)) : InferM (Array (LetDecl .pure) × Array (Arg .pure)) := do
    let mut lets := #[]
    let mut out := #[]
    for a in args do
      match a with
      | .fvar x =>
        let (ls, y) ← copyGeneric generic x
        lets := lets ++ ls
        out := out.push (Arg.fvar y)
      | a => out := out.push a
    return (lets, out)
  let wrap (lets : Array (LetDecl .pure)) (k : Code .pure) : Code .pure :=
    lets.foldr (fun d k => .let d k) k
  match c with
  | .let d k =>
    if let .const callee _ args := d.value then
      let readsGeneric := args.any fun | .fvar x => generic.contains x | _ => false
      let isCtor := (← getEnv).find? callee matches some (.ctorInfo _)
      if (isCtor && readsGeneric) || (← getScheme callee).any (isGeneric ·.1) then
        return ← unshareGeneric k (generic.insert d.fvarId d)
    match d.value with
    | .const n us args =>
      let (lets, args) ← copyArgs args
      return wrap lets (.let { d with value := .const n us args } (← unshareGeneric k generic))
    | .fvar f args =>
      let (fl, fs) ← copies #[f]
      let (lets, args) ← copyArgs args
      return wrap (fl ++ lets) (.let { d with value := .fvar fs[0]! args } (← unshareGeneric k generic))
    | .proj t i x =>
      let (lets, xs) ← copies #[x]
      return wrap lets (.let { d with value := .proj t i xs[0]! } (← unshareGeneric k generic))
    | _ => return .let d (← unshareGeneric k generic)
  | .jp d k =>
    let .mk fvarId binderName params type value := d
    return .jp (.mk fvarId binderName params type (← unshareGeneric value generic))
      (← unshareGeneric k generic)
  | .jmp j args =>
    let (lets, args) ← copyArgs args
    return wrap lets (.jmp j args)
  | .return x =>
    let (lets, xs) ← copies #[x]
    return wrap lets (.return xs[0]!)
  | .cases cs =>
    let .mk typeName resultType discr alts := cs
    let (lets, xs) ← copies #[discr]
    let alts ← alts.mapM fun
      | .alt ctor ps k h => return .alt ctor ps (← unshareGeneric k generic) h
      | .default k => return .default (← unshareGeneric k generic)
      | alt => return alt
    return wrap lets (.cases (.mk typeName resultType xs[0]! alts))
  | c => return c

/-- Make the copy `name` of `f` for the types `tys`. -/
def makeCopy (name f : Name) (tys : Array MTy) : PassM Unit := do
  let some d ← getMonoDecl? f | throwError s!"{f} has no compiled form."
  let .code code := d.value | throwError s!"{f} has no Lean code."
  let code ← unshareGeneric code
  let d := { d with value := .code code }
  let some (s, _) ← getScheme f | throwError s!"vxlc finds no signature for {f}."
  -- A root, such as `main`, has no caller to give its flexible variables a type.
  if tys.size > s.numVars || (tys.size < s.numVars && !tys.isEmpty) then
    throwError s!"{f} has {s.numVars} type variables, but the copy has {tys.size} types. \
      This is a bug in vxlc."
  modifyThe InferState fun st => { st with callVars := {} }
  let (copy, requests, types) ← withFreshUnify do
    let mut tys := tys.map MTy.unground
    while tys.size < s.numVars do tys := tys.push (← freshVar)
    let params := s.params.map (·.instantiate tys)
    let ret := s.ret.instantiate tys
    let (env, _) ← inferBody d params ret
    let u ← getThe UnifyState
    if !u.mismatches.isEmpty then
      let lines ← u.mismatches.toList.mapM fun m => do
        return s!"{m.site}: {← zonk m.left} and {← zonk m.right}"
      throwError s!"its types do not agree. This is a bug in vxlc.\n  {"\n  ".intercalate lines}"
    if u.higherKinded > 0 then
      throwError "it uses a type variable applied to types, such as `m α` in monadic code, in a \
        way that vxlc cannot translate yet."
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

/-- The functions that the Lean code of `d` calls, for `VXLC_DUMP`. -/
def calledFunctions (_ : Name) : Option (Decl .pure) → Array Name
  | some { value := .code c, .. } => (collectCalls c {}).fold (fun acc _ n =>
      if acc.contains n then acc else acc.push n) #[]
  | _ => #[]

/-- The signature of `f` as text, for `VXLC_DUMP`. -/
def schemeText (f : Name) : CoreM (Option String) := do
  let act : InferM (Option String) := do
    let some (s, src) ← getScheme f | return none
    return some s!"[{src.name}] {s.params} -> {s.ret}"
  let ((r, _), _) ← (act.run {}).run {}
  return r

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
  let ((((), st), _), _) ← ((act.run {}).run { polyValues := false }).run {}
  return st

end Vxlc.Specialize
