--===- Infer.lean - Vx Lean frontend ---------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The signature of each function, and the types in its body (section 3.3 of the plan).

A function gets its signature, with type variables, in one of these ways:

1. From its base-phase declaration (`getBaseDecl?`), or from the kernel type of a constant, such
   as a constructor or a function that Lean writes in C.
2. `f._redArg` is `f` without the parameters that `f` does not use. `f` calls `f._redArg` with the
   parameters that it keeps, so the call says which ones they are.
3. A function with neither, such as a lambda that the mono phase lifted (`f._lam_N`) or a closed
   term (`f._closed_N`), gets its signature from its body. Each `lcAny` in its mono signature is a
   new variable. The variables that the body does not solve become type variables.

`checkFn` checks a body against the signature of its function. Each type variable of the signature
equals only itself there. Each `lcAny` of the body is a new variable, and each call, constructor,
projection, `cases`, jump and `return` gives an equation.
-/
import Vxlc.Specialize.Types

namespace Vxlc.Specialize
open Lean Lean.Compiler.LCNF

/-- Where the signature of a function came from. -/
inductive SchemeSource where
  | base | kernel | redArg | body
  deriving Inhabited, BEq, Hashable, Repr

def SchemeSource.name : SchemeSource → String
  | .base => "base declaration"
  | .kernel => "kernel type"
  | .redArg => "mask of _redArg"
  | .body => "inferred from the body"

structure InferState where
  schemes : NameMap (Option (Scheme × SchemeSource)) := {}
  /-- The functions whose signature vxlc infers from the body right now. A recursive call of one
  of them has no signature yet. -/
  inProgress : NameSet := {}
  /-- The type variables of the callee at each call of the body that `inferBody` reads, by the
  variable that holds the result. Pass 2 makes the copy of the callee for these types. -/
  callVars : Std.HashMap FVarId (Array MTy) := {}
  /-- True when each use of a generic value, such as `[]`, gets its own type (`Env.poly`). Pass 2
  turns it off: it gives each use its own value first (`unshareGeneric`). -/
  polyValues : Bool := true
  /-- The number of variables that `unshareGeneric` made. -/
  nextCopy : Nat := 0

abbrev InferM := StateRefT InferState UnifyM

/-- Run `act` with its own variables, and restore the variables of the caller. -/
def withFreshUnify (act : InferM α) : InferM α := do
  let saved ← getThe UnifyState
  set ({} : UnifyState)
  try act finally set saved

def isRedArg : Name → Bool
  | .str _ "_redArg" => true
  | _ => false

/-- The result type of a mono-phase function type with `n` parameters. -/
def monoResultType (ty : Expr) (n : Nat) : Expr :=
  match n, ty with
  | n + 1, .forallE _ _ b _ => monoResultType b n
  | _, ty => ty

/-- Replace each variable of `t` that `ids` lists with its bound index. -/
partial def generalize (ids : Std.HashMap Nat Nat) : MTy → MTy
  | .var i => match ids[i]? with | some j => .bound j | none => .var i
  | .con n args => .con n (args.map (generalize ids))
  | .app h args => .app (generalize ids h) (args.map (generalize ids))
  | .arrow d c => .arrow (generalize ids d) (generalize ids c)
  | t => t

partial def freeVars (t : MTy) (acc : Array Nat := #[]) : Array Nat :=
  match t with
  | .var i => if acc.contains i then acc else acc.push i
  | .con _ args => args.foldl (fun acc a => freeVars a acc) acc
  | .app h args => args.foldl (fun acc a => freeVars a acc) (freeVars h acc)
  | .arrow d c => freeVars c (freeVars d acc)
  | _ => acc

partial def dynCauses (t : MTy) (acc : Array DynCause := #[]) : Array DynCause :=
  match t with
  | .dyn c => if acc.contains c then acc else acc.push c
  | .con _ args => args.foldl (fun acc a => dynCauses a acc) acc
  | .app h args => args.foldl (fun acc a => dynCauses a acc) (dynCauses h acc)
  | .arrow d c => dynCauses c (dynCauses d acc)
  | _ => acc

def litType : LitValue → MTy
  | .nat _ => .con ``Nat #[]
  | .str _ => .con ``String #[]
  | .uint8 _ => .con ``UInt8 #[]
  | .uint16 _ => .con ``UInt16 #[]
  | .uint32 _ => .con ``UInt32 #[]
  | .uint64 _ => .con ``UInt64 #[]
  | .usize _ => .con ``USize #[]

def arrows (doms : Array MTy) (cod : MTy) : MTy :=
  doms.foldr .arrow cod

/-- The variables that `code` reads. -/
partial def usedVars (code : Code .pure) (acc : FVarIdHashSet := {}) : FVarIdHashSet :=
  let arg (acc : FVarIdHashSet) : Arg .pure → FVarIdHashSet
    | .fvar x => acc.insert x
    | _ => acc
  match code with
  | .let decl k =>
    let acc := match decl.value with
      | .proj _ _ x => acc.insert x
      | .fvar f args => args.foldl arg (acc.insert f)
      | .const _ _ args => args.foldl arg acc
      | _ => acc
    usedVars k acc
  | .jp decl k | .fun decl k => usedVars k (usedVars decl.value acc)
  | .cases c => c.alts.foldl (fun acc alt => usedVars alt.getCode acc) (acc.insert c.discr)
  | .jmp _ args => args.foldl arg acc
  | .return x => acc.insert x
  | _ => acc

/-- The kept parameters of `g._redArg` (`r`). `none` means that `g` used no parameter, and
`g._redArg` takes one parameter with no data.

Lean stores `g` after its later passes, which inline the call of `g._redArg` back into `g`. So the
parameters that the stored body of `g` reads are the kept ones. When their number is wrong, vxlc
matches the names of the parameters instead: `reduceArity` keeps their order and names. -/
def redArgMask (g r : Decl .pure) : Option (Array Bool) := Id.run do
  if r.params.size == 1 && r.params[0]!.type.isConstOf ``lcVoid then return none
  if let .code code := g.value then
    let used := usedVars code
    let mask := g.params.map (used.contains ·.fvarId)
    if (mask.filter id).size == r.params.size then return some mask
  let mut mask := #[]
  let mut j := 0
  for p in g.params do
    if h : j < r.params.size then
      if r.params[j].binderName == p.binderName then
        mask := mask.push true
        j := j + 1
        continue
    mask := mask.push false
  return some mask

/-- The signature of the constructor `ctor`. Only the parameters of its type are type
variables. -/
def ctorScheme (ctor : ConstructorVal) : InferM Scheme := do
  let ty ← getOtherDeclBaseType ctor.name []
  let mut s ← schemeOfBaseType ty (ctor.numParams + ctor.numFields) ctor.numParams
  -- A field whose type depends on a value, such as `value : Payload isNum` or the field `snd` of
  -- `Sigma`, is a `DynVal`. Lean writes `lcAny` for the first and `β fst` for the second.
  for i in [ctor.numParams:s.params.size] do
    match s.params[i]! with
    | .bound v => if s.flexible.getD v false then s := s.withDyn v
    | .app (.bound _) args =>
      if args.all (· == .erased) then s := { s with params := s.params.set! i (.dyn .dependent) }
    | _ => pure ()
  return s

/-- The number of parameters of a base-phase type. -/
partial def arity (ty : Expr) : Nat :=
  match ty.headBeta with
  | .forallE _ _ b _ => arity b + 1
  | _ => 0

partial def boundVars (t : MTy) (acc : Array Nat := #[]) : Array Nat :=
  match t with
  | .bound i => if acc.contains i then acc else acc.push i
  | .con _ args => args.foldl (fun acc a => boundVars a acc) acc
  | .app h args => args.foldl (fun acc a => boundVars a acc) (boundVars h acc)
  | .arrow d c => boundVars c (boundVars d acc)
  | _ => acc

/-- True when the result of `s` has a type variable that no parameter has, as in
`Array.mkEmpty : Nat → Array α`. CSE can share one such value between uses at different types,
when its arguments are literals, such as an empty array. -/
def isGeneric (s : Scheme) : Bool :=
  let inParams := s.params.foldl (fun acc p => boundVars p acc) #[]
  (boundVars s.ret).any (!inParams.contains ·)

/-- The environment of a body: the type of each variable, and the parameters of each join
point. -/
structure Env where
  vars : Std.HashMap FVarId MTy := {}
  /-- Values that `isGeneric` calls make, such as `[]` or an empty array. CSE can share one of
  them between uses at different types, so each use gets its own type. -/
  poly : Std.HashSet FVarId := {}
  /-- The variables that hold a literal. -/
  lits : Std.HashSet FVarId := {}
  jps : Std.HashMap FVarId (Array MTy) := {}

structure BodyStats where
  /-- `lcCast` calls: places where Lean itself converts between types. -/
  casts : Nat := 0
  /-- Calls of a function with no signature (a recursive call during inference). -/
  unknownCallees : Nat := 0

mutual

/-- The signature of the function or constant `f`, and where it came from. -/
partial def getScheme (f : Name) : InferM (Option (Scheme × SchemeSource)) := do
  if let some s := (← get).schemes.find? f then return s
  if (← get).inProgress.contains f then return none
  let s ← computeScheme f
  modify fun st => { st with schemes := st.schemes.insert f s }
  let some (sch, .base) := s | return s
  -- A recursive call in the body sees the signature before this step.
  let s := some (← settleFlexible f sch, SchemeSource.base)
  modify fun st => { st with schemes := st.schemes.insert f s }
  return s

/-- `s` with each flexible variable that the body of `f` gives two types replaced by `dyn`, such
as the result of `build : (n : Nat) → Tuple n`, which is `Unit` or a pair. -/
partial def settleFlexible (f : Name) (s : Scheme) : InferM Scheme := do
  unless s.flexible.any id do return s
  let some d ← getMonoDecl? f | return s
  let .code _ := d.value | return s
  -- `callVars` belongs to the body that pass 2 copies now, and the ids of two bodies can be equal.
  let count (s : Scheme) : InferM Nat := withFreshUnify do
    let (params, ret) ← s.rigid
    if params.size != d.params.size then return 0
    let saved := (← get).callVars
    discard <| inferBody d params ret
    modify fun st => { st with callVars := saved }
    return (← getThe UnifyState).mismatches.size
  let mut best ← count s
  let mut s := s
  for i in [:s.numVars] do
    if best == 0 then break
    if s.flexible.getD i false then
      let s' := s.withDyn i
      let n ← count s'
      if n < best then
        s := s'
        best := n
  return s

partial def computeScheme (f : Name) : InferM (Option (Scheme × SchemeSource)) := do
  if let .str g "_redArg" := f then
    let some (gs, _) ← getScheme g | return none
    let some gDecl ← getMonoDecl? g | return none
    let some rDecl ← getMonoDecl? f | return none
    match redArgMask gDecl rDecl with
    | none => return some ({ gs with params := #[.erased] }, .redArg)
    | some mask =>
      let params := (gs.params.zip mask).filterMap fun (p, keep) => if keep then some p else none
      return some ({ gs with params }, .redArg)
  if let some d ← getBaseDecl? f then
    -- The mono form can take more parameters, such as the IO world of `main`.
    let n := match ← getMonoDecl? f with
      | some m => max m.params.size d.params.size
      | none => d.params.size
    return some (← schemeOfBaseType d.type n, .base)
  if let some info := (← getEnv).find? f then
    if let .ctorInfo ctor := info then return some (← ctorScheme ctor, .kernel)
    let ty ← getOtherDeclBaseType f []
    let n := match ← getMonoDecl? f with
      | some d => d.params.size
      | none => arity ty
    return some (← schemeOfBaseType ty n, .kernel)
  let some d ← getMonoDecl? f | return none
  modify fun st => { st with inProgress := st.inProgress.insert f }
  let s ← withFreshUnify do
    let params ← d.params.mapM fun p => ofExpr .fresh (fun _ => .dyn .other) p.type
    let ret ← ofExpr .fresh (fun _ => .dyn .other) (monoResultType d.type d.params.size)
    discard <| inferBody d params ret
    let params ← params.mapM fun t => zonk t
    let ret ← zonk ret
    let vars := (params.push ret).foldl (fun acc t => freeVars t acc) #[]
    let ids := vars.foldl (init := ({} : Std.HashMap Nat Nat)) fun m v => m.insert v m.size
    pure { numVars := vars.size, params := params.map (generalize ids), ret := generalize ids ret }
  modify fun st => { st with inProgress := st.inProgress.erase f }
  return some (s, .body)

/-- Infer the types in the body of `d`, whose parameters have the types `params` and whose
result has the type `ret`. Returns the environment at the end, with the type of each variable. -/
partial def inferBody (d : Decl .pure) (params : Array MTy) (ret : MTy) :
    InferM (Env × BodyStats) := do
  let .code code := d.value | return ({}, {})
  let mut env : Env := {}
  modifyThe UnifyState fun s => { s with site := "parameter" }
  for p in d.params, t in params do
    unify t (← ofExpr .fresh (fun _ => .dyn .other) p.type)
    env := { env with vars := env.vars.insert p.fvarId t }
  modifyThe UnifyState fun s => { s with site := "result type" }
  unify ret (← ofExpr .fresh (fun _ => .dyn .other) (monoResultType d.type d.params.size))
  let r ← inferCode code ret env {}
  solveDeferred
  return r

partial def argType (env : Env) : Arg .pure → InferM MTy
  | .fvar x => if env.poly.contains x then freshVar else match env.vars[x]? with
    | some t => pure t
    | none => freshVar
  | _ => pure .erased

/-- Apply a function of parameters `params` and result `ret` to `args`, with result `res`. -/
partial def apply (env : Env) (params : Array MTy) (ret : MTy) (args : Array (Arg .pure))
    (res : MTy) : InferM Unit := do
  for p in params, a in args do
    unless a matches .erased | .type .. do unify p (← argType env a)
  if args.size == params.size then unify res ret
  else if args.size < params.size then unify res (arrows params[args.size:] ret)
  else
    let rest ← args[params.size:].toArray.mapM (argType env)
    unify ret (arrows rest res)

partial def setSite (s : String) : InferM Unit :=
  modifyThe UnifyState fun st => { st with site := s }

partial def inferLet (env : Env) (stats : BodyStats) (decl : LetDecl .pure) :
    InferM BodyStats := do
  let x := env.vars[decl.fvarId]!
  match decl.value with
  | .lit l => setSite "literal"; unify x (litType l); return stats
  | .erased => return stats
  | .proj typeName idx s =>
    setSite s!"projection {typeName}.{idx}"
    let some (.inductInfo info) := (← getEnv).find? typeName | return stats
    let [ctorName] := info.ctors | return stats
    let some (.ctorInfo ctor) := (← getEnv).find? ctorName | return stats
    let (ps, r) ← (← ctorScheme ctor).instantiate
    unify (← argType env (.fvar s)) r
    unify x ps[ctor.numParams + idx]!
    return stats
  | .const c _ args =>
    if c == ``lcCast || c == ``unsafeCast then return { stats with casts := stats.casts + 1 }
    setSite s!"call {c}"
    let some (s, _) ← getScheme c | return { stats with unknownCallees := stats.unknownCallees + 1 }
    let (vars, ps, r) ← s.instantiateVars
    modify fun st => { st with callVars := st.callVars.insert decl.fvarId vars }
    apply env ps r args x
    return stats
  | .fvar f args =>
    setSite "call of a closure"
    let tys ← args.mapM (argType env)
    unify (← argType env (.fvar f)) (arrows tys x)
    return stats

partial def inferCode (code : Code .pure) (ret : MTy) (env : Env) (stats : BodyStats) :
    InferM (Env × BodyStats) := do
  match code with
  | .let decl k =>
    let x ← ofExpr .fresh (fun _ => .dyn .other) decl.type
    let env := { env with vars := env.vars.insert decl.fvarId x }
    let stats ← inferLet env stats decl
    let isPoly ← if !(← get).polyValues then pure false else match decl.value with
      | .const c _ args =>
        let constArgs := args.all fun
          | .fvar a => env.lits.contains a
          | _ => true
        if constArgs then pure ((← getScheme c).any fun (s, _) => isGeneric s) else pure false
      | _ => pure false
    let env := if decl.value matches .lit _ then { env with lits := env.lits.insert decl.fvarId }
      else env
    let env := if isPoly then { env with poly := env.poly.insert decl.fvarId } else env
    inferCode k ret env stats
  | .fun decl k | .jp decl k =>
    let ps ← decl.params.mapM fun p => ofExpr .fresh (fun _ => .dyn .other) p.type
    let mut inner := env
    for p in decl.params, t in ps do inner := { inner with vars := inner.vars.insert p.fvarId t }
    let env := { env with jps := env.jps.insert decl.fvarId ps }
    inner := { inner with jps := env.jps }
    let (after, stats) ← inferCode decl.value ret inner stats
    inferCode k ret { env with vars := after.vars } stats
  | .jmp j args =>
    setSite "jump"
    if let some ps := env.jps[j]? then
      for p in ps, a in args do unify p (← argType env a)
    return (env, stats)
  | .cases c =>
    let mut env := env
    let mut stats := stats
    for alt in c.alts do
      match alt with
      | .alt ctorName ps k _ =>
        setSite s!"cases {ctorName}"
        let some (.ctorInfo ctor) := (← getEnv).find? ctorName | continue
        let (fs, r) ← (← ctorScheme ctor).instantiate
        unify (← argType env (.fvar c.discr)) r
        for p in ps, i in [:ps.size] do
          let t ← ofExpr .fresh (fun _ => .dyn .other) p.type
          unify t fs[ctor.numParams + i]!
          env := { env with vars := env.vars.insert p.fvarId t }
        (env, stats) ← inferCode k ret env stats
      | .default k => (env, stats) ← inferCode k ret env stats
      | _ => pure ()
    return (env, stats)
  | .return x =>
    setSite "return"
    unify ret (← argType env (.fvar x))
    return (env, stats)
  | _ => return (env, stats)

end

/-- What `checkFn` found in one function. -/
structure FnReport where
  name : Name
  source : Option SchemeSource
  mismatches : Array Mismatch
  /-- Variables whose type holds `dyn`. -/
  dynVars : Nat
  /-- Why those types are `dyn`. -/
  dynCauses : Array DynCause
  /-- Variables whose type holds a variable that nothing solved. -/
  freeVars : Nat
  conversions : Nat
  higherKinded : Nat
  stats : BodyStats

/-- Check the body of `d` against the signature of its function. -/
def checkFn (d : Decl .pure) : InferM FnReport := do
  let src ← getScheme d.name
  withFreshUnify do
    let (params, ret) ← match src with
      | some (s, .body) => s.instantiate
      | some (s, _) => s.rigid
      | none => pure (← d.params.mapM fun _ => freshVar, ← freshVar)
    let (env, stats) ← if params.size == d.params.size then inferBody d params ret
      else
        setSite s!"the signature has {params.size} parameters, the code has {d.params.size}"
        let m : Mismatch := { left := .erased, right := .erased, site := (← getThe UnifyState).site }
        modifyThe UnifyState fun s => { s with mismatches := s.mismatches.push m }
        pure ({}, {})
    let mut dynVars := 0
    let mut causes := #[]
    let mut free := 0
    for (_, t) in env.vars do
      let t ← zonk t
      let cs := dynCauses t
      if !cs.isEmpty then
        dynVars := dynVars + 1
        for c in cs do if !causes.contains c then causes := causes.push c
      if !(freeVars t).isEmpty then free := free + 1
    let u ← getThe UnifyState
    return { name := d.name, source := src.map (·.2), mismatches := u.mismatches, dynVars,
             dynCauses := causes,
             freeVars := free, conversions := u.conversions, higherKinded := u.higherKinded, stats }

end Vxlc.Specialize
