--===- Types.lean - Vx Lean frontend ---------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The types that the specialization pass infers, and their unification.

At the mono phase, Lean writes the type variable of a polymorphic function as `lcAny`. So
`List.reverse` takes a `List lcAny`, and its body does not say which `lcAny` is which variable.
The specialization pass gives each unknown type a variable, and solves the equations that the
body gives (first-order unification). A type is one of:

- a variable, which unification can solve,
- a type constant with arguments, such as `List UInt64`,
- a variable applied to arguments, such as `m α` in monadic code,
- a function type (a closure),
- `erased`, a value with no data at run time, such as a proof or a type,
- `dyn`, a value whose type depends on a value. Such a value becomes a `DynVal`.

A signature (a `Scheme`) writes its own type variables as `bound i`. Each use of the signature
replaces them with new variables.
-/
import Lean

namespace Vxlc.Specialize
open Lean Lean.Compiler.LCNF

/-- Why a type is `dyn`. -/
inductive DynCause where
  /-- The type depends on a value, such as `T n` for a function `T : Nat → Type`. -/
  | dependent
  /-- The type is a field of a structure, such as `α` in `structure Box where (α : Type) (x : α)`. -/
  | existential
  /-- The type is bound inside another type, such as `α` in `(∀ α, α → α) → Nat`. The fields of a
  type class, such as `Monad.bind`, have such types. -/
  | rank2
  /-- A function on types that is not an inductive type, such as `StateT σ m`. -/
  | typeFunction
  /-- Lean wrote `lcAny` in a base-phase type. -/
  | baseAny
  | other
  deriving Inhabited, BEq, Hashable, Repr

def DynCause.name : DynCause → String
  | .dependent => "depends on a value"
  | .existential => "type field of a structure"
  | .rank2 => "type bound inside a type (such as a type class field)"
  | .typeFunction => "function on types (such as StateT)"
  | .baseAny => "lcAny in a base-phase type"
  | .other => "other"

inductive MTy where
  | var (id : Nat)
  | bound (idx : Nat)
  /-- A type variable of the function whose body is checked. It equals only itself. -/
  | rigid (idx : Nat)
  | con (name : Name) (args : Array MTy)
  | app (head : MTy) (args : Array MTy)
  | arrow (dom cod : MTy)
  /-- A function on types, such as `fun α => σ → α` for `StateT σ Id`, with `arity` parameters.
  Its body writes parameter `i` as `param i`. -/
  | tlam (arity : Nat) (body : MTy)
  | param (idx : Nat)
  | erased
  | dyn (cause : DynCause)
  deriving Inhabited, BEq, Hashable, Repr

partial def MTy.format : MTy → String
  | .var i => s!"?{i}"
  | .bound i => s!"#{i}"
  | .rigid i => s!"'{i}"
  | .con n args => if args.isEmpty then toString n else
      s!"({n} {" ".intercalate (args.toList.map MTy.format)})"
  | .app h args => s!"({h.format} {" ".intercalate (args.toList.map MTy.format)})"
  | .arrow d c => s!"({d.format} → {c.format})"
  | .tlam n b => s!"(fun/{n} => {b.format})"
  | .param i => s!"${i}"
  | .erased => "◾"
  | .dyn _ => "dyn"

instance : ToString MTy := ⟨MTy.format⟩

/-- The signature of a function: its parameters and its result, over `numVars` type variables. -/
structure Scheme where
  numVars : Nat
  params : Array MTy
  ret : MTy
  /-- The variables that stand for an `lcAny` of a base-phase type, by index. The body of the
  function can solve them, so a check of the body does not make them rigid. -/
  flexible : Array Bool := #[]
  deriving Inhabited

/-- Why two types do not unify. -/
structure Mismatch where
  left : MTy
  right : MTy
  /-- What the code did there, such as `call List.map` or `return`. -/
  site : String
  /-- True when the mismatch is inside a type variable applied to arguments, such as `m α`. -/
  underApp : Bool := false
  deriving Inhabited

structure UnifyState where
  next : Nat := 0
  subst : Std.HashMap Nat MTy := {}
  /-- The places where a `dyn` value meets a known type. Each one is a conversion to or from
  `DynVal`. -/
  conversions : Nat := 0
  /-- The places where a type applied to arguments meets a type that it cannot equal, such as a
  rigid `m` in `m Bool` against `Bool`. Such a value is a `DynVal`. -/
  higherKinded : Nat := 0
  mismatches : Array Mismatch := #[]
  /-- What the code does at the current equation, for a mismatch. -/
  site : String := ""
  /-- While `schemeOfBaseType` runs: the next index of a bound variable. -/
  nextBound : Nat := 0
  /-- True while `unify` works inside a type variable applied to arguments. -/
  inApp : Bool := false
  /-- Equations `m α = t` with an unknown `m`, and the site of each. They wait until `m` is known,
  because `m` can be a function on types, such as `Id`. -/
  deferred : Array (MTy × MTy × String) := #[]
  /-- True when `unify` must solve `m α = t` at once: `m` becomes a type constant. -/
  forcing : Bool := false

abbrev UnifyM := StateRefT UnifyState CoreM

def freshVar : UnifyM MTy := do
  let n := (← get).next
  modify fun s => { s with next := n + 1 }
  return .var n

/-- `t` with each solved variable replaced by its solution, at the top only. -/
partial def resolve (t : MTy) : UnifyM MTy := do
  match t with
  | .var i =>
    match (← get).subst[i]? with
    | some t' =>
      let r ← resolve t'
      modify fun s => { s with subst := s.subst.insert i r }
      return r
    | none => return t
  | _ => return t

/-- Replace the parameters of a function on types with `args`. -/
partial def MTy.substParams (args : Array MTy) : MTy → MTy
  | .param i => args[i]!
  | .con n as => .con n (as.map (MTy.substParams args))
  | .app h as => .app (h.substParams args) (as.map (MTy.substParams args))
  | .arrow d c => .arrow (d.substParams args) (c.substParams args)
  | t => t

/-- `t` with its head reduced. A function on types applied to enough arguments becomes its body,
and a type constant applied to more arguments takes them. -/
partial def whnf (t : MTy) : UnifyM MTy := do
  match ← resolve t with
  | .app h args =>
    if args.isEmpty then return ← whnf h
    match ← whnf h with
    | .tlam n body =>
      if args.size < n then return .app (.tlam n body) args
      whnf (.app (body.substParams args[:n]) args[n:])
    | .con c as => return .con c (as ++ args)
    | .app g as => return .app g (as ++ args)
    | h => return .app h args
  | t => return t

/-- `t` with every solved variable replaced by its solution. -/
partial def zonk (t : MTy) : UnifyM MTy := do
  match ← whnf t with
  | .con n args => return .con n (← args.mapM zonk)
  | .app h args => return .app (← zonk h) (← args.mapM zonk)
  | .arrow d c => return .arrow (← zonk d) (← zonk c)
  | .tlam n b => return .tlam n (← zonk b)
  | t => return t

partial def occurs (i : Nat) (t : MTy) : UnifyM Bool := do
  match ← resolve t with
  | .var j => return i == j
  | .con _ args => args.anyM (occurs i)
  | .app h args => return (← occurs i h) || (← args.anyM (occurs i))
  | .arrow d c => return (← occurs i d) || (← occurs i c)
  | .tlam _ b => occurs i b
  | _ => return false

private def mismatch (a b : MTy) : UnifyM Unit := do
  let a ← zonk a
  let b ← zonk b
  let st ← get
  let m : Mismatch := { left := a, right := b, site := st.site, underApp := st.inApp }
  modify fun s => { s with mismatches := s.mismatches.push m }

private def bind (i : Nat) (t : MTy) : UnifyM Unit := do
  if ← occurs i t then mismatch (.var i) t
  else modify fun s => { s with subst := s.subst.insert i t }

/-- Make `a` and `b` equal, or record a mismatch. A `dyn` meets a known type at a conversion. -/
partial def unify (a b : MTy) : UnifyM Unit := do
  let a ← whnf a
  let b ← whnf b
  match a, b with
  | .var i, .var j => if i != j then bind i b
  | .var i, t | t, .var i => bind i t
  | .dyn _, .dyn _ | .erased, .erased => pure ()
  | .dyn c, .con _ args | .con _ args, .dyn c =>
    -- The erased form of `T α` is `T DynVal`: each type argument that is not known is `dyn` too.
    modify fun s => { s with conversions := s.conversions + 1 }
    for x in args do unify x (.dyn c)
  | .dyn _, _ | _, .dyn _ => modify fun s => { s with conversions := s.conversions + 1 }
  | .rigid i, .rigid j => if i != j then mismatch a b
  | .param i, .param j => if i != j then mismatch a b
  | .con n as, .con m bs =>
    -- A value argument is `◾`, and one side may leave it out at the end.
    let k := min as.size bs.size
    if n == m && (as[k:].all (· == .erased)) && (bs[k:].all (· == .erased)) then
      for x in as, y in bs do unify x y
    else mismatch a b
  | .tlam n x, .tlam m y => if n == m then unify x y else mismatch a b
  | .arrow d c, .arrow d' c' => unify d d'; unify c c'
  | .app h as, t | t, .app h as =>
    let h ← whnf h
    if h matches .var _ && !(← get).forcing then
      modify fun s => { s with deferred := s.deferred.push (.app h as, t, s.site) }
      return
    match h, t with
    | .var i, t =>
      if as.all (· == .erased) then
        -- `motive t` against `T`: `motive` ignores its value argument.
        bind i (.tlam as.size t)
      else unifyApp h as t
    | _, t => unifyApp h as t
  | _, _ => mismatch a b
where
  /-- `h as = t`, where `h` is not a function on types. -/
  unifyApp (h : MTy) (as : Array MTy) (t : MTy) : UnifyM Unit := do
    match t with
    | .app g bs =>
      if as.size == bs.size then
        unify h g
        for x in as, y in bs do unify x y
      else mismatch (.app h as) t
    | .con n bs =>
      -- `m α` against `StateT σ Id α`: `m` is the constant with all but the last arguments.
      if as.size ≤ bs.size then
        let k := bs.size - as.size
        let saved := (← get).inApp
        modify fun s => { s with inApp := true }
        unify h (.con n bs[:k])
        for x in as, y in bs[k:] do unify x y
        modify fun s => { s with inApp := saved }
      else modify fun s => { s with higherKinded := s.higherKinded + 1 }
    | _ => modify fun s => { s with higherKinded := s.higherKinded + 1 }

/-- Solve the equations that wait for an unknown `m`. First retry them while that solves some.
Then solve each one that is left as a type constant applied to arguments. -/
partial def solveDeferred : UnifyM Unit := do
  let mut rounds := 0
  repeat
    let ds := (← get).deferred
    if ds.isEmpty then return
    modify fun s => { s with deferred := #[] }
    for (a, b, site) in ds do
      modify fun s => { s with site }
      unify a b
    let left := (← get).deferred.size
    rounds := rounds + 1
    if left == ds.size || rounds > 64 then break
  let ds := (← get).deferred
  modify fun s => { s with deferred := #[], forcing := true }
  for (a, b, site) in ds do
    modify fun s => { s with site }
    unify a b
  modify fun s => { s with forcing := false }

/-- Replace the bound variables of `t` with `vars`. -/
partial def MTy.instantiate (vars : Array MTy) : MTy → MTy
  | .bound i => vars[i]!
  | .con n args => .con n (args.map (MTy.instantiate vars))
  | .app h args => .app (h.instantiate vars) (args.map (MTy.instantiate vars))
  | .arrow d c => .arrow (d.instantiate vars) (c.instantiate vars)
  | .tlam n b => .tlam n (b.instantiate vars)
  | t => t

/-- A use of the scheme `s`, with a new variable for each of its type variables. Returns the
variables too. -/
def Scheme.instantiateVars (s : Scheme) : UnifyM (Array MTy × Array MTy × MTy) := do
  let mut vars := #[]
  for _ in [:s.numVars] do vars := vars.push (← freshVar)
  return (vars, s.params.map (·.instantiate vars), s.ret.instantiate vars)

/-- A use of the scheme `s`, with a new variable for each of its type variables. -/
def Scheme.instantiate (s : Scheme) : UnifyM (Array MTy × MTy) := do
  let (_, ps, r) ← s.instantiateVars
  return (ps, r)

/-- The scheme `s` with its type variable `i` replaced by `dyn`. -/
def Scheme.withDyn (s : Scheme) (i : Nat) : Scheme :=
  let vars := (List.range s.numVars).toArray.map fun j => if j == i then .dyn .baseAny else .bound j
  { s with params := s.params.map (·.instantiate vars), ret := s.ret.instantiate vars }

/-- The scheme `s` with its type variables rigid, to check the body of its function. A flexible
variable gets a new variable. -/
def Scheme.rigid (s : Scheme) : UnifyM (Array MTy × MTy) := do
  let mut vars := #[]
  for i in [:s.numVars] do
    vars := vars.push (← if s.flexible.getD i false then freshVar else pure (MTy.rigid i))
  return (s.params.map (·.instantiate vars), s.ret.instantiate vars)

/-! ## From Lean's types

vxlc reads two kinds of Lean types. A base-phase type, from a function's declaration or a
constant's kernel type, binds its type variables with `∀`. A mono-phase type, from the body, writes
every unknown type as `lcAny`. Both go through `ofExpr`, which follows `toMonoType`
(`LCNF/MonoTypes.lean`) and keeps the type variables.
-/

/-- The fvar that stands for the type variable `i` while `ofExpr` reads a base-phase type. -/
def tyVarFVar (i : Nat) : Expr := .fvar ⟨.num `_vxlc_tyvar i⟩

/-- The fvar that stands for parameter `i` of a function on types. -/
def tyParamFVar (i : Nat) : Expr := .fvar ⟨.num `_vxlc_typaram i⟩

/-- The fvar that stands for a value in a dependent type. -/
def valueFVar : Expr := .fvar ⟨`_vxlc_value⟩

/-- The fvar that stands for a type field of a structure. -/
def existentialFVar : Expr := .fvar ⟨`_vxlc_existential⟩

/-- The fvar that stands for a type bound inside a type. -/
def rank2FVar : Expr := .fvar ⟨`_vxlc_rank2⟩

def tyVarOf? : Expr → Option Nat
  | .fvar ⟨.num `_vxlc_tyvar i⟩ => some i
  | _ => none

def tyParamOf? : Expr → Option Nat
  | .fvar ⟨.num `_vxlc_typaram i⟩ => some i
  | _ => none

def fvarCause : Expr → DynCause
  | .fvar ⟨`_vxlc_value⟩ => .dependent
  | .fvar ⟨`_vxlc_existential⟩ => .existential
  | .fvar ⟨`_vxlc_rank2⟩ => .rank2
  | _ => .other

/-- True for the parameters of the type constant `n` that are types, from its base type. Lean keeps
only these arguments at the mono phase. -/
partial def typeArgMask (ty : Expr) : Array Bool :=
  match ty.headBeta with
  | .forallE _ d b _ => #[d matches .const ``lcErased _ | .sort _ || isTypeFormerType d] ++
      typeArgMask b
  | _ => #[]

/-- How `ofExpr` reads `lcAny`. -/
inductive AnyMode where
  /-- In a base-phase type, `lcAny` is a type that Lean could not write, such as a type that
  depends on a value. It becomes a new bound variable, which the body of the function can solve.
  When the body gives it two types, it is a `DynVal`. -/
  | bound
  /-- In a mono-phase type, `lcAny` is an unknown type: a new variable. -/
  | fresh

/-- The definition of the type constant `n`, such as `fun σ m α => σ → m (α × σ)` for `StateT`,
when it is a function on types and not an inductive type. -/
def typeDefinition? (n : Name) (us : List Level) : CoreM (Option Expr) := do
  let some (.defnInfo info) := (← getEnv).find? n | return none
  unless isTypeFormerType (← getOtherDeclBaseType n us) do return none
  return some (info.value.instantiateLevelParams info.levelParams us)

/-- The type of a Lean type. `bound` turns the type variable `i` of a scheme into a type. `masks i`
is `typeArgMask` of the kind of variable `i`: an argument of the variable that is a value, such as
`t` in `motive t`, is left out. Compiled code uses a motive that does not depend on its value.
`fuel` limits how many type definitions, such as `StateT`, `ofExpr` unfolds. -/
partial def ofExpr (mode : AnyMode) (bound : Nat → MTy) (e : Expr)
    (masks : Nat → Array Bool := fun _ => #[]) (fuel : Nat := 64) (inLam : Bool := false) :
    UnifyM MTy := do
  let ofExpr mode bound e := ofExpr mode bound e masks fuel inLam
  let e := e.headBeta
  match e with
  | .const .. | .app .. => e.withApp visitApp
  | .fvar .. => visitApp e #[]
  | .forallE _ d b _ =>
    if isTypeFormerType d then
      -- A type argument inside a type, such as `(∀ α, α → α) → Nat`. vxlc does not keep it.
      let cod ← ofExpr mode bound (b.instantiate1 rank2FVar)
      if cod == .erased then return .erased
      return .arrow .erased cod
    let cod ← ofExpr mode bound (b.instantiate1 valueFVar)
    if cod == .erased then return .erased
    return .arrow (← ofExpr mode bound d) cod
  | .sort _ => return .erased
  | .mdata _ b => ofExpr mode bound b
  | .lam .. =>
    -- A function on types. vxlc keeps only one level of them.
    if inLam then return .dyn .typeFunction
    let mut body := e
    let mut n := 0
    while body matches .lam .. do
      let .lam _ _ b _ := body | unreachable!
      body := b.instantiate1 (tyParamFVar n)
      n := n + 1
    return .tlam n (← Vxlc.Specialize.ofExpr mode bound body masks fuel true)
  | _ => return .dyn .other
where
  visitApp (f : Expr) (args : Array Expr) : UnifyM MTy := do
    let ofExpr mode bound e := ofExpr mode bound e masks fuel inLam
    let applied (h : MTy) : UnifyM MTy := do
      if args.isEmpty then return h
      return .app h (← args.mapM (ofExpr mode bound))
    match f with
    | .const ``lcErased _ | .const ``lcVoid _ => return .erased
    | .const ``lcAny _ =>
      match mode with
      | .bound =>
        let i := (← get).nextBound
        modify fun s => { s with nextBound := i + 1 }
        return .bound i
      | .fresh => freshVar
    | .fvar _ =>
      if let some i := tyParamOf? f then return ← applied (.param i)
      match tyVarOf? f with
      | some i =>
        let mask := masks i
        let mut tys := #[]
        for arg in args, j in [:args.size] do
          tys := tys.push (← if mask.getD j true then ofExpr mode bound arg else pure .erased)
        if tys.isEmpty then return bound i
        return .app (bound i) tys
      | none => return .dyn (fvarCause f)
    | .const n us =>
      -- Lean implements a type with computed fields, such as `Name`, by `Name._impl`.
      let n := match n with | .str p "_impl" => p | n => n
      if let some info ← hasTrivialStructure? n then
        let ctorType ← getOtherDeclBaseType info.ctorName []
        let fieldTy := (getParamTypes (← instantiateForall ctorType args[*...info.numParams]))
        return ← ofExpr mode bound fieldTy[info.fieldIdx]!
      let some (.inductInfo _) := (← getEnv).find? n | do
        if fuel > 0 then
          if let some value ← typeDefinition? n us then
            return ← Vxlc.Specialize.ofExpr mode bound (value.beta args) masks (fuel - 1) inLam
        return .dyn .typeFunction
      let ty ← getOtherDeclBaseType n us
      if ty.isErased then return .erased
      let mask := typeArgMask ty
      let mut out := #[]
      for arg in args, isType in mask do
        if isType then out := out.push (← ofExpr mode bound arg)
        else out := out.push .erased
      return .con n out
    | _ => return .dyn .other

/-- `ty`, with the type definitions at its head unfolded until it is a function type. Lean's code
can take more parameters than the declared type shows: a function of type `IO Unit` takes the
IO world, because `IO Unit` unfolds to a function type. -/
partial def unfoldToForall (ty : Expr) (fuel : Nat := 16) : CoreM Expr := do
  let ty := ty.headBeta
  if ty.isForall || fuel == 0 then return ty
  let .const n us := ty.getAppFn | return ty
  let some value ← typeDefinition? n us | return ty
  unfoldToForall (value.beta ty.getAppArgs) (fuel - 1)

/-- The scheme of a closed base-phase type `∀ (a₁ : A₁) ... (aₙ : Aₙ), B`, with `n` parameters.
Each of the first `numTypeParams` parameters that is a type becomes a type variable. A later
parameter that is a type, such as the type field of a structure, is not a variable: a value whose
type it is gets `dyn`. -/
partial def schemeOfBaseType (ty : Expr) (n : Nat) (numTypeParams : Nat := n) : UnifyM Scheme := do
  let mut ty := ty
  let mut params := #[]
  let mut masks : Array (Array Bool) := #[]
  let mut typeVars : Array Nat := #[]
  let savedBound := (← get).nextBound
  modify fun s => { s with nextBound := 0 }
  for i in [:n] do
    ty ← unfoldToForall ty
    let .forallE _ d b _ := ty.headBeta
      | throwError s!"vxlc: the type {ty} has fewer than {n} parameters. This is a bug in vxlc."
    if isTypeFormerType d && i < numTypeParams then
      params := params.push .erased
      let v := (← get).nextBound
      modify fun s => { s with nextBound := v + 1 }
      ty := b.instantiate1 (tyVarFVar typeVars.size)
      typeVars := typeVars.push v
      masks := masks.push (typeArgMask d)
    else
      params := params.push (← ofExpr .bound (.bound typeVars[·]!) d (masks.getD · #[]))
      ty := b.instantiate1 (if isTypeFormerType d then existentialFVar else valueFVar)
  let ret ← ofExpr .bound (.bound typeVars[·]!) ty (masks.getD · #[])
  let numVars := (← get).nextBound
  modify fun s => { s with nextBound := savedBound }
  let flexible := (List.range numVars).toArray.map fun v => !typeVars.contains v
  return { numVars, params, ret, flexible }

end Vxlc.Specialize
