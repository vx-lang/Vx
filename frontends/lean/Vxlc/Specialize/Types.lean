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
  | erased
  | dyn (cause : DynCause)
  deriving Inhabited, BEq, Repr

partial def MTy.format : MTy → String
  | .var i => s!"?{i}"
  | .bound i => s!"#{i}"
  | .rigid i => s!"'{i}"
  | .con n args => if args.isEmpty then toString n else
      s!"({n} {" ".intercalate (args.toList.map MTy.format)})"
  | .app h args => s!"({h.format} {" ".intercalate (args.toList.map MTy.format)})"
  | .arrow d c => s!"({d.format} → {c.format})"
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
  /-- True when the mismatch is inside a type variable applied to arguments, such as `m α`. The
  unification may have chosen the wrong `m`, because `m` can be a function on types, such as
  `Id`. -/
  underApp : Bool := false
  deriving Inhabited

structure UnifyState where
  next : Nat := 0
  subst : Std.HashMap Nat MTy := {}
  /-- The places where a `dyn` value meets a known type. Each one is a conversion to or from
  `DynVal`. -/
  conversions : Nat := 0
  /-- The places where a type variable applied to arguments, such as `m α`, meets a type that is
  not a type constant with arguments. `m` is then a function on types, such as `fun α => σ → α`,
  and first-order unification cannot solve it. Such a value is a `DynVal`. -/
  higherKinded : Nat := 0
  mismatches : Array Mismatch := #[]
  /-- What the code does at the current equation, for a mismatch. -/
  site : String := ""
  /-- While `schemeOfBaseType` runs: the next index of a bound variable. -/
  nextBound : Nat := 0
  /-- True while `unify` works inside a type variable applied to arguments. -/
  inApp : Bool := false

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

/-- `t` with every solved variable replaced by its solution. -/
partial def zonk (t : MTy) : UnifyM MTy := do
  match ← resolve t with
  | .con n args => return .con n (← args.mapM zonk)
  | .app h args => return .app (← zonk h) (← args.mapM zonk)
  | .arrow d c => return .arrow (← zonk d) (← zonk c)
  | t => return t

partial def occurs (i : Nat) (t : MTy) : UnifyM Bool := do
  match ← resolve t with
  | .var j => return i == j
  | .con _ args => args.anyM (occurs i)
  | .app h args => return (← occurs i h) || (← args.anyM (occurs i))
  | .arrow d c => return (← occurs i d) || (← occurs i c)
  | _ => return false

private def mismatch (a b : MTy) : UnifyM Unit := do
  let a ← zonk a
  let b ← zonk b
  let st ← get
  let m : Mismatch := { left := a, right := b, site := st.site, underApp := st.inApp }
  modify fun s => { s with mismatches := s.mismatches.push m }

/-- Make `a` and `b` equal, or record a mismatch. A `dyn` meets a known type at a conversion. -/
partial def unify (a b : MTy) : UnifyM Unit := do
  let a ← resolve a
  let b ← resolve b
  match a, b with
  | .var i, .var j => if i != j then modify fun s => { s with subst := s.subst.insert i b }
  | .var i, t | t, .var i =>
    if ← occurs i t then mismatch a b
    else modify fun s => { s with subst := s.subst.insert i t }
  | .dyn _, .dyn _ | .erased, .erased => pure ()
  | .dyn _, _ | _, .dyn _ => modify fun s => { s with conversions := s.conversions + 1 }
  | .rigid i, .rigid j => if i != j then mismatch a b
  | .con n as, .con m bs =>
    if n == m && as.size == bs.size then
      for x in as, y in bs do unify x y
    else mismatch a b
  | .app h as, .con n bs | .con n bs, .app h as =>
    -- `m α` against `StateT σ Id α`: `m` is the constant with all but the last arguments.
    if as.size ≤ bs.size then
      let k := bs.size - as.size
      let saved := (← get).inApp
      modify fun s => { s with inApp := true }
      unify h (.con n bs[:k])
      for x in as, y in bs[k:] do unify x y
      modify fun s => { s with inApp := saved }
    else
      -- `m Bool` against `Bool`: `m` is a function on types, such as `Id`.
      modify fun s => { s with higherKinded := s.higherKinded + 1 }
  | .app h as, .app g bs =>
    if as.size == bs.size then
      unify h g
      for x in as, y in bs do unify x y
    else mismatch a b
  | .app .., _ | _, .app .. => modify fun s => { s with higherKinded := s.higherKinded + 1 }
  | .arrow d c, .arrow d' c' => unify d d'; unify c c'
  | _, _ => mismatch a b

/-- Replace the bound variables of `t` with `vars`. -/
partial def MTy.instantiate (vars : Array MTy) : MTy → MTy
  | .bound i => vars[i]!
  | .con n args => .con n (args.map (MTy.instantiate vars))
  | .app h args => .app (h.instantiate vars) (args.map (MTy.instantiate vars))
  | .arrow d c => .arrow (d.instantiate vars) (c.instantiate vars)
  | t => t

/-- A use of the scheme `s`, with a new variable for each of its type variables. -/
def Scheme.instantiate (s : Scheme) : UnifyM (Array MTy × MTy) := do
  let mut vars := #[]
  for _ in [:s.numVars] do vars := vars.push (← freshVar)
  return (s.params.map (·.instantiate vars), s.ret.instantiate vars)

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

/-- The fvar that stands for a value in a dependent type. -/
def valueFVar : Expr := .fvar ⟨`_vxlc_value⟩

/-- The fvar that stands for a type field of a structure. -/
def existentialFVar : Expr := .fvar ⟨`_vxlc_existential⟩

/-- The fvar that stands for a type bound inside a type. -/
def rank2FVar : Expr := .fvar ⟨`_vxlc_rank2⟩

def tyVarOf? : Expr → Option Nat
  | .fvar ⟨.num `_vxlc_tyvar i⟩ => some i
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

/-- The type of a Lean type. `bound` turns the type variable `i` of a scheme into a type. `masks i`
is `typeArgMask` of the kind of variable `i`: an argument of the variable that is a value, such as
`t` in `motive t`, is left out. Compiled code uses a motive that does not depend on its value. -/
partial def ofExpr (mode : AnyMode) (bound : Nat → MTy) (e : Expr)
    (masks : Nat → Array Bool := fun _ => #[]) : UnifyM MTy := do
  let ofExpr mode bound e := ofExpr mode bound e masks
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
  | .lam .. => return .dyn .typeFunction
  | _ => return .dyn .other
where
  visitApp (f : Expr) (args : Array Expr) : UnifyM MTy := do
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
      match tyVarOf? f with
      | some i =>
        let mask := masks i
        let mut tys := #[]
        for arg in args, j in [:args.size] do
          if mask.getD j true then tys := tys.push (← ofExpr mode bound arg)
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
      let some (.inductInfo _) := (← getEnv).find? n | return .dyn .typeFunction
      let ty ← getOtherDeclBaseType n us
      if ty.isErased then return .erased
      let mask := typeArgMask ty
      let mut out := #[]
      for arg in args, isType in mask do
        if isType then out := out.push (← ofExpr mode bound arg)
        else out := out.push .erased
      return .con n out
    | _ => return .dyn .other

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
