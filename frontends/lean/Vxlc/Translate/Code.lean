--===- Code.lean - Vx Lean frontend ----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Translates the body of one Lean function, in Lean's compiled form, into Vx statements.

- `let x := v; k` becomes `let x : T = v;`, then `k`.
- `cases` on a `Bool` becomes `if`. On an enum it becomes `match`. On a struct it reads the
  fields.
- A join point is the code after an `if` or a `match` that several branches continue with. Lean
  writes `jp j (q) := J; K`, and each branch of `K` that continues ends with `jmp j (a)`.
  - vxlc makes `J` a helper function that takes the variables `J` uses and `q`. Each
    `jmp j (a)` becomes `return helper(..., a);`.
  - When `J` leads to a tail call of the loop, `J` becomes a state of the loop instead (below).
- A tail call (`Loops.lean`) becomes a jump back to the start of a `loop`:
  - When the function calls only itself, its parameters become `let mut` variables. The tail
    call computes all the new values first, then assigns them, then continues the loop. So
    `f b a` swaps the two values.
  - Otherwise the loop holds a `match` on a state enum. Each function of the tail-call group and
    each join point that is a state has a variant, which holds its arguments. A tail call or a
    jump sets the state and continues the loop. A group of two or more functions becomes one
    function `loop_<f>`, and each function of the group calls it.
- A `Nat` or an `Int` that the code uses as a value is cloned, because the code may use the
  variable again. A function of `lean_core` takes it by reference instead.
- A function that Lean writes in C becomes a call of its `lean_core` function, from
  `Extern/InitTable.lean`.
- A call with fewer arguments than the function takes is a closure: a value of a closure enum
  (`Closures.lean`). A call of a closure is one call of `apply` for each argument.
- In `main`, each `IO.println` of a number, a `Bool`, a `Nat` or an `Int` becomes `println!`. Of
  the result of an IO action, vxlc keeps the branch where the action succeeded: `println!` cannot
  fail.
-/
import Vxlc.Translate.Closures
import Vxlc.Translate.Ops
import Vxlc.Translate.Loops
import Vxlc.Extern.InitTable

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.Specialize (dynValName dynValExpr isDynVal)
open Vxlc.IR hiding Expr Ident Param

/-- A join point that became a helper function, or a state of the loop. -/
structure JoinPoint where
  /-- The name of the helper function, or of the variant of the state enum. -/
  helper : VxIdent
  /-- True when the join point is a state of the loop. -/
  isState : Bool
  /-- The variables of the enclosing code that the helper takes, before the join point's own
  parameters. -/
  captured : Array FVarId
  /-- One entry for each parameter of the join point: `false` when the parameter has no data at
  run time, so the call leaves it out. -/
  passed : Array Bool
  /-- The Lean type of each parameter of the join point. -/
  paramTypes : Array Expr

/-- What a variable of the Lean code is in the Vx code. -/
inductive Var where
  | val (v : Val)
  /-- In `main`: the result of an IO action that cannot fail, such as `IO.println`. -/
  | ioResult

/-- How the function runs its tail calls. -/
inductive LoopForm where
  /-- The function has no tail call of its group. -/
  | none
  /-- The function calls only itself in tail position. `vars` are the `let mut` variables that
  hold the parameters with data at run time, in order. -/
  | selfLoop (vars : Array (VxIdent × Ty))
  /-- A `loop` over a `match` on the variable `state`, of the enum `enumName`. `entries` holds
  the variant of each function of the group. -/
  | states (enumName : VxIdent) (entries : Array (Name × VxIdent))

structure FnState where
  /-- The Lean function, for error messages. -/
  fn : Name
  /-- True when the function is `main`. It returns an exit code. -/
  isMain : Bool
  /-- What the function returns. `none` for no value. -/
  ret : Option Ty
  /-- The Lean type that the function returns. -/
  retLean : Expr := erasedExpr
  vars : Std.HashMap FVarId Var := {}
  joinPoints : Std.HashMap FVarId JoinPoint := {}
  /-- The variables that have a Vx type, with their Vx names and types. -/
  locals : Std.HashMap FVarId (VxIdent × Ty) := {}
  /-- The Lean type of each variable, such as `List UInt64`. A constructor, a projection and a
  `cases` find the Vx type from it. -/
  leanTypes : Std.HashMap FVarId Expr := {}
  nextLocal : Nat := 0
  nextJoinPoint : Nat := 0
  /-- The tail-call group of the function. Empty for `main`. -/
  group : Array Name := #[]
  loop : LoopForm := .none
  info : LoopInfo := {}
  /-- True while vxlc translates the body of a helper function, which cannot continue the loop. -/
  inHelper : Bool := false
  /-- The join points that are states of the loop: the variant of each one with the types it
  holds, and its arm of the `match`. -/
  stateVariants : Array (VxIdent × List Ty) := #[]
  stateArms : Array (Pattern × List Stmt) := #[]

abbrev FnM := StateRefT FnState TransM

private def fnFail (msg : String) : FnM α := do
  fail (← get).fn msg

private def freshLocal : FnM VxIdent := do
  let n := (← get).nextLocal
  modify fun s => { s with nextLocal := n + 1 }
  ident s!"x{n}"

private def setVar (x : FVarId) (v : Var) : FnM Unit :=
  modify fun s => { s with vars := s.vars.insert x v }

/-- Bind the Lean variable `x` of type `ty`. Returns its Vx name, or `none` when it has no data at
run time. -/
private def bindParam (x : FVarId) (ty : Expr) : FnM (Option (VxIdent × Ty)) := do
  modify fun s => { s with leanTypes := s.leanTypes.insert x ty }
  match ← lowerType (← get).fn ty with
  | none => setVar x (.val .erased); return none
  | some vxTy =>
    let name ← freshLocal
    setVar x (.val (.rt (.var name) vxTy))
    modify fun s => { s with locals := s.locals.insert x (name, vxTy) }
    return some (name, vxTy)

private def getVar (x : FVarId) : FnM Var := do
  match (← get).vars.get? x with
  | some v => pure v
  | none => throwError s!"vxlc: a variable of {(← get).fn} has no value. This is a bug in vxlc."

private def argVal : Arg .pure → FnM Val
  | .fvar x => do
    match ← getVar x with
    | .val v => pure v
    | .ioResult => fnFail "it uses the result of IO. IO comes later."
  | .erased | .type .. => pure .erased

private def litOf (t : IntTy) (v : Nat) : FnM IntLit :=
  match IntLit.of? t v with
  | some l => pure l
  | none => throwError s!"vxlc: {v} does not fit in a {t.name}. This is a bug in vxlc."

/-- A `Nat` with the value `n`. A value above `2^64 - 1` is made from its 64-bit parts, with
shifts. This takes about 2 big-integer operations for each part. Building it from the decimal text
would take 2 for each digit. -/
private partial def natLit (n : Nat) : FnM VxExpr := do
  useRuntime "nat"
  let ofU64 (v : Nat) : FnM VxExpr := do
    return .call (← ident "lean_uint64_to_nat") [.lit (.int (← litOf .u64 v))]
  if n < 2 ^ 64 then return ← ofU64 n
  let shifted := Vxlc.IR.Expr.call (← ident "lean_nat_shiftl")
    [.ref false (← natLit (n / 2 ^ 64)), .ref false (← ofU64 64)]
  return .call (← ident "lean_nat_lor") [.ref false shifted, .ref false (← ofU64 (n % 2 ^ 64))]

/-- The Vx value of a variable that must hold data at run time. -/
private def rtExpr (v : Val) : FnM VxExpr := do
  match v with
  | .rt e _ _ => pure e
  | .erased => throwError s!"vxlc: {(← get).fn} uses an erased value. This is a bug in vxlc."
  | .nat _ (some name) => pure (.var name)
  | .nat n none => natLit n

/-- The Vx value of a variable that the code uses as a value: a clone for a `Nat` or an `Int`. -/
private def ownedExpr (v : Val) : FnM VxExpr := do
  match v with
  | .rt e ty _ => if ← needsClone ty then return .methodCall e (← ident "clone") [] else return e
  | .nat _ (some name) => return .methodCall (.var name) (← ident "clone") []
  | _ => rtExpr v

/-- `e` of type `ty` as a value of its own: a clone when the type is not `Copy`. For a field read,
which must not move the field out. -/
private def copyOf (e : VxExpr) (ty : Ty) : FnM VxExpr := do
  if ← needsClone ty then return .methodCall e (← ident "clone") [] else return e

/-- The Lean type of the variable `x`. -/
private def leanTypeOf (x : FVarId) : FnM Expr := do
  match (← get).leanTypes[x]? with
  | some t => pure t
  | none => throwError s!"vxlc: a variable of {(← get).fn} has no Lean type. This is a bug in vxlc."

/-- The value of `a` for a place of the Lean type `dst`, converted when the types differ, such as
a `UInt64` for a `DynVal`. -/
private def valueAt (a : Arg .pure) (dst : Expr) : FnM VxExpr := do
  let fn := (← get).fn
  let v ← argVal a
  match a, v with
  | _, .erased => if isDynVal dst then dynErased fn else rtExpr v
  | .fvar x, _ => convert fn (← ownedExpr v) (← leanTypeOf x) dst
  | _, _ => ownedExpr v

/-- The arguments of a call to `callee`, without those for parameters that have no data at run
time. -/
private def callArgs (callee : Name) (params : Array (Param .pure)) (args : Array (Arg .pure)) :
    FnM (List VxExpr) := do
  if args.size != params.size then
    fnFail s!"it calls {callee} with {args.size} arguments, but {callee} takes {params.size}. \
      Partial application comes later."
  let mut out := #[]
  for (p, a) in params.zip args do
    if (← lowerType callee p.type).isSome then
      out := out.push (← valueAt a p.type)
  return out.toList

/-- The value of a constructor of a struct or an enum that vxlc declares. `ty` is the Lean type
of the value, such as `List UInt64`. -/
private partial def ctorValue (ctor : Name) (info : ConstructorVal) (ty : Expr)
    (args : Array (Arg .pure)) : FnM Val := do
  let fn := (← get).fn
  -- A value that the code keeps as a `DynVal` is built in its erased form.
  if isDynVal ty then
    let natural ← erasedOfInductive info.induct
    let .rt e _ _ ← ctorValue ctor info natural args | return .erased
    let some dynTy ← lowerType fn ty | unreachable!
    return .rt (← convert fn e natural ty) dynTy
  let fieldArgs := args.extract info.numParams args.size
  let fieldTypes ← ctorFieldTypes info ty.getAppArgs
  match ← typeDecl fn ty with
  | .struct name _ fields =>
    let mut values := #[]
    for ((field, a), fty) in (fields.zip fieldArgs).zip fieldTypes do
      if let some (fieldName, _) := field then
        values := values.push (fieldName, ← valueAt a fty)
    return .rt (.structLit name values.toList) (.named name [])
  | .enum name ctors =>
    let some c := ctors.find? (·.ctor == ctor)
      | throwError s!"vxlc: {ctor} is not a constructor of {ty}. This is a bug in vxlc."
    match c.boxed with
    | none =>
      let mut values := #[]
      for ((fty, a), lt) in (c.fields.zip fieldArgs).zip fieldTypes do
        if fty.isSome then values := values.push (← valueAt a lt)
      return .rt (.variant name [] c.variant values.toList) (.named name [])
    | some (box, names) =>
      let mut values := #[]
      for ((f, a), lt) in (names.zip fieldArgs).zip fieldTypes do
        if let some f := f then values := values.push (f, ← valueAt a lt)
      let cell := Vxlc.IR.Expr.assocCall (.named (← ident "Shared") [.named box []])
        (← ident "new") [.structLit box values.toList]
      return .rt (.variant name [] c.variant [cell]) (.named name [])

/-- The Lean types of the fields of the constructor `ctor` in a value of type `t`. -/
private def fieldLeanTypes (ctor : Name) (t : Expr) : FnM (Array Expr) := do
  let some (.ctorInfo c) := (← getEnv).find? ctor
    | throwError s!"vxlc: {ctor} is not a constructor. This is a bug in vxlc."
  ctorFieldTypes c t.getAppArgs

/-- The type that a function of type `t` with `n` parameters returns. -/
private def resultTypeOf (t : Expr) : Nat → Expr
  | 0 => t
  | n + 1 => match t with
    | .forallE _ _ b _ => resultTypeOf b n
    | _ => t

/-- A call of the `lean_core` function for `callee`, which Lean writes in C. `resultTy` is the
Lean type of the result. -/
private def externCall (callee : Name) (params : Array (Param .pure)) (resultTy : Expr)
    (args : Array (Arg .pure)) : FnM Val := do
  let fn := (← get).fn
  let some cName := getExternNameFor (← getEnv) `c callee
    | fnFail s!"it calls {callee}, which Lean implements in C without a C name."
  let some row := Vxlc.Extern.find? cName
    | fnFail s!"it calls {callee}, which Lean implements in C as {cName}. \
        vxlc has no Vx function for {cName} yet."
  if args.size != params.size then
    fnFail s!"it calls {callee} with {args.size} arguments, but {callee} takes {params.size}. \
      Partial application comes later."
  let mut vals := #[]
  for (p, a) in params.zip args do
    if (← lowerType callee p.type).isSome then vals := vals.push (← argVal a)
  if vals.size != row.params.length then
    throwError s!"vxlc: {callee} takes {vals.size} values, but the row of {cName} has \
      {row.params.length}. This is a bug in vxlc."
  let mut out := #[]
  for (kind, v) in row.params.zip vals.toList do
    let e ← rtExpr v
    out := out.push <| match kind, v with
      | .nat, _ | .int, _ => Vxlc.IR.Expr.ref false e
      | .num t, .rt _ ty _ => if ty == .int t then e else .cast e (.int t)
      | _, _ => e
  useRuntime row.module
  let call := Vxlc.IR.Expr.call (← ident row.vxName) out.toList
  let some ty ← lowerType fn resultTy
    | throwError s!"vxlc: {callee} returns no value. This is a bug in vxlc."
  match row.result with
  | .num t => return .rt (if ty == .int t then call else .cast call ty) ty
  | _ => return .rt call ty

/-- True when `t` names no type that vxlc does not know: no `lcAny` and no `◾`. -/
private def isConcrete (t : Expr) : Bool :=
  (t.find? fun e => e.isConstOf ``lcAny || e.isConstOf ``lcErased).isNone

/-- The Lean types of the parameters of `n`, and of its result, at the mono phase. Empty for a
constant without such a type. -/
private def opSignature (n : Name) : FnM (Array Expr × Expr) := do
  let ty ← try getOtherDeclMonoType n catch _ => return (#[], erasedExpr)
  let rec go (t : Expr) (acc : Array Expr) : Array Expr × Expr :=
    match t with
    | .forallE _ d b _ => go b (acc.push d)
    | t => (acc, t)
  return go ty #[]

/-- The number of parameters of `n`: a function, a constructor or an operation. -/
private def arityOf? (n : Name) : FnM (Option Nat) := do
  if let some d ← peekDecl? n then return some d.params.size
  if let some (.ctorInfo c) := (← getEnv).find? n then return some (c.numParams + c.numFields)
  let (ps, _) ← opSignature n
  return if ps.isEmpty then none else some ps.size

/-- The closure `n a₁ ... aₖ` of type `ty`, where `n` takes `arity` parameters and `k` is less. -/
private def closureValue (n : Name) (args : Array (Arg .pure)) (ty : Expr) (arity : Nat) :
    FnM Val := do
  let fn := (← get).fn
  let decl ← match ← getDecl? n with
    | some d@{ value := .code _, .. } => pure d
    | _ =>
      -- An operation that Lean writes in C, such as `UInt64.add 5`: a function that calls it
      -- with all its arguments. Lean turns a constructor with too few arguments into a lambda.
      let mut argTypes := #[]
      for a in args do
        argTypes := argTypes.push (← match a with
          | .fvar x => leanTypeOf x
          | _ => pure erasedExpr)
      let mut rest := ty
      for _ in [args.size:arity] do
        let .forallE _ d b _ := rest
          | fnFail s!"it uses {n} as a closure of type {ty}, which takes too few arguments."
        argTypes := argTypes.push d
        rest := b
      wrapperFor n argTypes rest
  registerClosure fn decl args.size
  let mut held := #[]
  for (p, a) in decl.params.zip args do
    if (← lowerType decl.name p.type).isSome then held := held.push (← valueAt a p.type)
  let t := typeAfter decl args.size
  let c ← closureOf fn t
  let call := Vxlc.IR.Expr.call (← makeName c.name (← globalName decl.name)) held.toList
  let some vty ← lowerType fn ty | unreachable!
  return .rt (← convert fn call t ty) vty

/-- `f a₁ ... aₙ` for the closure `f` of Lean type `t`: one `apply` for each argument. The result
has the type `ty`. -/
private def applyClosure (f : VxExpr) (t : Expr) (args : Array (Arg .pure)) (ty : Expr) :
    FnM Val := do
  let fn := (← get).fn
  let mut e := f
  let mut t := normType t
  for a in args do
    let .forallE _ d b _ := t
      | fnFail s!"it calls a value of type {t} with more arguments than it takes."
    let c ← closureOf fn t
    let arg ← if (← lowerType fn d).isSome then pure [← valueAt a d] else pure []
    e := .call (← applyName c.name) (e :: arg)
    t := b
  -- Lean code is pure, so a call whose result has no data needs no code.
  let some vty ← lowerType fn ty | return .erased
  return .rt (← convert fn e t ty) vty

/-- The value of `let x : ty := v`. -/
private def letValue (v : LetValue .pure) (ty : Expr) : FnM Val := do
  let fn := (← get).fn
  match v with
  | .lit (.nat n) => return .nat n
  | .lit (.uint8 n) => return .rt (.lit (.int (← litOf .u8 n.toNat))) (.int .u8)
  | .lit (.uint16 n) => return .rt (.lit (.int (← litOf .u16 n.toNat))) (.int .u16)
  | .lit (.uint32 n) => return .rt (.lit (.int (← litOf .u32 n.toNat))) (.int .u32)
  | .lit (.uint64 n) => return .rt (.lit (.int (← litOf .u64 n.toNat))) (.int .u64)
  | .lit (.usize n) => return .rt (.lit (.int (← litOf .u64 n.toNat))) (.int .u64)
  | .lit (.str _) => fnFail "it uses a String. Strings come later."
  | .erased => return .erased
  -- Lean's pass `structProjCases` turns each projection into a `cases` before it saves the mono
  -- code.
  | .proj typeName .. =>
    throwError s!"vxlc: {fn} reads a field of {typeName} by a projection, but the mono code of \
      Lean has no projections. This is a bug in vxlc."
  | .const n _ args =>
    if let some arity ← arityOf? n then
      if args.size < arity then return ← closureValue n args ty arity
      -- Lean eta-expands a function that returns a closure, so its mono code has no such call.
      if args.size > arity then
        fnFail s!"it calls {n} with {args.size} arguments, but {n} takes {arity}. vxlc cannot \
          translate a call of the closure that a call returns yet."
    -- An operation on a `DynVal`, such as `UInt64.add`, takes the value out of it first.
    let (paramTypes, opRet) ← opSignature n
    let vals ← args.mapIdxM fun i a => do
      let v ← argVal a
      let (.fvar x, some pt) := (a, paramTypes[i]?) | return v
      if v matches .erased || !isConcrete pt then return v
      let lt ← leanTypeOf x
      if lt == pt || !(hasDynVal lt) then return v
      let some vty ← lowerType fn pt | return v
      return .rt (← convert fn (← ownedExpr v) lt pt) vty
    if let some val ← lowerOp fn n vals then
      if let .rt e _ _ := val then
        if isDynVal ty && isConcrete opRet && !isDynVal opRet then
          let some dynTy ← lowerType fn ty | unreachable!
          return .rt (← convert fn e opRet ty) dynTy
      return val
    -- Before the constructors: Lean writes some of them in C, such as `Int.ofNat`.
    let callee? ← getDecl? n
    if let some callee := callee? then
      if let .extern .. := callee.value then
        return ← externCall n callee.params (resultTypeOf callee.type callee.params.size) args
    if let some (.ctorInfo info) := (← getEnv).find? n then
      return ← ctorValue n info ty args
    let some callee := callee?
      | fnFail s!"it calls {n}, which vxlc cannot translate yet."
    enqueue n
    let retLean := resultTypeOf callee.type callee.params.size
    let ret ← lowerType fn retLean
    let call := Vxlc.IR.Expr.call (← globalName n) (← callArgs n callee.params args)
    match ret with
    | some rty =>
      if retLean != ty && (hasDynVal ty || hasDynVal retLean) then
        let some vty ← lowerType fn ty | return .erased
        return .rt (← convert fn call retLean ty) vty
      return .rt call rty
    | none => return .erased
  | .fvar f args => applyClosure (← ownedExpr (← argVal (.fvar f))) (← leanTypeOf f) args ty

/-- The type of the value that `IO.println` prints in `main`, from the function that Lean made
for that type. Lean's form after `mono` writes `Int8` as `UInt8`, but the earlier form does not. -/
private def printedType (println : Name) : FnM Name := do
  let some decl ← getBaseDecl? println
    | fnFail s!"it calls {println}, and vxlc cannot find what that function prints."
  let some p := decl.params[0]?
    | fnFail s!"it calls {println}, which takes no value to print."
  let .const t _ := p.type
    | fnFail s!"it prints a value of type {p.type}. Only numbers and Bool can be printed yet."
  return t

/-- The statement that prints `v` as Lean's `IO.println` prints a value of type `t`. -/
private def printStmt (t : Name) (v : Val) : FnM Stmt := do
  let e ← rtExpr v
  let shown ← match t with
    | ``UInt8 | ``UInt16 | ``UInt32 | ``UInt64 | ``USize | ``Bool => pure e
    | ``Nat => do
      useRuntime "nat"
      pure (Vxlc.IR.Expr.call (← ident "nat_repr") [.ref false e])
    | ``Int => do
      useRuntime "int"
      pure (Vxlc.IR.Expr.call (← ident "int_repr") [.ref false e])
    | _ =>
      match intFamilies.find? (·.lean == t) with
      | some { signed := some s, .. } => pure (Vxlc.IR.Expr.cast e (.int s))
      | _ => fnFail s!"it prints a value of type {t}. Lean writes it in a way that vxlc cannot \
          copy yet. Print a number, a Bool, a Nat or an Int, such as Float.toBits of a Float."
  return .print .stdout true [.value shown]

/-- The variables that the code `c` uses, with those that the join points it jumps to use. -/
private partial def usedVars (c : Code .pure) : FnM (Std.HashSet FVarId) := do
  let mut used : Std.HashSet FVarId := {}
  let argVars (args : Array (Arg .pure)) : List FVarId :=
    args.toList.filterMap fun | .fvar x => some x | _ => none
  match c with
  | .let d k =>
    used := used.insertMany <| match d.value with
      | .proj _ _ s => [s]
      | .const _ _ args => argVars args
      | .fvar f args => f :: argVars args
      | _ => []
    used := used.union (← usedVars k)
  | .fun d k _ => used := (← usedVars d.value).union (← usedVars k)
  | .jp d k => used := (← usedVars d.value).union (← usedVars k)
  | .jmp j args =>
    used := used.insertMany (argVars args)
    if let some jp := (← get).joinPoints.get? j then
      used := used.insertMany jp.captured
  | .cases c => do
    used := used.insert c.discr
    for alt in c.alts do
      used := used.union (← usedVars alt.getCode)
  | .return x => used := used.insert x
  | .unreach _ => pure ()
  return used

/-- True when `e` reads no variable, such as a `Nat` literal made of calls. -/
private partial def readsNoVariable : VxExpr → Bool
  | .lit _ => true
  | .call _ args => args.all readsNoVariable
  | .ref _ e => readsNoVariable e
  | _ => false

/-- The variable that the value `e` of a tail call reads: `x` for `x` or `x.clone()`. Returns
`none` when `e` reads no variable. -/
private def tailCallRead (e : VxExpr) : FnM (Option VxIdent) := do
  match e with
  | .var v => return some v
  | .methodCall (.var v) m [] => if m == (← ident "clone") then return some v
  | _ => if readsNoVariable e then return none
  throwError s!"vxlc: a tail call of {(← get).fn} has a value that is not a variable, a clone of \
    a variable or a literal. This is a bug in vxlc."

/-- Assign `values` to `vars` as if all at once: vxlc computes every value before any variable
changes. A value that reads a variable that an earlier assignment changes first goes to a new
variable. A value that is its own variable, or a clone of it, changes nothing. -/
private def parallelAssign (vars : Array (VxIdent × Ty)) (values : Array VxExpr) :
    FnM (List Stmt) := do
  if vars.size != values.size then
    throwError s!"vxlc: a tail call of {(← get).fn} has {values.size} values for {vars.size} \
      parameters. This is a bug in vxlc."
  let reads ← values.mapM tailCallRead
  let mut copies := #[]
  let mut assigns := #[]
  let mut assigned : Array VxIdent := #[]
  for ((v, ty), e, read) in vars.zip (values.zip reads) do
    if read == some v then continue
    if read.any assigned.contains then
      let t ← freshLocal
      copies := copies.push (.letDecl false t ty e)
      assigns := assigns.push (.assign (.var v) (.var t))
    else
      assigns := assigns.push (.assign (.var v) e)
    assigned := assigned.push v
  return (copies ++ assigns).toList

/-- Set the variable `state` to the variant `variant` with `values`, and continue the loop. -/
private def setState (variant : VxIdent) (values : List VxExpr) : FnM (List Stmt) := do
  let st ← get
  let .states enumName _ := st.loop
    | throwError s!"vxlc: {st.fn} sets the state of a loop that has none. This is a bug in vxlc."
  if st.inHelper then
    throwError s!"vxlc: a helper function of {st.fn} sets the state of the loop. This is a bug \
      in vxlc."
  return [.assign (.var (← ident "state")) (.variant enumName [] variant values), .cont]

/-- The statements of a tail call of `n`, a function of the tail-call group: give the parameters
their new values, and continue the loop. -/
private def lowerTailCall (n : Name) (args : Array (Arg .pure)) : FnM (List Stmt) := do
  let st ← get
  if st.inHelper then
    throwError s!"vxlc: a helper function of {st.fn} has a tail call of {n}. This is a bug in \
      vxlc."
  let some callee ← getDecl? n
    | throwError s!"vxlc: {n} has no compiled form. This is a bug in vxlc."
  let values ← callArgs n callee.params args
  match st.loop with
  | .none =>
    throwError s!"vxlc: {st.fn} has a tail call of {n}, but no loop. This is a bug in vxlc."
  | .selfLoop vars => return (← parallelAssign vars values.toArray) ++ [.cont]
  | .states _ entries =>
    let some (_, variant) := entries.find? (·.1 == n)
      | throwError s!"vxlc: {n} has no state in the loop of {st.fn}. This is a bug in vxlc."
    setState variant values

/-- What a function returns in Vx. `main` returns an exit code. -/
private def retTyOf (isMain : Bool) (ret : Option Ty) : RetTy :=
  if isMain then .value (.int .i32) else
    match ret with
    | some ty => .value ty
    | none => .void

mutual

/-- The statements of `c`. `scope` holds the variables with a Vx value that `c` can use, in the
order that they were bound. -/
partial def lowerCode (scope : Array FVarId) (c : Code .pure) : FnM (List Stmt) := do
  match c with
  | .let d k =>
    if (← get).isMain then
      if let .const n _ args := d.value then
        if (`IO.println).isPrefixOf n && n != `IO.println then
          let some (Arg.fvar x) := args[0]? | fnFail s!"it calls {n} without a value to print."
          let stmt ← printStmt (← printedType n) (← argVal (.fvar x))
          setVar d.fvarId .ioResult
          return stmt :: (← lowerCode scope k)
    if let some (n, args) := tailCall? d k then
      -- A partial application of a function of the group is a closure, not a tail call.
      let full := (← peekDecl? n).any (·.params.size == args.size)
      if (← get).group.contains n && full then return ← lowerTailCall n args
    modify fun s => { s with leanTypes := s.leanTypes.insert d.fvarId d.type }
    match ← letValue d.value d.type with
    | .rt e ty known =>
      let name ← freshLocal
      setVar d.fvarId (.val (.rt (.var name) ty known))
      modify fun s => { s with locals := s.locals.insert d.fvarId (name, ty) }
      return .letDecl false name ty e :: (← lowerCode (scope.push d.fvarId) k)
    | .nat n none =>
      if n < 2 ^ 64 then
        setVar d.fvarId (.val (.nat n))
        return ← lowerCode scope k
      -- Built once here, where Lean binds it, and not again at each use.
      let name ← freshLocal
      let some ty ← lowerType (← get).fn (.const ``Nat [])
        | throwError "vxlc: Nat has no Vx type. This is a bug in vxlc."
      setVar d.fvarId (.val (.nat n (some name)))
      modify fun s => { s with locals := s.locals.insert d.fvarId (name, ty) }
      return .letDecl false name ty (← natLit n) :: (← lowerCode (scope.push d.fvarId) k)
    | v =>
      setVar d.fvarId (.val v)
      lowerCode scope k
  | .jp d k =>
    lowerJoinPoint scope d
    lowerCode scope k
  | .jmp j args =>
    let some jp := (← get).joinPoints.get? j
      | throwError s!"vxlc: a jump in {(← get).fn} has no join point. This is a bug in vxlc."
    let mut values := #[]
    for x in jp.captured do values := values.push (← ownedExpr (← argVal (.fvar x)))
    for ((keep, a), t) in (jp.passed.zip args).zip jp.paramTypes do
      if keep then values := values.push (← valueAt a t)
    if jp.isState then return ← setState jp.helper values.toList
    let call := Vxlc.IR.Expr.call jp.helper values.toList
    return [← returnStmt call]
  | .cases cs => lowerCases scope cs
  | .return x =>
    match ← getVar x with
    | .ioResult => return [.ret (some (.lit (.int (← exitCode 0))))]
    | .val .erased =>
      if (← get).ret.isSome then fnFail "it returns an erased value where Vx needs one."
      return [.ret none]
    | .val _ => return [.ret (some (← valueAt (.fvar x) (← get).retLean))]
  | .unreach _ =>
    useRuntime "prim"
    -- vxc refuses a bare call to a `-> !` function at the end of an `if` branch in a function
    -- that returns a value. `return` around the call works.
    return [← returnStmt (.call (← ident "lean_internal_panic_unreachable") [])]
  | .fun .. => fnFail "it has a local function. Closures come later."
where
  exitCode (n : Int) : FnM IntLit :=
    match IntLit.of? .i32 n with
    | some l => pure l
    | none => throwError "vxlc: an exit code does not fit in an i32. This is a bug in vxlc."
  /-- `return call;`, or `call;` when the function returns no value. The call is the last
  statement of its branch, so the function returns after it. -/
  returnStmt (call : VxExpr) : FnM Stmt := do
    if (← get).ret.isSome || (← get).isMain then return .ret (some call)
    return .expr call

/-- Make the join point `d` a state of the loop or a helper function, and remember it for the
jumps to it. -/
partial def lowerJoinPoint (scope : Array FVarId) (d : FunDecl .pure) : FnM Unit := do
  let st ← get
  let isState := st.info.states.contains d.fvarId
  if isState && st.inHelper then
    throwError s!"vxlc: a helper function of {st.fn} holds a state of the loop. This is a bug in \
      vxlc."
  let used ← usedVars d.value
  let captured := scope.filter used.contains
  let fnName ← globalName st.fn
  let helper ← ident s!"jp_{(fnName.name.drop 2).toString}_{st.nextJoinPoint}"
  modify fun s => { s with nextJoinPoint := s.nextJoinPoint + 1 }
  let mut params := #[]
  for x in captured do
    let some (name, ty) := (← get).locals.get? x
      | throwError s!"vxlc: a variable of {st.fn} has no Vx type. This is a bug in vxlc."
    params := params.push { name, ty : VxParam }
  let mut passed := #[]
  let mut inner := captured
  for p in d.params do
    match ← bindParam p.fvarId p.type with
    | some (name, ty) =>
      params := params.push { name, ty : VxParam }
      passed := passed.push true
      inner := inner.push p.fvarId
    | none => passed := passed.push false
  if isState then
    let body ← lowerCode inner d.value
    let .states enumName _ := (← get).loop
      | throwError s!"vxlc: {st.fn} has a state of a loop, but no loop. This is a bug in vxlc."
    let binds := params.toList.map (Pattern.bind ·.name)
    modify fun s => { s with
      stateVariants := s.stateVariants.push (helper, params.toList.map (·.ty))
      stateArms := s.stateArms.push (.variant enumName [] helper binds, body) }
  else
    modify fun s => { s with inHelper := true }
    let body ← lowerCode inner d.value
    modify fun s => { s with inHelper := st.inHelper }
    addItem (1, helper.name)
      (.fn { name := helper, params := params.toList, ret := retTyOf st.isMain st.ret, body })
  modify fun s => { s with
    joinPoints := s.joinPoints.insert d.fvarId
      { helper, isState, captured, passed, paramTypes := d.params.map (·.type) } }

/-- The statements of a `cases`. -/
partial def lowerCases (scope : Array FVarId) (cs : Cases .pure) : FnM (List Stmt) := do
  let fn := (← get).fn
  let discr ← getVar cs.discr
  if let .ioResult := discr then
    -- `IO.println` cannot fail in Vx, so only the branch where it succeeded runs.
    for alt in cs.alts do
      if let .alt ``EST.Out.ok params code := alt then
        for p in params do setVar p.fvarId (.val .erased)
        return ← lowerCode scope code
    fnFail "it uses the result of IO in a way that vxlc cannot translate yet."
  let .val leanVal := discr | unreachable!
  let leanTy ← leanTypeOf cs.discr
  -- A `cases` on a `DynVal` works on the erased form in it, in a new variable.
  let (pre, discrVal, discrLean) ← if isDynVal leanTy && cs.typeName != dynValName then do
      let natural ← erasedOfInductive cs.typeName
      let some ty ← lowerType fn natural
        | fnFail s!"it has a case of {cs.typeName}, whose values have no data."
      let x ← freshLocal
      let e ← convert fn (← ownedExpr leanVal) leanTy natural
      pure ([Stmt.letDecl false x ty e], Val.rt (.var x) ty none, natural)
    else pure ([], leanVal, leanTy)
  let fromDyn := !pre.isEmpty
  let d ← rtExpr discrVal
  -- The value of a field of Lean type `ft`, for the parameter `p` of the branch.
  let fieldValue (e : VxExpr) (fty : Ty) (ft : Expr) (p : Param .pure) : FnM VxExpr := do
    convert fn (← copyOf e fty) ft p.type
  if cs.typeName == ``Bool then
    let mut onTrue := none
    let mut onFalse := none
    for alt in cs.alts do
      match alt with
      | .alt ``Bool.true _ code => onTrue := some code
      | .alt ``Bool.false _ code => onFalse := some code
      | .default code =>
        onTrue := onTrue <|> some code
        onFalse := onFalse <|> some code
      | _ => fnFail "it has a case of Bool that is neither true nor false."
    -- In each branch, the condition has a known value. Lean uses it there as a literal, such as
    -- the sign of `Float.ofScientific`.
    let branch (value : Bool) : Option (Code .pure) → FnM (List Stmt)
      | some code => do
        if fromDyn then return ← lowerCode scope code
        let .rt e ty _ := discrVal | unreachable!
        setVar cs.discr (.val (.rt e ty (some value)))
        let body ← lowerCode scope code
        setVar cs.discr discr
        return body
      | none => pure []
    return pre ++ [.ifElse d (← branch true onTrue) (← branch false onFalse)]
  match ← typeDecl fn discrLean with
  | .struct _ _ fields =>
    let some alt := cs.alts[0]? | fnFail s!"it has a case of {cs.typeName} with no branch."
    match alt with
    | .default code => return pre ++ (← lowerCode scope code)
    | .alt ctor params code =>
      let fieldTypes ← fieldLeanTypes ctor discrLean
      let mut stmts := #[]
      let mut inner := scope
      for ((p, field), ft) in (params.zip fields).zip fieldTypes do
        match field with
        | some (fieldName, fty) =>
          let some (name, ty) ← bindParam p.fvarId p.type | continue
          stmts := stmts.push (.letDecl false name ty (← fieldValue (.field d fieldName) fty ft p))
          inner := inner.push p.fvarId
        | none => setVar p.fvarId (.val .erased)
      return pre ++ stmts.toList ++ (← lowerCode inner code)
    | _ => unreachable!
  | .enum name ctors =>
    -- A value that is not `Copy` stays where it is: the `match` is on a clone. A pattern cannot
    -- bind a reference instead, because a loop can assign the variable inside the `match`.
    let .rt _ discrTy _ := discrVal | unreachable!
    let byClone ← needsClone discrTy
    let mut arms := #[]
    for alt in cs.alts do
      match alt with
      | .default code => arms := arms.push (.wildcard, ← lowerCode scope code)
      | .alt ctor params code =>
        let some c := ctors.find? (·.ctor == ctor)
          | fnFail s!"it has a case for {ctor}, which is not a constructor of {cs.typeName}."
        let fieldTypes ← fieldLeanTypes ctor discrLean
        let mut binds := #[]
        let mut stmts := #[]
        let mut inner := scope
        match c.boxed with
        | some (_, names) =>
          let cell ← freshLocal
          binds := binds.push (Pattern.bind cell)
          let value := Vxlc.IR.Expr.methodCall (.var cell) (← ident "get") []
          for (((p, f), fty), ft) in ((params.zip names).zip c.fields).zip fieldTypes do
            match ← bindParam p.fvarId p.type, f, fty with
            | some (x, ty), some f, some fty =>
              stmts := stmts.push (.letDecl false x ty (← fieldValue (.field value f) fty ft p))
              inner := inner.push p.fvarId
            | _, _, _ => pure ()
        | none =>
          for ((p, fty), ft) in (params.zip c.fields).zip fieldTypes do
            match ← bindParam p.fvarId p.type, fty with
            | some (x, ty), some _ =>
              if ft == p.type || !(hasDynVal ft || hasDynVal p.type) then
                binds := binds.push (Pattern.bind x)
              else
                -- The field has another form of the type: bind it, then convert it.
                let raw ← freshLocal
                binds := binds.push (Pattern.bind raw)
                stmts := stmts.push (.letDecl false x ty (← convert fn (.var raw) ft p.type))
              inner := inner.push p.fvarId
            | some (x, ty), none =>
              stmts := stmts.push (.letDecl false x ty (← convert fn (← dynErased fn) dynValExpr p.type))
              inner := inner.push p.fvarId
            | none, _ => pure ()
        let body ← lowerCode inner code
        arms := arms.push (.variant name [] c.variant binds.toList, stmts.toList ++ body)
      | _ => unreachable!
    return pre ++ [.matchOn (← if byClone then copyOf d discrTy else pure d) arms.toList]

end

/-- Get ready to translate the body `body` of `decl`, in the tail-call group `group`. The
variables of an earlier function of the group are forgotten, but the numbers of the Vx names go
on, so that each name stays unique in the merged function. -/
private def startBody (decl : Decl .pure) (group : Array Name) (body : Code .pure) : FnM Unit :=
  modify fun s => { s with fn := decl.name, vars := {}, joinPoints := {}, locals := {},
                           nextJoinPoint := 0, group, info := loopInfo group body,
                           retLean := resultTypeOf decl.type decl.params.size }

/-- New Vx parameters for the parameters of `decl` that have data at run time. -/
private def freshParams (decl : Decl .pure) : FnM (Array VxParam) := do
  let mut params := #[]
  for p in decl.params do
    if let some ty ← lowerType decl.name p.type then
      params := params.push { name := ← freshLocal, ty }
  return params

/-- The statements of a `loop` over a `match` on the state, which starts as `init`.
`members` holds each function of the group with its body and its variant. Also declares the
state enum. -/
private def lowerStates (enumName : VxIdent) (members : Array (Decl .pure × Code .pure × VxIdent))
    (init : VxExpr) : FnM (List Stmt) := do
  let group := members.map (·.1.name)
  let mut variants := #[]
  let mut arms := #[]
  for (decl, body, variant) in members do
    startBody decl group body
    let mut binds := #[]
    let mut types := #[]
    let mut scope := #[]
    for p in decl.params do
      if let some (name, ty) ← bindParam p.fvarId p.type then
        binds := binds.push (Pattern.bind name)
        types := types.push ty
        scope := scope.push p.fvarId
    let stmts ← lowerCode scope body
    variants := variants.push (variant, types.toList)
    arms := arms.push (.variant enumName [] variant binds.toList, stmts)
  let st ← get
  let allVariants := (variants ++ st.stateVariants).toList
  let state ← ident "state"
  let stateTy := Ty.named enumName []
  let allArms := (arms ++ st.stateArms).toList
  unless ← allVariants.anyM (·.2.anyM fun t => needsClone t) do
    addItem (0, enumName.name) (.enum { name := enumName, variants := allVariants })
    addItem (0, enumName.name ++ " copy") (.implCopy enumName)
    return [.letDecl true state stateTy init, .loop [.matchOn (.var state) allArms]]
  -- A variant holds a `Nat` or an `Int`, so the enum is not `Copy`, and the `match` moves the
  -- state. Each pass takes the state into `current` and leaves `taken` in `state`. Without that,
  -- the move check of vxc sees `state` moved after an `if` whose branches end in `return` or
  -- `continue`. The `taken` arm never runs. An enum with no `Nat` and no `Int` keeps the shape
  -- above, because the extra copy makes the loop slower at -O0.
  let taken ← ident "taken"
  addItem (0, enumName.name) (.enum { name := enumName, variants := allVariants ++ [(taken, [])] })
  let current ← ident "current"
  useRuntime "prim"
  let takenArm := (.variant enumName [] taken [],
    [.expr (.call (← ident "lean_internal_panic_unreachable") [])])
  return [.letDecl true state stateTy init,
          .loop [.letDecl false current stateTy (.var state),
                 .assign (.var state) (.variant enumName [] taken []),
                 .matchOn (.var current) (allArms ++ [takenArm])]]

/-- Translate a tail-call group of two or more functions. One function `loop_<f>` holds the
loop, and each function of the group calls it with its own state. -/
private def lowerGroup (group : Array Name) : TransM Unit := do
  modify fun s => { s with lowered := group.foldl (·.insert ·) s.lowered,
                           seen := group.foldl (·.insert ·) s.seen }
  let mut members := #[]
  let mut ret := none
  for n in group do
    let some decl ← getDecl? n
      | throwError s!"vxlc: {n} has no compiled form. This is a bug in vxlc."
    let .code body := decl.value
      | throwError s!"vxlc: {n} has no Lean code. This is a bug in vxlc."
    -- Each function returns what the others return, so all have the same type.
    let r ← lowerType n (resultTypeOf decl.type decl.params.size)
    if r.isNone then
      fail n "it calls other functions in tail position, and returns no value. vxlc cannot \
        translate that yet."
    if members.isEmpty then ret := r
    else if r != ret then
      throwError s!"vxlc: {n} and {group[0]!} call each other in tail position, but they \
        return different types. This is a bug in vxlc."
    members := members.push (decl, body, ← globalName n)
  let first ← globalName group[0]!
  let enumName ← ident s!"state_{first.name}"
  let loopName ← ident s!"loop_{first.name}"
  let retTy := retTyOf false ret
  let act : FnM Unit := do
    let start ← freshLocal
    modify fun s => { s with loop := .states enumName (members.map fun (d, _, v) => (d.name, v)) }
    let stmts ← lowerStates enumName members (.var start)
    let startParam : VxParam := { name := start, ty := .named enumName [] }
    addItem (1, loopName.name)
      (.fn { name := loopName, params := [startParam], ret := retTy, body := stmts })
    for (decl, _, variant) in members do
      let params ← freshParams decl
      let call := Vxlc.IR.Expr.call loopName
        [.variant enumName [] variant (params.toList.map (.var ·.name))]
      let body := [Stmt.ret (some call)]
      addItem (1, variant.name)
        (.fn { name := variant, params := params.toList, ret := retTy, body })
  discard <| act.run { fn := group[0]!, isMain := false, ret }

/-- Translate the Lean function `decl`, or its whole tail-call group. -/
def lowerFn (decl : Decl .pure) : TransM Unit := do
  if (← get).lowered.contains decl.name then return
  let isMain := decl.name == `main
  let .code body := decl.value
    | fail decl.name "Lean implements it in C. vxlc cannot translate it yet."
  if isMain then
    -- `main : IO UInt32` also has one parameter (the IO world), so check the type that Lean shows.
    let ty := (← getConstInfo decl.name).type
    unless ty.isAppOfArity ``IO 1 && (ty.appArg!.isConstOf ``Unit || ty.appArg!.isConstOf ``PUnit) do
      fail decl.name s!"main has the type {ty}. Only `main : IO Unit` works yet."
  let group ← if isMain then pure #[] else tailCallGroup decl.name
  if group.size > 1 then return ← lowerGroup group
  modify fun s => { s with lowered := s.lowered.insert decl.name }
  let ret ← if isMain then pure none
    else lowerType decl.name (resultTypeOf decl.type decl.params.size)
  let name ← if isMain then ident "main" else globalName decl.name
  let act : FnM FnDecl := do
    startBody decl group body
    let info := (← get).info
    let retTy := retTyOf isMain ret
    if !info.states.isEmpty then
      -- A join point leads to a tail call, so the loop needs a state for it.
      let params ← freshParams decl
      let enumName ← ident s!"state_{name.name}"
      modify fun s => { s with loop := .states enumName #[(decl.name, name)] }
      let init := Vxlc.IR.Expr.variant enumName [] name (params.toList.map (.var ·.name))
      let stmts ← lowerStates enumName #[(decl, body, name)] init
      return { name, params := params.toList, ret := retTy, body := stmts }
    let changed := changedParams decl.name decl.params body
    let mut params := #[]
    let mut scope := #[]
    let mut vars := #[]
    let mut start := #[]
    for (p, isChanged) in decl.params.zip changed do
      if isMain then
        setVar p.fvarId (.val .erased)
      else if let some (v, ty) ← bindParam p.fvarId p.type then
        scope := scope.push p.fvarId
        -- A parameter that keeps its value still goes to `parallelAssign`, which skips it.
        if info.loops then vars := vars.push (v, ty)
        if info.loops && isChanged then
          -- The loop changes the parameter, so it lives in a `let mut` variable.
          let param ← freshLocal
          params := params.push { name := param, ty : VxParam }
          start := start.push (Stmt.letDecl true v ty (.var param))
        else
          params := params.push { name := v, ty : VxParam }
    if info.loops then
      modify fun s => { s with loop := .selfLoop vars }
      let stmts ← lowerCode scope body
      return { name, params := params.toList, ret := retTy, body := start.toList ++ [.loop stmts] }
    let stmts ← lowerCode scope body
    return { name, params := params.toList, ret := retTy, body := stmts }
  let (fnDecl, _) ← act.run { fn := decl.name, isMain, ret }
  addItem (1, fnDecl.name.name) (.fn fnDecl)

end Vxlc.Translate
