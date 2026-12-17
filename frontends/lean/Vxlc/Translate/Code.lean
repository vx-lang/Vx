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
  writes `jp j (q) := J; K`, and each branch of `K` that continues ends with `jmp j (a)`. vxlc
  makes `J` a helper function that takes the variables `J` uses and `q`. Each `jmp j (a)`
  becomes `return helper(..., a);`. A join point that jumps to itself is a loop, and loops come
  later.
- A `Nat` or an `Int` that the code uses as a value is cloned, because the code may use the
  variable again. A function of `lean_core` takes it by reference instead.
- A function that Lean writes in C becomes a call of its `lean_core` function, from
  `Extern/InitTable.lean`.
- In `main`, each `IO.println` of a number, a `Bool`, a `Nat` or an `Int` becomes `println!`. Of
  the result of an IO action, vxlc keeps the branch where the action succeeded: `println!` cannot
  fail.
-/
import Vxlc.Translate.Types
import Vxlc.Translate.Ops
import Vxlc.Extern.InitTable

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.IR hiding Expr Ident Param

/-- A join point that became a helper function. -/
structure JoinPoint where
  helper : VxIdent
  /-- The variables of the enclosing code that the helper takes, before the join point's own
  parameters. -/
  captured : Array FVarId
  /-- One entry for each parameter of the join point: `false` when the parameter has no data at
  run time, so the call leaves it out. -/
  passed : Array Bool

/-- What a variable of the Lean code is in the Vx code. -/
inductive Var where
  | val (v : Val)
  /-- In `main`: the result of an IO action that cannot fail, such as `IO.println`. -/
  | ioResult

structure FnState where
  /-- The Lean function, for error messages. -/
  fn : Name
  /-- True when the function is `main`. It returns an exit code. -/
  isMain : Bool
  /-- What the function returns. `none` for no value. -/
  ret : Option Ty
  vars : Std.HashMap FVarId Var := {}
  joinPoints : Std.HashMap FVarId JoinPoint := {}
  /-- The variables that have a Vx type, with their Vx names and types. -/
  locals : Std.HashMap FVarId (VxIdent × Ty) := {}
  nextLocal : Nat := 0
  nextJoinPoint : Nat := 0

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
  | .rt e ty _ => if isShared ty then return .methodCall e (← ident "clone") [] else return e
  | .nat _ (some name) => return .methodCall (.var name) (← ident "clone") []
  | _ => rtExpr v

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
      out := out.push (← ownedExpr (← argVal a))
  return out.toList

/-- The value of a constructor of a struct or an enum that vxlc declares. -/
private def ctorValue (ctor : Name) (info : ConstructorVal) (args : Array (Arg .pure)) :
    FnM Val := do
  let fn := (← get).fn
  let fieldArgs := args.extract info.numParams args.size
  match ← typeDecl fn info.induct with
  | .struct name _ fields =>
    let mut values := #[]
    for (field, a) in fields.zip fieldArgs do
      if let some (fieldName, _) := field then
        values := values.push (fieldName, ← ownedExpr (← argVal a))
    return .rt (.structLit name values.toList) (.named name [])
  | .enum name ctors =>
    let some (_, variant, tys) := ctors.find? (·.1 == ctor)
      | throwError s!"vxlc: {ctor} is not a constructor of {info.induct}. This is a bug in vxlc."
    let mut values := #[]
    for (ty, a) in tys.zip fieldArgs do
      if ty.isSome then values := values.push (← ownedExpr (← argVal a))
    return .rt (.variant name [] variant values.toList) (.named name [])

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

/-- The value of `let x : ty := v`. -/
private def letValue (v : LetValue .pure) : FnM Val := do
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
  | .proj typeName idx s =>
    match ← typeDecl fn typeName with
    | .struct _ _ fields =>
      match fields[idx]? with
      | some (some (field, ty)) => return .rt (.field (← rtExpr (← argVal (.fvar s))) field) ty
      | some none => return .erased
      | none => throwError s!"vxlc: {typeName} has no field {idx}. This is a bug in vxlc."
    | .enum .. => fnFail s!"it reads a field of {typeName}, which has several constructors."
  | .const n _ args =>
    let vals ← args.mapM argVal
    if let some val ← lowerOp fn n vals then return val
    -- Before the constructors: Lean writes some of them in C, such as `Int.ofNat`.
    let callee? ← getMonoDecl? n
    if let some callee := callee? then
      if let .extern .. := callee.value then
        return ← externCall n callee.params (resultTypeOf callee.type callee.params.size) args
    if let some (.ctorInfo info) := (← getEnv).find? n then
      return ← ctorValue n info args
    let some callee := callee?
      | fnFail s!"it calls {n}, which vxlc cannot translate yet."
    enqueue n
    let ret ← lowerType fn (resultTypeOf callee.type callee.params.size)
    let call := Vxlc.IR.Expr.call (← globalName n) (← callArgs n callee.params args)
    match ret with
    | some ty => return .rt call ty
    | none => return .erased
  | .fvar .. => fnFail "it calls a function value. Closures come later."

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

/-- True when the code `c` jumps to the join point `j`. -/
private partial def jumpsTo (j : FVarId) : Code .pure → Bool
  | .let _ k => jumpsTo j k
  | .fun d k _ => jumpsTo j d.value || jumpsTo j k
  | .jp d k => jumpsTo j d.value || jumpsTo j k
  | .jmp x _ => x == j
  | .cases c => c.alts.any (jumpsTo j ·.getCode)
  | .return _ | .unreach _ => false

/-- The variables that the code `c` uses, with those that the join points it jumps to take. -/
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
    match ← letValue d.value with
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
    for (keep, a) in jp.passed.zip args do
      if keep then values := values.push (← ownedExpr (← argVal a))
    let call := Vxlc.IR.Expr.call jp.helper values.toList
    return [← returnStmt call]
  | .cases cs => lowerCases scope cs
  | .return x =>
    match ← getVar x with
    | .ioResult => return [.ret (some (.lit (.int (← exitCode 0))))]
    | .val .erased =>
      if (← get).ret.isSome then fnFail "it returns an erased value where Vx needs one."
      return [.ret none]
    | .val v => return [.ret (some (← ownedExpr v))]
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

/-- Make the join point `d` a helper function, and remember it for the jumps to it. -/
partial def lowerJoinPoint (scope : Array FVarId) (d : FunDecl .pure) : FnM Unit := do
  if jumpsTo d.fvarId d.value then
    fnFail "it has a loop (a join point that jumps to itself). Loops come later."
  let used ← usedVars d.value
  let captured := scope.filter used.contains
  let st ← get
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
  let body ← lowerCode inner d.value
  let ret : RetTy := if st.isMain then .value (.int .i32) else
    match st.ret with
    | some ty => .value ty
    | none => .void
  addItem (1, helper.name) (.fn { name := helper, params := params.toList, ret, body })
  modify fun s => { s with joinPoints := s.joinPoints.insert d.fvarId { helper, captured, passed } }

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
  let .val discrVal := discr | unreachable!
  let d ← rtExpr discrVal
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
        let .rt e ty _ := discrVal | unreachable!
        setVar cs.discr (.val (.rt e ty (some value)))
        let body ← lowerCode scope code
        setVar cs.discr discr
        return body
      | none => pure []
    return [.ifElse d (← branch true onTrue) (← branch false onFalse)]
  match ← typeDecl fn cs.typeName with
  | .struct _ _ fields =>
    let some alt := cs.alts[0]? | fnFail s!"it has a case of {cs.typeName} with no branch."
    match alt with
    | .default code => lowerCode scope code
    | .alt _ params code =>
      let mut stmts := #[]
      let mut inner := scope
      for (p, field) in params.zip fields do
        match field with
        | some (fieldName, _) =>
          let some (name, ty) ← bindParam p.fvarId p.type | continue
          stmts := stmts.push (.letDecl false name ty (.field d fieldName))
          inner := inner.push p.fvarId
        | none => setVar p.fvarId (.val .erased)
      return stmts.toList ++ (← lowerCode inner code)
    | _ => unreachable!
  | .enum name ctors =>
    let mut arms := #[]
    for alt in cs.alts do
      match alt with
      | .default code => arms := arms.push (.wildcard, ← lowerCode scope code)
      | .alt ctor params code =>
        let some (_, variant, _) := ctors.find? (·.1 == ctor)
          | fnFail s!"it has a case for {ctor}, which is not a constructor of {cs.typeName}."
        let mut binds := #[]
        let mut inner := scope
        for p in params do
          match ← bindParam p.fvarId p.type with
          | some (x, _) =>
            binds := binds.push (Pattern.bind x)
            inner := inner.push p.fvarId
          | none => pure ()
        let body ← lowerCode inner code
        arms := arms.push (.variant name [] variant binds.toList, body)
      | _ => unreachable!
    return [.matchOn d arms.toList]

end

/-- Translate the Lean function `decl`. -/
def lowerFn (decl : Decl .pure) : TransM Unit := do
  let isMain := decl.name == `main
  let .code body := decl.value
    | fail decl.name "Lean implements it in C. vxlc cannot translate it yet."
  if isMain then
    -- `main : IO UInt32` also has one parameter (the IO world), so check the type that Lean shows.
    let ty := (← getConstInfo decl.name).type
    unless ty.isAppOfArity ``IO 1 && (ty.appArg!.isConstOf ``Unit || ty.appArg!.isConstOf ``PUnit) do
      fail decl.name s!"main has the type {ty}. Only `main : IO Unit` works yet."
  let ret ← if isMain then pure none
    else lowerType decl.name (resultTypeOf decl.type decl.params.size)
  let act : FnM FnDecl := do
    let mut params := #[]
    let mut scope := #[]
    for p in decl.params do
      if isMain then
        setVar p.fvarId (.val .erased)
      else if let some (name, ty) ← bindParam p.fvarId p.type then
        params := params.push { name, ty : VxParam }
        scope := scope.push p.fvarId
    let stmts ← lowerCode scope body
    let retTy : RetTy := if isMain then .value (.int .i32) else
      match ret with
      | some ty => .value ty
      | none => .void
    return { name := ← (if isMain then ident "main" else globalName decl.name),
             params := params.toList, ret := retTy, body := stmts }
  let (fnDecl, _) ← act.run { fn := decl.name, isMain, ret }
  addItem (1, fnDecl.name.name) (.fn fnDecl)

end Vxlc.Translate
