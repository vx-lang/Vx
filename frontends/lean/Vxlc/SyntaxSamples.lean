--===- SyntaxSamples.lean - Vx Lean frontend -------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
A Vx module that uses every constructor of the syntax tree. `tests/syntax_check.py` prints it and
checks that `vxc` parses it, so a change of the Vx grammar that breaks the printer fails a test.

`missing` names each constructor that the module does not use. So a new constructor needs a
sample before the test passes.
-/
import Lean
import Vxlc.IR.VxAST

namespace Vxlc.SyntaxSamples
open Vxlc.IR

open Lean Elab Term in
/-- The constructors of an inductive type, read while Lean compiles this file. -/
elab "ctors_of% " t:ident : term => do
  let n ← realizeGlobalConstNoOverloadWithInfo t
  let some (.inductInfo i) := (← getEnv).find? n | throwError "{n} is not an inductive type"
  return toExpr i.ctors

/-! Helpers that turn a value that Vx refuses into an error. -/

private def ident (s : String) : Except String Ident :=
  match Ident.ofString? s with
  | some i => .ok i
  | none => .error s!"'{s}' is not a Vx name"

private def int (t : IntTy) (v : Int) : Except String IntLit :=
  match IntLit.of? t v with
  | some l => .ok l
  | none => .error s!"{v} does not fit in a {t.name}"

private def text (s : String) : Except String Text :=
  match Text.ofString? s with
  | some t => .ok t
  | none => .error s!"a Vx string cannot hold {repr s}"

private def tuple (xs : List α) : Except String (Tuple α) :=
  match Tuple.of? xs with
  | some t => .ok t
  | none => .error s!"Vx has no tuple of {xs.length} elements"

/-- The sample module. Each value that the printer prints in a special way is here too: a
negative number, the smallest number of a type, a tuple field of a tuple field, and a struct
literal before a block. -/
def module : Except String Module := do
  let x ← ident "x"
  let y ← ident "y"
  let p ← ident "p"
  let s ← ident "s"
  let t ← ident "t"
  let v ← ident "v"
  let point ← ident "Point"
  let shape ← ident "Shape"
  let option ← ident "Option"
  let vec ← ident "Vec"
  let some_ ← ident "Some"
  let none_ ← ident "None"
  let empty ← ident "Empty"
  let circle ← ident "Circle"
  let pair ← ident "Pair"
  let lit (l : IntLit) : Expr := .lit (.int l)
  let i64Min ← int .i64 (-9223372036854775808)
  let one ← int .i64 1
  let minus5 ← int .i8 (-5)
  let i32Zero ← int .i32 0
  let tupleTy ← tuple [Ty.int .i8, .int .i16, .int .u8, .int .u16, .int .u32, .int .usize]
  -- The tuple sizes 2 to 6, as expressions.
  let tuples ← [2, 3, 4, 5, 6].mapM fun n => do
    return Expr.tuple (← tuple ((List.range n).map fun _ => lit one))
  let pointLit := Expr.structLit point [(x, lit one), (y, .lit (.f64 0x3FF0000000000000))]
  let exprs : List Expr := [
    lit one, lit i64Min, .lit (.int minus5), .lit (.f32 0x3F800000), .lit (.bool false),
    .unary .neg (.var x), .unary .not (.lit (.bool true)),
    .cast (.var x) (.float .f32),
    .call v [lit one, .var x],
    .methodCall (.var x) (← ident "to_bits") [],
    .methodCall (.tupleField (.var t) 0) v [lit one],
    .field (.var p) x,
    .tupleField (.var t) 0,
    .tupleField (.tupleField (.var t) 0) 1,
    .field (.tupleField (.var t) 0) x,
    pointLit,
    .variant shape [] empty [],
    .variant shape [] circle [.lit (.f64 0)],
    .variant option [.named point []] some_ [pointLit],
    .ref false (.var x), .ref true (.var p), .deref (.var p),
    .ifElse (.lit (.bool true)) (lit one) (lit i64Min),
    .assocCall (.named vec [.int .u64]) (← ident "new") [lit one]] ++ tuples ++
    ([.add, .sub, .mul, .div, .rem, .eq, .ne, .lt, .le, .gt, .ge, .and, .or,
      .bitAnd, .bitOr, .bitXor, .shl, .shr].map fun op => .binary op (.var x) (lit one))
  let letAll := exprs.map fun e => Stmt.letDecl false v (.int .i64) e
  let patterns : List Pattern := [
    .lit (.int i64Min), .lit (.int minus5), .lit (.int one), .lit (.bool true),
    .tuple (← tuple [.lit (.bool true), .wildcard]),
    .variant shape [] empty [],
    .variant shape [] pair [.bind y, .lit (.bool false)],
    .variant option [.int .u64] none_ [],
    -- Vx refuses an arm that matches every value when arms follow it, so this one is last.
    .bind y]
  let stmts : List Stmt := [
    .letDecl true y (.int .i64) (lit one),
    .assign (.var y) (lit one),
    .assign (.field (.var p) x) (lit one),
    .assign (.deref (.var p)) pointLit,
    -- A struct literal right before a block.
    .expr (.call v [pointLit]),
    .ifElse pointLit [.brk] [],
    .ifElse (.var x) [.cont] [.ret none],
    .whileLoop (.binary .lt (.var y) (lit one)) [.brk],
    .loop [],
    .matchOn (.var s) (patterns.map fun pat => (pat, [])),
    .print .stdout true [.text (← text "braces {} quote \" slash \\ tab \t\r\n "), .value (.var y)],
    .print .stdout false [.value (.var y)],
    .print .stderr true [.text (← text "done")],
    .print .stderr false [],
    .ret none]
  let allTypes : List Ty :=
    ([IntTy.i8, .i16, .i32, .i64, .u8, .u16, .u32, .u64, .usize].map Ty.int) ++
    [.float .f32, .float .f64, .bool, .named point [], .named vec [.int .u64],
     .ref false (.named shape []), .ref true (.named point []), .tuple tupleTy] ++
    ((← [2, 3, 4, 5].mapM fun n => tuple ((List.range n).map fun _ => Ty.bool)).map Ty.tuple)
  let params ← allTypes.zipIdx.mapM fun (ty, i) => do
    return { name := ← ident s!"a{i}", ty : Param }
  return {
    imports := [[← ident "core", ← ident "option"]]
    items := [
      .const { name := ← ident "SMALLEST", value := .int i64Min },
      .const { name := ← ident "NEGATIVE", value := .int minus5 },
      .const { name := ← ident "FLAG", value := .bool true },
      .struct { name := point, fields := [(x, .int .i64), (y, .float .f64)] },
      .enum { name := shape, variants := [(empty, []), (circle, [.float .f64]),
                                          (pair, [.int .i32, .bool])] },
      .fn { name := ← ident "every_type", params, ret := .void, body := [] },
      .fn { name := ← ident "every_expression", params := [], ret := .value (.int .i32),
            body := letAll ++ [.ret (some (lit i32Zero))] },
      .fn { name := ← ident "every_statement", params := [], ret := .void, body := stmts },
      .fn { name := ← ident "never_returns", params := [], ret := .never, body := [.loop []] },
      .implCopy point,
      .fn { name := ← ident "clone_shape", params := [{ name := s, ty := .ref false (.named shape []) }],
            ret := .value (.named shape []), body := [.ret (some (.variant shape [] empty []))] },
      .implClone shape (← ident "clone_shape")]
  }

/-! Which constructors the module uses. Each walk lists every constructor without `_`, so a new
constructor does not compile until its walk handles it. -/

private abbrev Walk := StateM (Array (String × Nat))

private def note (type : String) (index : Nat) : Walk Unit :=
  modify (·.push (type, index))

private def walkTuple (t : Tuple α) (f : α → Walk Unit) : Walk Unit := do
  note "Tuple" t.ctorIdx
  t.elems.forM f

private def walkLit (l : Lit) : Walk Unit := do
  note "Lit" l.ctorIdx
  match l with
  | .int l => note "IntTy" l.ty.ctorIdx
  | .f32 _ => pure ()
  | .f64 _ => pure ()
  | .bool _ => pure ()

private partial def walkTy (ty : Ty) : Walk Unit := do
  note "Ty" ty.ctorIdx
  match ty with
  | .int t => note "IntTy" t.ctorIdx
  | .float t => note "FloatTy" t.ctorIdx
  | .bool => pure ()
  | .named _ args => args.forM walkTy
  | .ref _ t => walkTy t
  | .tuple ts => walkTuple ts walkTy

private partial def walkExpr (e : Expr) : Walk Unit := do
  note "Expr" e.ctorIdx
  match e with
  | .lit l => walkLit l
  | .var _ => pure ()
  | .unary op a => do note "UnOp" op.ctorIdx; walkExpr a
  | .binary op a b => do note "BinOp" op.ctorIdx; walkExpr a; walkExpr b
  | .cast a ty => do walkExpr a; walkTy ty
  | .call _ args => args.forM walkExpr
  | .methodCall r _ args => do walkExpr r; args.forM walkExpr
  | .field a _ => walkExpr a
  | .tupleField a _ => walkExpr a
  | .tuple es => walkTuple es walkExpr
  | .structLit _ fields => fields.forM (walkExpr ·.2)
  | .variant _ tys _ args => do tys.forM walkTy; args.forM walkExpr
  | .ref _ a => walkExpr a
  | .deref a => walkExpr a
  | .ifElse c a b => do walkExpr c; walkExpr a; walkExpr b
  | .assocCall ty _ args => do walkTy ty; args.forM walkExpr

private partial def walkPlace (pl : Place) : Walk Unit := do
  note "Place" pl.ctorIdx
  match pl with
  | .var _ => pure ()
  | .field b _ => walkPlace b
  | .deref b => walkPlace b

private partial def walkPattern (pat : Pattern) : Walk Unit := do
  note "Pattern" pat.ctorIdx
  match pat with
  | .wildcard => pure ()
  | .bind _ => pure ()
  | .lit l => note "PatLit" l.ctorIdx
  | .tuple ps => walkTuple ps walkPattern
  | .variant _ tys _ ps => do tys.forM walkTy; ps.forM walkPattern

private partial def walkStmt (st : Stmt) : Walk Unit := do
  note "Stmt" st.ctorIdx
  match st with
  | .letDecl _ _ ty e => do walkTy ty; walkExpr e
  | .assign pl e => do walkPlace pl; walkExpr e
  | .expr e => walkExpr e
  | .ret e => e.forM walkExpr
  | .ifElse c a b => do walkExpr c; a.forM walkStmt; b.forM walkStmt
  | .whileLoop c b => do walkExpr c; b.forM walkStmt
  | .loop b => b.forM walkStmt
  | .brk => pure ()
  | .cont => pure ()
  | .matchOn e arms => do walkExpr e; arms.forM fun (pat, b) => do walkPattern pat; b.forM walkStmt
  | .print stream _ parts => do
    note "Stream" stream.ctorIdx
    parts.forM fun part => do
      note "FmtPart" part.ctorIdx
      match part with
      | .text _ => pure ()
      | .value e => walkExpr e

private def walkItem (item : Item) : Walk Unit := do
  note "Item" item.ctorIdx
  match item with
  | .fn f => do
    f.params.forM (walkTy ·.ty)
    note "RetTy" f.ret.ctorIdx
    match f.ret with
    | .value ty => walkTy ty
    | .void => pure ()
    | .never => pure ()
    f.body.forM walkStmt
  | .struct s => s.fields.forM (walkTy ·.2)
  | .enum e => e.variants.forM (·.2.forM walkTy)
  | .const c => do
    note "ConstValue" c.value.ctorIdx
    match c.value with
    | .int l => note "IntTy" l.ty.ctorIdx
    | .bool _ => pure ()
  | .implCopy _ => pure ()
  | .implClone _ _ => pure ()

/-- The types of the tree, with their constructors. -/
private def treeTypes : List (String × List Lean.Name) := [
  ("IntTy", ctors_of% Vxlc.IR.IntTy), ("FloatTy", ctors_of% Vxlc.IR.FloatTy),
  ("Lit", ctors_of% Vxlc.IR.Lit), ("Tuple", ctors_of% Vxlc.IR.Tuple),
  ("Ty", ctors_of% Vxlc.IR.Ty), ("RetTy", ctors_of% Vxlc.IR.RetTy),
  ("UnOp", ctors_of% Vxlc.IR.UnOp), ("BinOp", ctors_of% Vxlc.IR.BinOp),
  ("Expr", ctors_of% Vxlc.IR.Expr), ("Place", ctors_of% Vxlc.IR.Place),
  ("FmtPart", ctors_of% Vxlc.IR.FmtPart), ("Stream", ctors_of% Vxlc.IR.Stream),
  ("PatLit", ctors_of% Vxlc.IR.PatLit), ("Pattern", ctors_of% Vxlc.IR.Pattern),
  ("Stmt", ctors_of% Vxlc.IR.Stmt), ("ConstValue", ctors_of% Vxlc.IR.ConstValue),
  ("Item", ctors_of% Vxlc.IR.Item)]

/-- The constructors that `m` does not use. -/
def missing (m : Module) : List Lean.Name :=
  let used := ((m.items.forM walkItem).run #[]).2
  treeTypes.flatMap fun (type, ctors) =>
    ctors.zipIdx.filterMap fun (ctor, i) => if used.contains (type, i) then none else some ctor

/-- The checked constructors must refuse what Vx refuses. Returns each one that does not. -/
def wrongRefusals : List String :=
  let names := reservedWords.filter (Ident.ofString? · |>.isSome)
  let sizes := [0, 1, 7].filter fun n => (Tuple.of? (List.replicate n ())).isSome
  let ints := [(IntTy.i8, (128 : Int)), (.i8, -129), (.u8, -1), (.usize, 9223372036854775808),
    (.u64, 18446744073709551616)].filter fun (t, val) => (IntLit.of? t val).isSome
  names.map (s!"Ident.ofString? accepts the reserved word '{·}'") ++
  sizes.map (s!"Tuple.of? accepts a list of {·} elements, but Vx has no such tuple") ++
  ints.map fun (t, val) => s!"IntLit.of? accepts {val} as a {t.name}"

end Vxlc.SyntaxSamples
