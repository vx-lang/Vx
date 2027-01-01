--===- PrintVx.lean - Vx Lean frontend -------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Prints a `Vxlc.IR.Module` as Vx source.

The printer puts each compound expression in parentheses, so the meaning never depends on the
precedence of Vx operators. `vx-format` then lays the source out (`Vxlc.Build`), so the same
tree always gives the same bytes.
-/
import Vxlc.IR.VxAST

namespace Vxlc.Emit
open Vxlc.IR

private def sepBy (sep : String) (xs : List String) : String :=
  sep.intercalate xs

private def indentLines (s : String) : String :=
  "\n".intercalate ((s.splitOn "\n").map fun line => if line.isEmpty then line else "  " ++ line)

def printIntLit (l : IntLit) : String :=
  let suffix := l.ty.name
  let (lo, _) := l.ty.range
  if l.value ≥ 0 then
    s!"{l.value}{suffix}"
  else if l.value == lo then
    -- The literal `9223372036854775808i64` does not fit in an `i64`, so the smallest value is
    -- written as the largest one, negated, minus 1.
    s!"(-{-(lo + 1)}{suffix} - 1{suffix})"
  else
    s!"(-{-l.value}{suffix})"

def printLit : Lit → String
  | .int l => printIntLit l
  | .f32 bits => s!"f32::from_bits({bits.toNat}u32)"
  | .f64 bits => s!"f64::from_bits({bits.toNat}u64)"
  | .bool b => if b then "true" else "false"

/-- A pattern cannot hold parentheses or arithmetic, but it reads `-` and the digits as one
value. So `-9223372036854775808i64` is a valid pattern, though it is not a valid expression. -/
def printPatLit : PatLit → String
  | .int l => if l.value ≥ 0 then s!"{l.value}{l.ty.name}" else s!"-{-l.value}{l.ty.name}"
  | .bool b => if b then "true" else "false"

def printUnOp : UnOp → String
  | .neg => "-" | .not => "!"

def printBinOp : BinOp → String
  | .add => "+" | .sub => "-" | .mul => "*" | .div => "/" | .rem => "%"
  | .eq => "==" | .ne => "!=" | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">="
  | .and => "&&" | .or => "||"
  | .bitAnd => "&" | .bitOr => "|" | .bitXor => "^" | .shl => "<<" | .shr => ">>"

partial def printTy : Ty → String
  | .int t => t.name
  | .float .f32 => "f32"
  | .float .f64 => "f64"
  | .bool => "bool"
  | .named n [] => n.name
  | .named n args => s!"{n.name}<{sepBy ", " (args.map printTy)}>"
  | .ref m t => (if m then "&mut " else "&") ++ printTy t
  | .tuple ts => s!"({sepBy ", " (ts.elems.map printTy)})"

def printRetTy : RetTy → String
  | .value t => printTy t
  | .void => "void"
  | .never => "!"

private def typePrefix (n : Ident) (args : List Ty) : String :=
  match args with
  | [] => n.name
  | _ => s!"{n.name}<{sepBy ", " (args.map printTy)}>"

partial def printExpr : Expr → String
  | .lit l => printLit l
  | .var n => n.name
  | .unary op e => s!"({printUnOp op}{printExpr e})"
  | .binary op a b => s!"({printExpr a} {printBinOp op} {printExpr b})"
  | .cast e t => s!"({printExpr e} as {printTy t})"
  | .call f args => s!"{f.name}({sepBy ", " (args.map printExpr)})"
  | .methodCall r@(.tupleField _ _) m args =>
    s!"({printExpr r}).{m.name}({sepBy ", " (args.map printExpr)})"
  | .methodCall r m args => s!"{printExpr r}.{m.name}({sepBy ", " (args.map printExpr)})"
  -- After a tuple field, the lexer reads `0.x` as the start of a number, so `t.0.x` does not
  -- parse. A tuple field gets parentheses before any other field: `(t.0).x` and `(t.0).1`.
  | .field e@(.tupleField _ _) n => s!"({printExpr e}).{n.name}"
  | .field e n => s!"{printExpr e}.{n.name}"
  | .tupleField e@(.tupleField _ _) i => s!"({printExpr e}).{i}"
  | .tupleField e i => s!"{printExpr e}.{i}"
  | .tuple es => s!"({sepBy ", " (es.elems.map printExpr)})"
  -- In parentheses, because a struct literal right before a block reads as a name and a block.
  | .structLit n fields =>
    s!"({n.name} \{ {sepBy ", " (fields.map fun (f, e) => s!"{f.name} : {printExpr e}")} })"
  | .variant e args v [] => s!"{typePrefix e args}::{v.name}"
  | .variant e args v vals =>
    s!"{typePrefix e args}::{v.name}({sepBy ", " (vals.map printExpr)})"
  | .ref m e => s!"({if m then "&mut " else "&"}{printExpr e})"
  | .deref e => s!"(*{printExpr e})"
  | .ifElse c t e => s!"(if {printExpr c} \{ {printExpr t} } else \{ {printExpr e} })"
  | .assocCall t f args => s!"{printTy t}::{f.name}({sepBy ", " (args.map printExpr)})"

partial def printPlace : Place → String
  | .var n => n.name
  | .field p n => s!"{printPlace p}.{n.name}"
  | .deref p => s!"(*{printPlace p})"

partial def printPattern : Pattern → String
  | .wildcard => "_"
  | .bind n => n.name
  | .lit l => printPatLit l
  | .tuple ps => s!"({sepBy ", " (ps.elems.map printPattern)})"
  | .variant e args v [] => s!"{typePrefix e args}::{v.name}"
  | .variant e args v ps =>
    s!"{typePrefix e args}::{v.name}({sepBy ", " (ps.map printPattern)})"

/-- Text inside a Vx string literal that is also a format string. -/
def escapeText (t : Text) : String :=
  t.value.foldl (init := "") fun acc c =>
    acc ++ match c with
      | '\n' => "\\n"
      | '\t' => "\\t"
      | '\r' => "\\r"
      | '"' => "\\\""
      | '\\' => "\\\\"
      | '{' => "{{"
      | '}' => "}}"
      | c => c.toString

def printFormat (stream : Stream) (newline : Bool) (parts : List FmtPart) : String :=
  let base := match stream with
    | .stdout => "print"
    | .stderr => "eprint"
  let mac := base ++ (if newline then "ln" else "") ++ "!"
  let fmt := parts.foldl (init := "") fun acc p =>
    acc ++ match p with
      | .text t => escapeText t
      | .value _ => "{}"
  let args := parts.filterMap fun
    | .value e => some (printExpr e)
    | .text _ => none
  match args with
  | [] => s!"{mac}(\"{fmt}\");"
  | _ => s!"{mac}(\"{fmt}\", {sepBy ", " args});"

mutual

partial def printBlock (body : List Stmt) : String :=
  match body with
  | [] => "{\n}"
  | _ => "{\n" ++ indentLines ("\n".intercalate (body.map printStmt)) ++ "\n}"

partial def printStmt : Stmt → String
  | .letDecl m n t e =>
    s!"let {if m then "mut " else ""}{n.name} : {printTy t} = {printExpr e};"
  | .assign p e => s!"{printPlace p} = {printExpr e};"
  | .expr e => s!"{printExpr e};"
  | .ret none => "return;"
  | .ret (some e) => s!"return {printExpr e};"
  | .ifElse c t [] => s!"if {printExpr c} {printBlock t}"
  | .ifElse c t e => s!"if {printExpr c} {printBlock t} else {printBlock e}"
  | .whileLoop c b => s!"while {printExpr c} {printBlock b}"
  | .loop b => s!"loop {printBlock b}"
  | .brk => "break;"
  | .cont => "continue;"
  | .matchOn e arms =>
    let printed := arms.map fun (p, b) => s!"{printPattern p} => {printBlock b}"
    s!"match {printExpr e} \{\n{indentLines (sepBy ",\n" printed)}\n}"
  | .print s nl parts => printFormat s nl parts

end

def printFn (f : FnDecl) : String :=
  let params := sepBy ", " (f.params.map fun p => s!"{p.name.name} : {printTy p.ty}")
  s!"fn {f.name.name}({params}) -> {printRetTy f.ret} {printBlock f.body}"

def printStruct (s : StructDecl) : String :=
  let fields := s.fields.map fun (n, t) => s!"  {n.name} : {printTy t},"
  s!"struct {s.name.name} \{\n{"\n".intercalate fields}\n}"

def printEnum (e : EnumDecl) : String :=
  let variants := e.variants.map fun
    | (n, []) => s!"  {n.name},"
    | (n, ts) => s!"  {n.name}({sepBy ", " (ts.map printTy)}),"
  s!"enum {e.name.name} \{\n{"\n".intercalate variants}\n}"

def printConst (c : ConstDecl) : String :=
  match c.value with
  | .int l => s!"const {c.name.name} : {l.ty.name} = {printIntLit l};"
  | .bool b => s!"const {c.name.name} : bool = {if b then "true" else "false"};"

def printItem : Item → String
  | .fn f => printFn f
  | .struct s => printStruct s
  | .enum e => printEnum e
  | .const c => printConst c
  | .implCopy n => s!"impl Copy for {n.name} \{}"
  | .implClone n helper =>
    let fn := s!"fn clone(self : &{n.name}) -> {n.name} \{\n  return {helper.name}(self);\n}"
    s!"impl Clone for {n.name} \{\n{indentLines fn}\n}"

/-! The imports that a tree needs. `core::num` holds `from_bits`, which a float literal uses, and
the methods of the number types, such as `to_bits`. `core::marker` holds `Copy`. -/

mutual

partial def exprNeedsCoreNum : Expr → Bool
  | .lit (.f32 _) | .lit (.f64 _) => true
  | .lit _ | .var _ => false
  | .unary _ e | .cast e _ | .field e _ | .tupleField e _ | .ref _ e | .deref e =>
    exprNeedsCoreNum e
  | .binary _ a b => exprNeedsCoreNum a || exprNeedsCoreNum b
  | .call _ args | .variant _ _ _ args | .assocCall _ _ args => args.any exprNeedsCoreNum
  | .methodCall _ _ _ => true
  | .tuple t => t.elems.any exprNeedsCoreNum
  | .structLit _ fields => fields.any (exprNeedsCoreNum ·.2)
  | .ifElse c t e => exprNeedsCoreNum c || exprNeedsCoreNum t || exprNeedsCoreNum e

partial def stmtNeedsCoreNum : Stmt → Bool
  | .letDecl _ _ _ e | .assign _ e | .expr e | .ret (some e) => exprNeedsCoreNum e
  | .ret none | .brk | .cont => false
  | .ifElse c t e => exprNeedsCoreNum c || t.any stmtNeedsCoreNum || e.any stmtNeedsCoreNum
  | .whileLoop c b => exprNeedsCoreNum c || b.any stmtNeedsCoreNum
  | .loop b => b.any stmtNeedsCoreNum
  | .matchOn e arms =>
    exprNeedsCoreNum e || arms.any fun (_, b) => b.any stmtNeedsCoreNum
  | .print _ _ parts => parts.any fun
    | .value e => exprNeedsCoreNum e
    | .text _ => false

end

private def itemNeedsCoreNum : Item → Bool
  | .fn f => f.body.any stmtNeedsCoreNum
  | _ => false

private def corePath (name : String) : Option (List Ident) := do
  let core ← Ident.ofString? "core"
  let n ← Ident.ofString? name
  pure [core, n]

private def isImplCopy : Item → Bool
  | .implCopy _ => true
  | _ => false

private def isImplClone : Item → Bool
  | .implClone .. => true
  | _ => false

/-- The module as Vx source, before `vx-format`. -/
def printModule (m : Module) : String :=
  let wanted := [("num", m.items.any itemNeedsCoreNum), ("marker", m.items.any isImplCopy),
                ("clone", m.items.any isImplClone)]
  let needed := wanted.filterMap fun (name, used) => do
    let path ← corePath name
    if used && !m.imports.contains path then some path else none
  let imports := (m.imports ++ needed).map fun path =>
    s!"import {sepBy "::" (path.map (·.name))};"
  let header := if imports.isEmpty then "" else "\n".intercalate imports ++ "\n\n"
  header ++ "\n\n".intercalate (m.items.map printItem) ++ "\n"

end Vxlc.Emit
