--===- VxAST.lean - Vx Lean frontend ---------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
A syntax tree for the Vx that vxlc generates.

vxlc builds Vx only through this tree, and `Vxlc.Emit.PrintVx` prints it. The tree has no form
for syntax that Vx does not have, such as a `static` item, a labelled block or a type parameter
on a declaration (the generated program is monomorphic). Three kinds of value can still be wrong:
a name, an integer literal and a piece of text. Each has a checked constructor (`Ident.ofString?`,
`IntLit.of?` and `Text.ofString?`), so a tree cannot hold one that Vx would not parse.
-/
namespace Vxlc.IR

/-- The words that the Vx lexer reads as keywords (`src/lexer.rs`), the literals and type names
that a program cannot use as a name, and `_`. -/
def reservedWords : List String :=
  ["fn", "let", "mut", "for", "in", "if", "else", "loop", "while", "break", "continue", "return",
   "spawn", "tasks", "on", "where", "transfer", "transfer_async", "unroll", "across", "match",
   "Topology", "Memory", "Ref", "Verified", "Distinct", "DisjointRanges", "Pinned",
   "HardwareState", "struct", "unsafe", "safe", "extern", "pub", "trait", "type", "impl",
   "comptime", "import", "assert", "enum", "as", "grad", "vjp", "jvp", "requires", "ensures",
   "invariant", "macro_rules", "true", "false", "self", "Self", "void", "bool", "i4", "i8", "i16",
   "i32", "i64", "u4", "u8", "u16", "u32", "u64", "usize", "f16", "bf16", "f32", "f64", "_"]

/-- A Vx name: an ASCII letter or `_`, then letters, digits and `_`, and not a reserved word. -/
structure Ident where
  private mk ::
  name : String
  deriving BEq, Repr

namespace Ident

private def isStart (c : Char) : Bool := c.isAlpha || c == '_'
private def isRest (c : Char) : Bool := c.isAlphanum || c == '_'

/-- The name `s`, or `none` when Vx would not read `s` as one name. -/
def ofString? (s : String) : Option Ident :=
  match s.toList with
  | c :: rest =>
    if isStart c && rest.all isRest && !reservedWords.contains s then some ⟨s⟩ else none
  | [] => none

end Ident

/-- The integer types of Vx. -/
inductive IntTy where
  | i8 | i16 | i32 | i64 | u8 | u16 | u32 | u64 | usize
  deriving BEq, Repr

namespace IntTy

def name : IntTy → String
  | .i8 => "i8" | .i16 => "i16" | .i32 => "i32" | .i64 => "i64"
  | .u8 => "u8" | .u16 => "u16" | .u32 => "u32" | .u64 => "u64" | .usize => "usize"

/-- The smallest and the largest value of the type. A Vx `usize` holds 0 to the largest `i64`. -/
def range : IntTy → Int × Int
  | .i8 => (-128, 127)
  | .i16 => (-32768, 32767)
  | .i32 => (-2147483648, 2147483647)
  | .i64 => (-9223372036854775808, 9223372036854775807)
  | .u8 => (0, 255)
  | .u16 => (0, 65535)
  | .u32 => (0, 4294967295)
  | .u64 => (0, 18446744073709551615)
  | .usize => (0, 9223372036854775807)

end IntTy

/-- An integer of a given type. `IntLit.of?` checks that the value fits the type. -/
structure IntLit where
  private mk ::
  ty : IntTy
  value : Int
  deriving BEq, Repr

namespace IntLit

/-- The value `v` as a `t`, or `none` when `v` does not fit in `t`. -/
def of? (t : IntTy) (v : Int) : Option IntLit :=
  let (lo, hi) := t.range
  if lo ≤ v && v ≤ hi then some ⟨t, v⟩ else none

end IntLit

/-- The float types of Vx. -/
inductive FloatTy where
  | f32 | f64
  deriving BEq, Repr

/-- A value that is known while compiling. A float is given by its bits, so that the printed Vx
gives exactly the same value. -/
inductive Lit where
  | int (lit : IntLit)
  | f32 (bits : UInt32)
  | f64 (bits : UInt64)
  | bool (value : Bool)
  deriving BEq, Repr

/-- The elements of a tuple. A Vx tuple has 2 to 6 elements, so there is one constructor for
each size, and a tuple of another size cannot be built. -/
inductive Tuple (α : Type) where
  | two (a b : α)
  | three (a b c : α)
  | four (a b c d : α)
  | five (a b c d e : α)
  | six (a b c d e f : α)
  deriving BEq, Repr

namespace Tuple

def elems : Tuple α → List α
  | .two a b => [a, b]
  | .three a b c => [a, b, c]
  | .four a b c d => [a, b, c, d]
  | .five a b c d e => [a, b, c, d, e]
  | .six a b c d e f => [a, b, c, d, e, f]

/-- The tuple of `xs`, or `none` when Vx has no tuple of that size. -/
def of? : List α → Option (Tuple α)
  | [a, b] => some (.two a b)
  | [a, b, c] => some (.three a b c)
  | [a, b, c, d] => some (.four a b c d)
  | [a, b, c, d, e] => some (.five a b c d e)
  | [a, b, c, d, e, f] => some (.six a b c d e f)
  | _ => none

end Tuple

/-- A Vx type. -/
inductive Ty where
  | int (t : IntTy)
  | float (t : FloatTy)
  | bool
  /-- A struct or an enum. `args` are the type arguments of a library type such as `Vec<u64>`.
  A struct or an enum that vxlc declares has none. -/
  | named (name : Ident) (args : List Ty)
  | ref (mutable : Bool) (target : Ty)
  | tuple (elems : Tuple Ty)
  deriving BEq, Repr

/-- What a function returns. `void` and `!` are not types of a value, so they are only here. -/
inductive RetTy where
  | value (t : Ty)
  | void
  | never
  deriving BEq, Repr

inductive UnOp where
  | neg | not
  deriving BEq, Repr

inductive BinOp where
  | add | sub | mul | div | rem
  | eq | ne | lt | le | gt | ge
  | and | or
  | bitAnd | bitOr | bitXor | shl | shr
  deriving BEq, Repr

/-- A Vx expression. -/
inductive Expr where
  | lit (l : Lit)
  | var (name : Ident)
  | unary (op : UnOp) (operand : Expr)
  | binary (op : BinOp) (lhs rhs : Expr)
  | cast (value : Expr) (to : Ty)
  | call (fn : Ident) (args : List Expr)
  /-- `receiver.method(args)`, such as `x.to_bits()`. -/
  | methodCall (receiver : Expr) (method : Ident) (args : List Expr)
  | field (base : Expr) (name : Ident)
  | tupleField (base : Expr) (index : Nat)
  | tuple (elems : Tuple Expr)
  /-- `Name { field : value, .. }`, for a struct that vxlc declares. -/
  | structLit (name : Ident) (fields : List (Ident × Expr))
  /-- `Enum<args>::Variant(values)`. `typeArgs` are for a library enum such as `Option<u64>`. -/
  | variant (enumName : Ident) (typeArgs : List Ty) (variant : Ident) (args : List Expr)
  | ref (mutable : Bool) (target : Expr)
  | deref (target : Expr)
  /-- `if cond { thenValue } else { elseValue }`, which has a value. -/
  | ifElse (cond thenValue elseValue : Expr)
  /-- `Type<args>::fn(args)`, such as `Shared<Node>::new(n)`. -/
  | assocCall (ty : Ty) (fn : Ident) (args : List Expr)
  deriving BEq, Repr

/-- A place that a statement can assign to. -/
inductive Place where
  | var (name : Ident)
  | field (base : Place) (name : Ident)
  | deref (target : Place)
  deriving BEq, Repr

/-- Text in a `print!`. Vx strings know the escapes `\n`, `\t`, `\r`, `\"` and `\\` only, so
`Text.ofString?` refuses any other control character. -/
structure Text where
  private mk ::
  value : String
  deriving BEq, Repr

namespace Text

private def printable (c : Char) : Bool := c.toNat ≥ 0x20 || c == '\n' || c == '\t' || c == '\r'

/-- The text `s`, or `none` when a Vx string cannot hold it. -/
def ofString? (s : String) : Option Text :=
  if s.toList.all printable && s.toList.all (· != '\x7f') then some ⟨s⟩ else none

end Text

/-- A part of what a `print!` writes: text, or the value of an expression. -/
inductive FmtPart where
  | text (t : Text)
  | value (e : Expr)
  deriving BEq, Repr

inductive Stream where
  | stdout | stderr
  deriving BEq, Repr

/-- A value that a pattern can test. Vx has no float pattern, so a float is compared with `==`. -/
inductive PatLit where
  | int (lit : IntLit)
  | bool (value : Bool)
  deriving BEq, Repr

/-- A pattern of a `match` arm. -/
inductive Pattern where
  | wildcard
  | bind (name : Ident)
  | lit (l : PatLit)
  | tuple (elems : Tuple Pattern)
  | variant (enumName : Ident) (typeArgs : List Ty) (variant : Ident) (fields : List Pattern)
  deriving BEq, Repr

/-- A Vx statement. A `break` or a `continue` acts on the innermost loop: Vx has no labels. -/
inductive Stmt where
  /-- `let name : ty = init;`, with `mut` when `mutable`. The type is always written. -/
  | letDecl (mutable : Bool) (name : Ident) (ty : Ty) (init : Expr)
  | assign (place : Place) (value : Expr)
  | expr (e : Expr)
  | ret (value : Option Expr)
  | ifElse (cond : Expr) (thenBody elseBody : List Stmt)
  | whileLoop (cond : Expr) (body : List Stmt)
  | loop (body : List Stmt)
  | brk
  | cont
  | matchOn (scrutinee : Expr) (arms : List (Pattern × List Stmt))
  /-- `print!`, `println!`, `eprint!` or `eprintln!`. -/
  | print (stream : Stream) (newline : Bool) (parts : List FmtPart)
  deriving BEq, Repr

structure Param where
  name : Ident
  ty : Ty
  deriving BEq, Repr

structure FnDecl where
  name : Ident
  params : List Param
  ret : RetTy
  body : List Stmt
  deriving BEq, Repr

structure StructDecl where
  name : Ident
  fields : List (Ident × Ty)
  deriving BEq, Repr

structure EnumDecl where
  name : Ident
  variants : List (Ident × List Ty)
  deriving BEq, Repr

/-- The value of a `const`. A Vx `const` holds only a number or a `bool`. -/
inductive ConstValue where
  | int (lit : IntLit)
  | bool (value : Bool)
  deriving BEq, Repr

structure ConstDecl where
  name : Ident
  value : ConstValue
  deriving BEq, Repr

inductive Item where
  | fn (decl : FnDecl)
  | struct (decl : StructDecl)
  | enum (decl : EnumDecl)
  | const (decl : ConstDecl)
  /-- `impl Copy for Name {}`. A Vx struct or enum moves unless it implements `Copy`. -/
  | implCopy (name : Ident)
  /-- `impl Clone for Name { fn clone(self : &Name) -> Name { return helper(self); } }`. The
  helper is a function of the module, because the tree has no `self`. -/
  | implClone (name : Ident) (helper : Ident)
  deriving BEq, Repr

/-- One Vx source file. Each import is a path such as `core::option`. The printer adds the
imports that the tree needs by itself: `core::num` for a float literal or a method of a float,
`core::marker` for `Copy` and `core::clone` for `Clone`. -/
structure Module where
  imports : List (List Ident)
  items : List Item
  deriving BEq, Repr

end Vxlc.IR
