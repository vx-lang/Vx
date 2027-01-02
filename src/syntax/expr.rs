//===- expr.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Abstract Syntax Tree nodes for Vx expressions, including mathematical operators and function calls.
//
//===----------------------------------------------------------------------===//

use super::*;

use crate::symbol::Symbol;
use crate::syntax;
#[derive(Debug, PartialEq, Clone)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    MatMul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, PartialEq, Clone)]
pub enum RelationalOp {
    Eq,
    NotEq,
    Lt,
    Gt,
    Le,
    Ge,
}

#[derive(Debug, PartialEq, Clone)]
pub enum LogicalOp {
    And,
    Or,
}

#[derive(Debug, PartialEq, Clone)]
pub enum UnaryOp {
    Not,
    Neg,
    /// `x?`: the value of an `Ok`, or the `Err` passed up unchanged. The checker turns it into a
    /// `match`, so no later pass sees it.
    Try,
}

impl BinaryOp {
    /// How the program writes the operator.
    pub fn symbol(&self) -> &'static str {
        match self {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
            BinaryOp::MatMul => "@",
            BinaryOp::Div => "/",
            BinaryOp::Rem => "%",
            BinaryOp::BitAnd => "&",
            BinaryOp::BitOr => "|",
            BinaryOp::BitXor => "^",
            BinaryOp::Shl => "<<",
            BinaryOp::Shr => ">>",
        }
    }
}

impl RelationalOp {
    /// How the program writes the operator.
    pub fn symbol(&self) -> &'static str {
        match self {
            RelationalOp::Eq => "==",
            RelationalOp::NotEq => "!=",
            RelationalOp::Lt => "<",
            RelationalOp::Gt => ">",
            RelationalOp::Le => "<=",
            RelationalOp::Ge => ">=",
        }
    }
}

impl LogicalOp {
    /// How the program writes the operator.
    pub fn symbol(&self) -> &'static str {
        match self {
            LogicalOp::And => "&&",
            LogicalOp::Or => "||",
        }
    }
}

impl UnaryOp {
    /// How the program writes the operator. `?` comes after its operand.
    pub fn symbol(&self) -> &'static str {
        match self {
            UnaryOp::Not => "!",
            UnaryOp::Neg => "-",
            UnaryOp::Try => "?",
        }
    }
}

#[derive(Debug, Clone)]
pub struct IdentifierExpr {
    pub name: Symbol,
    pub span: Span,
    /// The local variable that the name refers to. `None` for a name that is not a local, such
    /// as a function or a const, and for a use that a pass wrote with no ID.
    pub local: Option<LocalId>,
}
impl IdentifierExpr {
    pub fn new(name: Symbol, span: Span) -> Self {
        Self {
            name,
            span,
            local: None,
        }
    }
}
// Not by `local` yet: the checker still writes uses of a local with no ID.
impl PartialEq for IdentifierExpr {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.span == other.span
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct EnumVariantExpr {
    /// The name of the enum, with no type arguments: `Option` in `Option<i32>::Some(5)`.
    pub enum_name: Symbol,
    /// The type arguments that the program writes, such as `[i32]`.
    pub type_args: Option<Vec<Type>>,
    pub variant_name: Symbol,
    pub payload: Option<Vec<Expr>>,
    pub span: Span,
}
impl EnumVariantExpr {
    pub fn new(
        enum_name: Symbol,
        variant_name: Symbol,
        payload: Option<Vec<Expr>>,
        span: Span,
    ) -> Self {
        Self {
            enum_name,
            type_args: None,
            variant_name,
            payload,
            span,
        }
    }

    /// The type of the enum that the program writes: `Option<i32>`, or `Option` with no type
    /// arguments.
    pub fn ty(&self) -> Type {
        match self.type_args.as_deref() {
            Some(args) if !args.is_empty() => Type::GenericInstance(
                Box::new(Type::Struct(self.enum_name.clone(), None)),
                args.to_vec(),
            ),
            _ => Type::Enum(self.enum_name.clone(), None),
        }
    }
}

/// A number compares by its value and type, not its place: a number can be a tensor dimension,
/// and `[4]` written in two places is one type.
#[derive(Debug, Clone)]
pub struct NumberExpr {
    pub value: Symbol,
    pub ty: Option<ElementType>,
    pub span: Span,
    /// How and where the program wrote the number. `None` for a literal the compiler made.
    /// Left out of `==`: a parsed `0xA` and a synthesised `10` are the same dimension.
    pub written: Option<WrittenNumber>,
}

/// A number literal as it is in the source file.
#[derive(Debug, Clone)]
pub struct WrittenNumber {
    /// The number without its type suffix, such as `0x1FF` for `0x1FFu8`.
    pub text: Symbol,
    /// Where the literal is.
    pub span: Span,
    /// Whether the literal has a type suffix, as `5u64` has. The suffix fixes the type, so an
    /// argument does not take the type of its parameter.
    pub has_suffix: bool,
}

impl PartialEq for NumberExpr {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.ty == other.ty
    }
}

impl NumberExpr {
    pub fn new(value: String, ty: Option<ElementType>, span: Span) -> Self {
        Self {
            written: None,
            value: value.into(),
            ty,
            span,
        }
    }

    /// Whether the program wrote a type suffix on this literal, as in `5u64`.
    pub fn has_suffix(&self) -> bool {
        self.written.as_ref().is_some_and(|w| w.has_suffix)
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct StringLiteralExpr {
    pub value: Symbol,
    pub span: Span,
}
impl StringLiteralExpr {
    pub fn new(value: String, span: Span) -> Self {
        Self {
            value: value.into(),
            span,
        }
    }
}

/// How the loop of a `spawn` region runs, decided once by the checker and recorded on the
/// statement. Both code generators read this instead of deciding again, so the W1033 warning
/// and the program cannot disagree.
#[derive(Debug, PartialEq, Clone, Default)]
pub enum SpawnSplit {
    /// No check has recorded how this region's loop runs. Parsing leaves the field at this value,
    /// and the checker replaces it with one of the answers below. A code generator that meets it
    /// has a region the checks never saw, so it refuses in a debug build rather than quietly
    /// running the loop on one thread.
    #[default]
    NotRecorded,
    /// The region is not one loop that the compiler offers to the split proofs: it has no single
    /// loop over a known range, it maps its own work with `across` loops, or its passes write
    /// memory that another pass may write too. It runs on one thread, and there is nothing to
    /// warn about: the program asked for that shape.
    NotOffered,
    /// The loop at statement `index` runs its `trip` passes on threads or host workers.
    Flat { index: usize, trip: u64 },
    /// The region is a loop of blocks, at `block`, that holds loops of threads, at `threads`.
    /// `trip` packs the block count, the thread count and the barrier flag as the lowering
    /// encodes them.
    TwoLevel {
        block: Span,
        threads: Vec<Span>,
        trip: u64,
    },
    /// Every pass writes only memory of its own, and something else stops the split. The loop
    /// runs on one thread, and W1033 says why.
    Serial { why: String, span: Span },
}

#[derive(Debug, PartialEq, Clone)]
pub struct SpawnOnExpr {
    pub top: Topology,
    pub stmts: Vec<Statement>,
    pub ret: Option<Box<Expr>>,
    pub span: Span,
    /// For a region with code after its `across` nest of blocks, or code of a group: the memory
    /// that holds the count of the passes that ended, and a shared memory of a block, set by the
    /// checker. The last pass runs that code.
    pub arrivals: Option<(
        crate::syntax::MemorySpace,
        Option<crate::syntax::MemorySpace>,
    )>,
    pub max_registers: Option<u64>,
    /// The index of this region's record in the `spawn_regions` of `--diagnostics-json`, set
    /// by the checker when it records the region. The program graph uses it to name the record.
    pub region_index: Option<usize>,
    /// How the region's loop runs, set by the checker. Both code generators read it, and neither
    /// decides again: one authority, so the W1033 warning and the emitted code agree.
    pub split: SpawnSplit,
}
impl SpawnOnExpr {
    pub fn new(top: Topology, stmts: Vec<Statement>, ret: Option<Box<Expr>>, span: Span) -> Self {
        Self {
            top,
            stmts,
            ret,
            span,
            arrivals: None,
            max_registers: None,
            split: SpawnSplit::NotRecorded,
            region_index: None,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct TransferExpr {
    pub expr: Box<Expr>,
    pub space: MemorySpace,
    /// The device of `transfer(x, Topology::X[i])`, which moves `x` into the memory of that
    /// device. The checker sets `space` to that memory. `None` when the transfer names a memory.
    pub device: Option<crate::syntax::Topology>,
    /// The bandwidth-derived roofline cost, filled in by sema. Cycles for a `B/cyc` hop,
    /// picoseconds for a `B/s` one — `u64` because picoseconds overflow `u32` at 4.3 ms.
    pub cost: Option<u64>,
    /// The `impl Transfer` lowering sema matched for this site, when one exists and is
    /// emittable: codegen inlines that lowering's body in place of the builtin copy.
    /// Recorded as the (from, to, topology) key -- the lowering itself is looked up again
    /// at emission, where the bodies live.
    ///
    /// The topology is part of the key because the edge alone no longer identifies a
    /// lowering: two machines may implement `Memory::L2 -> Memory::SMEM` differently, and
    /// the one that runs here is the one sema picked, not whichever the lookup finds first.
    pub lowering: Option<(MemorySpace, MemorySpace, String)>,
    /// `transfer_async(x, M)`: the copy gives a `Token`, whose `.wait()` gives the placed
    /// tensor. The code generators copy as for `transfer` today, and the wait is the value.
    pub is_async: bool,
    /// Set by sema when the source is a `&` tensor and the edge is `: shared`. The result is still
    /// a copy, but the lowering may skip the copy when every use of it only reads.
    pub shared: bool,
    /// Set by sema with `shared` when the source is memory that nothing can write: a view made
    /// from a `*const` pointer. The lowering may then read it in place, also when it is not a
    /// parameter.
    pub read_only_source: bool,
    /// Set by sema with `shared` when the source is reached through a shared reference that a
    /// parameter holds, such as `layer.codes` with `layer : &Layer`. Nothing can write it until
    /// the call returns, so the lowering may read it in place, as it reads a `&` parameter.
    pub source_borrowed_for_call: bool,
    /// The index of this hop's record in the `routes` of `--diagnostics-json`, set by the
    /// checker when it records the route. The program graph uses it to name the route.
    pub route_index: Option<usize>,
    pub span: Span,
}

/// `Reachable<A, B>` used as a value: a compile-time boolean, true iff a transfer path exists
/// from `from` to `to` in the cost graph. Evaluated at comptime (e.g. inside
/// `comptime { if Reachable<A, B> { … } }`); topology variables are substituted during
/// monomorphization first.
///
/// Its arguments are TOPOLOGIES, and it names no particular lowering -- which is why it is no
/// longer spelled `Transfer<A, B>`. That name now belongs to the edge lowering
/// (`impl Transfer<Memory::A, Memory::B> for Topology::X`), whose arguments are memory spaces.
#[derive(Debug, PartialEq, Clone)]
pub struct TransferPredicateExpr {
    pub from: Topology,
    pub to: Topology,
    pub span: Span,
}
impl TransferExpr {
    pub fn new(expr: Box<Expr>, space: MemorySpace, span: Span) -> Self {
        Self {
            expr,
            space,
            device: None,
            cost: None,
            lowering: None,
            is_async: false,
            shared: false,
            read_only_source: false,
            source_borrowed_for_call: false,
            route_index: None,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct FunctionCallExpr {
    /// Type arguments before `::`, separate from the function's type arguments.
    pub owner_type_args: Option<Vec<Type>>,
    pub name: Symbol,
    /// The local that `name` is when the call calls a local variable, such as a closure. The
    /// numbering pass gives it, as it gives the local of an `IdentifierExpr`.
    pub local: Option<crate::syntax::LocalId>,
    pub type_args: Option<Vec<Type>>,
    pub args: Vec<Expr>,
    pub span: Span,
    /// The compiler wrote this call, as `c_str_equals` for `s == "hi"`. The program did not, so
    /// the check of visibility skips it (docs/lang/visibility.md, section 4, rule 4). The AST
    /// code generator also writes `transpose(t, [1, 0])` for the method `t.transpose([1, 0])`.
    pub by_the_compiler: bool,
}
impl FunctionCallExpr {
    pub fn new(name: Symbol, type_args: Option<Vec<Type>>, args: Vec<Expr>, span: Span) -> Self {
        Self {
            owner_type_args: None,
            name,
            local: None,
            type_args,
            args,
            span,
            by_the_compiler: false,
        }
    }

    /// The callee as a use of a variable: the name, and the local that the call holds when it
    /// calls a local.
    pub fn callee(&self) -> IdentifierExpr {
        IdentifierExpr {
            local: self.local,
            name: self.name.clone(),
            span: self.span,
        }
    }

    /// A call that the compiler writes, not the program.
    pub fn by_the_compiler(name: Symbol, args: Vec<Expr>, span: Span) -> Self {
        Self {
            by_the_compiler: true,
            ..Self::new(name, None, args, span)
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct AsCastExpr {
    pub expr: Box<Expr>,
    pub target_ty: Type,
    pub source_ty: Option<Type>, // Added by sema
    pub span: Span,
}

/// The expression that the binary operator `op` reads for its operand `e`, and whether it is
/// the tensor `h` of `h as f32`, when `h` holds `f16` or `bf16` values and has rank 1 or more.
/// The operator converts each element of `h` in its loop, so the cast makes no copy of `h`. A
/// matmul reads its operands as they are.
pub fn binary_operand<'e>(e: &'e Expr, op: &BinaryOp) -> (&'e Expr, bool) {
    match widened_half_tensor(e) {
        Some(h) if *op != BinaryOp::MatMul => (h, true),
        _ => (e, false),
    }
}

fn widened_half_tensor(e: &Expr) -> Option<&Expr> {
    let Expr::AsCast(c) = e else {
        return None;
    };
    let source = match c.source_ty.as_ref()? {
        Type::Borrow { inner, .. } => &**inner,
        other => other,
    };
    let half = matches!(
        source,
        Type::Tensor(ElementType::F16 | ElementType::BF16, dims, _) if !dims.is_empty()
    );
    (half && c.target_ty == Type::Scalar(ElementType::F32)).then_some(&*c.expr)
}

#[derive(Debug, PartialEq, Clone)]
pub struct IndirectCallExpr {
    pub callee: Box<Expr>,
    pub args: Vec<Expr>,
    pub target_func_ty: Option<syntax::Type>,
    pub span: Span,
}
impl IndirectCallExpr {
    pub fn new(callee: Box<Expr>, args: Vec<Expr>, span: Span) -> Self {
        Self {
            callee,
            args,
            target_func_ty: None,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct ArrayExpr {
    pub elements: Vec<Expr>,
    pub span: Span,
}
impl ArrayExpr {
    pub fn new(elements: Vec<Expr>, span: Span) -> Self {
        Self { elements, span }
    }

    /// If this is a nested initializer list (its first element is itself an array), return the
    /// inferred shape: this level's length followed by the sub-shape. A *flat* array returns
    /// `None` -- the `Tensor` constructor reads a flat array as an explicit dims list (a shape),
    /// so `Tensor<f32>([2, 4])` stays a 2x4 shape while `Tensor<f32>([[..],[..]])` is data.
    pub fn initializer_shape(&self) -> Option<Vec<usize>> {
        match self.elements.first() {
            Some(Expr::Array(inner)) => {
                let mut shape = vec![self.elements.len()];
                match inner.initializer_shape() {
                    Some(sub) => shape.extend(sub),
                    None => shape.push(inner.elements.len()),
                }
                Some(shape)
            }
            _ => None,
        }
    }

    /// Row-major flatten of a nested initializer list into its scalar element expressions,
    /// e.g. `[[a, b], [c, d]]` -> `[a, b, c, d]`.
    pub fn initializer_values(&self) -> Vec<&Expr> {
        let mut out = Vec::new();
        for el in &self.elements {
            match el {
                Expr::Array(inner) => out.extend(inner.initializer_values()),
                other => out.push(other),
            }
        }
        out
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct MemberAccessExpr {
    pub base: Box<Expr>,
    pub member: Symbol,
    /// The type of the struct that holds `member`, such as `Point` or `Vec<i32>`. The checker
    /// sets it.
    pub struct_ty: Option<Type>,
    pub span: Span,
}
impl MemberAccessExpr {
    pub fn new(base: Box<Expr>, member: Symbol, span: Span) -> Self {
        Self {
            base,
            member,
            struct_ty: None,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct IndexAccessExpr {
    pub base: Box<Expr>,
    pub index: Box<Expr>,
    pub span: Span,
}
impl IndexAccessExpr {
    pub fn new(base: Box<Expr>, index: Box<Expr>, span: Span) -> Self {
        Self { base, index, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct MethodCallExpr {
    pub base: Box<Expr>,
    pub method_name: Symbol,
    pub type_args: Option<Vec<Type>>,
    pub args: Vec<Expr>,
    pub span: Span,
}
impl MethodCallExpr {
    pub fn new(
        base: Box<Expr>,
        method_name: Symbol,
        type_args: Option<Vec<Type>>,
        args: Vec<Expr>,
        span: Span,
    ) -> Self {
        Self {
            base,
            method_name,
            type_args,
            args,
            span,
        }
    }

    /// `t.reshape(shape, PadMode::Pad)`: a reshape that makes a new tensor rather than a view.
    pub fn is_padding_reshape(&self) -> bool {
        self.method_name.as_ref() == "reshape" && self.args.get(1).is_some_and(is_pad_mode_pad)
    }
}

/// Whether `e` is `PadMode::Pad`.
pub fn is_pad_mode_pad(e: &Expr) -> bool {
    matches!(e, Expr::EnumVariant(v)
        if v.enum_name.as_ref() == "PadMode" && v.variant_name.as_ref() == "Pad")
}

pub trait BinaryOperator {
    fn lhs(&self) -> &Expr;
    fn rhs(&self) -> &Expr;
    fn span(&self) -> &Span;
}

#[derive(Debug, PartialEq, Clone)]
pub struct BinaryOpExpr {
    pub lhs: Box<Expr>,
    pub op: BinaryOp,
    pub rhs: Box<Expr>,
    pub span: Span,
    /// The operands' element type, filled in by the checker: for two vectors, their lane
    /// type. An MLIR integer carries no sign, so `/`, `%` and `>>` cannot be lowered without
    /// it. `None` until the checker has run, and for an operand that is not a number.
    pub operand_ty: Option<ElementType>,
}
impl BinaryOpExpr {
    pub fn new(lhs: Box<Expr>, op: BinaryOp, rhs: Box<Expr>, span: Span) -> Self {
        Self {
            lhs,
            op,
            rhs,
            span,
            operand_ty: None,
        }
    }
}

impl BinaryOperator for BinaryOpExpr {
    fn lhs(&self) -> &Expr {
        &self.lhs
    }
    fn rhs(&self) -> &Expr {
        &self.rhs
    }
    fn span(&self) -> &Span {
        &self.span
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct RelationalOpExpr {
    pub lhs: Box<Expr>,
    pub op: RelationalOp,
    pub rhs: Box<Expr>,
    pub span: Span,
    /// The operands' element type, filled in by the checker, as on `BinaryOpExpr`: `<` on
    /// an unsigned number needs the unsigned predicate. `None` until the checker has run.
    pub operand_ty: Option<ElementType>,
}
impl RelationalOpExpr {
    pub fn new(lhs: Box<Expr>, op: RelationalOp, rhs: Box<Expr>, span: Span) -> Self {
        Self {
            lhs,
            op,
            rhs,
            span,
            operand_ty: None,
        }
    }
}

impl BinaryOperator for RelationalOpExpr {
    fn lhs(&self) -> &Expr {
        &self.lhs
    }
    fn rhs(&self) -> &Expr {
        &self.rhs
    }
    fn span(&self) -> &Span {
        &self.span
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct LogicalOpExpr {
    pub lhs: Box<Expr>,
    pub op: LogicalOp,
    pub rhs: Box<Expr>,
    pub span: Span,
}
impl LogicalOpExpr {
    pub fn new(lhs: Box<Expr>, op: LogicalOp, rhs: Box<Expr>, span: Span) -> Self {
        Self { lhs, op, rhs, span }
    }
}

impl BinaryOperator for LogicalOpExpr {
    fn lhs(&self) -> &Expr {
        &self.lhs
    }
    fn rhs(&self) -> &Expr {
        &self.rhs
    }
    fn span(&self) -> &Span {
        &self.span
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct UnaryOpExpr {
    pub op: UnaryOp,
    pub expr: Box<Expr>,
    pub span: Span,
}
impl UnaryOpExpr {
    pub fn new(op: UnaryOp, expr: Box<Expr>, span: Span) -> Self {
        Self { op, expr, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct BorrowExpr {
    pub expr: Box<Expr>,
    pub is_mut: bool,
    pub span: Span,
}
impl BorrowExpr {
    pub fn new(expr: Box<Expr>, is_mut: bool, span: Span) -> Self {
        Self { expr, is_mut, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct DereferenceExpr {
    pub expr: Box<Expr>,
    pub ty: Option<syntax::Type>,
    pub span: Span,
}
impl DereferenceExpr {
    pub fn new(expr: Box<Expr>, span: Span) -> Self {
        Self {
            expr,
            ty: None,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct UnsafeBlockExpr {
    pub stmts: Vec<Statement>,
    pub ret: Option<Box<Expr>>,
    pub span: Span,
    /// The compiler made this block (for `vec![..]`), so W1010 never warns about it or counts it
    /// as a block around another one.
    pub generated: bool,
    /// The checker made this block from a `tasks` block or a task body. Each pass treats it as a
    /// plain block, which T7 allows. The flat code generator runs a task on a thread of its own.
    pub task: Option<TaskBlockKind>,
    /// A `tasks` block with a task that can fail: the type of the block, `Result<U, E>`. A
    /// `join()` of a task that failed leaves the block with an `Err` of this type.
    pub fails_as: Option<Type>,
    /// A task body whose value is this `Result` type. When it ends with an `Err`, it cancels its
    /// `tasks` block (F3).
    pub cancels_on_err: Option<Type>,
    /// A `tasks` block with a value: the type of that value, set by the checker. A code generator
    /// keeps the value in a slot of this type when an exit can leave the block.
    pub value_ty: Option<Type>,
    /// The program wrote this block as the body of a closure, `|x| { .. }`. It is a plain block,
    /// so the code in it cannot do what needs `unsafe`.
    pub closure_body: bool,
    /// A task body: the variables from outside that the task moves or copies (T4), set by the
    /// checker as uses with their IDs. The task takes each one at its `spawn`, and then uses a
    /// copy of its own.
    pub takes: Vec<IdentifierExpr>,
}
impl UnsafeBlockExpr {
    pub fn new(stmts: Vec<Statement>, ret: Option<Box<Expr>>, span: Span) -> Self {
        Self {
            stmts,
            ret,
            span,
            generated: false,
            task: None,
            fails_as: None,
            cancels_on_err: None,
            value_ty: None,
            closure_body: false,
            takes: Vec::new(),
        }
    }
}

/// Which block a [`TaskBlockExpr`] is.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum TaskBlockKind {
    /// `tasks { .. }`: when the block ends, every task that it started is finished.
    Tasks,
    /// `spawn { .. }` in a `tasks` block: a task. Its value is a `Task<T>`.
    Spawn,
}

/// `tasks { .. }`, or `spawn { .. }` without `on`. The design is in
/// docs/discussions/cpu_tasks_send_sync_and_shared_atomics.md. The checker makes both blocks an
/// [`UnsafeBlockExpr`] with a `task` mark once it has checked them. The code generators never see
/// one.
#[derive(Debug, PartialEq, Clone)]
pub struct TaskBlockExpr {
    pub kind: TaskBlockKind,
    pub stmts: Vec<Statement>,
    pub ret: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Debug, PartialEq, Clone)]
pub struct ComptimeBlockExpr {
    pub stmts: Vec<Statement>,
    pub ret: Option<Box<Expr>>,
    pub span: Span,
}
impl ComptimeBlockExpr {
    pub fn new(stmts: Vec<Statement>, ret: Option<Box<Expr>>, span: Span) -> Self {
        Self { stmts, ret, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct StructInitExpr {
    /// The name of the struct, with no type arguments: `Pair` for `Pair<i64, bool> { .. }`.
    pub name: Symbol,
    /// The type arguments of a generic struct, `[i64, bool]` for `Pair<i64, bool> { .. }`. The
    /// parser keeps the ones the program writes, and the checker adds the ones it infers.
    pub type_args: Vec<Type>,
    pub fields: Vec<(Symbol, Expr)>,
    /// The resolved GID of the struct being initialized, attached by the type checker
    /// (`check_structinit_expr`). `None` until type-checked, or for a monomorphized/generated struct
    /// whose identity isn't a plain module symbol. Lets consumers (e.g. the flat-HIR lowerer) map the
    /// construction to its registry layout without re-resolving the name (#199).
    pub type_id: Option<crate::gid::TypeId>,
    /// True for a literal that the checker writes, such as the `Location` of a `Caller` argument.
    /// The parser never sets it, so E8014 can let the compiler build a type with an invariant.
    pub made_by_the_compiler: bool,
    pub span: Span,
}
impl StructInitExpr {
    pub fn new(name: Symbol, fields: Vec<(Symbol, Expr)>, span: Span) -> Self {
        Self {
            name,
            type_args: Vec::new(),
            fields,
            type_id: None,
            made_by_the_compiler: false,
            span,
        }
    }

    /// The type of the literal, as the checker gives it: `Pair<i64, bool>` for a generic
    /// struct.
    pub fn ty(&self) -> Type {
        let base = Type::Struct(self.name.clone(), None);
        if self.type_args.is_empty() {
            base
        } else {
            Type::GenericInstance(Box::new(base), self.type_args.clone())
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct MemorySpaceExpr {
    pub space: MemorySpace,
    pub span: Span,
}
impl MemorySpaceExpr {
    pub fn new(space: MemorySpace, span: Span) -> Self {
        Self { space, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct TopologyExpr {
    pub top: Topology,
    pub span: Span,
}
impl TopologyExpr {
    pub fn new(top: Topology, span: Span) -> Self {
        Self { top, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct GradExpr {
    pub target_fn: Symbol,
    pub args: Vec<Expr>,
    pub span: Span,
}
impl GradExpr {
    pub fn new(target_fn: Symbol, args: Vec<Expr>, span: Span) -> Self {
        Self {
            target_fn,
            args,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct VjpExpr {
    pub target_fn: Symbol,
    pub args: Vec<Expr>,
    pub cotangent: Box<Expr>,
    pub span: Span,
}
impl VjpExpr {
    pub fn new(target_fn: Symbol, args: Vec<Expr>, cotangent: Box<Expr>, span: Span) -> Self {
        Self {
            target_fn,
            args,
            cotangent,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct JvpExpr {
    pub target_fn: Symbol,
    pub args: Vec<Expr>,
    pub tangent: Box<Expr>,
    pub span: Span,
}
impl JvpExpr {
    pub fn new(target_fn: Symbol, args: Vec<Expr>, tangent: Box<Expr>, span: Span) -> Self {
        Self {
            target_fn,
            args,
            tangent,
            span,
        }
    }
}

/// Whether any arm of a `match` ends in a tail expression, making the match evaluate to a value.
///
/// This is the rule the AST lowering already uses to decide whether its merge block takes a block
/// argument, and the flat emitter needs the same answer for the opposite reason: it has no value
/// form for `match`, so it must decline rather than drop the value.
///
/// The question is *not* "does every arm return". `Option::unwrap`'s `None` arm ends in an
/// `assert`, which aborts rather than returning, so control falls through to the merge block --
/// and a default return there is correct, because nothing arrives carrying a value. What breaks is
/// an arm ending in a bare expression: `match x { 0 => { 7 }, _ => { 9 } }` computed 7 and 9 and
/// then returned the default, silently.
pub fn match_yields_a_value(m: &MatchExpr) -> bool {
    m.arms.iter().any(|a| block_gives_a_value(&a.body))
}

/// Whether `body`, a `match` arm or an `if` branch, gives a value: its last statement is an
/// expression with no `;`. A last `match` or `if` gives a value only when one of its own arms or
/// branches does. So an arm that ends in a `match` whose arms all `return` gives none.
pub fn block_gives_a_value(body: &[Statement]) -> bool {
    match body.last() {
        Some(Statement::ExprStmt(ExprStmtStmt {
            expr,
            has_semi: false,
            ..
        })) => match expr {
            Expr::Match(m) => match_yields_a_value(m),
            Expr::If(i) => {
                block_gives_a_value(&i.then_block)
                    || i.else_block.as_deref().is_some_and(block_gives_a_value)
            }
            _ => true,
        },
        _ => false,
    }
}

/// Whether control can reach the end of `stmts`, or whether every path out of it returns.
///
/// A function with a non-void return type whose body can complete is missing a return. Today that
/// is not a frontend error: it reaches codegen, the emitter leaves a block with no terminator, and
/// the MLIR verifier reports it as `block with no terminator` naming an arith op -- with no source
/// location and no statement of what is wrong.
///
/// `abort()` and `panic(msg)` count as exits: they are primitives that end the process, so no path
/// continues past them. `assert` deliberately does *not* -- it only aborts when its condition is false, so control
/// reaches the next statement in general.
///
/// `never(name)` says whether the function `name` is declared `-> !`; a call to one is an exit too.
pub fn block_always_exits(stmts: &[Statement], never: &dyn Fn(&str) -> bool) -> bool {
    stmts.iter().any(|s| statement_always_exits(s, never))
}

/// Whether this single statement ends control flow on every path through it.
pub fn statement_always_exits(stmt: &Statement, never: &dyn Fn(&str) -> bool) -> bool {
    match stmt {
        Statement::Return(_) => true,
        Statement::ExprStmt(ExprStmtStmt { expr, .. }) => match expr {
            Expr::If(IfExpr {
                then_block,
                else_block: Some(else_block),
                ..
            }) => block_always_exits(then_block, never) && block_always_exits(else_block, never),
            // A value that matches no arm goes to the code after the `match`.
            Expr::Match(MatchExpr { arms, .. }) => {
                arms_cover_every_value(arms)
                    && arms.iter().all(|a| block_always_exits(&a.body, never))
            }
            Expr::FunctionCall(c) => is_abort_or_panic(c) || never(c.name.as_ref()),
            Expr::UnsafeBlock(UnsafeBlockExpr { stmts, .. }) => block_always_exits(stmts, never),
            Expr::TaskBlock(TaskBlockExpr {
                kind: TaskBlockKind::Tasks,
                stmts,
                ..
            }) => block_always_exits(stmts, never),
            _ => false,
        },
        // A `loop` that no `break` leaves ends only through a `return` or the end of the program.
        Statement::Loop(l) => !breaks_out_of_loop(&l.body),
        _ => false,
    }
}

/// Whether one of `arms`, the arms of a `match`, runs for every value that the `match` can get.
///
/// A `_` arm or a name arm takes every value. Arms that are all enum variants, or all `true` and
/// `false`, count too: the type checker reports a missing one as E3020. It refuses such an arm in
/// a `match` on a number (E3051). A number arm takes one value, and the type checker does not
/// count the values of a number type. So a `match` with a number arm needs a `_` arm or a name
/// arm.
pub fn arms_cover_every_value(arms: &[MatchArm]) -> bool {
    let takes_every_value =
        |arm: &MatchArm| matches!(arm.pattern, Pattern::Wildcard | Pattern::Identifier(_, _));
    let checked_by_the_type_checker = |arm: &MatchArm| match &arm.pattern {
        Pattern::EnumVariant { .. } => true,
        Pattern::Literal(lit) => {
            matches!(&**lit, Expr::Identifier(id) if matches!(id.name.as_ref(), "true" | "false"))
        }
        Pattern::Wildcard | Pattern::Identifier(_, _) | Pattern::Tuple(_) => false,
    };
    !arms.is_empty()
        && (arms.iter().any(takes_every_value) || arms.iter().all(checked_by_the_type_checker))
}

/// Whether a `break` in `stmts`, the body of a loop, can leave that loop. A `break` in an inner
/// loop leaves the inner loop only. A `break` deep inside another expression counts, to be safe.
pub fn breaks_out_of_loop(stmts: &[Statement]) -> bool {
    holds_a_jump(stmts, |s| matches!(s, Statement::Break(_)))
}

/// Whether a `continue` in `stmts`, the body of a loop, can start the next pass of that loop.
/// It counts the same statements as [`breaks_out_of_loop`].
pub fn continues_loop(stmts: &[Statement]) -> bool {
    holds_a_jump(stmts, |s| matches!(s, Statement::Continue(_)))
}

/// Whether a `break` in the expression `e` can leave the loop around it.
pub fn expr_breaks_out_of_loop(e: &Expr) -> bool {
    expr_holds_a_jump(e, |s| matches!(s, Statement::Break(_)))
}

/// Whether a `continue` in the expression `e` can start the next pass of the loop around it.
pub fn expr_continues_loop(e: &Expr) -> bool {
    expr_holds_a_jump(e, |s| matches!(s, Statement::Continue(_)))
}

/// Whether `stmts` hold a `return` or a `?` that leaves the function or closure around them. One
/// in a closure inside `stmts` leaves only that closure, so it does not count.
pub fn holds_a_return(stmts: &[Statement]) -> bool {
    stmts.iter().any(|s| match s {
        Statement::Return(_) => true,
        Statement::Loop(l) => holds_a_return(&l.body),
        Statement::ForLoop(f) => expr_holds_a_return(&f.iterable) || holds_a_return(&f.body),
        other => {
            let mut found = false;
            visit_exprs_pruned(std::slice::from_ref(other), &mut |e| {
                found = found || expr_holds_a_return(e);
                false
            });
            found
        }
    })
}

/// [`holds_a_return`] for an expression.
pub fn expr_holds_a_return(e: &Expr) -> bool {
    let mut found = false;
    visit_expr_pruned(e, &mut |e| {
        if found {
            return false;
        }
        let (head, blocks): (Option<&Expr>, Vec<&[Statement]>) = match e {
            Expr::Closure(_) => return false,
            Expr::UnaryOp(u) if matches!(u.op, UnaryOp::Try) => {
                found = true;
                return false;
            }
            Expr::If(i) => (
                Some(&i.cond),
                std::iter::once(i.then_block.as_slice())
                    .chain(i.else_block.as_deref())
                    .collect(),
            ),
            Expr::Match(m) => (
                Some(&m.expr),
                m.arms.iter().map(|a| a.body.as_slice()).collect(),
            ),
            Expr::UnsafeBlock(b) => (b.ret.as_deref(), vec![b.stmts.as_slice()]),
            Expr::TaskBlock(b) => (b.ret.as_deref(), vec![b.stmts.as_slice()]),
            Expr::ComptimeBlock(b) => (b.ret.as_deref(), vec![b.stmts.as_slice()]),
            Expr::SpawnOn(b) => (b.ret.as_deref(), vec![b.stmts.as_slice()]),
            _ => return true,
        };
        // Walk the blocks here, because the visitor does not show their statements.
        found = head.is_some_and(expr_holds_a_return) || blocks.into_iter().any(holds_a_return);
        false
    });
    found
}

/// Whether `stmts`, the body of a loop, holds a statement that `is_jump` accepts and that is
/// not in an inner loop.
fn holds_a_jump(stmts: &[Statement], is_jump: fn(&Statement) -> bool) -> bool {
    stmts.iter().any(|s| match s {
        s if is_jump(s) => true,
        Statement::Loop(_) => false,
        Statement::ForLoop(f) => expr_holds_a_jump(&f.iterable, is_jump),
        Statement::ExprStmt(ExprStmtStmt { expr, .. }) => match expr {
            Expr::If(i) => {
                expr_holds_a_jump(&i.cond, is_jump)
                    || holds_a_jump(&i.then_block, is_jump)
                    || i.else_block
                        .as_deref()
                        .is_some_and(|b| holds_a_jump(b, is_jump))
            }
            Expr::Match(m) => {
                expr_holds_a_jump(&m.expr, is_jump)
                    || m.arms.iter().any(|a| holds_a_jump(&a.body, is_jump))
            }
            Expr::UnsafeBlock(UnsafeBlockExpr { stmts, ret, .. })
            | Expr::TaskBlock(TaskBlockExpr { stmts, ret, .. }) => {
                holds_a_jump(stmts, is_jump)
                    || ret
                        .as_deref()
                        .is_some_and(|e| expr_holds_a_jump(e, is_jump))
            }
            e => expr_holds_a_jump(e, is_jump),
        },
        other => {
            let mut found = false;
            visit_exprs(std::slice::from_ref(other), &mut |e| {
                found |= expr_holds_a_jump(e, is_jump)
            });
            found
        }
    })
}

/// Whether a block inside `e` holds a statement that `is_jump` accepts, at any depth. This also
/// counts a jump of an inner loop, so it may say yes when no jump is of the loop around `e`.
fn expr_holds_a_jump(e: &Expr, is_jump: fn(&Statement) -> bool) -> bool {
    let mut found = false;
    visit_expr(e, &mut |e| {
        let blocks: Vec<&[Statement]> = match e {
            Expr::If(i) => std::iter::once(i.then_block.as_slice())
                .chain(i.else_block.as_deref())
                .collect(),
            Expr::Match(m) => m.arms.iter().map(|a| a.body.as_slice()).collect(),
            Expr::UnsafeBlock(b) => vec![&b.stmts],
            Expr::TaskBlock(b) => vec![&b.stmts],
            Expr::ComptimeBlock(b) => vec![&b.stmts],
            Expr::SpawnOn(b) => vec![&b.stmts],
            _ => Vec::new(),
        };
        found |= blocks.iter().any(|b| b.iter().any(is_jump));
    });
    found
}

/// Whether this call is `abort()` or `panic(msg)`, the two built-ins that end the program. A
/// `panic` can also have a `Caller`, and after the checker it has a file and a line instead.
pub fn is_abort_or_panic(c: &FunctionCallExpr) -> bool {
    match c.name.as_ref() {
        "abort" => c.args.is_empty(),
        "panic" => (1..=3).contains(&c.args.len()),
        _ => false,
    }
}

/// The runtime function that a `panic` in CPU code calls. The name starts with `$`. A name in the
/// program and a mangled name (such as `vx$panic_at` for a method) start with a letter or `_`.
pub const PANIC_AT: &str = "$vx_panic_at";

/// The callee of the statement the checker puts before the drops of an exit from a `tasks`
/// block. No program can name it. It waits for the tasks of the innermost `tasks` block.
pub const TASKS_WAIT: &str = "$tasks_wait";

/// `$tasks_wait();`, for the exit at `span`.
pub fn tasks_wait_stmt(span: Span) -> super::Statement {
    super::Statement::ExprStmt(super::ExprStmtStmt {
        expr: Expr::FunctionCall(FunctionCallExpr::new(
            TASKS_WAIT.into(),
            None,
            Vec::new(),
            span,
        )),
        has_semi: true,
        span,
    })
}

/// The callee of the statement the checker puts at the end of the body of a `tasks` block, before
/// the drops of what its tasks use. No program can name it. It joins each task of the block that
/// is not joined yet, as the end of the block does, and cancels none of them.
pub const TASKS_JOIN: &str = "$tasks_join";

/// `$tasks_join();`, at the end of a body whose last statement is at `span`.
pub fn tasks_join_stmt(span: Span) -> super::Statement {
    super::Statement::ExprStmt(super::ExprStmtStmt {
        expr: Expr::FunctionCall(FunctionCallExpr::new(
            TASKS_JOIN.into(),
            None,
            Vec::new(),
            span,
        )),
        has_semi: true,
        span,
    })
}

/// Whether `e` is the call of [`tasks_join_stmt`].
pub fn is_tasks_join(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall(c) if c.name.as_ref() == TASKS_JOIN)
}

/// The callee that `h.join()` becomes, with `h` as its argument. No program can name it. The
/// code generators wait for the task of `h` at the call, and its value is the value of `h`.
pub const TASK_JOIN: &str = "$task_join";

/// `$task_join(handle)`, for the join at `span`.
pub fn task_join_expr(handle: Expr, span: Span) -> Expr {
    Expr::FunctionCall(FunctionCallExpr::new(
        TASK_JOIN.into(),
        None,
        vec![handle],
        span,
    ))
}

/// The handle of a call of [`task_join_expr`].
pub fn task_join_handle(e: &Expr) -> Option<&Expr> {
    match e {
        Expr::FunctionCall(c) if c.name.as_ref() == TASK_JOIN => c.args.first(),
        _ => None,
    }
}

/// `Err(value)` of the type `Result<U, E>` of a `tasks` block that can fail, as the parser and
/// the checker write a construction: the name of the enum, and its type arguments apart.
pub fn failure_of(result: &Type, value: Expr, span: Span) -> EnumVariantExpr {
    let Type::GenericInstance(base, args) = result else {
        panic!("a tasks block that can fail gives a Result<U, E>, not {result}");
    };
    let mut ev = EnumVariantExpr::new(
        base.to_string().into(),
        "Err".into(),
        Some(vec![value]),
        span,
    );
    ev.type_args = Some(args.clone());
    ev
}

/// Whether `e` is the call of [`tasks_wait_stmt`].
pub fn is_tasks_wait(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall(c) if c.name.as_ref() == TASKS_WAIT)
}

/// Whether this expression cannot be a value, so a trailing one is a statement rather than the
/// block's result.
///
/// The parser rewrites a trailing semicolon-less expression to `return <expr>`, which is right for
/// `if c { 1 } else { 2 }` and wrong for anything that produces nothing: the rewrite then returns a
/// void from a function that promised a value, reporting a type mismatch the source never wrote --
/// or, in a `void` function, emitting `func.return %v : i32` and failing the MLIR verifier.
///
/// Two shapes qualify. An `if` with no `else` has a path that yields nothing. An `unsafe { .. }`
/// with no trailing expression is a block of statements.
pub fn yields_no_value(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::If(IfExpr {
            else_block: None,
            ..
        }) | Expr::UnsafeBlock(UnsafeBlockExpr { ret: None, .. })
            | Expr::TaskBlock(TaskBlockExpr {
                kind: TaskBlockKind::Tasks,
                ret: None,
                ..
            })
    )
}

/// Whether an `if`/`match` returns on every path, and so is a statement rather than a value.
///
/// Two callers need the same answer. The parser rewrites a trailing semicolon-less expression to
/// `return <expr>`, which is right for `if c { 1 } else { 2 }` and wrong for
/// `if c { return 1; } else { return 2; }` -- the second yields nothing, and rewriting it produced
/// `return <void>` and a type error naming a void the source never wrote. The emitter needs it to
/// know that control does not reach past such a statement, so it does not branch to a merge block
/// that nothing arrives at and no terminator closes.
///
/// Only the case where *every* path returns counts. A construct where one arm returns and another
/// yields a value is still a value.
pub fn diverges_on_every_path(expr: &Expr) -> bool {
    // A branch may also end in a `match` or an `unsafe` block that exits on every path; that is a
    // statement too.
    fn block_returns(stmts: &[Statement]) -> bool {
        match stmts.last() {
            Some(Statement::Return(_)) => true,
            Some(last @ Statement::ExprStmt(ExprStmtStmt { expr, .. })) => {
                diverges_on_every_path(expr)
                    || (matches!(expr, Expr::Match(_) | Expr::UnsafeBlock(_))
                        && statement_always_exits(last, &|_| false))
            }
            _ => false,
        }
    }
    match expr {
        // A folded `if comptime` keeps one branch and leaves the other empty.
        Expr::If(IfExpr {
            is_comptime: true,
            then_block,
            else_block,
            ..
        }) if then_block.is_empty() || else_block.as_ref().is_none_or(|e| e.is_empty()) => {
            let taken = if then_block.is_empty() {
                else_block.as_deref().unwrap_or_default()
            } else {
                then_block
            };
            block_returns(taken)
        }
        // An `if` with no `else` always has a path that falls through.
        Expr::If(IfExpr {
            then_block,
            else_block: Some(else_block),
            ..
        }) => block_returns(then_block) && block_returns(else_block),
        // `unsafe { ..; return x; }` as a function's last statement.
        Expr::UnsafeBlock(UnsafeBlockExpr {
            stmts, ret: None, ..
        }) => block_returns(stmts),
        // Deliberately not `match`. A `match` whose arms all return already compiled correctly --
        // the rewrite to `return <match>` is harmless there, because the arm blocks carry their own
        // terminators and the chain never falls through to the merge block. Treating it as
        // diverging broke that working case, so the rule covers only the construct that failed.
        _ => false,
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct IfExpr {
    pub is_comptime: bool,
    pub cond: Box<Expr>,
    pub then_block: Vec<Statement>,
    pub else_block: Option<Vec<Statement>>,
    pub span: Span,
}
impl IfExpr {
    pub fn new(
        is_comptime: bool,
        cond: Box<Expr>,
        then_block: Vec<Statement>,
        else_block: Option<Vec<Statement>>,
        span: Span,
    ) -> Self {
        Self {
            is_comptime,
            cond,
            then_block,
            else_block,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct RangeExpr {
    pub start: Box<Expr>,
    pub end: Box<Expr>,
    pub span: Span,
}
impl RangeExpr {
    pub fn new(start: Box<Expr>, end: Box<Expr>, span: Span) -> Self {
        Self { start, end, span }
    }

    /// Both ends, when both are literal numbers: `(1, 3)` for `1..3`.
    pub fn literal_ends(&self) -> Option<(u64, u64)> {
        let literal = |e: &Expr| match e {
            Expr::Number(n) => n.value.parse::<u64>().ok(),
            _ => None,
        };
        Some((literal(&self.start)?, literal(&self.end)?))
    }
}

#[derive(Debug, PartialEq, Clone)]
pub enum Pattern {
    Wildcard,
    Literal(Box<Expr>), // e.g. Number, StringLiteral
    /// A name that binds the value, and the local that it declares.
    Identifier(Symbol, Option<LocalId>),
    /// A tuple's elements, kept as patterns for type checking and field bindings.
    Tuple(Vec<Pattern>),
    /// `Option<i32>::Some(x)`: a variant, and the patterns of its payload.
    EnumVariant {
        /// The name of the enum, with no type arguments: `Option`.
        enum_name: Symbol,
        /// The type arguments that the pattern writes, such as `[i32]`.
        type_args: Option<Vec<Type>>,
        variant_name: Symbol,
        payload: Option<Vec<Pattern>>,
    },
}

impl Pattern {
    /// A name, `_`, or a tuple made entirely from these binds without an inner test.
    /// The checker still has to validate the tuple's type and arity.
    pub fn is_binding_pattern(&self) -> bool {
        match self {
            Self::Identifier(_, _) | Self::Wildcard => true,
            Self::Tuple(parts) => parts.iter().all(Self::is_binding_pattern),
            Self::Literal(_) | Self::EnumVariant { .. } => false,
        }
    }

    /// The pattern of the variant `variant_name` of the enum type `ty`. `Result<i32, E>` gives
    /// the name `Result` and the type arguments `[i32, E]`.
    pub fn variant_of(ty: &Type, variant_name: Symbol, payload: Option<Vec<Pattern>>) -> Pattern {
        let (enum_name, type_args) = match ty {
            Type::GenericInstance(base, args) => (base.to_string().into(), Some(args.clone())),
            other => (other.to_string().into(), None),
        };
        Pattern::EnumVariant {
            enum_name,
            type_args,
            variant_name,
            payload,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct MatchArm {
    pub pattern: Pattern,
    pub body: Vec<Statement>,
    /// The arm's first token. `Span::default()` for an arm the compiler wrote itself.
    pub span: Span,
}

#[derive(Debug, PartialEq, Clone)]
pub struct MatchExpr {
    pub expr: Box<Expr>,
    pub arms: Vec<MatchArm>,
    pub span: Span,
    /// The checker sets it when the matched value is a reference. Each name in a pattern then
    /// binds a reference to its part of the value, not a copy of it.
    pub binds_references: bool,
}
impl MatchExpr {
    pub fn new(expr: Box<Expr>, arms: Vec<MatchArm>, span: Span) -> Self {
        Self {
            expr,
            arms,
            span,
            binds_references: false,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct VecMacroExpr {
    pub elements: Vec<Expr>,
    pub span: Span,
}
impl VecMacroExpr {
    pub fn new(elements: Vec<Expr>, span: Span) -> Self {
        Self { elements, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct ClosureExpr {
    pub params: Vec<(Symbol, Type)>,
    /// The local that each parameter declares, in the numbering of the enclosing function.
    /// Empty when no pass numbered the locals.
    pub param_locals: Vec<LocalId>,
    pub body: Box<Expr>,
    pub captures: Vec<(Symbol, Type)>,
    pub ret_ty: Option<Type>,
    pub span: Span,
}
impl ClosureExpr {
    pub fn new(params: Vec<(Symbol, Type)>, body: Box<Expr>, span: Span) -> Self {
        Self {
            params,
            param_locals: Vec::new(),
            body,
            captures: Vec::new(),
            ret_ty: None,
            span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct MacroCallExpr {
    pub name: Symbol,
    pub token_tree: TokenTree,
    pub block_tree: Option<TokenTree>,
    pub span: Span,
    /// The variables and parameters in scope at the call. The expansion parses the tokens of
    /// the call again, and `a < b` after one of these names is a comparison there too.
    pub locals: Vec<Symbol>,
}
impl MacroCallExpr {
    pub fn new(
        name: String,
        token_tree: TokenTree,
        block_tree: Option<TokenTree>,
        span: Span,
    ) -> Self {
        Self {
            name: name.into(),
            token_tree,
            block_tree,
            span,
            locals: Vec::new(),
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct PrintExpr {
    pub args: Vec<Expr>,
    pub span: Span,
    /// `eprint!`: the arguments go to standard error.
    pub to_stderr: bool,
    /// For each argument, the number of decimals of a `{:.N}` in the format string, or `None`
    /// for a `{}`. Empty when no argument has one.
    pub precisions: Vec<Option<u8>>,
}
impl PrintExpr {
    pub fn new(args: Vec<Expr>, span: Span) -> Self {
        Self {
            args,
            span,
            to_stderr: false,
            precisions: Vec::new(),
        }
    }

    /// The decimals that argument `i` prints with, from a `{:.N}`.
    pub fn precision(&self, i: usize) -> Option<u8> {
        self.precisions.get(i).copied().flatten()
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct PrintlnExpr {
    pub args: Vec<Expr>,
    pub span: Span,
    /// `eprintln!`: the arguments and the newline go to standard error.
    pub to_stderr: bool,
    /// For each argument, the number of decimals of a `{:.N}` in the format string, or `None`
    /// for a `{}`. Empty when no argument has one.
    pub precisions: Vec<Option<u8>>,
}
impl PrintlnExpr {
    pub fn new(args: Vec<Expr>, span: Span) -> Self {
        Self {
            args,
            span,
            to_stderr: false,
            precisions: Vec::new(),
        }
    }

    /// The decimals that argument `i` prints with, from a `{:.N}`.
    pub fn precision(&self, i: usize) -> Option<u8> {
        self.precisions.get(i).copied().flatten()
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct SizeOfExpr {
    pub target_ty: Type,
    pub span: Span,
}
impl SizeOfExpr {
    pub fn new(target_ty: Type, span: Span) -> Self {
        Self { target_ty, span }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct InlineMlirExpr {
    pub inputs: Vec<(Symbol, Expr, String)>, // "%argN", expr, mlir_type_str
    pub clobbers: Vec<Expr>,
    pub returns: Option<Type>, // None for void
    pub dialects: Vec<String>,
    /// What the block writes, as `atomic(t)` clauses. Not evaluated, so visitors skip them.
    pub ensures: Vec<Expr>,
    /// `threads : N`: every thread of a threadgroup of at least `N` runs the block. `None` for a
    /// block that runs as the code around it runs.
    pub threads: Option<u32>,
    pub block_str: String,
    pub span: Span,
}

#[derive(Debug, PartialEq, Clone)]
pub enum Expr {
    Identifier(IdentifierExpr),
    EnumVariant(EnumVariantExpr),
    Number(NumberExpr),
    StringLiteral(StringLiteralExpr),
    Transfer(TransferExpr),
    TransferPredicate(TransferPredicateExpr),
    FunctionCall(FunctionCallExpr),
    IndirectCall(IndirectCallExpr),
    Array(ArrayExpr),
    MemberAccess(MemberAccessExpr),
    IndexAccess(IndexAccessExpr),
    MethodCall(MethodCallExpr),
    BinaryOp(BinaryOpExpr),
    RelationalOp(RelationalOpExpr),
    LogicalOp(LogicalOpExpr),
    UnaryOp(UnaryOpExpr),
    Borrow(BorrowExpr),
    Dereference(DereferenceExpr),
    UnsafeBlock(UnsafeBlockExpr),
    ComptimeBlock(ComptimeBlockExpr),
    StructInit(StructInitExpr),
    MemorySpace(MemorySpaceExpr),
    Topology(TopologyExpr),
    If(IfExpr),
    Range(RangeExpr),
    Match(MatchExpr),
    Grad(GradExpr),
    Vjp(VjpExpr),
    Jvp(JvpExpr),
    SpawnOn(SpawnOnExpr),
    TaskBlock(TaskBlockExpr),
    VecMacro(VecMacroExpr),
    Closure(ClosureExpr),
    MacroCall(MacroCallExpr),
    AsCast(AsCastExpr),
    Print(PrintExpr),
    Println(PrintlnExpr),
    SizeOf(SizeOfExpr),
    InlineMlir(InlineMlirExpr),
}

macro_rules! delegate_expr {
    ($self:ident, $method:ident) => {
        match $self {
            Expr::Identifier(e) => e.$method.clone(),
            Expr::EnumVariant(e) => e.$method.clone(),
            Expr::Number(e) => e.$method.clone(),
            Expr::StringLiteral(e) => e.$method.clone(),
            Expr::Transfer(e) => e.$method.clone(),
            Expr::TransferPredicate(e) => e.$method.clone(),
            Expr::FunctionCall(e) => e.$method.clone(),
            Expr::IndirectCall(e) => e.$method.clone(),
            Expr::Array(e) => e.$method.clone(),
            Expr::MemberAccess(e) => e.$method.clone(),
            Expr::IndexAccess(e) => e.$method.clone(),
            Expr::MethodCall(e) => e.$method.clone(),
            Expr::BinaryOp(e) => e.$method.clone(),
            Expr::RelationalOp(e) => e.$method.clone(),
            Expr::LogicalOp(e) => e.$method.clone(),
            Expr::UnaryOp(e) => e.$method.clone(),
            Expr::Borrow(e) => e.$method.clone(),
            Expr::Dereference(e) => e.$method.clone(),
            Expr::UnsafeBlock(e) => e.$method.clone(),
            Expr::ComptimeBlock(e) => e.$method.clone(),
            Expr::StructInit(e) => e.$method.clone(),
            Expr::MemorySpace(e) => e.$method.clone(),
            Expr::Topology(e) => e.$method.clone(),
            Expr::If(e) => e.$method.clone(),
            Expr::Range(e) => e.$method.clone(),
            Expr::Match(e) => e.$method.clone(),
            Expr::Grad(e) => e.$method.clone(),
            Expr::Vjp(e) => e.$method.clone(),
            Expr::Jvp(e) => e.$method.clone(),
            Expr::SpawnOn(e) => e.$method.clone(),
            Expr::TaskBlock(e) => e.$method.clone(),
            Expr::VecMacro(e) => e.$method.clone(),
            Expr::Closure(e) => e.$method.clone(),
            Expr::MacroCall(e) => e.$method.clone(),
            Expr::AsCast(e) => e.$method.clone(),
            Expr::Print(e) => e.$method.clone(),
            Expr::Println(e) => e.$method.clone(),
            Expr::SizeOf(e) => e.$method.clone(),
            Expr::InlineMlir(e) => e.$method.clone(),
        }
    };
}

/// Replace whole identifiers in a fragment of MLIR text with their bound types. Only complete
/// words are replaced: the `N` in `memref<N x M x f32>` becomes the bound extent, the one
/// inside `NxMxf32` does not.
fn substitute_words(text: &str, mapping: &std::collections::HashMap<Symbol, Type>) -> String {
    if mapping.is_empty() || !mapping.keys().any(|k| text.contains(&**k)) {
        return text.to_string();
    }
    let mut result = String::with_capacity(text.len());
    let mut word = String::new();
    let flush = |word: &mut String, result: &mut String| {
        if word.is_empty() {
            return;
        }
        match mapping.get(word.as_str()) {
            Some(ty) => result.push_str(&ty.to_string()),
            None => result.push_str(word),
        }
        word.clear();
    };
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            flush(&mut word, &mut result);
            result.push(c);
        }
    }
    flush(&mut word, &mut result);
    result
}

/// An `mlir!` block's `returns` type is parsed without the enclosing function's type
/// parameters in scope, so `returns : T` reads as a type named `T`. A name the substitution
/// binds is that parameter, so it is substituted like one.
fn substitute_mlir_returns(ty: &Type, mapping: &std::collections::HashMap<Symbol, Type>) -> Type {
    match ty {
        Type::Struct(name, None) if mapping.contains_key(name) => mapping[name].clone(),
        Type::Pointer(inner, mem, is_mut) => Type::Pointer(
            Box::new(substitute_mlir_returns(inner, mapping)),
            super::types::substitute_memory(mem, mapping),
            *is_mut,
        ),
        _ => ty.substitute(mapping),
    }
}

/// The checker records the vector type on a built-in `splat`. Calls it adds for vector
/// arithmetic always use the built-in, even when the program defines its own `splat`.
pub fn builtin_splat_call(
    fc: &FunctionCallExpr,
    user_defined: bool,
) -> Option<(&ElementType, usize, &Expr)> {
    if fc.name.as_ref() != "splat" || (user_defined && !fc.by_the_compiler) {
        return None;
    }
    match (fc.type_args.as_deref()?, fc.args.as_slice()) {
        ([Type::Simd(elem, lanes)], [arg]) => Some((elem, *lanes, arg)),
        _ => None,
    }
}

/// The rank of the tensor that a view over raw memory has: 1 for `tensor_view_1d(ptr, len)`,
/// 2 for `tensor_view_2d(ptr, rows, cols)`. `None` for any other function.
pub fn tensor_view_rank(name: &str) -> Option<usize> {
    match name {
        "tensor_view_1d" => Some(1),
        "tensor_view_2d" => Some(2),
        _ => None,
    }
}

/// Is this a tensor construction -- storage the compiler allocated?
///
/// A view built with `tensor_view_1d` or `tensor_view_2d` has the same type and a shape the checker enforces, but
/// names memory the compiler does not control: two views over one pointer are two names for one
/// buffer, which no rule about names can see.
pub fn is_tensor_construction(e: &Expr) -> bool {
    match bare_unsafe_value(e) {
        Expr::FunctionCall(fc) => {
            let n = fc.name.as_ref();
            if matches!(n, "Tensor::new" | "Tensor::uninit" | "Tensor::fill") {
                return true;
            }
            n.starts_with("Tensor") && !n.contains("::") && !n.contains('$') && !n.contains("__")
        }
        _ => false,
    }
}

/// `unsafe { e }` with nothing else in it, as `e`, so code that recognises a shape sees
/// `unsafe { Tensor<..>::uninit() }` as the allocation it is. Peels any number of them.
pub fn bare_unsafe_value(e: &Expr) -> &Expr {
    let mut e = e;
    while let Expr::UnsafeBlock(u) = e {
        match (u.stmts.is_empty(), u.ret.as_deref()) {
            (true, Some(r)) => e = r,
            _ => break,
        }
    }
    e
}

/// The local an `@` operand reads, when the operand is a bare name or a borrow of one.
///
/// `None` for anything else, which is the answer a caller wants: `dst = a @ b` fills `dst` in
/// place, and that is only correct while `dst` is disjoint from both operands. A name, and the
/// declared type behind it, is as far as the caller can settle that without alias analysis.
pub fn matmul_operand_root(e: &Expr) -> Option<&IdentifierExpr> {
    let e = match e {
        Expr::Borrow(b) => b.expr.as_ref(),
        other => other,
    };
    match e {
        Expr::Identifier(id) => Some(id),
        _ => None,
    }
}

/// The locals in `stmts` whose address is taken with `&x` or `&mut x`. A use with no ID counts
/// for each local of its name in `locals`.
pub fn locals_with_address_taken(
    locals: &[LocalInfo],
    stmts: &[Statement],
) -> std::collections::HashSet<LocalId> {
    let mut taken = std::collections::HashSet::new();
    visit_exprs(stmts, &mut |e| {
        let Expr::Borrow(b) = e else {
            return;
        };
        let Expr::Identifier(id) = &*b.expr else {
            return;
        };
        match id.local {
            Some(local) => {
                taken.insert(local);
            }
            None => taken.extend(
                (0u32..)
                    .zip(locals)
                    .filter(|(_, l)| l.name == id.name)
                    .map(|(i, _)| LocalId(i)),
            ),
        }
    });
    taken
}

/// The start of the name of the `let` that the parser adds for the sum in `let r = (v + w)[1]`.
pub const INDEXED_TEMPORARY: &str = "$indexed";

/// Whether `stmts` compare with a string literal: `==` or `!=` with one or with a name in
/// `literal_names`, or a `match` arm with a string literal pattern. Such code calls
/// `core::c_str`.
pub fn compares_with_a_string_literal(
    stmts: &[Statement],
    literal_names: &std::collections::HashSet<Symbol>,
) -> bool {
    let is_text = |e: &Expr| match e {
        Expr::StringLiteral(_) => true,
        Expr::Identifier(id) => literal_names.contains(&id.name),
        _ => false,
    };
    let mut found = false;
    visit_exprs(stmts, &mut |e| match e {
        Expr::RelationalOp(r)
            if matches!(r.op, RelationalOp::Eq | RelationalOp::NotEq)
                && (is_text(&r.lhs) || is_text(&r.rhs)) =>
        {
            found = true
        }
        Expr::Match(m) if m.arms.iter().any(|arm| is_string_pattern(&arm.pattern)) => found = true,
        _ => {}
    });
    found
}

/// Whether `pattern` is a string literal, such as `"hello" => ..`.
pub fn is_string_pattern(pattern: &Pattern) -> bool {
    matches!(pattern, Pattern::Literal(lit) if matches!(&**lit, Expr::StringLiteral(_)))
}

/// Calls `f` on every expression in `stmts`, each one before the expressions inside it. The
/// tokens of a macro that was not expanded are not expressions, and are not visited.
pub fn visit_exprs<'a>(stmts: &'a [Statement], f: &mut dyn FnMut(&'a Expr)) {
    visit_exprs_pruned(stmts, &mut |e| {
        f(e);
        true
    });
}

/// Calls `f` on `e` and then on every expression inside it; see [`visit_exprs`].
pub fn visit_expr<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    visit_expr_pruned(e, &mut |e| {
        f(e);
        true
    });
}

/// [`visit_exprs`], but it skips the expressions inside an expression for which `f` returns false.
pub fn visit_exprs_pruned<'a>(stmts: &'a [Statement], f: &mut dyn FnMut(&'a Expr) -> bool) {
    for stmt in stmts {
        match stmt {
            Statement::LetDecl(l) => visit_expr_pruned(&l.expr, f),
            Statement::Return(r) => {
                if let Some(e) = &r.expr {
                    visit_expr_pruned(e, f);
                }
            }
            Statement::ExprStmt(e) => visit_expr_pruned(&e.expr, f),
            Statement::ForLoop(l) => {
                visit_expr_pruned(&l.iterable, f);
                l.invariants.iter().for_each(|e| visit_expr_pruned(e, f));
                visit_exprs_pruned(&l.body, f);
            }
            Statement::Assign(a) => {
                visit_expr_pruned(&a.lhs, f);
                visit_expr_pruned(&a.rhs, f);
            }
            Statement::CompoundAssign(a) => {
                visit_expr_pruned(&a.lhs, f);
                visit_expr_pruned(&a.rhs, f);
            }
            Statement::Assert(a) => visit_expr_pruned(&a.expr, f),
            Statement::Loop(l) => {
                l.invariants.iter().for_each(|e| visit_expr_pruned(e, f));
                visit_exprs_pruned(&l.body, f);
            }
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::MacroCall(_)
            | Statement::Drop(_)
            | Statement::Error(_) => {}
        }
    }
}

/// The value that each branch of an `if`, a `match` or an `unsafe` block ends with. `None` for
/// each other kind of expression. A branch whose last statement gives no value adds nothing.
pub fn branch_values(e: &Expr) -> Option<Vec<&Expr>> {
    fn tail(stmts: &[Statement]) -> Option<&Expr> {
        match stmts.last() {
            Some(Statement::ExprStmt(e)) if !e.has_semi => Some(&e.expr),
            _ => None,
        }
    }
    Some(match e {
        Expr::If(i) => tail(&i.then_block)
            .into_iter()
            .chain(i.else_block.as_deref().and_then(tail))
            .collect(),
        Expr::Match(m) => m.arms.iter().filter_map(|a| tail(&a.body)).collect(),
        Expr::UnsafeBlock(u) => u.ret.as_deref().into_iter().collect(),
        _ => return None,
    })
}

/// [`visit_expr`], but it skips the expressions inside an expression for which `f` returns false.
pub fn visit_expr_pruned<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Expr) -> bool) {
    if !f(e) {
        return;
    }
    let all = |es: &'a [Expr], f: &mut dyn FnMut(&'a Expr) -> bool| {
        es.iter().for_each(|e| visit_expr_pruned(e, f))
    };
    match e {
        Expr::Identifier(_)
        | Expr::Number(_)
        | Expr::StringLiteral(_)
        | Expr::TransferPredicate(_)
        | Expr::MemorySpace(_)
        | Expr::Topology(_)
        | Expr::MacroCall(_)
        | Expr::SizeOf(_) => {}
        Expr::EnumVariant(v) => {
            if let Some(payload) = &v.payload {
                all(payload, f);
            }
        }
        Expr::Transfer(t) => visit_expr_pruned(&t.expr, f),
        Expr::FunctionCall(c) => all(&c.args, f),
        Expr::IndirectCall(c) => {
            visit_expr_pruned(&c.callee, f);
            all(&c.args, f);
        }
        Expr::Array(a) => all(&a.elements, f),
        Expr::MemberAccess(m) => visit_expr_pruned(&m.base, f),
        Expr::IndexAccess(i) => {
            visit_expr_pruned(&i.base, f);
            visit_expr_pruned(&i.index, f);
        }
        Expr::MethodCall(m) => {
            visit_expr_pruned(&m.base, f);
            all(&m.args, f);
        }
        Expr::BinaryOp(b) => {
            visit_expr_pruned(&b.lhs, f);
            visit_expr_pruned(&b.rhs, f);
        }
        Expr::RelationalOp(r) => {
            visit_expr_pruned(&r.lhs, f);
            visit_expr_pruned(&r.rhs, f);
        }
        Expr::LogicalOp(l) => {
            visit_expr_pruned(&l.lhs, f);
            visit_expr_pruned(&l.rhs, f);
        }
        Expr::UnaryOp(u) => visit_expr_pruned(&u.expr, f),
        Expr::Borrow(b) => visit_expr_pruned(&b.expr, f),
        Expr::Dereference(d) => visit_expr_pruned(&d.expr, f),
        Expr::UnsafeBlock(b) => {
            visit_exprs_pruned(&b.stmts, f);
            if let Some(r) = &b.ret {
                visit_expr_pruned(r, f);
            }
        }
        Expr::ComptimeBlock(b) => {
            visit_exprs_pruned(&b.stmts, f);
            if let Some(r) = &b.ret {
                visit_expr_pruned(r, f);
            }
        }
        Expr::SpawnOn(b) => {
            visit_exprs_pruned(&b.stmts, f);
            if let Some(r) = &b.ret {
                visit_expr_pruned(r, f);
            }
        }
        Expr::TaskBlock(b) => {
            visit_exprs_pruned(&b.stmts, f);
            if let Some(r) = &b.ret {
                visit_expr_pruned(r, f);
            }
        }
        Expr::StructInit(s) => s.fields.iter().for_each(|(_, e)| visit_expr_pruned(e, f)),
        Expr::If(i) => {
            visit_expr_pruned(&i.cond, f);
            visit_exprs_pruned(&i.then_block, f);
            if let Some(b) = &i.else_block {
                visit_exprs_pruned(b, f);
            }
        }
        Expr::Range(r) => {
            visit_expr_pruned(&r.start, f);
            visit_expr_pruned(&r.end, f);
        }
        Expr::Match(m) => {
            visit_expr_pruned(&m.expr, f);
            m.arms
                .iter()
                .for_each(|arm| visit_exprs_pruned(&arm.body, f));
        }
        Expr::Grad(g) => all(&g.args, f),
        Expr::Vjp(v) => {
            all(&v.args, f);
            visit_expr_pruned(&v.cotangent, f);
        }
        Expr::Jvp(j) => {
            all(&j.args, f);
            visit_expr_pruned(&j.tangent, f);
        }
        Expr::VecMacro(v) => all(&v.elements, f),
        Expr::Closure(c) => visit_expr_pruned(&c.body, f),
        Expr::AsCast(c) => visit_expr_pruned(&c.expr, f),
        Expr::Print(p) => all(&p.args, f),
        Expr::Println(p) => all(&p.args, f),
        Expr::InlineMlir(m) => {
            m.inputs
                .iter()
                .for_each(|(_, e, _)| visit_expr_pruned(e, f));
            all(&m.clobbers, f);
        }
    }
}

fn visit_stmts_children_mut(stmts: &mut [Statement], child: &mut dyn FnMut(&mut Expr)) {
    for stmt in stmts {
        match stmt {
            Statement::LetDecl(l) => child(&mut l.expr),
            Statement::Return(r) => {
                if let Some(e) = &mut r.expr {
                    child(e);
                }
            }
            Statement::ExprStmt(e) => child(&mut e.expr),
            Statement::ForLoop(l) => {
                child(&mut l.iterable);
                l.invariants.iter_mut().for_each(&mut *child);
                visit_stmts_children_mut(&mut l.body, child);
            }
            Statement::Assign(a) => {
                child(&mut a.lhs);
                child(&mut a.rhs);
            }
            Statement::CompoundAssign(a) => {
                child(&mut a.lhs);
                child(&mut a.rhs);
            }
            Statement::Assert(a) => child(&mut a.expr),
            Statement::Loop(l) => {
                l.invariants.iter_mut().for_each(&mut *child);
                visit_stmts_children_mut(&mut l.body, child);
            }
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::MacroCall(_)
            | Statement::Drop(_)
            | Statement::Error(_) => {}
        }
    }
}

fn visit_expr_children_mut(e: &mut Expr, child: &mut dyn FnMut(&mut Expr)) {
    match e {
        Expr::Identifier(_)
        | Expr::Number(_)
        | Expr::StringLiteral(_)
        | Expr::TransferPredicate(_)
        | Expr::MemorySpace(_)
        | Expr::Topology(_)
        | Expr::MacroCall(_)
        | Expr::SizeOf(_) => {}
        Expr::EnumVariant(v) => {
            if let Some(payload) = &mut v.payload {
                payload.iter_mut().for_each(child);
            }
        }
        Expr::Transfer(t) => child(&mut t.expr),
        Expr::FunctionCall(c) => c.args.iter_mut().for_each(child),
        Expr::IndirectCall(c) => {
            child(&mut c.callee);
            c.args.iter_mut().for_each(child);
        }
        Expr::Array(a) => a.elements.iter_mut().for_each(child),
        Expr::MemberAccess(m) => child(&mut m.base),
        Expr::IndexAccess(i) => {
            child(&mut i.base);
            child(&mut i.index);
        }
        Expr::MethodCall(m) => {
            child(&mut m.base);
            m.args.iter_mut().for_each(child);
        }
        Expr::BinaryOp(b) => {
            child(&mut b.lhs);
            child(&mut b.rhs);
        }
        Expr::RelationalOp(r) => {
            child(&mut r.lhs);
            child(&mut r.rhs);
        }
        Expr::LogicalOp(l) => {
            child(&mut l.lhs);
            child(&mut l.rhs);
        }
        Expr::UnaryOp(u) => child(&mut u.expr),
        Expr::Borrow(b) => child(&mut b.expr),
        Expr::Dereference(d) => child(&mut d.expr),
        Expr::UnsafeBlock(b) => {
            visit_stmts_children_mut(&mut b.stmts, child);
            if let Some(r) = &mut b.ret {
                child(r);
            }
        }
        Expr::ComptimeBlock(b) => {
            visit_stmts_children_mut(&mut b.stmts, child);
            if let Some(r) = &mut b.ret {
                child(r);
            }
        }
        Expr::SpawnOn(b) => {
            visit_stmts_children_mut(&mut b.stmts, child);
            if let Some(r) = &mut b.ret {
                child(r);
            }
        }
        Expr::TaskBlock(b) => {
            visit_stmts_children_mut(&mut b.stmts, child);
            if let Some(r) = &mut b.ret {
                child(r);
            }
        }
        Expr::StructInit(s) => s.fields.iter_mut().for_each(|(_, e)| child(e)),
        Expr::If(i) => {
            child(&mut i.cond);
            visit_stmts_children_mut(&mut i.then_block, child);
            if let Some(b) = &mut i.else_block {
                visit_stmts_children_mut(b, child);
            }
        }
        Expr::Range(r) => {
            child(&mut r.start);
            child(&mut r.end);
        }
        Expr::Match(m) => {
            child(&mut m.expr);
            m.arms
                .iter_mut()
                .for_each(|arm| visit_stmts_children_mut(&mut arm.body, child));
        }
        Expr::Grad(g) => g.args.iter_mut().for_each(child),
        Expr::Vjp(v) => {
            v.args.iter_mut().for_each(&mut *child);
            child(&mut v.cotangent);
        }
        Expr::Jvp(j) => {
            j.args.iter_mut().for_each(&mut *child);
            child(&mut j.tangent);
        }
        Expr::VecMacro(v) => v.elements.iter_mut().for_each(child),
        Expr::Closure(c) => child(&mut c.body),
        Expr::AsCast(c) => child(&mut c.expr),
        Expr::Print(p) => p.args.iter_mut().for_each(child),
        Expr::Println(p) => p.args.iter_mut().for_each(child),
        Expr::InlineMlir(m) => {
            m.inputs.iter_mut().for_each(|(_, e, _)| child(e));
            m.clobbers.iter_mut().for_each(child);
        }
    }
}

/// Calls `f` on every expression in `stmts`, each one after the expressions inside it, so that
/// `f` can replace an expression. See [`visit_exprs`].
pub fn visit_exprs_mut(stmts: &mut [Statement], f: &mut dyn FnMut(&mut Expr)) {
    visit_stmts_children_mut(stmts, &mut |e| visit_expr_mut(e, f));
}

/// Calls `f` on every expression inside `e`, and then on `e`; see [`visit_exprs_mut`].
pub fn visit_expr_mut(e: &mut Expr, f: &mut dyn FnMut(&mut Expr)) {
    visit_expr_children_mut(e, &mut |c| visit_expr_mut(c, f));
    f(e);
}

/// Calls `f` on `e` and then on every expression inside it, skipping the expressions inside one
/// for which `f` returns false.
pub fn visit_expr_mut_pruned(e: &mut Expr, f: &mut dyn FnMut(&mut Expr) -> bool) {
    if !f(e) {
        return;
    }
    visit_expr_children_mut(e, &mut |c| visit_expr_mut_pruned(c, f));
}

impl Expr {
    pub fn span(&self) -> Span {
        delegate_expr!(self, span)
    }

    pub fn is_binary_operator(&self) -> bool {
        matches!(
            self,
            Expr::BinaryOp(_) | Expr::RelationalOp(_) | Expr::LogicalOp(_)
        )
    }

    pub fn get_binary_operands(&self) -> Option<(&Expr, &Expr)> {
        match self {
            Expr::BinaryOp(e) => Some((&e.lhs, &e.rhs)),
            Expr::RelationalOp(e) => Some((&e.lhs, &e.rhs)),
            Expr::LogicalOp(e) => Some((&e.lhs, &e.rhs)),
            _ => None,
        }
    }

    pub fn substitute(&self, mapping: &std::collections::HashMap<Symbol, Type>) -> Expr {
        if mapping.is_empty() {
            return self.clone();
        }
        match self {
            Expr::Transfer(e) => Expr::Transfer(TransferExpr {
                expr: Box::new(e.expr.substitute(mapping)),
                space: e.space.clone(),
                device: e.device.as_ref().map(|d| d.substitute(mapping)),
                cost: e.cost,
                lowering: e.lowering.clone(),
                is_async: e.is_async,
                shared: e.shared,
                read_only_source: e.read_only_source,
                source_borrowed_for_call: e.source_borrowed_for_call,
                // A copy for other type arguments is checked again and gets its own route.
                route_index: None,
                span: e.span,
            }),
            // Type substitution does not touch topologies; topology substitution is done
            // separately during monomorphization.
            Expr::TransferPredicate(e) => Expr::TransferPredicate(e.clone()),
            Expr::ComptimeBlock(e) => Expr::ComptimeBlock(ComptimeBlockExpr {
                stmts: e.stmts.iter().map(|s| s.substitute(mapping)).collect(),
                ret: e.ret.as_ref().map(|r| Box::new(r.substitute(mapping))),
                span: e.span,
            }),
            Expr::FunctionCall(e) => {
                let mut new_name = e.name.clone();
                if new_name.starts_with("Tensor_") {
                    let t_name = new_name.strip_prefix("Tensor_").unwrap();
                    if let Some(concrete_el) = mapping.get(t_name) {
                        new_name = format!("Tensor_{}", concrete_el).into();
                    }
                } else if new_name.contains('<') {
                    new_name = crate::syntax::substitute_type_name(&new_name, mapping).into();
                } else if let Some(ty) = new_name
                    .rsplit_once("::")
                    .and_then(|(owner, method)| Some((mapping.get(owner)?, method)))
                    .map(|(ty, method)| format!("{ty}::{method}"))
                {
                    // `T::default()`, `Self::Item::default()`: a static call on a type variable
                    // is a static call on what the variable stands for.
                    new_name = ty.into();
                }
                let substituted_type_args = e
                    .type_args
                    .as_ref()
                    .map(|tys| tys.iter().map(|ty| ty.substitute(mapping)).collect());
                Expr::FunctionCall(FunctionCallExpr {
                    owner_type_args: e
                        .owner_type_args
                        .as_ref()
                        .map(|args| args.iter().map(|ty| ty.substitute(mapping)).collect()),
                    name: new_name,
                    local: e.local,
                    type_args: substituted_type_args,
                    args: e.args.iter().map(|a| a.substitute(mapping)).collect(),
                    span: e.span,
                    by_the_compiler: e.by_the_compiler,
                })
            }
            Expr::IndirectCall(e) => Expr::IndirectCall(IndirectCallExpr {
                callee: Box::new(e.callee.substitute(mapping)),
                args: e.args.iter().map(|arg| arg.substitute(mapping)).collect(),
                target_func_ty: e.target_func_ty.clone(),
                span: e.span,
            }),
            Expr::Array(e) => Expr::Array(ArrayExpr {
                elements: e.elements.iter().map(|a| a.substitute(mapping)).collect(),
                span: e.span,
            }),
            Expr::MemberAccess(e) => Expr::MemberAccess(MemberAccessExpr {
                base: Box::new(e.base.substitute(mapping)),
                member: e.member.clone(),
                struct_ty: e.struct_ty.as_ref().map(|t| t.substitute(mapping)),
                span: e.span,
            }),
            Expr::IndexAccess(e) => Expr::IndexAccess(IndexAccessExpr {
                base: Box::new(e.base.substitute(mapping)),
                index: Box::new(e.index.substitute(mapping)),
                span: e.span,
            }),
            Expr::MethodCall(e) => {
                let substituted_type_args = e
                    .type_args
                    .as_ref()
                    .map(|tys| tys.iter().map(|ty| ty.substitute(mapping)).collect());
                Expr::MethodCall(MethodCallExpr {
                    base: Box::new(e.base.substitute(mapping)),
                    method_name: e.method_name.clone(),
                    type_args: substituted_type_args,
                    args: e.args.iter().map(|a| a.substitute(mapping)).collect(),
                    span: e.span,
                })
            }
            Expr::BinaryOp(e) => Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(e.lhs.substitute(mapping)),
                op: e.op.clone(),
                rhs: Box::new(e.rhs.substitute(mapping)),
                span: e.span,
                operand_ty: None,
            }),
            Expr::RelationalOp(e) => Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(e.lhs.substitute(mapping)),
                op: e.op.clone(),
                rhs: Box::new(e.rhs.substitute(mapping)),
                span: e.span,
                operand_ty: None,
            }),
            Expr::LogicalOp(e) => Expr::LogicalOp(LogicalOpExpr {
                lhs: Box::new(e.lhs.substitute(mapping)),
                op: e.op.clone(),
                rhs: Box::new(e.rhs.substitute(mapping)),
                span: e.span,
            }),
            Expr::UnaryOp(e) => Expr::UnaryOp(UnaryOpExpr {
                op: e.op.clone(),
                expr: Box::new(e.expr.substitute(mapping)),
                span: e.span,
            }),
            Expr::Borrow(e) => Expr::Borrow(BorrowExpr {
                expr: Box::new(e.expr.substitute(mapping)),
                is_mut: e.is_mut,
                span: e.span,
            }),
            Expr::Dereference(e) => Expr::Dereference(DereferenceExpr {
                expr: Box::new(e.expr.substitute(mapping)),
                ty: e.ty.as_ref().map(|t| t.substitute(mapping)),
                span: e.span,
            }),
            Expr::UnsafeBlock(e) => Expr::UnsafeBlock(UnsafeBlockExpr {
                stmts: e.stmts.iter().map(|s| s.substitute(mapping)).collect(),
                ret: e.ret.as_ref().map(|r| Box::new(r.substitute(mapping))),
                span: e.span,
                generated: e.generated,
                task: e.task,
                fails_as: e.fails_as.as_ref().map(|t| t.substitute(mapping)),
                cancels_on_err: e.cancels_on_err.as_ref().map(|t| t.substitute(mapping)),
                value_ty: e.value_ty.as_ref().map(|t| t.substitute(mapping)),
                closure_body: e.closure_body,
                takes: e.takes.clone(),
            }),
            Expr::StructInit(e) => Expr::StructInit(StructInitExpr {
                name: e.name.clone(),
                type_args: e.type_args.iter().map(|t| t.substitute(mapping)).collect(),
                fields: e
                    .fields
                    .iter()
                    .map(|(n, ex)| (n.clone(), ex.substitute(mapping)))
                    .collect(),
                type_id: e.type_id,
                made_by_the_compiler: e.made_by_the_compiler,
                span: e.span,
            }),
            Expr::AsCast(e) => Expr::AsCast(AsCastExpr {
                expr: Box::new(e.expr.substitute(mapping)),
                target_ty: e.target_ty.substitute(mapping),
                source_ty: e.source_ty.as_ref().map(|t| t.substitute(mapping)),
                span: e.span,
            }),
            Expr::If(e) => Expr::If(IfExpr {
                is_comptime: e.is_comptime,
                cond: Box::new(e.cond.substitute(mapping)),
                then_block: e.then_block.iter().map(|s| s.substitute(mapping)).collect(),
                else_block: e
                    .else_block
                    .as_ref()
                    .map(|b| b.iter().map(|s| s.substitute(mapping)).collect()),
                span: e.span,
            }),
            Expr::Range(e) => Expr::Range(RangeExpr {
                start: Box::new(e.start.substitute(mapping)),
                end: Box::new(e.end.substitute(mapping)),
                span: e.span,
            }),
            Expr::Match(e) => Expr::Match(MatchExpr {
                expr: Box::new(e.expr.substitute(mapping)),
                arms: e
                    .arms
                    .iter()
                    .map(|arm| MatchArm {
                        // The type arguments of a pattern stay as the program wrote them.
                        pattern: arm.pattern.clone(),
                        body: arm.body.iter().map(|s| s.substitute(mapping)).collect(),
                        span: arm.span,
                    })
                    .collect(),
                span: e.span,
                binds_references: e.binds_references,
            }),
            Expr::Grad(e) => Expr::Grad(GradExpr {
                target_fn: e.target_fn.clone(),
                args: e.args.iter().map(|a| a.substitute(mapping)).collect(),
                span: e.span,
            }),
            Expr::Vjp(e) => Expr::Vjp(VjpExpr {
                target_fn: e.target_fn.clone(),
                args: e.args.iter().map(|a| a.substitute(mapping)).collect(),
                cotangent: Box::new(e.cotangent.substitute(mapping)),
                span: e.span,
            }),
            Expr::Jvp(e) => Expr::Jvp(JvpExpr {
                target_fn: e.target_fn.clone(),
                args: e.args.iter().map(|a| a.substitute(mapping)).collect(),
                tangent: Box::new(e.tangent.substitute(mapping)),
                span: e.span,
            }),
            Expr::SpawnOn(e) => Expr::SpawnOn(SpawnOnExpr {
                // The device index is substituted too: `spawn on(NPU[R])` in a generic body must
                // become `NPU[5]` at `f<5>`, or dispatch silently falls back to device 0 (#284).
                top: e.top.substitute(mapping),
                stmts: e.stmts.iter().map(|s| s.substitute(mapping)).collect(),
                ret: e.ret.as_ref().map(|r| Box::new(r.substitute(mapping))),
                span: e.span,
                arrivals: e.arrivals.clone(),
                max_registers: e.max_registers,
                split: e.split.clone(),
                // A copy for other type arguments is checked again and gets its own record.
                region_index: None,
            }),
            Expr::TaskBlock(e) => Expr::TaskBlock(TaskBlockExpr {
                kind: e.kind,
                stmts: e.stmts.iter().map(|s| s.substitute(mapping)).collect(),
                ret: e.ret.as_ref().map(|r| Box::new(r.substitute(mapping))),
                span: e.span,
            }),
            Expr::Identifier(id) => {
                if let Some(mapped_ty) = mapping.get(&*id.name) {
                    if let Type::Generic(val_str, _) = mapped_ty {
                        if val_str.parse::<f64>().is_ok() {
                            return Expr::Number(syntax::NumberExpr {
                                written: None,
                                value: val_str.to_string().into(),
                                ty: None,
                                span: id.span,
                            });
                        } else {
                            return Expr::Identifier(syntax::IdentifierExpr {
                                local: None,
                                name: val_str.clone(),
                                span: id.span,
                            });
                        }
                    } else if let Type::Const(expr) = mapped_ty {
                        return (**expr).clone();
                    }
                }
                self.clone()
            }
            Expr::EnumVariant(e) => Expr::EnumVariant(EnumVariantExpr {
                enum_name: e.enum_name.clone(),
                type_args: e
                    .type_args
                    .as_ref()
                    .map(|args| args.iter().map(|ty| ty.substitute(mapping)).collect()),
                variant_name: e.variant_name.clone(),
                payload: e
                    .payload
                    .as_ref()
                    .map(|p| p.iter().map(|ex| ex.substitute(mapping)).collect()),
                span: e.span,
            }),
            Expr::VecMacro(e) => Expr::VecMacro(VecMacroExpr {
                elements: e.elements.iter().map(|ex| ex.substitute(mapping)).collect(),
                span: e.span,
            }),
            Expr::Closure(e) => Expr::Closure(ClosureExpr {
                param_locals: e.param_locals.clone(),
                params: e
                    .params
                    .iter()
                    .map(|(n, t)| (n.clone(), t.substitute(mapping)))
                    .collect(),
                body: Box::new(e.body.substitute(mapping)),
                captures: e
                    .captures
                    .iter()
                    .map(|(n, t)| (n.clone(), t.substitute(mapping)))
                    .collect(),
                ret_ty: e.ret_ty.as_ref().map(|t| t.substitute(mapping)),
                span: e.span,
            }),
            Expr::MacroCall(e) => Expr::MacroCall(MacroCallExpr {
                name: e.name.clone(),
                token_tree: e.token_tree.clone(),
                block_tree: e.block_tree.clone(),
                span: e.span,
                locals: e.locals.clone(),
            }),
            Expr::Print(e) => Expr::Print(PrintExpr {
                args: e.args.iter().map(|ex| ex.substitute(mapping)).collect(),
                span: e.span,
                to_stderr: e.to_stderr,
                precisions: e.precisions.clone(),
            }),
            Expr::Println(e) => Expr::Println(PrintlnExpr {
                args: e.args.iter().map(|ex| ex.substitute(mapping)).collect(),
                span: e.span,
                to_stderr: e.to_stderr,
                precisions: e.precisions.clone(),
            }),
            Expr::SizeOf(e) => Expr::SizeOf(SizeOfExpr {
                target_ty: e.target_ty.substitute(mapping),
                span: e.span,
            }),
            // An `mlir!` block is text, so its type parameters are substituted word by word.
            // The declared input types are the same text and take the same pass: leaving them
            // alone gave the generated wrapper a `memref<NxMxf32>` signature over a body that
            // had already become `2x2` (Vx#414).
            Expr::InlineMlir(e) => Expr::InlineMlir(InlineMlirExpr {
                inputs: e
                    .inputs
                    .iter()
                    .map(|(n, ex, t)| {
                        (
                            n.clone(),
                            ex.substitute(mapping),
                            substitute_words(t, mapping),
                        )
                    })
                    .collect(),
                clobbers: e.clobbers.iter().map(|ex| ex.substitute(mapping)).collect(),
                returns: e
                    .returns
                    .as_ref()
                    .map(|t| substitute_mlir_returns(t, mapping)),
                dialects: e.dialects.clone(),
                ensures: e.ensures.iter().map(|ex| ex.substitute(mapping)).collect(),
                threads: e.threads,
                block_str: substitute_words(&e.block_str, mapping),
                span: e.span,
            }),
            Expr::Topology(e) => Expr::Topology(TopologyExpr {
                top: e.top.substitute(mapping),
                span: e.span,
            }),
            Expr::Number(_) | Expr::StringLiteral(_) | Expr::MemorySpace(_) => self.clone(),
        }
    }
}
