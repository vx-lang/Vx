//===- flatten.rs - Vx Compiler ------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// HIR lowering (#197): the instruction-selection pass that flattens a
// type-checked function *body* from the tree AST into the worker's
// `local_hir_stream` (`Vec<HirInstruction>`), the flat bytecode Phase-7 codegen
// consumes. Distinct from `hir/lower_ast.rs`, which builds an arena *tree* HIR.
//
// SSA-by-position: the instruction at index `i` defines `Register(i)`; operands
// name earlier instructions by index; `type_idx` indexes `local_type_stream`.
//
//===----------------------------------------------------------------------===//
use crate::bytecode::{
    encode_field_index, TENSOR_DROP_FIELD, TENSOR_DROP_FLAG, TENSOR_DROP_PLACED_SHIFT,
};
use crate::bytecode::{
    EnumPayloadIndex, HirInstruction, Opcode, Register, TypeIdx, IMM_BLOCK_BOUND, IMM_BLOCK_INIT,
    IMM_BLOCK_STEP, IMM_PARALLEL_BOUND, IMM_PARALLEL_INIT, IMM_PARALLEL_STEP, IMM_THREAD_INIT,
    IMM_THREAD_STEP,
};
use crate::decline::{Decline, Lowered};
use crate::gid::TypeId;
use crate::hir::check::parallel::TwoLevelPlan;
use crate::layout::FieldTy;
use crate::registry::ImmutableGlobalRegistry;
use crate::session::LocalWorkerState;
use crate::symbol::Symbol;
use crate::syntax::scalar_of;
use crate::syntax::{
    BinaryOp, Dim, ElementType, Expr, Function, IdentifierExpr, LocalId, LocalInfo, LogicalOp,
    NumberExpr, RelationalOp, Statement, Type, UnaryOp,
};
use std::collections::{HashMap, HashSet};

/// The stable GID of a primitive scalar type: module 0 (builtin) + a content hash of the element
/// name. Single source of truth so a scalar has the *same* GID whether it appears in a signature
/// (`pipeline.rs`) or a lowered body — the flat type stream must agree on identity.
pub fn scalar_gid(elem: &ElementType) -> TypeId {
    let sym = crate::hash::DefPath::Named(&format!("$prim::{elem:?}")).compute_symbol_hash();
    TypeId::new(0, sym, 0, 0)
}

/// The stable GID of a tensor type: module 0 (builtin) + a content hash of its element type and
/// canonical shape, so `Tensor<f32,[2,4]>` and `Tensor<f32,[4,4]>` are distinct and a tensor has the
/// *same* identity in a signature (`pipeline.rs`) and a lowered body — the flat type stream must
/// agree on identity, exactly as for scalars.
pub fn tensor_gid(elem: &ElementType, shape: &[String]) -> TypeId {
    let sym = crate::hash::DefPath::Named(&format!("$tensor::{elem:?}::[{}]", shape.join(",")))
        .compute_symbol_hash();
    TypeId::new(0, sym, 0, 0)
}

/// The stable GID of a vector type (`<N x T>`): module 0 (builtin) + a content hash of the element
/// type and lane count, so `<4 x f32>` and `<8 x f32>` are distinct and a vector has the same
/// identity in a signature and a lowered body. `N` participates as an integer argument, which is
/// what makes the type a generic instantiation over `T` and `N` like any other.
pub fn vector_gid(elem: &ElementType, lanes: usize) -> TypeId {
    let sym =
        crate::hash::DefPath::Named(&format!("$vec::{elem:?}::{lanes}")).compute_symbol_hash();
    TypeId::new(0, sym, 0, 0)
}

/// The scalar element types that have a GID of their own.
const SCALAR_ELEMENTS: [ElementType; 24] = {
    use ElementType::*;
    [
        F16, F32, F64, BF16, F8E4M3, F8E5M2, F4E2M1, F8E8M0, I4, U4, I8, U8, I16, U16, I32, U32,
        I64, U64, I128, U128, I256, U256, USize, Bool,
    ]
};

/// A scalar or vector type that a GID stands for.
#[derive(Clone)]
enum BuiltinValueTy {
    Scalar(ElementType),
    Vector(ElementType, usize),
}

/// Each scalar GID and each vector GID, with the type it stands for. A GID is a hash, so this
/// table is the inverse of `scalar_gid` and `vector_gid`. The checker refuses a count of lanes
/// that is not a power of two, and the table holds the counts up to 1024.
static BUILTIN_VALUE_TYPES: std::sync::LazyLock<HashMap<TypeId, BuiltinValueTy>> =
    std::sync::LazyLock::new(|| {
        let mut types = HashMap::new();
        for elem in SCALAR_ELEMENTS {
            for lanes in (0..=10).map(|shift| 1usize << shift) {
                types.insert(
                    vector_gid(&elem, lanes),
                    BuiltinValueTy::Vector(elem.clone(), lanes),
                );
            }
            types.insert(scalar_gid(&elem), BuiltinValueTy::Scalar(elem));
        }
        types
    });

/// The element type of the scalar whose GID is `gid`, the inverse of `scalar_gid`.
pub fn scalar_of_gid(gid: TypeId) -> Option<ElementType> {
    match BUILTIN_VALUE_TYPES.get(&gid)? {
        BuiltinValueTy::Scalar(elem) => Some(elem.clone()),
        BuiltinValueTy::Vector(..) => None,
    }
}

/// The element type and the count of lanes of the vector whose GID is `gid`, the inverse of
/// `vector_gid`.
pub fn vector_of_gid(gid: TypeId) -> Option<(ElementType, usize)> {
    match BUILTIN_VALUE_TYPES.get(&gid)? {
        BuiltinValueTy::Vector(elem, lanes) => Some((elem.clone(), *lanes)),
        BuiltinValueTy::Scalar(_) => None,
    }
}

/// The stable GID of a raw pointer type (`!llvm.ptr`): module 0 (builtin) + a content hash of a fixed
/// name. Every pointer — a string value, a `*mut i8`/`*const u8` FFI argument or result — is the same
/// opaque `!llvm.ptr`, so one GID identifies them all (matching MLIR's opaque pointer model). Kept
/// distinct from any scalar/tensor GID so `elem_of_gid` never mistakes a pointer for a scalar. (#231)
pub fn ptr_gid() -> TypeId {
    let sym = crate::hash::DefPath::Named("$prim::ptr").compute_symbol_hash();
    TypeId::new(0, sym, 0, 0)
}

/// Set in the `imm` of a `CallIndirect` whose callee returns `void`. The low 32 bits are the
/// argument count.
pub const CALL_INDIRECT_VOID: u64 = 1 << 32;

/// Set in the `imm` of a `CallIndirect` whose callee returns a reference to a tensor: the
/// memref of that tensor, which the caller does not own.
pub const CALL_INDIRECT_REFERENCE: u64 = 1 << 33;

/// Bit `CALL_INDIRECT_OWNED + i` of the `imm` of a `CallIndirect` is set when the callee takes
/// its argument `i` by value, and so frees it.
pub const CALL_INDIRECT_OWNED: u32 = 34;

/// The stable GID of a concrete data-carrying enum (`Option<i32>`).
/// The hash includes the declaration ID, type arguments, and placement.
/// Signatures and bodies use the same ID for an instance.
/// Generated enum IDs use module 0, separate from registry structs.
/// Unsupported type-level expressions have no generated ID.
pub fn enum_instance_gid<'a>(
    base: impl Into<crate::layout::identity::AggregateBase<'a>>,
    args: &[Type],
    identities: &crate::layout::identity::AggregateIdentities,
) -> Option<TypeId> {
    let (_, base) = identities.resolve_base(base.into())?;
    let mangled = args
        .iter()
        .map(|ty| identities.type_key(ty))
        .collect::<Option<Vec<_>>>()?;
    let sym = crate::hash::DefPath::Named(&format!("$enum::{base:?}<{}>", mangled.join(",")))
        .compute_symbol_hash();
    Some(TypeId::new(0, sym, 0, 0))
}

/// The block a `comptime` `if` folded to. The checker evaluates the condition and empties the
/// branch that lost, so the survivor is the then-block when it still has statements, else the
/// else-block (or nothing). `None` for a run-time `if`.
fn comptime_survivor(e: &crate::syntax::IfExpr) -> Option<&[Statement]> {
    if !e.is_comptime {
        return None;
    }
    if !e.then_block.is_empty() {
        return Some(&e.then_block);
    }
    Some(e.else_block.as_deref().unwrap_or(&[]))
}

/// Whether the body of a `tasks` block has a `return`, `break` or `continue` that leaves it.
/// The checker puts a wait for the tasks before each one. A wait of a `tasks` block inside
/// this one also counts.
pub(crate) fn has_tasks_exit(stmts: &[Statement], ret: Option<&Expr>) -> bool {
    let mut found = false;
    let mut check = |e: &Expr| found |= crate::syntax::is_tasks_wait(e);

    crate::syntax::visit_exprs(stmts, &mut check);
    if let Some(expr) = ret {
        crate::syntax::visit_expr(expr, &mut check);
    }

    found
}

/// Whether an expression's value is a construction's slot: a struct or enum construction, or
/// an `unsafe`/`comptime` block whose trailing value is one.
fn construction_tail(e: &Expr) -> bool {
    match e {
        Expr::StructInit(_) | Expr::EnumVariant(_) => true,
        Expr::UnsafeBlock(u) => u.ret.as_deref().is_some_and(construction_tail),
        Expr::ComptimeBlock(c) => c.ret.as_deref().is_some_and(construction_tail),
        _ => false,
    }
}

/// Whether two extents agree: equal, or either a `?`, which agrees with anything.
/// One argument of a `print!`, lowered and not printed yet.
enum PrintPiece {
    Text(String),
    /// A float with this many decimals, from a `{:.N}`.
    Fixed(Val, u8),
    Value(Val),
    /// A NUL-terminated copy of a `String`, which the runtime made and printing frees.
    StringCopy(Val),
}

fn extents_agree(x: &str, y: &str) -> bool {
    x == y || x == DYN_DIM || y == DYN_DIM
}

/// An inline `mlir!` block as the emitter needs it: the named inputs with their declared MLIR
/// types, the body text, whether it yields nothing, and where it is in the source.
#[derive(Debug, Clone, PartialEq)]
pub struct InlineBlock {
    pub inputs: Vec<(String, String)>,
    pub body: String,
    pub void: bool,
    pub line: usize,
    pub column: usize,
    /// `threads : N`: every thread of the threadgroup runs the block, so the CPU cannot.
    pub threads: bool,
}

/// The stable per-instance GID of a monomorphized generic struct whose layout depends on its
/// arguments (`Array<f32, 10>`): module 0 + a content hash of the declaration ID and each argument's
/// identity. Numeric constants contribute their evaluated values, matching payload metadata.
pub fn struct_instance_gid<'a>(
    base: impl Into<crate::layout::identity::AggregateBase<'a>>,
    args: &[Type],
    identities: &crate::layout::identity::AggregateIdentities,
) -> Option<TypeId> {
    let (_, base) = identities.resolve_base(base.into())?;
    let keys = args
        .iter()
        .map(|ty| identities.type_key(ty))
        .collect::<Option<Vec<_>>>()?;
    let sym = crate::hash::DefPath::Named(&format!("$struct::{base:?}<{}>", keys.join(",")))
        .compute_symbol_hash();
    Some(TypeId::new(0, sym, 0, 0))
}

/// The GID of the `{ env, func }` layout of a closure value (`||->i32`).
pub fn closure_pair_gid() -> TypeId {
    let sym = crate::hash::DefPath::Named("$closure_pair").compute_symbol_hash();
    TypeId::new(0, sym, 0, 0)
}

/// The tensor GID of a `Type::Tensor`, or `None` if it is not a tensor, its element is generic, or a
/// dim is not a literal or a plain name (canonicalizing an arbitrary expression would not be stable).
pub fn tensor_gid_of(ty: &Type) -> Option<TypeId> {
    let (elem, shape) = tensor_elem_shape(ty)?;
    Some(tensor_gid(&elem, &shape))
}

/// The element type + canonical shape of a `Type::Tensor`, or `None` if it is unmodelled (generic
/// element, or a dim that isn't a literal/name). The shape is what the flat lowerer rank-reduces on
/// indexing.
fn tensor_elem_shape(ty: &Type) -> Option<(ElementType, Vec<String>)> {
    // At run time, a `Distinct` tensor is its tensor.
    let ty = match ty {
        Type::Distinct(inner) | Type::DisjointRanges(inner) => inner.as_ref(),
        ty => ty,
    };
    let Type::Tensor(elem, dims, _) = ty else {
        return None;
    };
    if matches!(elem, ElementType::Generic(_)) {
        return None;
    }
    let shape: Vec<String> = dims.iter().map(tensor_dim_string).collect::<Option<_>>()?;
    Some((elem.clone(), shape))
}

/// A dimension whose extent is a run-time value. Spelled the way MLIR spells it, and distinct from
/// every const-generic name, so a shape entry is either a literal, a name, or this.
pub(crate) const DYN_DIM: &str = "?";

/// Where a tensor value is flowing, so a shape mismatch there can say which position it was.
#[derive(Clone, Copy)]
enum ExtentSite {
    Argument,
    Return,
}

impl ExtentSite {
    fn rank_mismatch(self) -> &'static str {
        match self {
            ExtentSite::Argument => "a tensor argument whose rank differs from the parameter",
            ExtentSite::Return => "a returned tensor whose rank differs from the return type",
        }
    }

    fn extent_mismatch(self) -> &'static str {
        match self {
            ExtentSite::Argument => "a tensor argument whose extents differ from the parameter",
            ExtentSite::Return => "a returned tensor whose extents differ from the return type",
        }
    }
}

/// Does this call allocate a tensor?
///
/// Two spellings reach here: `Tensor<T>([d0, d1])`, which names the constructor and splits the
/// element and shape between the generic argument and the call arguments, and `Tensor<T, [d0,
/// d1]>::uninit()`, which writes the type. One predicate so the four sites that ask cannot drift.
pub(crate) fn is_tensor_alloc_call(fc: &crate::syntax::FunctionCallExpr) -> bool {
    matches!(
        fc.name.as_ref(),
        "Tensor" | "Tensor::new" | "Tensor::uninit" | "Tensor::fill"
    )
}

/// The placement a tensor allocation was written with, if any.
///
/// A placed region-local is BLOCK-SHARED storage rather than thread-private scratch, which is the
/// one thing the two-level walk needs to know about a `let`'s initializer.
pub(crate) fn tensor_alloc_placement(
    fc: &crate::syntax::FunctionCallExpr,
) -> Option<&crate::syntax::Placement> {
    fc.type_args.as_ref()?.first()?.placement()
}

/// Canonicalize a tensor dimension for the GID: a numeric literal by value, a const/generic name by
/// its name. Anything else declines (so the tensor stays unmodelled rather than hashing unstably).
fn tensor_dim_string(d: &Dim) -> Option<String> {
    match d {
        Dim::Static(Expr::Number(n)) => Some(n.value.as_ref().to_string()),
        Dim::Static(Expr::Identifier(id)) => Some(id.name.as_ref().to_string()),
        Dim::Static(_) => None,
        Dim::Dyn(_) => Some(DYN_DIM.to_string()),
    }
}

/// `type_idx` sentinel for *effect* instructions (`Store`/`Br`/`CondBr`/`BlockStart`) that produce
/// no result value and therefore have no result type.
const NO_TYPE: u32 = u32::MAX;

/// The `Expr` variant name, for the `VX_FLAT_DBG` decline survey (which construct is unsupported).
fn expr_kind(e: &Expr) -> &'static str {
    match e {
        Expr::MethodCall(_) => "MethodCall",
        Expr::Array(_) => "Array",
        Expr::Closure(_) => "Closure",
        Expr::Range(_) => "Range",
        Expr::SpawnOn(_) => "SpawnOn",
        Expr::ComptimeBlock(_) => "ComptimeBlock",
        Expr::TransferPredicate(_) => "TransferPredicate",
        Expr::LogicalOp(_) => "LogicalOp",
        Expr::Borrow(_) => "Borrow",
        Expr::Dereference(_) => "Dereference",
        Expr::Match(_) => "Match",
        Expr::If(_) => "If",
        Expr::IndirectCall(_) => "IndirectCall",
        Expr::VecMacro(_) => "VecMacro",
        Expr::MacroCall(_) => "MacroCall",
        Expr::EnumVariant(_) => "EnumVariant",
        Expr::Grad(_) => "Grad",
        Expr::Vjp(_) => "Vjp",
        Expr::Jvp(_) => "Jvp",
        Expr::StringLiteral(_) => "StringLiteral",
        Expr::MemorySpace(_) => "MemorySpace",
        Expr::Topology(_) => "Topology",
        Expr::Identifier(_) => "Identifier",
        Expr::Number(_) => "Number",
        Expr::Transfer(_) => "Transfer",
        Expr::FunctionCall(_) => "FunctionCall",
        Expr::MemberAccess(_) => "MemberAccess",
        Expr::IndexAccess(_) => "IndexAccess",
        Expr::BinaryOp(_) => "BinaryOp",
        Expr::RelationalOp(_) => "RelationalOp",
        Expr::UnaryOp(_) => "UnaryOp",
        Expr::UnsafeBlock(_) => "UnsafeBlock",
        Expr::TaskBlock(_) => "TaskBlock",
        Expr::StructInit(_) => "StructInit",
        Expr::AsCast(_) => "AsCast",
        Expr::Print(_) => "Print",
        Expr::Println(_) => "Println",
        Expr::SizeOf(_) => "SizeOf",
        Expr::InlineMlir(_) => "InlineMlir",
    }
}

/// The `Statement` variant name, for the `VX_FLAT_DBG` decline survey.
fn stmt_kind(s: &Statement) -> &'static str {
    match s {
        Statement::Loop(_) => "Loop",
        Statement::Assert(_) => "Assert",
        Statement::MacroCall(_) => "MacroCall",
        Statement::ExprStmt(_) => "ExprStmt",
        _ => "other-stmt",
    }
}

/// Stop recursive generic declarations whose type arguments continually grow.
const MAX_LAYOUT_RESOLUTION_DEPTH: usize = 128;

/// The declaration and normalized type arguments that identify a layout.
#[derive(Clone, Debug)]
struct ConcreteLayoutIdentity {
    declaration: TypeId,
    arguments: Vec<Type>,
}

impl ConcreteLayoutIdentity {
    fn semantically_eq(
        &self,
        other: &Self,
        identities: &crate::layout::identity::AggregateIdentities,
    ) -> bool {
        self.declaration == other.declaration
            && self.arguments.len() == other.arguments.len()
            && self
                .arguments
                .iter()
                .zip(&other.arguments)
                .all(|(left, right)| {
                    matches!((identities.type_key(left), identities.type_key(right)),
                    (Some(left), Some(right)) if left == right)
                })
    }
}

/// The type of a lowered value: a primitive scalar, or an aggregate nominal (struct/enum) named by
/// its GID. Aggregates size their `Alloca` from the frozen-registry layout (#199); scalar ops
/// (`Add`/`Cmp`/`Cast`) apply only to `Scalar`. This is what the flat *type stream* carries per
/// value instruction.
#[derive(Clone)]
enum LoweredTy {
    Scalar(ElementType),
    Aggregate(TypeId),
    /// A tensor by element type + canonical shape. Passed by reference (a memref descriptor), so it
    /// lives as an SSA value — never `Alloca`'d into a slot. The shape is carried (not just the GID)
    /// so indexing can rank-reduce it to a row/sub-view or the scalar element.
    Tensor {
        elem: ElementType,
        shape: Vec<String>,
    },
    /// A raw pointer (`!llvm.ptr`): a string value, or a `*const`/`*mut` FFI argument or result. All
    /// pointers share one opaque type (matching MLIR), so no element is carried. Stored in a slot via
    /// `llvm.alloca` in memory mode; a value otherwise. (#231/#235)
    Ptr,
    /// `<N x T>`, lowered to `vector<NxT>`. A register value: POD, no descriptor, no drop.
    Vector {
        elem: ElementType,
        lanes: usize,
    },
}

impl LoweredTy {
    /// The GID this type contributes to `local_type_stream`.
    fn gid(&self) -> TypeId {
        match self {
            LoweredTy::Scalar(e) => scalar_gid(e),
            LoweredTy::Aggregate(id) => *id,
            LoweredTy::Tensor { elem, shape } => tensor_gid(elem, shape),
            LoweredTy::Ptr => ptr_gid(),
            LoweredTy::Vector { elem, lanes } => vector_gid(elem, *lanes),
        }
    }
}

/// A lowered value: the SSA register holding it and its type.
#[derive(Clone)]
struct Val {
    reg: Register,
    ty: LoweredTy,
}

/// How an in-scope name is materialized.
#[derive(Clone)]
enum Binding {
    /// Straight-line SSA: the name aliases an existing value register (no control flow).
    Reg(Val),
    /// Memory model: the name is a stack slot (`Alloca`); reads emit `SlotLoad`, writes `Store`, so
    /// the value survives across basic blocks. `ty` is the slot's type.
    Slot { reg: Register, ty: LoweredTy },
    /// A non-escaping reference bound as a symbolic *place* (#275, §5): the reference names a location
    /// — the **place expression** that was borrowed — whose address is never materialized. A read of
    /// `*r` re-lowers `place` as a value (`Identifier(x)` reads the local directly, so `let r = &x;
    /// *r` needs no `alloca` — §5 Example A; `MemberAccess(p.x)` `FieldLoad`s the field — Example B/C);
    /// a write `*r = v` re-lowers `place` as an assignment target. `ty` is the pointee type. Created
    /// only when escape analysis proves the reference never needs a real address — an escaping borrow
    /// (call arg, return, struct field) instead materializes its base and binds a `Ptr`, as before.
    ///
    /// Storing the borrowed expression (rather than a base + interned projection list) keeps the
    /// variable-length path in the AST it already lives in and lets `*r` reuse the existing field
    /// read/store lowering wholesale (§5.5: a non-escaping place is pure lowerer data). The projection
    /// path §5.4's disjointness needs is recovered from `place` on demand.
    Place { place: Box<Expr> },
}

/// The launch shape of a `spawn` region: each size with its axis, from its `across` loops, and
/// whether it has `across` loops. `max_registers` is the register budget of `on(...)`, or 0.
struct RegionLaunch<'a> {
    shape: &'a [(u64, Val)],
    across: bool,
    max_registers: u64,
}

/// What the end of a block undoes.
enum Undo {
    /// A local that the block declares. Its binding and its type end with the block.
    Declared(LocalId),
    /// The local that a name found before the block declared another local of that name.
    Name(Symbol, Option<LocalId>),
    /// The binding of an outer local before the block replaced it.
    Binding(LocalId, Option<Binding>),
}

/// What an exit from a `tasks` block does after the block ends.
#[derive(Clone, Copy)]
enum TasksExitKind {
    Return,
    Break,
    Continue,
    /// The join of a task that failed leaves the block. The code after the block goes on.
    Leave,
}

/// A `tasks` block with a `return`, `break` or `continue` that leaves it. Such an exit writes
/// its number to `code` and leaves the region. After the region, the code reads `code` and
/// does what the exit does. It is 0 when the region ends at its end.
struct TasksExits {
    /// `spawn_depth` inside the block's region.
    spawn_depth: u32,
    /// `loop_stack.len()` at the block: a `break` of one of these loops leaves the block.
    loops: usize,
    /// An `i32` slot.
    code: Register,
    /// The slot for the value of a `return` in a function that returns one.
    ret: Option<Val>,
    /// The slot for the value of a block that can fail, with its type `Result<U, E>`.
    value: Option<(Register, Type)>,
    /// Each exit, in the order of their numbers, from 1.
    exits: Vec<TasksExitKind>,
}

/// A task body that a `return` or a `?` can leave. The exit gives the value of the task, which
/// the task stores before it ends.
#[derive(Clone)]
struct TaskBody {
    /// `spawn_depth` inside the task's region.
    spawn_depth: u32,
    /// Whether the region gives a value.
    want_value: bool,
    /// The `Result` type of a task that can fail. An exit with an `Err` cancels its block.
    fails: Option<Type>,
}

/// Lookups return `Some(None)` for untyped inner bindings so callers do not fall through to outer ones.
#[derive(Default)]
struct InferLocals {
    entries: Vec<InferLocal>,
}

/// A variable that a `let` or a pattern declares in the expression whose type is inferred.
struct InferLocal {
    name: Symbol,
    local: Option<LocalId>,
    lowered: Option<LoweredTy>,
    ast: Option<Type>,
}

impl InferLocals {
    fn mark(&self) -> usize {
        self.entries.len()
    }

    fn truncate(&mut self, mark: usize) {
        self.entries.truncate(mark);
    }

    fn push(
        &mut self,
        name: Symbol,
        local: Option<LocalId>,
        lowered: Option<LoweredTy>,
        ast: Option<Type>,
    ) {
        self.entries.push(InferLocal {
            name,
            local,
            lowered,
            ast,
        });
    }

    /// The variable that a use of `name` with the local `local` names. A use with a local finds
    /// that local. A use with no local finds the nearest variable of its name.
    fn find(&self, name: &Symbol, local: Option<LocalId>) -> Option<&InferLocal> {
        (self.entries.iter().rev()).find(|e| match local {
            Some(_) => e.local == local,
            None => &e.name == name,
        })
    }

    fn lookup_lowered(&self, name: &Symbol, local: Option<LocalId>) -> Option<Option<&LoweredTy>> {
        self.find(name, local).map(|e| e.lowered.as_ref())
    }

    fn lookup_ast(&self, name: &Symbol, local: Option<LocalId>) -> Option<Option<&Type>> {
        self.find(name, local).map(|e| e.ast.as_ref())
    }
}

/// Per-function lowering accumulator. Instructions and their result-type GIDs are built into local
/// buffers and only committed to the worker on full success, so a partial (aborted) lowering leaves
/// no trace.
struct Lowerer<'r> {
    code: Vec<HirInstruction>,
    types: Vec<TypeId>,
    scope: HashMap<LocalId, Binding>,
    /// The local that each name finds here. It is for a use that has no ID, and for a name that
    /// a call, a task or a type holds.
    names: HashMap<Symbol, LocalId>,
    /// The slots whose value cannot change, with that value: the slot of a local that is not
    /// `mut`, such as a parameter whose address is taken. A device region uses the value, because
    /// it cannot read a stack slot of the host.
    fixed_slots: HashMap<u32, Val>,
    /// The frozen nominal-type registry — the source of aggregate layouts (size/align/field offsets)
    /// used to size an aggregate's `Alloca` and select field indices.
    registry: &'r ImmutableGlobalRegistry,
    /// When set, named locals live in memory (`Alloca`/`Store`/`SlotLoad`) so values survive across
    /// basic blocks — chosen for functions with control flow (or an aggregate local, which must sit
    /// in a slot to be addressable), matching the AST codegen's `alloca`-backed locals. Straight-line
    /// scalar functions stay pure-SSA (bindings are `Reg`).
    memory: bool,
    /// Next basic-block id to hand out (0 is the entry block).
    next_block: u32,
    /// Enclosing loops: `(continue_target, break_target)` block ids. `continue` branches to the
    /// first (the header for `loop`, the increment latch for `for`), `break` to the second (exit).
    loop_stack: Vec<(u32, u32)>,
    /// The open `tasks` blocks that a `return`, `break` or `continue` leaves, innermost last.
    tasks_exits: Vec<TasksExits>,
    /// The open task bodies, innermost last.
    task_bodies: Vec<TaskBody>,
    /// For the next `lower_region`: a slot that the region's last value is stored into.
    region_tail_slot: Option<Register>,
    /// The `Result` type of the next task region, when its task can fail. An `Err` value at its
    /// end cancels its `tasks` block (F3).
    region_cancels_on_err: Option<Type>,
    /// The variables that the next task region moves or copies. The region starts with a
    /// `TaskTakes` for each one that is in a slot.
    region_takes: Vec<Symbol>,
    /// Tensor-type side table `GID -> (element, shape)`, recorded as tensor-typed values are emitted.
    /// Tensor GIDs are content hashes, so codegen recovers a tensor's memref shape from here rather
    /// than by inverting the GID (which is impossible). Committed onto the worker.
    tensor_types: Vec<(TypeId, ElementType, Vec<String>)>,
    /// String side table: the bytes for each `PrintStr` emitted, in emission order. A `PrintStr`'s
    /// `imm` indexes here; codegen emits an `llvm.mlir.global` per entry. Committed onto the worker.
    strings: Vec<String>,
    /// The concrete AST type of each in-scope name (params + `let` locals) — the flat-path analogue of
    /// the AST codegen's identifier→type env. It is the only source of a *pointer's pointee element
    /// type*, which the frozen `layouts` erase (a pointer field is `Opaque`): recovering `self.data`'s
    /// `*mut i32` for a `self.data[i]` index needs `self : &mut Vec<i32>`'s type substituted into the
    /// base struct's `data : *mut T` field. See `infer_ast_type` (#242).
    ast_types: HashMap<LocalId, Type>,
    /// The program's `impl Transfer` bodies, which a transfer site copies in.
    transfer_lowerings: std::sync::Arc<crate::session::TransferLowerings>,
    /// One frame for each block being lowered: what its end undoes.
    block_frames: Vec<Vec<Undo>>,
    /// The slots whose lifetime `start_lifetime` started. Only these get an end: a task writes
    /// into the slot of its `let` while the code goes on, so that slot gets neither.
    started_slots: std::collections::HashSet<u32>,
    /// How many drops lower their statements now (`PendingDrop::Call`).
    in_drop: u32,
    /// In a drop, one list for each statement that is being lowered: the slots of the structs and
    /// enums that the statement binds, such as the payload of an enum. Only the statement uses
    /// them, so they end with the `match` arm that binds them, or else with the statement. LLVM
    /// can then give the slots of the drops at each exit of a function one place.
    statement_slots: Vec<Vec<Register>>,
    /// The tensors that a `match` moved out of an enum's payload. Like a struct field, a payload
    /// holds only heap buffers, so the drop of such a tensor frees it.
    payload_tensors: std::collections::HashSet<u32>,
    /// Generated struct and enum layouts, transferred to the worker without discarding metadata.
    agg_layouts: Vec<crate::layout::GeneratedAggregateLayout>,
    /// Look up generated layouts by ID while keeping their insertion order in `agg_layouts`.
    agg_layout_indices: HashMap<TypeId, usize>,
    /// This function's inline `mlir!` blocks, handed to the worker as `local_inline_blocks`.
    inline_blocks: Vec<InlineBlock>,
    /// Complete worker-local aggregate layouts used for allocation and field access.
    /// Non-generic structs retain their nominal IDs. Generic instances use their concrete IDs.
    /// The emitter receives the corresponding records through `agg_layouts`.
    instance_layouts: HashMap<TypeId, crate::registry::TypeDefinition>,
    /// Structural identities of completed layouts, checked before cache reuse.
    completed_layout_identities: HashMap<TypeId, ConcreteLayoutIdentity>,
    /// Layout IDs and structural identities whose fields are currently being resolved.
    resolving_layouts: Vec<(TypeId, ConcreteLayoutIdentity)>,
    /// The function's lowered return type, for a `return <match>` whose arms `return` themselves:
    /// the match's fall-through merge block needs a terminator, so it returns a default (zero) value of
    /// this type — mirroring the AST codegen's default-return merge block (`Option::unwrap`). (#242)
    ret_ty: Option<LoweredTy>,
    /// The function's declared return type, as written.
    ret_decl_ty: Type,
    /// The function returns `void`. Its `return f(x);` (a closure body calling a void function)
    /// runs the call and returns nothing.
    ret_void: bool,
    /// Base locals whose address must be **materialized** — a borrow of them *escapes* (a call arg, a
    /// return, a struct field, or a reference local used as anything but `*r`). Such a local lives in an
    /// addressable `Slot` so `&x` has a real pointer to yield. This refines the old "any `&x` slots x"
    /// rule (§9): a `&x` that only feeds value reads `*r` does not materialize. Its base stays a
    /// register and the reference is a `Binding::Place` (§5 Example A). `RefUseScan` lists the uses
    /// of `*r` that escape. Computed by the escape pre-pass. (#230/#275)
    materialized: HashSet<LocalId>,
    /// Locals reassigned after their `let` (`x = ..`, `x += ..`). A *scalar* such local needs a memory
    /// slot to carry its new value across a block boundary — but **only when the function has control
    /// flow**; a straight-line reassignment stays a pure-SSA rebind. This is the per-local half of the
    /// step-2 refinement (§3.2): a non-mutated scalar keeps a register even under control flow, where
    /// the old function-global rule slotted *every* local. (#230)
    mutated: HashSet<LocalId>,
    /// Locals written through an index, `x[i] = ..`. For a vector, a lane write gives the local a
    /// new value, so a vector in this set needs a slot as a local in `mutated` does.
    index_written: HashSet<LocalId>,
    /// Whether the function has control flow (`if`/`loop`/`for`/`match`/logical op) — the precondition
    /// for the mutated-scalar slot rule above. Distinct from `memory` (which also turns on for an
    /// aggregate param / struct construction to drive the block model): a mutated scalar in a
    /// *straight-line* struct-constructing function does not need a slot. (#230)
    has_control_flow: bool,
    /// Ref-locals the escape analysis realized as symbolic places (§5): a `let r = &<lvalue>` in this
    /// set binds `r` to a `Binding::Place` over the borrowed lvalue rather than materializing an
    /// address. (#275)
    place_bindings: HashSet<LocalId>,
    /// Set while lowering a place-write `*r = v` (M2b-2): the borrowed place's `(root local, field
    /// path)`. The `FieldStore` the write lowers to reads this to tag itself as a place-write for
    /// alias-scope metadata; a direct `p.x = v` leaves it `None` and its store is untagged. (#275, §5.4)
    pending_place_write: Option<(LocalId, Vec<Symbol>)>,
    /// Armed by `lower_spawn` for exactly the one statement the checker's recorded split named: the next
    /// `lower_for` takes it and tags its induction-variable init and latch increment
    /// (`IMM_PARALLEL_INIT`/`IMM_PARALLEL_STEP`) so the device clone can grid-stride the loop (#251).
    stride_next_for: bool,
    /// How many `spawn` regions enclose the code being lowered.
    spawn_depth: u32,
    /// How many of those regions are not tasks or `tasks` blocks. Inside one, `panic` does not
    /// print: the region may run on a device.
    device_depth: u32,
    /// The `AffineFor` instructions of the open affine loops, outermost first.
    affine_open: Vec<usize>,
    /// The two-level plan `parallel_two_level` proved for the region being lowered, when it proved
    /// one (Vx#379): which `ForLoopStmt` is the block loop and which are thread loops, addressed by
    /// AST node identity (the AST does not move during lowering). `lower_for` consults it to pick
    /// block/thread stride tags; any loop not in the plan lowers serially.
    stride_plan: Option<TwoLevelPlan>,
    /// The region with `across` loops being lowered, when there is one (#252).
    across: AcrossState,
    /// Place-write field stores collected during lowering, as `(stream position, borrowed root, field
    /// path)`. Post-lowering these reduce to a numeric group/sibling table (`reduce_place_alias`) so
    /// codegen can attach `alias_scopes`/`noalias_scopes` — carrying the borrow checker's disjointness
    /// of simultaneously live `&mut o.field` borrows into the IR. (#275, §5.4)
    place_field_stores: Vec<(usize, LocalId, Vec<Symbol>)>,
    /// The `requires !overlaps(p, q, n)` clauses of the function whose `p`, `q` and `n` the body
    /// never changes.
    overlap_clauses: Vec<(LocalId, LocalId, LocalId)>,
    /// The `for i in 0..n` loops around the statement being lowered, as `(i, n)`, where `n` is the
    /// length of an `overlap_clauses` entry. An access `p[i]` in one is in the first `n` elements.
    range_loops: Vec<(LocalId, LocalId)>,
    /// Each pointer access in the first `n` elements of an `overlap_clauses` entry: its stream
    /// position, the clause, and whether it goes through the clause's second pointer. Codegen puts
    /// the two pointers' accesses in two alias scopes that do not alias each other.
    overlap_accesses: Vec<(usize, usize, bool)>,
    /// Drops marked `after_value` in the block being lowered, waiting for the statement they
    /// precede. Each holds the register the name had at the drop, which an assignment may rebind.
    queued_drops: Vec<PendingDrop>,
    /// The `queued_drops` of the statement being lowered: they run once its value is computed.
    value_drops: Vec<PendingDrop>,
    /// The fresh tensors the statement being lowered has made: each is
    /// dropped when the statement ends unless something took it.
    temps: Vec<Register>,
    /// Tensors passed by value to a call, which then owns them.
    moved_args: HashSet<u32>,
    /// The block depth at which each tensor local's register was bound, by register.
    tensor_depth: HashMap<u32, usize>,
}

/// The dispatch id of the device memory that the tensor a drop frees names, if any.
fn placed_id(d: &crate::syntax::DropStmt) -> Option<u32> {
    d.placement
        .as_ref()
        .map(|p| crate::arch::memory_space_dispatch_id(&p.space) as u32)
}

/// A tensor drop waiting for a value to be computed: the owner's register, and the name of its
/// moved flag, read when the drop runs.
#[derive(Clone)]
enum PendingDrop {
    /// A tensor to free: the owner itself, or (`field`) a tensor that a struct field or an enum
    /// payload held. The struct or the enum owned it.
    Tensor {
        reg: Register,
        flag: Option<IdentifierExpr>,
        field: bool,
        /// For a field: the dispatch id of the device memory its type names.
        placed: Option<u32>,
    },
    /// The statements that run a drop: a `Drop` impl's `drop`, with cancellation off around
    /// it, or a `match` on an enum whose arms hold more drops.
    Call { stmts: Vec<Statement> },
    /// The end of the lifetime of a struct's or enum's stack slot.
    LifetimeEnd { slot: Register },
}

impl<'r> Lowerer<'r> {
    fn new(registry: &'r ImmutableGlobalRegistry) -> Self {
        Self {
            code: Vec::new(),
            types: Vec::new(),
            scope: HashMap::new(),
            names: HashMap::new(),
            fixed_slots: HashMap::new(),
            registry,
            memory: false,
            next_block: 1,
            loop_stack: Vec::new(),
            tasks_exits: Vec::new(),
            task_bodies: Vec::new(),
            region_tail_slot: None,
            region_cancels_on_err: None,
            region_takes: Vec::new(),
            tensor_types: Vec::new(),
            strings: Vec::new(),
            ast_types: HashMap::new(),
            transfer_lowerings: std::sync::Arc::default(),
            block_frames: Vec::new(),
            started_slots: std::collections::HashSet::new(),
            in_drop: 0,
            statement_slots: Vec::new(),
            payload_tensors: std::collections::HashSet::new(),
            agg_layouts: Vec::new(),
            agg_layout_indices: HashMap::new(),
            inline_blocks: Vec::new(),
            instance_layouts: HashMap::new(),
            completed_layout_identities: HashMap::new(),
            resolving_layouts: Vec::new(),
            ret_ty: None,
            ret_decl_ty: Type::Unknown,
            ret_void: false,
            materialized: HashSet::new(),
            mutated: HashSet::new(),
            index_written: HashSet::new(),
            has_control_flow: false,
            place_bindings: HashSet::new(),
            pending_place_write: None,
            place_field_stores: Vec::new(),
            overlap_clauses: Vec::new(),
            range_loops: Vec::new(),
            overlap_accesses: Vec::new(),
            stride_next_for: false,
            spawn_depth: 0,
            device_depth: 0,
            affine_open: Vec::new(),
            stride_plan: None,
            across: AcrossState::default(),
            queued_drops: Vec::new(),
            value_drops: Vec::new(),
            temps: Vec::new(),
            moved_args: HashSet::new(),
            tensor_depth: HashMap::new(),
        }
    }

    /// Emit a *value* instruction defining a fresh SSA register (= its stream position) with result
    /// type `ty` (scalar or aggregate), pushing its GID onto the type stream.
    fn emit_typed(
        &mut self,
        opcode: Opcode,
        o1: Register,
        o2: Register,
        ty: LoweredTy,
        imm: u64,
    ) -> Val {
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(ty.gid());
        // Record tensor types in the side table so codegen can recover the memref shape by GID.
        if let LoweredTy::Tensor { elem, shape } = &ty {
            self.tensor_types
                .push((ty.gid(), elem.clone(), shape.clone()));
            if makes_a_fresh_tensor(opcode) {
                self.note_temp(Register(self.code.len() as u32));
            }
        }
        let reg = Register(self.code.len() as u32);
        self.code
            .push(HirInstruction::new(opcode, o1, o2, type_idx, imm));
        Val { reg, ty }
    }

    /// Convenience for the common scalar case: emit a value with a scalar result type.
    fn emit_value(
        &mut self,
        opcode: Opcode,
        o1: Register,
        o2: Register,
        ty: ElementType,
        imm: u64,
    ) -> Val {
        self.emit_typed(opcode, o1, o2, LoweredTy::Scalar(ty), imm)
    }

    /// Emit an `Alloca` slot for a value of type `ty`. `type_idx` is the slot's element/aggregate
    /// GID; for an aggregate `imm` carries its byte size from the registry layout (0 for a scalar,
    /// whose element type already implies its size). The result register is the slot handle.
    fn emit_alloca(&mut self, ty: LoweredTy) -> Val {
        let imm = match &ty {
            // A tensor is a reference (memref), not a stack value, so it is never `Alloca`'d — but
            // keep the match total; if one ever reaches here its size is left unencoded. A pointer
            // slot is a single `!llvm.ptr` cell, so its size is likewise implied by its type.
            LoweredTy::Scalar(_)
            | LoweredTy::Tensor { .. }
            | LoweredTy::Ptr
            | LoweredTy::Vector { .. } => 0,
            LoweredTy::Aggregate(id) => {
                self.layout_of(id).map(|d| d.size_bytes as u64).unwrap_or(0)
            }
        };
        self.emit_typed(Opcode::Alloca, Register(0), Register(0), ty, imm)
    }

    /// Whether `&x` needs the address of `local`.
    fn is_materialized(&self, local: LocalId) -> bool {
        self.materialized.contains(&local)
    }

    /// Emit the slot of `local`.
    fn emit_local_slot(&mut self, local: Option<LocalId>, ty: LoweredTy) -> Val {
        let materialized = local.is_some_and(|id| self.is_materialized(id));
        self.emit_slot_with_address(ty, materialized)
    }

    /// A materialized scalar or vector needs an `llvm.alloca` (a real `!llvm.ptr`) so `&x` yields a
    /// pointer, not a rank-0 `memref` (which cannot be `getelementptr`'d). `IMM_ADDRESS_TAKEN` on
    /// the `Alloca` tells codegen. Every other slot is an `emit_alloca`, so a never-borrowed scalar
    /// keeps the memref (`imm = 0`).
    fn emit_slot_with_address(&mut self, ty: LoweredTy, materialized: bool) -> Val {
        if materialized && matches!(ty, LoweredTy::Scalar(_) | LoweredTy::Vector { .. }) {
            return self.emit_typed(
                Opcode::Alloca,
                Register(0),
                Register(0),
                ty,
                crate::bytecode::IMM_ADDRESS_TAKEN,
            );
        }
        self.emit_alloca(ty)
    }

    /// The slot of a local struct or enum starts its lifetime, before the first store into it.
    /// The checker writes where it ends (`DropStmt::ends_lifetime`).
    fn start_lifetime(&mut self, slot: &Val) {
        if matches!(slot.ty, LoweredTy::Aggregate(_)) {
            self.emit_effect(Opcode::LifetimeStart, slot.reg, Register(0), 0);
            self.started_slots.insert(slot.reg.0);
        }
    }

    /// Emit an *effect* instruction (no result value): `type_idx` is the [`NO_TYPE`] sentinel.
    fn emit_effect(&mut self, opcode: Opcode, o1: Register, o2: Register, imm: u64) {
        self.code
            .push(HirInstruction::new(opcode, o1, o2, TypeIdx(NO_TYPE), imm));
    }

    fn new_block(&mut self) -> u32 {
        let b = self.next_block;
        self.next_block += 1;
        b
    }

    /// Whether the last emitted instruction is a block terminator — so we don't append a second one
    /// (e.g. a `Br` to the merge after a branch already `return`ed).
    fn block_terminated(&self) -> bool {
        matches!(
            self.code.last().map(|i| i.opcode),
            Some(Opcode::Ret | Opcode::Br | Opcode::CondBr | Opcode::RegionExit)
        )
    }

    /// Whether a `return` (`loop_exit` false), or a `break` or `continue` of the innermost
    /// loop (true), here leaves a `tasks` block.
    fn leaving_tasks(&self, loop_exit: bool) -> bool {
        self.tasks_exits.last().is_some_and(|t| {
            t.spawn_depth == self.spawn_depth && (!loop_exit || self.loop_stack.len() <= t.loops)
        })
    }

    /// Whether a `return` or a `?` here leaves a task.
    fn leaving_task(&self) -> bool {
        self.task_bodies
            .last()
            .is_some_and(|t| t.spawn_depth == self.spawn_depth)
    }

    /// `return v` or `return;` in a task: the task ends with the value.
    fn lower_task_return(&mut self, value: Option<&Expr>) -> Lowered<()> {
        let v = value.map(|e| self.lower_expr(e)).transpose()?;
        self.run_value_drops()?;
        self.drop_temps_here(v.as_ref().map(|v| v.reg));
        self.emit_task_exit(v, value)
    }

    /// Leave the innermost task with the value `v` of the expression `e`. A task with a handle
    /// and no result gives `false`, as its last value does.
    fn emit_task_exit(&mut self, v: Option<Val>, e: Option<&Expr>) -> Lowered<()> {
        let t = self
            .task_bodies
            .last()
            .cloned()
            .expect("an exit leaves an open task");
        if !t.want_value {
            self.emit_effect(Opcode::RegionExit, Register(0), Register(0), 0);
            return Ok(());
        }
        let v = match v {
            Some(v) => v,
            None => self.emit_value(
                Opcode::Const,
                Register(0),
                Register(0),
                ElementType::Bool,
                0,
            ),
        };
        if let (Some(ty), Some(e)) = (&t.fails, e) {
            self.cancel_on_err(ty, e, &v)?;
        }
        self.emit_typed(Opcode::RegionExit, v.reg, Register(0), v.ty.clone(), 0);
        Ok(())
    }

    /// Leave the innermost `tasks` block's region by the exit `kind`.
    fn emit_tasks_exit(&mut self, kind: TasksExitKind) {
        let t = self
            .tasks_exits
            .last_mut()
            .expect("an exit leaves an open tasks block");
        t.exits.push(kind);
        let (slot, number) = (t.code, t.exits.len() as u64);
        let number = self.emit_value(
            Opcode::Const,
            Register(0),
            Register(0),
            ElementType::I32,
            number,
        );
        self.emit_effect(Opcode::Store, slot, number.reg, 0);
        self.emit_effect(Opcode::RegionExit, Register(0), Register(0), 0);
    }

    /// The function returns `v`. In a `tasks` block, `v` waits in a slot until the block ends.
    fn emit_ret(&mut self, v: Option<Val>) -> Lowered<()> {
        if !self.leaving_tasks(false) {
            match v {
                Some(v) => {
                    self.emit_typed(Opcode::Ret, v.reg, Register(0), v.ty, 0);
                }
                None => self.emit_effect(Opcode::Ret, Register(0), Register(0), 0),
            }
            return Ok(());
        }
        let slot = self.tasks_exits.last().and_then(|t| t.ret.clone());
        match (v, slot) {
            (Some(v), Some(slot)) => self.emit_effect(Opcode::Store, slot.reg, v.reg, 0),
            (None, _) => {}
            (Some(_), None) => {
                return Err(Decline::Unsupported {
                    what: "a return of a value of this type from inside a tasks block",
                })
            }
        }
        self.emit_tasks_exit(TasksExitKind::Return);
        Ok(())
    }

    /// A `break` or `continue`: a branch to the loop's target, or an exit from a `tasks` block
    /// inside the loop.
    fn lower_loop_exit(&mut self, kind: TasksExitKind) -> Lowered<()> {
        if self.leaving_tasks(true) {
            self.emit_tasks_exit(kind);
            return Ok(());
        }
        let (cont, brk) = *self.loop_stack.last().ok_or(Decline::Unsupported {
            what: "a break or continue outside a loop",
        })?;
        let target = match kind {
            TasksExitKind::Break => brk,
            _ => cont,
        };
        self.emit_effect(Opcode::Br, Register(0), Register(0), target as u64);
        Ok(())
    }

    /// Bind a fresh local name to a value: an SSA alias in straight-line mode, or an `Alloca` slot
    /// (+ initializing `Store`) in memory mode.
    /// Emit a `Print` for a value: `type_idx` carries the value's type (scalar or tensor) so codegen
    /// routes to the right `vx_print_*` / `printMemref*` runtime helper.
    /// A number where a rank-0 tensor of its type is wanted, `want`, goes into a new one-element
    /// buffer, as in a `let`. A function returns it, or a call gives it to the function it calls.
    /// Any other value passes through.
    fn wrap_scalar_in_rank0(&mut self, v: Val, want: Option<&LoweredTy>) -> Lowered<Val> {
        let wrap = matches!(
            (want, &v.ty),
            (Some(LoweredTy::Tensor { elem, shape }), LoweredTy::Scalar(se))
                if shape.is_empty() && elem == se
        );
        if !wrap {
            return Ok(v);
        }
        let LoweredTy::Scalar(se) = v.ty.clone() else {
            return Ok(v);
        };
        let bytes = crate::hir::memory::element_bits(&se)
            .ok_or(Decline::TypeNotModelled {
                what: "a rank-0 tensor of this element",
            })?
            .div_ceil(8);
        let buf = self.emit_typed(
            Opcode::TensorAlloc,
            Register(0),
            Register(0),
            LoweredTy::Tensor {
                elem: se,
                shape: vec![],
            },
            bytes,
        );
        self.emit_effect(Opcode::TensorStore, buf.reg, v.reg, 0);
        Ok(buf)
    }

    /// A rank-0 tensor in scalar position reads as its element: `let t : Tensor<el, [?, ?]> = v`
    /// wraps a scalar, and arithmetic/comparisons operate on the value (Vx#396).
    fn read_rank0(&mut self, v: Val) -> Val {
        match &v.ty {
            LoweredTy::Tensor { elem, shape } if shape.is_empty() => {
                let e = elem.clone();
                self.emit_typed(
                    Opcode::TensorLoad,
                    v.reg,
                    Register(0),
                    LoweredTy::Scalar(e),
                    0,
                )
            }
            _ => v,
        }
    }

    /// Skip the cast that marks an unsigned tensor for the AST code generator, even inside
    /// a borrow. The flat code generator reads the element type from the tensor itself.
    fn print_operand(arg: &Expr) -> &Expr {
        let value = match arg {
            Expr::Borrow(b) => &*b.expr,
            _ => arg,
        };
        match value {
            Expr::AsCast(c) if c.target_ty.peel_tensor_element().is_some() => &c.expr,
            _ => arg,
        }
    }

    fn emit_print(&mut self, v: Val) -> Lowered<()> {
        // A rank-0 tensor prints its one value, as the legacy code generator prints it.
        let v = self.read_rank0(v);
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(v.ty.gid());
        if let LoweredTy::Tensor { elem, shape } = &v.ty {
            self.tensor_types
                .push((v.ty.gid(), elem.clone(), shape.clone()));
        }
        self.code.push(HirInstruction::new(
            Opcode::Print,
            v.reg,
            Register(0),
            type_idx,
            0,
        ));
        Ok(())
    }

    /// Emit a `PrintStr` for a string literal (no result): record the bytes in the string side table
    /// and carry that entry's index in `imm`. Codegen emits an `llvm.mlir.global` for the bytes and
    /// calls `@vx_print_str` — matching the AST path's string `print!` argument.
    fn emit_print_str(&mut self, s: &str) {
        let imm = self.strings.len() as u64;
        self.strings.push(s.to_string());
        self.emit_effect(Opcode::PrintStr, Register(0), Register(0), imm);
    }

    /// Emit a `PrintStream` (no result): the following prints go to standard error, or back to
    /// standard output.
    fn emit_print_stream(&mut self, to_stderr: bool) {
        self.emit_effect(
            Opcode::PrintStream,
            Register(0),
            Register(0),
            u64::from(to_stderr),
        );
    }

    /// Emit a `StringConst` for a string literal in *value* position: record the bytes in the string
    /// side table and carry that entry's index in `imm`. The result is an `!llvm.ptr` value (codegen
    /// emits the global + `addressof`), which a `let`/argument can carry — matching the AST path's
    /// `StringLiteralExpr`. (#231)
    fn emit_string_const(&mut self, s: &str) -> Val {
        let imm = self.strings.len() as u64;
        self.strings.push(s.to_string());
        self.emit_typed(
            Opcode::StringConst,
            Register(0),
            Register(0),
            LoweredTy::Ptr,
            imm,
        )
    }

    /// Lower a `print!` or a `println!`, and an `eprint!` or an `eprintln!` between two
    /// `PrintStream`s.
    fn lower_print(
        &mut self,
        args: &[Expr],
        precisions: &[Option<u8>],
        newline: bool,
        to_stderr: bool,
    ) -> Lowered<()> {
        if to_stderr {
            self.emit_print_stream(true);
        }
        // Every argument is evaluated, left to right, before anything is printed, so a call in
        // an argument that prints cannot split the line.
        let mut pieces = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let piece = self.lower_print_arg(arg)?;
            pieces.push(match (piece, precisions.get(i).copied().flatten()) {
                (PrintPiece::Value(v), Some(decimals)) => PrintPiece::Fixed(v, decimals),
                (piece, _) => piece,
            });
        }
        for piece in pieces {
            self.emit_print_piece(piece)?;
        }
        if newline {
            self.emit_print_str("\n");
        }
        if to_stderr {
            self.emit_print_stream(false);
        }
        Ok(())
    }

    /// Print what `lower_print_arg` made of one argument.
    fn emit_print_piece(&mut self, piece: PrintPiece) -> Lowered<()> {
        match piece {
            PrintPiece::Text(text) => self.emit_print_str(&text),
            PrintPiece::Value(v) => self.emit_print(v)?,
            // `imm` is the count of decimals plus 1, and 0 for a plain print.
            PrintPiece::Fixed(v, decimals) => {
                self.emit_print(v)?;
                if let Some(last) = self.code.last_mut() {
                    last.imm = u64::from(decimals) + 1;
                }
            }
            // A NUL-terminated copy of a `String`, freed once it is printed.
            PrintPiece::StringCopy(c) => {
                self.emit_print(c.clone())?;
                self.emit_runtime_call(
                    "vx_string_free_c_str",
                    &[c.reg],
                    LoweredTy::Scalar(ElementType::I32),
                )
                .ok_or(Decline::TypeNotModelled {
                    what: "a String print without std::string's runtime entry points in scope",
                })?;
            }
        }
        Ok(())
    }

    /// Lower one `print!`/`println!` argument to what is printed: a string literal is text, and
    /// any other argument is lowered as a value, which `emit_print` routes to the scalar or tensor
    /// `vx_print_*` helper by its type.
    fn lower_print_arg(&mut self, arg: &Expr) -> Lowered<PrintPiece> {
        if let Expr::StringLiteral(sl) = arg {
            return Ok(PrintPiece::Text(sl.value.to_string()));
        }
        // A `String` value prints its bytes: the runtime hands out a C copy of the handle in
        // the `ptr` field, `vx_print_str` prints it, and the copy is freed. The runtime's entry
        // points are the ones `std::string` declares, so a program that has not brought them
        // into scope declines.
        let is_string = self.infer_ast_type(arg).is_some_and(
            |t| matches!(deref_to_pointee(&t), Type::Struct(n, _) if n.as_ref() == "String"),
        );
        if is_string {
            let (base, gid) = self.lower_agg_base(arg)?;
            let access = self
                .layout_of(&gid)
                .and_then(|d| d.fields.iter().position(|f| f.name.as_ref() == "ptr"))
                .map(encode_field_index)
                .ok_or(Decline::TypeNotModelled {
                    what: "a String with no ptr field",
                })?;
            let handle =
                self.emit_typed(Opcode::FieldLoad, base, Register(0), LoweredTy::Ptr, access);
            let missing = Decline::TypeNotModelled {
                what: "a String print without std::string's runtime entry points in scope",
            };
            let c = self
                .emit_runtime_call("vx_string_as_c_str", &[handle.reg], LoweredTy::Ptr)
                .ok_or(missing)?;
            return Ok(PrintPiece::StringCopy(c));
        }
        Ok(PrintPiece::Value(
            self.lower_expr(Self::print_operand(arg))?,
        ))
    }

    /// A call to a runtime entry point the registry knows by name (an `extern` a stdlib module
    /// declares), the way `lower_call` emits one: the arguments as `Arg`s, the callee's GID in
    /// the type table. `None` when the name is not in scope.
    fn emit_runtime_call(&mut self, name: &str, args: &[Register], ret: LoweredTy) -> Option<Val> {
        let gid = self.registry.fn_sigs.get(name)?.gid;
        for &a in args {
            self.emit_effect(Opcode::Arg, a, Register(0), 0);
        }
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(gid);
        let reg = Register(self.code.len() as u32);
        self.code.push(HirInstruction::new(
            Opcode::Call,
            Register(0),
            Register(0),
            type_idx,
            args.len() as u64,
        ));
        Some(Val { reg, ty: ret })
    }

    /// Lower `body` as a block: a `let` in it hides an outer variable of the same name only
    /// until the block ends, as in Rust.
    fn scoped<T>(&mut self, body: impl FnOnce(&mut Self) -> Lowered<T>) -> Lowered<T> {
        let depth = self.open_block();
        let lowered = body(self);
        self.close_blocks_to(depth);
        lowered
    }

    /// Lower a block's last expression. The drops that wait for its value stay queued: a
    /// statement inside the expression, in an `if` for example, must not run them.
    fn lower_block_value(&mut self, e: &Expr) -> Lowered<Val> {
        let waiting = std::mem::take(&mut self.queued_drops);
        let lowered = self.lower_expr(e);
        self.queued_drops.extend(waiting);
        lowered
    }

    /// Lower a block's statements, with `scoped`'s rule for the names it declares.
    fn lower_block(&mut self, stmts: &[Statement]) -> Lowered<()> {
        self.scoped(|me| {
            if let Some(level) = me.across.level {
                let lane0 = me.across.lane0.clone();
                let lowered = me.lower_stretches(stmts, level);
                me.across.lane0 = lane0;
                lowered?;
            } else {
                for s in stmts {
                    me.lower_stmt(s)?;
                }
            }
            me.run_queued_drops()
        })
    }

    /// `Statement::Drop`: free the owner now, or once the next statement has its value.
    /// Whether the tensor local `name` came out of an enum payload.
    fn payload_binding(&self, id: &IdentifierExpr) -> bool {
        match self.binding_of(id) {
            Some(Binding::Reg(v)) => self.payload_tensors.contains(&v.reg.0),
            Some(Binding::Slot { reg, .. }) => self.payload_tensors.contains(&reg.0),
            _ => false,
        }
    }

    fn lower_drop(&mut self, d: &crate::syntax::DropStmt) -> Lowered<()> {
        let drop = if d.ends_lifetime {
            match self.binding_of_drop(d) {
                Some(Binding::Slot {
                    reg,
                    ty: LoweredTy::Aggregate(_),
                }) if self.started_slots.contains(&reg.0) => {
                    PendingDrop::LifetimeEnd { slot: *reg }
                }
                // With no start, the slot lives for the whole call.
                Some(Binding::Slot {
                    ty: LoweredTy::Aggregate(_),
                    ..
                }) => return Ok(()),
                // A payload-free enum is a number: in a register, or in a number's slot, which
                // gets no lifetime markers.
                Some(Binding::Reg(Val {
                    ty: LoweredTy::Scalar(_),
                    ..
                }))
                | Some(Binding::Slot {
                    ty: LoweredTy::Scalar(_),
                    ..
                }) => return Ok(()),
                _ => {
                    return Err(Decline::Unsupported {
                        what: "the end of the lifetime of a struct not held in a slot",
                    })
                }
            }
        } else if let Some(stmts) = d.call_statements() {
            PendingDrop::Call { stmts }
        } else if let Some(place) = d.expr.as_deref() {
            let v = self.lower_expr(place)?;
            if !matches!(v.ty, LoweredTy::Tensor { .. }) {
                return Err(Decline::Unsupported {
                    what: "a drop of a field that is not a tensor",
                });
            }
            PendingDrop::Tensor {
                reg: v.reg,
                flag: d.flag_use(),
                field: true,
                placed: placed_id(d),
            }
        } else {
            let (reg, from_payload) = match self.binding_of_drop(d).cloned() {
                Some(Binding::Reg(v)) if matches!(v.ty, LoweredTy::Tensor { .. }) => {
                    (v.reg, self.payload_tensors.contains(&v.reg.0))
                }
                Some(Binding::Slot { reg, ty }) if matches!(ty, LoweredTy::Tensor { .. }) => {
                    let from_payload = self.payload_tensors.contains(&reg.0);
                    let v = self.emit_typed(Opcode::SlotLoad, reg, Register(0), ty, 0);
                    (v.reg, from_payload)
                }
                // A rank-0 tensor that an operator gave is its one value, a number. It holds no
                // memory to free.
                Some(Binding::Reg(Val {
                    ty: LoweredTy::Scalar(_),
                    ..
                }))
                | Some(Binding::Slot {
                    ty: LoweredTy::Scalar(_),
                    ..
                }) => return Ok(()),
                _ => {
                    return Err(Decline::Unsupported {
                        what: "a drop of a tensor not held in a register",
                    })
                }
            };
            PendingDrop::Tensor {
                reg,
                flag: d.flag_use(),
                field: from_payload,
                placed: placed_id(d),
            }
        };
        if d.after_value {
            self.queued_drops.push(drop);
            Ok(())
        } else {
            self.emit_drop(drop)
        }
    }

    fn emit_drop(&mut self, d: PendingDrop) -> Lowered<()> {
        let (reg, flag, field, placed) = match d {
            PendingDrop::Tensor {
                reg,
                flag,
                field,
                placed,
                ..
            } => (reg, flag, field, placed),
            PendingDrop::LifetimeEnd { slot } => {
                self.emit_effect(Opcode::LifetimeEnd, slot, Register(0), 0);
                return Ok(());
            }
            PendingDrop::Call { stmts, .. } => {
                self.in_drop += 1;
                let lowered = stmts
                    .iter()
                    .try_for_each(|stmt| self.lower_stmt_inner(stmt));
                self.in_drop -= 1;
                return lowered;
            }
        };
        let field_bit = match (field, placed) {
            (true, Some(id)) => TENSOR_DROP_FIELD | (u64::from(id) << TENSOR_DROP_PLACED_SHIFT),
            (true, None) => TENSOR_DROP_FIELD,
            (false, _) => 0,
        };
        let Some(flag) = flag else {
            self.emit_effect(Opcode::TensorDrop, reg, Register(0), field_bit);
            return Ok(());
        };
        let moved = match self.binding_of(&flag).cloned() {
            Some(Binding::Reg(v)) => v.reg,
            Some(Binding::Slot { reg, ty }) => {
                self.emit_typed(Opcode::SlotLoad, reg, Register(0), ty, 0)
                    .reg
            }
            _ => {
                return Err(Decline::Unsupported {
                    what: "a drop flag the flat path does not track",
                })
            }
        };
        self.emit_effect(Opcode::TensorDrop, reg, moved, TENSOR_DROP_FLAG | field_bit);
        Ok(())
    }

    /// Run the drops waiting for the value of the statement being lowered. Called once the value
    /// is computed, and before a `return` leaves.
    fn run_value_drops(&mut self) -> Lowered<()> {
        for d in std::mem::take(&mut self.value_drops) {
            self.emit_drop(d)?;
        }
        Ok(())
    }

    /// End a `return` statement that gives `value`, if any. The returned expression can leave the
    /// function through an inner `return`, as a closure body or a `comptime` block can. The
    /// checker dropped each owner before that inner `return`, so the drops waiting for this outer
    /// `return` never run.
    fn finish_return(&mut self, value: Option<Val>) -> Lowered<()> {
        if self.block_terminated() {
            self.value_drops.clear();
            return Ok(());
        }
        self.run_value_drops()?;
        self.drop_temps_here(value.as_ref().map(|v| v.reg));
        self.emit_ret(value)
    }

    /// Run the drops waiting for a block's last expression, which is lowered without
    /// `lower_stmt`.
    fn run_queued_drops(&mut self) -> Lowered<()> {
        if self.block_terminated() {
            assert!(
                self.queued_drops.is_empty(),
                "a drop waits for a value after its block has ended"
            );
            return Ok(());
        }
        for d in std::mem::take(&mut self.queued_drops) {
            self.emit_drop(d)?;
        }
        Ok(())
    }

    /// Start a block, returning the depth to close it back to.
    fn open_block(&mut self) -> usize {
        self.block_frames.push(Vec::new());
        self.block_frames.len() - 1
    }

    /// End every block opened above `depth`. Its locals end, and the names and bindings that it
    /// changed come back.
    fn close_blocks_to(&mut self, depth: usize) {
        while self.block_frames.len() > depth {
            let frame = self.block_frames.pop().expect("a frame above depth");
            for undo in frame.into_iter().rev() {
                match undo {
                    Undo::Declared(local) => {
                        self.scope.remove(&local);
                        self.ast_types.remove(&local);
                    }
                    Undo::Name(name, Some(local)) => {
                        self.names.insert(name, local);
                    }
                    Undo::Name(name, None) => {
                        self.names.remove(&name);
                    }
                    Undo::Binding(local, Some(b)) => {
                        self.scope.insert(local, b);
                    }
                    Undo::Binding(local, None) => {
                        self.scope.remove(&local);
                    }
                }
            }
        }
    }

    /// Declares `local`, the binder of `name`, with its type. Call it after the value of a `let`
    /// is lowered: from here on, a use of `name` with no ID finds this local.
    fn declare(&mut self, name: &Symbol, local: Option<LocalId>, ty: Option<Type>) -> LocalId {
        let local = local.unwrap_or_else(|| panic!("the binder of `{name}` has no ID"));
        if let Some(frame) = self.block_frames.last_mut() {
            if !frame
                .iter()
                .any(|u| matches!(u, Undo::Name(n, _) if n == name))
            {
                frame.push(Undo::Name(name.clone(), self.names.get(name).copied()));
            }
            frame.push(Undo::Declared(local));
        }
        self.names.insert(name.clone(), local);
        match ty {
            Some(t) => self.ast_types.insert(local, t),
            None => self.ast_types.remove(&local),
        };
        local
    }

    /// Gives the outer local `local` the binding `b` until the block ends.
    fn rebind_in_block(&mut self, local: LocalId, b: Binding) {
        let before = self.scope.insert(local, b);
        if let Some(frame) = self.block_frames.last_mut() {
            frame.push(Undo::Binding(local, before));
        }
    }

    /// The local that the use `id` reads: its ID, or for a use with no ID, the local that its
    /// name finds here.
    fn local_of(&self, id: &IdentifierExpr) -> Option<LocalId> {
        id.local.or_else(|| self.names.get(&id.name).copied())
    }

    fn binding_of(&self, id: &IdentifierExpr) -> Option<&Binding> {
        self.scope.get(&self.local_of(id)?)
    }

    fn binding_named(&self, name: &Symbol) -> Option<&Binding> {
        self.scope.get(self.names.get(name)?)
    }

    /// What a drop frees. A drop can name a local that a later `let` hid.
    fn binding_of_drop(&self, d: &crate::syntax::DropStmt) -> Option<&Binding> {
        match d.local {
            Some(local) => self.scope.get(&local),
            None => self.binding_named(&d.name),
        }
    }

    fn ast_type_of(&self, id: &IdentifierExpr) -> Option<&Type> {
        self.ast_types.get(&self.local_of(id)?)
    }

    /// The type of the local that a call of a local calls.
    fn ast_type_of_call(&self, fc: &crate::syntax::FunctionCallExpr) -> Option<&Type> {
        self.ast_types.get(&fc.local?)
    }

    /// `starts_lifetime`: a struct's slot starts its lifetime here, for a `let` the checker ends.
    /// `may_change`: the local is a `let mut` or a `mut` parameter. The slot of any other local
    /// keeps the value that it starts with.
    fn bind_local(&mut self, local: LocalId, v: Val, starts_lifetime: bool, may_change: bool) {
        if matches!(v.ty, LoweredTy::Tensor { .. }) {
            self.tensor_depth.insert(v.reg.0, self.block_frames.len());
        }
        let materialized = self.is_materialized(local);
        // The per-local slot decision (§3.2 step 2 + §5 escape refinement):
        //   - an aggregate always needs a slot (its fields must be `getelementptr`'d, #215);
        //   - a scalar needs one only if its address is *materialized* (an escaping `&x`, #275) or it is
        //     reassigned in a control-flow function (the new value must cross a block boundary). A
        //     non-materialized, non-mutated scalar stays a dominating SSA register — and a scalar
        //     borrowed only into a non-escaping place is *not* materialized, so `let r = &x; *r` needs
        //     no slot at all (§5 Example A);
        //   - a *pointer* local gets the same per-local rule as a scalar (M3b, §11's remainder): a slot
        //     when it is *address-taken* (`&p` — a pointer-to-pointer, so `&p` has a real `!llvm.ptr`
        //     cell to hand out; this is how nested `&mut &mut T` materializes, #278) or reassigned in a
        //     control-flow function (the new pointer value must cross a block boundary). A non-reassigned,
        //     non-address-taken pointer — e.g. a materialized `&mut x` used as `*p` in a branch — stays a
        //     dominating SSA register, one fewer `alloca`;
        //   - a tensor local keeps the coarser function-global model.
        // Safety: a register only ever holds a *single-definition* local's value (the right one), and
        // any read outside that definition's dominance is rejected by the MLIR verifier — so the flat
        // path declines to the AST oracle rather than ever silently miscompiling.
        let needs_slot = match &v.ty {
            LoweredTy::Aggregate(_) => true,
            // Code that lane 0 alone runs keeps each name in a slot, which later code can read.
            LoweredTy::Scalar(_) | LoweredTy::Ptr => {
                materialized
                    || (self.has_control_flow && self.mutated.contains(&local))
                    || self.across.on_lane0
            }
            // A lane write `v[i] = x` gives a vector a new value, as `v = ..` does.
            LoweredTy::Vector { .. } => {
                let changes = self.mutated.contains(&local) || self.index_written.contains(&local);
                materialized || (self.has_control_flow && changes) || self.across.on_lane0
            }
            _ => self.memory,
        };
        if needs_slot {
            let slot = self.emit_slot_with_address(v.ty.clone(), materialized);
            if starts_lifetime {
                self.start_lifetime(&slot);
            } else if matches!(v.ty, LoweredTy::Aggregate(_)) && !self.statement_slots.is_empty() {
                self.emit_effect(Opcode::LifetimeStart, slot.reg, Register(0), 0);
                let slots = self.statement_slots.last_mut().expect("checked above");
                slots.push(slot.reg);
            }
            self.emit_effect(Opcode::Store, slot.reg, v.reg, 0);
            // A value that code of lane 0 alone made may not reach the code after it, so the slot
            // keeps it.
            let a_value = matches!(
                v.ty,
                LoweredTy::Scalar(_) | LoweredTy::Ptr | LoweredTy::Vector { .. }
            );
            if a_value && !may_change && !self.across.on_lane0 {
                self.fixed_slots.insert(slot.reg.0, v.clone());
            }
            self.scope.insert(
                local,
                Binding::Slot {
                    reg: slot.reg,
                    ty: v.ty,
                },
            );
        } else {
            self.scope.insert(local, Binding::Reg(v));
        }
    }

    /// Assign to an already-bound name: a `Store` to its slot (memory mode) or an SSA rebind
    /// (straight-line). `None` if the name is unbound.
    /// Whether giving the tensor local `name` a new value here would happen inside a branch or
    /// loop that its value was not bound in. A tensor local is one register, so the new value
    /// could not leave that block: the other paths would read the wrong tensor.
    fn tensor_reassigned_deeper(&self, local: LocalId) -> bool {
        match self.scope.get(&local) {
            Some(Binding::Reg(old)) if matches!(old.ty, LoweredTy::Tensor { .. }) => {
                let bound = self.tensor_depth.get(&old.reg.0).copied().unwrap_or(0);
                self.block_frames.len() > bound
            }
            _ => false,
        }
    }

    /// Whether the name under the indexes of `ix` is a tensor held in a slot.
    fn index_root_is_tensor_slot(&self, ix: &crate::syntax::expr::IndexAccessExpr) -> bool {
        let mut root = &*ix.base;
        while let Expr::IndexAccess(inner) = root {
            root = &*inner.base;
        }
        matches!(root, Expr::Identifier(id) if matches!(
            self.binding_of(id),
            Some(Binding::Slot { ty: LoweredTy::Tensor { .. }, .. })
        ))
    }

    /// Whether each index of the place `e` is a literal or a name that is never given a new value.
    fn indexes_cannot_change(&self, mut e: &Expr) -> bool {
        while let Expr::IndexAccess(ix) = e {
            let fixed = match &*ix.index {
                Expr::Number(_) => true,
                Expr::Identifier(id) => self
                    .local_of(id)
                    .is_none_or(|local| !self.mutated.contains(&local)),
                _ => false,
            };
            if !fixed {
                return false;
            }
            e = &ix.base;
        }
        true
    }

    fn assign_local(&mut self, local: LocalId, v: Val) -> Option<()> {
        match self.scope.get(&local)?.clone() {
            Binding::Slot { reg, .. } => {
                self.emit_effect(Opcode::Store, reg, v.reg, 0);
                Some(())
            }
            Binding::Reg(_) => {
                self.scope.insert(local, Binding::Reg(v));
                Some(())
            }
            // A place-bound reference reassigned by name (`r = ..`) is an escape the analysis routes to
            // materialization; if one reaches here, decline to the AST oracle. (#275)
            Binding::Place { .. } => None,
        }
    }

    /// A number literal of type `elem`. A constant holds 64 bits, so a wider value, such as an
    /// `i128` outside the range of `i64`, is built from 64-bit parts: `(high << 64) | low`.
    fn lower_number_literal(&mut self, text: &str, elem: &ElementType) -> Lowered<Val> {
        if let Some(imm) = encode_imm(text, elem) {
            return Ok(self.emit_value(Opcode::Const, Register(0), Register(0), elem.clone(), imm));
        }
        let unsigned = match elem.int_bits() {
            Some(128) => ElementType::U128,
            Some(256) => ElementType::U256,
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "a literal that does not encode",
                })
            }
        };
        let bits = unsigned.int_bits().expect("an integer type");
        let mut value: num_bigint::BigInt = text.parse().map_err(|_| Decline::TypeNotModelled {
            what: "a literal that does not encode",
        })?;
        // The checker refuses a literal that its type cannot hold.
        let two_to_bits = num_bigint::BigInt::from(1) << bits;
        let lowest: num_bigint::BigInt = -(&two_to_bits >> 1u32);
        assert!(
            lowest <= value && value < two_to_bits,
            "the literal {text} does not fit `{elem}`"
        );
        if value.sign() == num_bigint::Sign::Minus {
            value += two_to_bits;
        }
        // The parts, lowest first. An unsigned constant fills its upper bits with zeroes.
        let (_, parts) = value.to_u64_digits();
        let part = |i: usize| parts.get(i).copied().unwrap_or(0);
        let emit_part = |this: &mut Self, imm: u64| {
            this.emit_value(
                Opcode::Const,
                Register(0),
                Register(0),
                unsigned.clone(),
                imm,
            )
        };
        let count = (bits / 64) as usize;
        let mut result = emit_part(self, part(count - 1));
        for i in (0..count - 1).rev() {
            let shift = emit_part(self, 64);
            let low = emit_part(self, part(i));
            let high = self.emit_value(Opcode::Shl, result.reg, shift.reg, unsigned.clone(), 0);
            result = self.emit_value(Opcode::BitOr, high.reg, low.reg, unsigned.clone(), 0);
        }
        // A signed and an unsigned type of one width are the same MLIR type, so this cast writes
        // no code.
        Ok(self.emit_value(Opcode::Cast, result.reg, Register(0), elem.clone(), 0))
    }

    /// Lower an expression to the register holding its result (emitting instructions as needed).
    /// Returns `None` for anything outside the current subset — the caller then aborts.
    fn lower_expr(&mut self, e: &Expr) -> Lowered<Val> {
        match e {
            Expr::Number(n) => {
                let elem = number_elem(n).ok_or(Decline::TypeNotModelled {
                    what: "a numeric literal with no element type",
                })?;
                self.lower_number_literal(n.value.as_ref(), &elem)
            }
            // A name read: an SSA alias (no instruction) or a `SlotLoad` from its memory slot. A name
            // that isn't a local but names a registered function is a *function pointer* value (a bare
            // `square` passed to `apply_func`), lowered to a `FuncConst`. (#242)
            Expr::Identifier(id) => {
                // Boolean literals parse as the identifiers `true`/`false` (matching the AST codegen);
                // lower to a `bool` (i1) constant, `1` or `0`.
                if id.name.as_ref() == "true" || id.name.as_ref() == "false" {
                    let v = (id.name.as_ref() == "true") as u64;
                    return Ok(self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::Bool,
                        v,
                    ));
                }
                match self.binding_of(id).cloned() {
                    Some(Binding::Reg(v)) => Ok(v),
                    Some(Binding::Slot { reg, ty }) => {
                        Ok(self.emit_typed(Opcode::SlotLoad, reg, Register(0), ty, 0))
                    }
                    // Reading a place-bound reference *as a value* (`f(r)`, `return r`) is an escape —
                    // the analysis materializes those, so this arm is the safety-net decline. (#275)
                    Some(Binding::Place { .. }) => Err(Decline::TypeNotModelled {
                        what: "a place-bound reference in value position",
                    }),
                    None => {
                        if let Some((at, table)) = self.registry.const_table(&id.name) {
                            let ty = LoweredTy::Tensor {
                                elem: table.elem.clone(),
                                shape: vec![table.len.to_string()],
                            };
                            return Ok(self.emit_typed(
                                Opcode::ConstTable,
                                Register(0),
                                Register(0),
                                ty,
                                at as u64,
                            ));
                        }
                        self.lower_func_const(&id.name)
                            .ok_or(Decline::TypeNotModelled {
                                what: "a name that is neither a local nor a function",
                            })
                    }
                }
            }
            Expr::BinaryOp(b) => {
                // `h as f32` on a half tensor: the operator reads `h`, and the code generator
                // converts each element in its loop, so the cast makes no copy of `h`.
                let (lhs, lhs_widened) = crate::syntax::expr::binary_operand(&b.lhs, &b.op);
                let (rhs, rhs_widened) = crate::syntax::expr::binary_operand(&b.rhs, &b.op);
                let widened = lhs_widened || rhs_widened;
                let l = self.lower_expr(lhs)?;
                let l = self.read_rank0(l);
                let r = self.lower_expr(rhs)?;
                let r = self.read_rank0(r);
                let op = binop_opcode(&b.op).ok_or(Decline::Unsupported {
                    what: "this binary operator",
                })?;
                // Operands are type-checked *assignable* but not necessarily identical; the result
                // carries the left operand's type. When either operand is a tensor the op is
                // *elementwise* and the result is the tensor type (a scalar operand broadcasts) -- an
                // arith opcode with a tensor result type is the flat HIR's elementwise form, mirroring
                // `arith.mulf` on a vector in codegen. With a half tensor read for `h as f32`, the
                // result is f32, and codegen converts each half element as it reads it.
                let widen = |t: &LoweredTy| -> LoweredTy {
                    match t {
                        LoweredTy::Tensor { shape, .. } if widened => LoweredTy::Tensor {
                            elem: ElementType::F32,
                            shape: shape.clone(),
                        },
                        other => other.clone(),
                    }
                };
                // Matmul is not elementwise, so neither half of the rule above applies to it:
                // `[m, k] @ [k, n]` is `[m, n]`, not the left operand's shape, and a half matmul
                // accumulates in f32 but stores half, so its element type does not widen. Anything
                // but two rank-2 statically shaped operands declines -- the AST path sizes those
                // with a runtime `memref.dim`, and stays the oracle for them.
                let result_ty = if matches!(b.op, BinaryOp::MatMul) {
                    let (
                        LoweredTy::Tensor { elem, shape: ls },
                        LoweredTy::Tensor { shape: rs, .. },
                    ) = (&l.ty, &r.ty)
                    else {
                        return Err(Decline::TypeNotModelled {
                            what: "a matmul operand that is not a tensor",
                        });
                    };
                    // Rank 2 each, with inner extents that agree where both are static; a `?`
                    // agrees with anything, and the result carries one where an operand does.
                    if ls.len() != 2 || rs.len() != 2 || !extents_agree(&ls[1], &rs[0]) {
                        return Err(Decline::TypeNotModelled {
                            what: "a matmul whose operands are not two matrices with agreeing inner extents",
                        });
                    }
                    LoweredTy::Tensor {
                        elem: elem.clone(),
                        shape: vec![ls[0].clone(), rs[1].clone()],
                    }
                } else {
                    match (&l.ty, &r.ty) {
                        (LoweredTy::Tensor { .. }, _) => widen(&l.ty),
                        (_, LoweredTy::Tensor { .. }) => widen(&r.ty),
                        _ => l.ty.clone(),
                    }
                };
                // Two scalar operands already share a type: the checker types both to the same scalar
                // and rejects a genuine mismatch (no implicit conversion, #240), so no coercion here.
                Ok(self.emit_typed(op, l.reg, r.reg, result_ty, 0))
            }
            // A comparison yields a `bool`; the relation is carried in `imm`.
            Expr::RelationalOp(r) => {
                let l = self.lower_expr(&r.lhs)?;
                let l = self.read_rank0(l);
                let rhs = self.lower_expr(&r.rhs)?;
                let rhs = self.read_rank0(rhs);
                // Two vectors compare lane by lane, and give a vector of `bool`.
                if let LoweredTy::Vector { lanes, .. } = &l.ty {
                    let ty = LoweredTy::Vector {
                        elem: ElementType::Bool,
                        lanes: *lanes,
                    };
                    return Ok(self.emit_typed(Opcode::Cmp, l.reg, rhs.reg, ty, rel_code(&r.op)));
                }
                // Two tensors compare element by element, and give a tensor of `bool`.
                if let LoweredTy::Tensor { shape, .. } = &l.ty {
                    let ty = LoweredTy::Tensor {
                        elem: ElementType::Bool,
                        shape: shape.clone(),
                    };
                    return Ok(self.emit_typed(Opcode::Cmp, l.reg, rhs.reg, ty, rel_code(&r.op)));
                }
                // Both operands already share a type (the checker reconciles them and rejects a
                // genuine mismatch, #240), so `Cmp` compares them directly.
                Ok(self.emit_value(
                    Opcode::Cmp,
                    l.reg,
                    rhs.reg,
                    ElementType::Bool,
                    rel_code(&r.op),
                ))
            }
            Expr::UnaryOp(u) => {
                let v = self.lower_expr(&u.expr)?;
                let v = self.read_rank0(v);
                let op = match u.op {
                    UnaryOp::Neg => Opcode::Neg,
                    UnaryOp::Not => Opcode::Not,
                    UnaryOp::Try => unreachable!("the checker turns `?` into a match"),
                };
                Ok(self.emit_typed(op, v.reg, Register(0), v.ty, 0))
            }
            // A scalar `as` cast: the result carries the (scalar) target type.
            Expr::AsCast(c) => {
                // `c as ||->i32`: the closure becomes the pair `{ env, func }`.
                if matches!(c.target_ty, Type::Closure(..)) {
                    let pair = self.closure_pair_layout();
                    return self.closure_value(&c.expr, pair);
                }
                let v = self.lower_expr(&c.expr)?;
                // An integer cast to a pointer (`0 as *mut T`, the null-pointer idiom): the
                // result is a bare `!llvm.ptr` value, spelled with the pointer GID so codegen
                // emits `llvm.inttoptr` -- the same op the AST path uses. Only integer sources:
                // inttoptr of a float is not valid IR on either path.
                if matches!(c.target_ty, Type::Pointer(..)) {
                    // `&mut x as *mut T`, or `*const T` to `*mut T`: the value already is the address.
                    if matches!(v.ty, LoweredTy::Ptr) {
                        return Ok(v);
                    }
                    if let LoweredTy::Scalar(src) = &v.ty {
                        if !src.is_float() {
                            return Ok(self.emit_typed(
                                Opcode::Cast,
                                v.reg,
                                Register(0),
                                LoweredTy::Ptr,
                                0,
                            ));
                        }
                    }
                    return Err(Decline::TypeNotModelled {
                        what: "a pointer cast from something that is not an integer",
                    });
                }
                let target = scalar_of(&c.target_ty).ok_or(Decline::TypeNotModelled {
                    what: "a cast to a non-scalar",
                })?;
                // `t as f32` on a tensor in memory: a new tensor of the same shape.
                if let LoweredTy::Tensor { shape, .. } = &v.ty {
                    let ty = LoweredTy::Tensor {
                        elem: target,
                        shape: shape.clone(),
                    };
                    return Ok(self.emit_typed(Opcode::TensorCast, v.reg, Register(0), ty, 0));
                }
                // `v as f32` on a vector: a vector of the same count of lanes.
                if let LoweredTy::Vector { lanes, .. } = &v.ty {
                    let ty = LoweredTy::Vector {
                        elem: target,
                        lanes: *lanes,
                    };
                    return Ok(self.emit_typed(Opcode::Cast, v.reg, Register(0), ty, 0));
                }
                Ok(self.emit_value(Opcode::Cast, v.reg, Register(0), target, 0))
            }
            // A struct field read `base.member`. `base` is either a local aggregate slot (`p.x`,
            // #215) or a pointer to an aggregate (`self.len`/`self.data` where `self : &mut Vec`,
            // #242) — `lower_agg_base` resolves both to the `!llvm.ptr` addressing the struct plus its
            // layout GID. The field's index and type come from the registry layout: a scalar field
            // yields its element, a pointer field (`Vec`'s `data`) an opaque `!llvm.ptr`, and a by-value
            // nested-aggregate field (`VecMap`'s `f : Closure1`) the whole `!llvm.struct` value (#242).
            Expr::MemberAccess(m) => {
                let (base_reg, gid) = self.lower_agg_base(&m.base)?;
                let v = self.load_field(base_reg, &gid, m.member.as_ref())?;
                if self.closure_moves_field(&m.base, &gid, m.member.as_ref()) {
                    self.code[v.reg.0 as usize].imm |= crate::bytecode::FIELD_TAKEN_FLAG;
                }
                Ok(v)
            }
            // Indexing `base[index]`. A *tensor* base rank-reduces along its outermost dimension (a
            // remaining shape yields a row/sub-view tensor, an empty one the scalar element; chained
            // `q[i][j]` recurses). A *raw-pointer* base (`self.data[i]` where `self.data : *mut T`)
            // GEP-loads the pointee element — the element type recovered from the base's AST type,
            // since the layout erases a pointer's pointee (#242).
            Expr::IndexAccess(ix) => {
                // `t.extent(k)`, which the checker rewrote to this indexed-member form: the
                // runtime extent of dimension k -- one construct, as on the AST path.
                if let Expr::MemberAccess(ma) = &*ix.base {
                    if ma.member.as_ref() == "$extent" {
                        let t = self.lower_expr(&ma.base)?;
                        if matches!(t.ty, LoweredTy::Tensor { .. }) {
                            let k = self.lower_expr(&ix.index)?;
                            return Ok(self.emit_value(
                                Opcode::TensorDim,
                                t.reg,
                                k.reg,
                                ElementType::I32,
                                0,
                            ));
                        }
                        return Err(Decline::TypeNotModelled {
                            what: "a shape query on something that is not a tensor",
                        });
                    }
                }
                let base = self.lower_expr(&ix.base)?;
                match &base.ty {
                    LoweredTy::Tensor { elem, shape } => {
                        let (elem, shape) = (elem.clone(), shape.clone());
                        if shape.is_empty() {
                            return Err(Decline::TypeNotModelled {
                                what: "an index of a rank-0 value",
                            }); // cannot index a rank-0 value
                        }

                        if let Expr::Range(range) = &*ix.index {
                            return self.lower_tensor_range(base.reg, elem, shape, range);
                        }

                        let index = self.lower_expr(&ix.index)?;
                        if !matches!(index.ty, LoweredTy::Scalar(_)) {
                            return Err(Decline::TypeNotModelled {
                                what: "an index that is not a scalar",
                            }); // index must be a scalar
                        }
                        let reduced: Vec<String> = shape[1..].to_vec();
                        // docs/lane_reductions.md: a read of an element of this lane alone.
                        let (result_ty, imm) = if reduced.is_empty() {
                            (LoweredTy::Scalar(elem), self.lane_own(ix))
                        } else {
                            let ty = LoweredTy::Tensor {
                                elem,
                                shape: reduced,
                            };
                            (ty, 0)
                        };
                        Ok(self.emit_typed(
                            Opcode::TensorIndex,
                            base.reg,
                            index.reg,
                            result_ty,
                            imm,
                        ))
                    }
                    LoweredTy::Ptr => {
                        let elem = self
                            .pointer_elem_synth(&self.infer_ast_type(&ix.base).ok_or(
                                Decline::TypeNotModelled {
                                    what: "an index base whose type cannot be inferred",
                                },
                            )?)
                            .ok_or(Decline::TypeNotModelled {
                                what: "an index whose element type is not modelled",
                            })?;
                        let index = self.lower_expr(&ix.index)?;
                        if !matches!(index.ty, LoweredTy::Scalar(_)) {
                            return Err(Decline::TypeNotModelled {
                                what: "an index that is not a scalar",
                            }); // index must be a scalar
                        }
                        if let Some((clause, second)) = self.overlap_access(ix) {
                            self.overlap_accesses
                                .push((self.code.len(), clause, second));
                        }
                        Ok(self.emit_typed(Opcode::PtrIndex, base.reg, index.reg, elem, 0))
                    }
                    // A lane of a vector, `v[2]`: the checker made sure that the index is a
                    // constant below the lane count. The emitter reads it with `vector.extract`.
                    LoweredTy::Vector { elem, .. } => {
                        let index = self.lower_expr(&ix.index)?;
                        if !matches!(index.ty, LoweredTy::Scalar(_)) {
                            return Err(Decline::TypeNotModelled {
                                what: "an index that is not a scalar",
                            });
                        }
                        Ok(self.emit_typed(
                            Opcode::TensorIndex,
                            base.reg,
                            index.reg,
                            LoweredTy::Scalar(elem.clone()),
                            0,
                        ))
                    }
                    _ => Err(Decline::TypeNotModelled {
                        what: "a member access the flat path has no layout for",
                    }),
                }
            }
            // `transfer(src, Memory::X)`: re-home a tensor into another memory space. The result has
            // the same element + shape, so the destination is sized to hold the source ("enough
            // storage on the receiving side").
            Expr::Transfer(t) => {
                let body = match &t.lowering {
                    Some(key) => Some(self.transfer_body(key)?),
                    None => None,
                };
                let src = self.lower_expr(&t.expr)?;
                // A scalar transfers too: the op is an identity at lowering, and the result
                // restates the operand's type.
                let result_ty = match &src.ty {
                    LoweredTy::Tensor { elem, shape } => LoweredTy::Tensor {
                        elem: elem.clone(),
                        shape: shape.clone(),
                    },
                    LoweredTy::Scalar(e) => LoweredTy::Scalar(e.clone()),
                    _ => {
                        return Err(Decline::TypeNotModelled {
                            what: "a transfer of something that is not a tensor or a scalar",
                        })
                    }
                };
                let mem_id = crate::arch::memory_space_dispatch_id(&t.space) as u32 as u64;
                // Where the value is now, which its type says.
                let source = self.infer_ast_type(&t.expr).map_or(0, |ty| {
                    crate::arch::source_topology_id(&ty, |p| p.space.clone()) as u32
                });
                let shared = if t.shared {
                    crate::bytecode::TRANSFER_SHARED
                } else {
                    0
                };
                let imm = mem_id | ((source as u64) << 32) | shared;
                let mut flag = if body.is_some() {
                    crate::bytecode::TRANSFER_USER_LOWERED
                } else {
                    0
                };
                if t.is_async {
                    flag |= crate::bytecode::TRANSFER_ASYNC;
                }
                if t.read_only_source {
                    flag |= crate::bytecode::TRANSFER_READ_ONLY_SOURCE;
                }
                if t.source_borrowed_for_call {
                    flag |= crate::bytecode::TRANSFER_SOURCE_BORROWED_FOR_CALL;
                }
                let flag = Register(flag);
                let placed = self.emit_typed(Opcode::Transfer, src.reg, flag, result_ty, imm);
                if let Some(body) = body {
                    self.inline_transfer_body(&body, src.clone(), placed.clone())?;
                }
                Ok(placed)
            }
            // `Tensor<T>([..])` allocates a buffer. Any other name is an ordinary function call.
            Expr::FunctionCall(fc) if fc.name.as_ref() == crate::syntax::TASK_JOIN => {
                let v = self.lower_expr(&fc.args[0])?;
                self.emit_effect(Opcode::TaskJoin, v.reg, Register(0), 0);
                Ok(v)
            }
            Expr::IndirectCall(ic) => self.lower_indirect_call_expr(ic),
            Expr::FunctionCall(fc) => {
                if is_tensor_alloc_call(fc) {
                    return self.lower_tensor_alloc(fc).ok_or(Decline::TypeNotModelled {
                        what: "a tensor allocation the flat path does not model",
                    });
                }
                if let Some((elem, lanes, arg)) = crate::syntax::expr::builtin_splat_call(
                    fc,
                    self.registry.fn_sigs.contains_key("splat"),
                ) {
                    let x = self.lower_expr(arg)?;
                    if !matches!(x.ty, LoweredTy::Scalar(_)) {
                        return Err(Decline::TypeNotModelled {
                            what: "a splat of a value that is not a scalar",
                        });
                    }
                    return Ok(self.emit_typed(
                        Opcode::VectorSplat,
                        x.reg,
                        Register(0),
                        LoweredTy::Vector {
                            elem: elem.clone(),
                            lanes,
                        },
                        lanes as u64,
                    ));
                }
                // The `raw::` primitives of a user transfer lowering. The checker allows them
                // only in such a body.
                if let Some(prim) = fc.name.as_ref().strip_prefix("raw::") {
                    return self.lower_raw_primitive(prim, &fc.args);
                }
                // `tensor_view_1d(ptr, len)` and `tensor_view_2d(ptr, rows, cols)`: a view over
                // memory the caller owns.
                if let Some(rank) = crate::syntax::expr::tensor_view_rank(&fc.name) {
                    if fc.args.len() == rank + 1 {
                        return self.lower_tensor_view(fc, rank);
                    }
                }
                // `barrier()` (Vx#379): an effect, not a call -- there is no callee anywhere.
                // The checker typed it i32, so hand back a constant for the value position
                // nobody should be using it in.
                if let Some(routine) = crate::hir::check::lanes::lane_routine(&fc.name) {
                    let args: Vec<&Expr> = fc.args.iter().collect();
                    return match self.lower_lane_call(routine, &args)? {
                        Some(v) => Ok(v),
                        // The value of a routine with no value, which nothing reads.
                        None => Ok(self.emit_value(
                            Opcode::Const,
                            Register(0),
                            Register(0),
                            ElementType::I32,
                            0,
                        )),
                    };
                }
                // Around the call of a `Drop` impl's `drop` (F6, F6a): an effect on the
                // runtime, with the time limit of the drop in nanoseconds.
                if fc.name.as_ref() == crate::syntax::stmt::CANCEL_OFF
                    || fc.name.as_ref() == crate::syntax::stmt::CANCEL_ON
                {
                    let limit = match fc.args.first() {
                        Some(limit) => self.lower_expr(limit)?.reg,
                        None => Register(0),
                    };
                    let op = if fc.args.is_empty() {
                        Opcode::CancelOn
                    } else {
                        Opcode::CancelOff
                    };
                    self.emit_effect(op, limit, Register(0), 0);
                    return Ok(self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        0,
                    ));
                }
                if fc.name.as_ref() == "barrier" {
                    self.emit_effect(Opcode::Barrier, Register(0), Register(0), 0);
                    return Ok(self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        0,
                    ));
                }
                // `matmul_into(&mut dst, &a, &b)`: an in-place matmul over rank-2 tensors. One
                // effect op carries all three (dst rides the imm — see `Opcode::MatmulInto`).
                // The checker typed the call void; the Const is for the value position nothing
                // should read. Any shape surprise declines the program to the AST path, which
                // has always lowered this call.
                if fc.name.as_ref() == "matmul_into" {
                    if fc.args.len() != 3 {
                        return Err(Decline::BuiltinShape {
                            builtin: "matmul_into",
                            why: "the wrong number of arguments",
                        });
                    }
                    let mut regs = [Register(0); 3];
                    for (n, arg) in fc.args.iter().enumerate() {
                        let v = self.lower_expr(arg)?;
                        let LoweredTy::Tensor { shape, .. } = &v.ty else {
                            return Err(Decline::BuiltinShape {
                                builtin: "matmul_into",
                                why: "an argument that is not a tensor",
                            });
                        };
                        if shape.len() != 2 {
                            return Err(Decline::BuiltinShape {
                                builtin: "matmul_into",
                                why: "a tensor that is not rank 2",
                            });
                        }
                        regs[n] = v.reg;
                    }
                    self.emit_effect(Opcode::MatmulInto, regs[1], regs[2], regs[0].0 as u64);
                    return Ok(self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        0,
                    ));
                }
                self.lower_call(fc)
            }
            // `unsafe { .. }` in value position (e.g. a stdlib wrapper's `return unsafe { sqrtf(self) }`).
            // Safety was checked upstream, so `unsafe` is transparent to lowering: run the block's
            // statements, then yield its trailing value expression.
            Expr::UnsafeBlock(u) if u.task.is_some() => {
                match self.lower_task_region(u, u.task.unwrap(), u.ret.is_some())? {
                    Some(v) => Ok(v),
                    None => Ok(self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        0,
                    )),
                }
            }
            Expr::UnsafeBlock(u) => self.scoped(|me| {
                for s in &u.stmts {
                    me.lower_stmt(s)?;
                }
                match u.ret.as_deref() {
                    Some(e) => {
                        let v = me.lower_block_value(e)?;
                        me.run_queued_drops()?;
                        Ok(v)
                    }
                    // A closure body such as `{ return x; }` already returned. An op after the
                    // `return` is invalid, and nothing reads the value.
                    None if me.block_terminated() => Ok(Val {
                        reg: Register(0),
                        ty: LoweredTy::Scalar(ElementType::I32),
                    }),
                    // No trailing value: the block is an effect, which is what a nested
                    // `unsafe { unsafe { .. } }` parses to. Hand back a constant for the value
                    // position nobody should be using it in, as `barrier()` does.
                    None => Ok(me.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        0,
                    )),
                }
            }),
            // A struct literal in value position (e.g. `return P { .. }`, #215): construct it in a slot
            // (the `let x = P { .. }` form is handled directly in `lower_stmt`). The `Val` is the slot,
            // which a `Ret` loads + returns by value.
            Expr::StructInit(si) => self.lower_struct_init(si, false),
            // A `comptime { .. }` block: the AST codegen lowers it *transparently* (its `sizeof<T>()`
            // folds to a constant and its `assert`s are runtime no-ops), so at runtime a compile-time
            // block produces no observable effect. Mirror that — lower the inner statements, then the
            // trailing value (or a discarded dummy for a statement-position block). #228
            Expr::ComptimeBlock(cb) => self.scoped(|me| {
                for s in &cb.stmts {
                    me.lower_stmt(s)?;
                }
                match &cb.ret {
                    Some(r) => {
                        let v = me.lower_expr(r)?;
                        me.run_queued_drops()?;
                        Ok(v)
                    }
                    // No trailing value. When the block's own statements already returned, do
                    // not materialize the placeholder either -- a constant after a terminator
                    // is invalid in the block, and nothing can read it.
                    None if me.block_terminated() => Ok(Val {
                        reg: Register(0),
                        ty: LoweredTy::Scalar(ElementType::I32),
                    }),
                    None => Ok(me.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        0,
                    )),
                }
            }),
            // `sizeof<T>()` is a constant `i64` that holds the byte size of `T`. `sizeof_bytes` gives
            // the size of scalars, pointers, tensors and vectors. A struct or an enum with a payload
            // takes the size of its layout. An enum without a payload lowers to a scalar and takes
            // that scalar's size. Any other type, such as `void` or a function type, gives 8.
            Expr::SizeOf(s) => {
                // The checker refuses a call that leaves a type parameter unbound, so one here
                // is an instance that slipped through; its size has no right answer.
                assert!(
                    !matches!(s.target_ty, Type::Generic(..)),
                    "sizeof<{}>() reached lowering with its type parameter unbound",
                    s.target_ty
                );
                // A generic instance (`Pair<i64>`) has its own layout, so it is resolved
                // here, not through its base struct.
                let size = sizeof_bytes(&s.target_ty)
                    .or_else(|| match self.lower_ty_synth(&s.target_ty) {
                        Some(LoweredTy::Aggregate(g)) => {
                            self.layout_of(&g).map(|d| d.size_bytes as u64)
                        }
                        Some(LoweredTy::Scalar(e))
                            if base_nominal_layout_id(&s.target_ty, self.registry)
                                .is_some_and(|id| self.registry.is_payload_free_enum(id)) =>
                        {
                            sizeof_bytes(&Type::Scalar(e))
                        }
                        _ => None,
                    })
                    .unwrap_or(8);
                Ok(self.emit_value(
                    Opcode::Const,
                    Register(0),
                    Register(0),
                    ElementType::I64,
                    size,
                ))
            }
            // Construct an enum value. A payload-free (C-like) variant (`Color::Green`, #227) is a bare
            // `i32` discriminant. A data-carrying variant (`Option<i32>::Some(30)` / `::None`, #242) is
            // a `{ i32 tag, payload }` aggregate — see `lower_enum_construct`.
            Expr::EnumVariant(ev) => {
                if let Some(variants) = self.registry.enum_variants.get(&ev.enum_name) {
                    if ev.payload.as_ref().is_none_or(|p| p.is_empty()) {
                        let ordinal = variants.iter().position(|v| v == &ev.variant_name).ok_or(
                            Decline::TypeNotModelled {
                                what: "a variant not in the enum",
                            },
                        )? as u64;
                        return Ok(self.emit_value(
                            Opcode::Const,
                            Register(0),
                            Register(0),
                            ElementType::I32,
                            ordinal,
                        ));
                    }
                }
                self.lower_enum_construct(ev, false)
            }
            // `&<expr>`: a borrow. A tensor is a memref — already a reference value — so borrowing it
            // is transparent: yield the tensor itself, matching the AST codegen (`BorrowExpr` returns
            // the memref for an allocated tensor identifier). This backs `print(&t)`. Borrowing a
            // *local* that lives in a slot (`&v` where `v` is a struct slot, or `&x` where `x` is an
            // address-taken scalar demoted to a slot by the pre-pass, #230) yields the slot's
            // `!llvm.ptr` — the pointer a `&Vec<T>` method receives so `v.len()` lowers (#242), or the
            // `&i32` a `pick(a : &i32, ..)` argument passes. A tensor can be slotted too, and the
            // read below gives the tensor for it.
            Expr::Borrow(b) => {
                if let Expr::Identifier(id) = &*b.expr {
                    if let Some(Binding::Slot { reg, ty }) = self.binding_of(id).cloned() {
                        // Every tensor slot holds the tensor's memref, not its address. That
                        // is why this read gives the tensor. A tensor local gets a slot in
                        // four cases:
                        //   - a `let` given a new value in code with control flow (see
                        //     `LetDecl`)
                        //   - any tensor local in a memory-mode function (see `bind_local`)
                        //   - a tensor that a `match` takes out of an enum's payload (see
                        //     `bind_local`)
                        //   - the result slot of `let x : T = if ..` (see `LetDecl`)
                        // Borrowing a tensor is transparent, so the borrow is the memref read
                        // out of the slot.
                        if matches!(ty, LoweredTy::Tensor { .. }) {
                            return Ok(self.emit_typed(Opcode::SlotLoad, reg, Register(0), ty, 0));
                        }
                        if matches!(ty, LoweredTy::Scalar(_) | LoweredTy::Vector { .. }) {
                            let alloc = &self.code[reg.0 as usize];
                            assert!(
                                alloc.opcode == Opcode::Alloca
                                    && alloc.imm == crate::bytecode::IMM_ADDRESS_TAKEN,
                                "borrowed local `{}` has a memref slot, not an address-taken alloca",
                                id.name
                            );
                        }
                        return Ok(Val {
                            reg,
                            ty: LoweredTy::Ptr,
                        });
                    }
                    // `&add_one`, a function by its name: a slot holds the function's address.
                    if self.binding_of(id).is_none() {
                        if let Some(fnptr) = self.lower_func_const(&id.name) {
                            let slot = self.emit_typed(
                                Opcode::Alloca,
                                Register(0),
                                Register(0),
                                LoweredTy::Ptr,
                                0,
                            );
                            self.emit_effect(Opcode::Store, slot.reg, fnptr.reg, 0);
                            return Ok(Val {
                                reg: slot.reg,
                                ty: LoweredTy::Ptr,
                            });
                        }
                    }
                }
                // `&*ptr` / `&mut *ptr`: a reborrow of a raw pointer is the pointer itself, the
                // `Vec::as_mut_slice` shape. A reborrow of a tensor reference is the tensor, since
                // borrowing a tensor is transparent.
                if let Expr::Dereference(d) = &*b.expr {
                    let p = self.lower_expr(&d.expr)?;
                    if matches!(p.ty, LoweredTy::Tensor { .. }) {
                        return Ok(p);
                    }
                    if matches!(p.ty, LoweredTy::Ptr) {
                        return Ok(Val {
                            reg: p.reg,
                            ty: LoweredTy::Ptr,
                        });
                    }
                }
                // `&t[i]` or `&mut t[i][j]`, one number of a tensor: the address of the element in
                // the tensor's own buffer, so a write through `&mut` reaches the tensor.
                if let Expr::IndexAccess(ix) = &*b.expr {
                    if self.tensor_number_at(ix).is_some() {
                        let place = self.lower_place(&b.expr)?;
                        let reg = Register(self.code.len() as u32);
                        let type_idx = TypeIdx(self.types.len() as u32);
                        self.types.push(ptr_gid());
                        self.code.push(HirInstruction::new(
                            Opcode::TensorElementAddress,
                            place.reg,
                            Register(0),
                            type_idx,
                            0,
                        ));
                        return Ok(Val {
                            reg,
                            ty: LoweredTy::Ptr,
                        });
                    }
                }
                // `&self.data[i]`: the address of an element behind a raw pointer, as `Vec::get_ref`
                // takes it. Lowering the element as a value would hand back a copy in this
                // function's frame, which dangles once it returns. A tensor element is the
                // exception: a reference to a tensor is the tensor, and the copy of its descriptor
                // names the buffer that the element names.
                if let Expr::IndexAccess(ix) = &*b.expr {
                    if let Some(Type::Pointer(elem, ..)) = self.infer_ast_type(&ix.base) {
                        if matches!(*elem, Type::Tensor(..)) {
                            return self.lower_expr(&b.expr);
                        }
                        let place = self.lower_place(&b.expr)?;
                        return Ok(Val {
                            reg: place.reg,
                            ty: LoweredTy::Ptr,
                        });
                    }
                }
                // `&s.f`: `s` is lowered once, and the field's type picks what the borrow is.
                // Lowering `s` a second time would run a call in it twice.
                let v = if let Expr::MemberAccess(m) = &*b.expr {
                    let (parent_reg, parent_gid) = self.lower_agg_base(&m.base)?;
                    let (offset, fty) = self.field_of(&parent_gid, m.member.as_ref())?;
                    // The address of a by-value nested-aggregate field (a method receiver
                    // `self.iter.next()` -> `&self.iter`), or of a scalar field (a reference return
                    // `probe(m : &Map) -> &i32 { return &m.slot; }`). The borrow checker already
                    // proved that the field outlives the borrow.
                    let addr_gid = match &fty {
                        FieldTy::Nominal(gid) => Some(*gid),
                        FieldTy::Scalar(e) => Some(scalar_gid(e)),
                        FieldTy::Vector(e, lanes) => Some(vector_gid(e, *lanes)),
                        // A pointer field, such as the `*mut T` that `SharedCell<*mut T>` holds.
                        FieldTy::Opaque
                            if matches!(self.infer_ast_type(&b.expr), Some(Type::Pointer(..))) =>
                        {
                            Some(ptr_gid())
                        }
                        _ => None,
                    };
                    if let Some(gid) = addr_gid {
                        return Ok(Val {
                            reg: self.emit_field_addr(parent_reg, gid, offset),
                            ty: LoweredTy::Ptr,
                        });
                    }
                    let v = self.load_field(parent_reg, &parent_gid, m.member.as_ref())?;
                    // A pointer to an aggregate is the borrow itself.
                    if matches!(v.ty, LoweredTy::Ptr) && self.agg_base_gid(&b.expr).is_ok() {
                        return Ok(v);
                    }
                    v
                } else {
                    self.lower_expr(&b.expr)?
                };
                match v.ty {
                    LoweredTy::Tensor { .. } => Ok(v),
                    // An aggregate: a construction already sits in a slot, whose address this is.
                    // A value with no slot of its own -- a call's by-value result, such as a
                    // closure returned by a closure or the `Vec<i32>` a `get` hands back -- is
                    // given one. The slot is the function's, so it outlives the borrow.
                    LoweredTy::Aggregate(_) => {
                        if construction_tail(&b.expr) {
                            return Ok(Val {
                                reg: v.reg,
                                ty: LoweredTy::Ptr,
                            });
                        }
                        let slot = self.emit_alloca(v.ty.clone());
                        self.emit_effect(Opcode::Store, slot.reg, v.reg, 0);
                        Ok(Val {
                            reg: slot.reg,
                            ty: LoweredTy::Ptr,
                        })
                    }
                    // A temporary number or pointer, such as `&(a + b)`, `&f(x)` or the outer `&`
                    // of `&&a`: nothing else names it, so a fresh slot of this function holds it,
                    // as for a struct above. A place (`&x`, `&p.f`, `&t[i]`) declines: a copy of
                    // it would lose a write through `&mut`, and give `&x` two addresses.
                    LoweredTy::Scalar(_) | LoweredTy::Ptr if !names_a_place(&b.expr) => {
                        let address_taken = if matches!(v.ty, LoweredTy::Scalar(_)) {
                            crate::bytecode::IMM_ADDRESS_TAKEN
                        } else {
                            0
                        };
                        let slot = self.emit_typed(
                            Opcode::Alloca,
                            Register(0),
                            Register(0),
                            v.ty.clone(),
                            address_taken,
                        );
                        self.emit_effect(Opcode::Store, slot.reg, v.reg, 0);
                        Ok(Val {
                            reg: slot.reg,
                            ty: LoweredTy::Ptr,
                        })
                    }
                    _ => Err(Decline::TypeNotModelled {
                        what: "a borrow of something that is not a tensor",
                    }),
                }
            }
            // A value-position `if` in expression context: nested (`if c { if d { .. } else { .. } }
            // else { .. }`), a call argument, an implicit return (the parser rewrites a trailing `if`
            // to `return if ..`), or a compound-assign RHS (#229). Infer the result type from the
            // then-branch's trailing value, allocate a slot, store each branch's value into it, and
            // load the result. (The annotated `let v: T = if ..` form uses its annotation directly in
            // `lower_stmt`, a more precise path that this does not replace.)
            Expr::If(if_expr) => {
                let result_ty = self.infer_if_ty(if_expr).ok_or(Decline::TypeNotModelled {
                    what: "an if branch whose type cannot be inferred",
                })?;
                let slot = self.emit_alloca(result_ty.clone());
                self.lower_if_into_slot(if_expr, slot.reg)?;
                Ok(self.emit_typed(Opcode::SlotLoad, slot.reg, Register(0), result_ty, 0))
            }
            // A `match` used as a value, such as a return value, local initializer, or call argument.
            // Infer its result type from an arm's trailing expression and allocate a result slot.
            // Generate branches that store the selected arm's value, then load the result.
            // An arm with an explicit `return` leaves the function directly without storing a value.
            Expr::Match(m) => {
                let result_ty = self.infer_expr_ty(e).ok_or(Decline::TypeNotModelled {
                    what: "a match arm whose type cannot be inferred",
                })?;
                let slot = self.emit_alloca(result_ty.clone());
                self.lower_match_with_result(m, Some(slot.reg))?;
                Ok(self.emit_typed(Opcode::SlotLoad, slot.reg, Register(0), result_ty, 0))
            }
            // A string literal in value position (`let s = "…"`, a string function argument): emit the
            // module-level global + `addressof`, yielding a first-class `!llvm.ptr` value — the same
            // shape the AST path's `StringLiteralExpr` produces. Backs the string-passing FFI programs
            // (`vx_stdout_write(msg, 14)`). A print-*position* string never reaches here; it takes the
            // `PrintStr` effect path in `lower_print_arg`. (#231)
            Expr::StringLiteral(sl) => Ok(self.emit_string_const(sl.value.as_ref())),
            // `*p`: a raw-pointer dereference read, lowered as `p[0]` (`let v = *p`, a `Box`'s heap
            // cell). The store form (`*p = val`) is in `lower_stmt`'s assignment. (#242)
            Expr::Dereference(d) => {
                // `*r` where `r` is a non-escaping place resolves by *re-lowering the borrowed place
                // expression* as a value — no address is materialized (§5): `Identifier(x)` reads the
                // local directly (Example A), `MemberAccess(p.x)` `FieldLoad`s the field (Example B/C).
                // Any other `*p` is a real pointer deref. (#275)
                if let Expr::Identifier(id) = &*d.expr {
                    if let Some(Binding::Place { place, .. }) = self.binding_of(id).cloned() {
                        return self.lower_expr(&place);
                    }
                }
                // `*r` with `r : &Tensor<..>`: a reference to a tensor is the tensor's buffer.
                if matches!(
                    self.infer_ast_type(&d.expr),
                    Some(Type::Borrow { ref inner, .. }) if matches!(**inner, Type::Tensor(..))
                ) {
                    return self.lower_expr(&d.expr);
                }
                self.lower_ptr_deref(&d.expr, false)
            }
            // Short-circuit `&&` / `||` (#239): a branch skeleton producing a `bool`.
            Expr::LogicalOp(l) => self.lower_logical(l),
            // A value array literal `[a, b, c]` (#239): a rank-1 tensor buffer with the elements
            // stored into it. (A `Tensor<T>([…])` shape argument is consumed by `lower_tensor_alloc`.)
            Expr::Array(arr) => self.lower_array(arr),
            // A topology used as a value is its stable runtime dispatch id, an i32 -- which is
            // what makes `Topology::GPU` storable in a `Vec<Topology>` and comparable at run
            // time. Comptime placement comparisons fold before this, so one reaching here is
            // genuinely being used as a value.
            Expr::Topology(t) => {
                let id = crate::arch::topology_dispatch_id(&t.top) as u64;
                Ok(self.emit_value(
                    Opcode::Const,
                    Register(0),
                    Register(0),
                    ElementType::I32,
                    id,
                ))
            }
            // `let v = spawn on(..) { .. }`: the region's tail is the value. A region with no
            // value, the trailing expression of an `unsafe` block, gets the placeholder a void
            // call gets: a type never read.
            Expr::SpawnOn(sp) => match self.lower_spawn(sp, sp.ret.is_some())? {
                Some(v) => Ok(v),
                None => Ok(self.emit_value(
                    Opcode::Const,
                    Register(0),
                    Register(0),
                    ElementType::I32,
                    0,
                )),
            },
            Expr::InlineMlir(im) => self.lower_inline_mlir(im),
            // `let status = print!(..)`: the arguments print as in statement position, and the
            // value is a placeholder `i32`; the status the AST path's helper returns is never
            // read.
            Expr::Print(p) => {
                self.lower_print(&p.args, &p.precisions, false, p.to_stderr)?;
                Ok(self.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I32, 0))
            }
            Expr::Println(p) => {
                self.lower_print(&p.args, &p.precisions, true, p.to_stderr)?;
                Ok(self.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I32, 0))
            }
            Expr::MethodCall(mc)
                if matches!(
                    mc.method_name.as_ref(),
                    "reshape" | "transpose" | "broadcast"
                ) =>
            {
                self.lower_tensor_reshape(mc)
            }
            Expr::MethodCall(mc)
                if mc.method_name.as_ref() == "pad"
                    && matches!(mc.args.as_slice(), [Expr::Array(_)]) =>
            {
                self.lower_tensor_reshape(mc)
            }
            Expr::MethodCall(mc) if mc.method_name.as_ref() == "clone" && mc.args.is_empty() => {
                self.lower_tensor_clone(mc)
            }
            Expr::MethodCall(mc)
                if matches!(mc.method_name.as_ref(), "as_ptr" | "as_mut_ptr")
                    && mc.args.is_empty() =>
            {
                self.lower_tensor_as_ptr(mc)
            }
            Expr::MethodCall(mc) if mc.method_name.as_ref() == "map" => self.lower_tensor_map(mc),
            Expr::MethodCall(mc) if mc.method_name.as_ref() == "reduce" && mc.args.len() == 2 => {
                self.lower_tensor_reduce(mc)
            }
            // The differentiated calls. All three go through one opcode; see `lower_autodiff`.
            Expr::Grad(g) => self.lower_autodiff(&g.target_fn, &g.args, false, None),
            Expr::Vjp(v) => self.lower_autodiff(&v.target_fn, &v.args, false, Some(&v.cotangent)),
            Expr::Jvp(j) => self.lower_autodiff(&j.target_fn, &j.args, true, Some(&j.tangent)),
            other => {
                if std::env::var("VX_FLAT_DBG").is_ok() {
                    eprintln!("[flat-dbg]   unsupported expr: {}", expr_kind(other));
                }
                Err(Decline::UnsupportedExpr(expr_kind(other)))
            }
        }
    }

    /// Infer an expression's HIR type without generating instructions, so branch result storage can be sized.
    /// Record an enum's layout when needed. Return `None` for expressions whose type cannot be inferred.
    fn infer_expr_ty(&mut self, e: &Expr) -> Option<LoweredTy> {
        let mut locals = InferLocals::default();
        self.infer_expr_ty_in(e, &mut locals)
    }

    fn infer_expr_ty_in(&mut self, e: &Expr, locals: &mut InferLocals) -> Option<LoweredTy> {
        match e {
            Expr::Number(n) => Some(LoweredTy::Scalar(number_elem(n)?)),
            Expr::EnumVariant(ev) => self.lower_ty_synth(&ev.ty()),
            Expr::Identifier(id) if matches!(id.name.as_ref(), "true" | "false") => {
                Some(LoweredTy::Scalar(ElementType::Bool))
            }
            Expr::Identifier(id) => {
                if let Some(ty) = locals.lookup_lowered(&id.name, id.local) {
                    return ty.cloned();
                }
                match self.binding_of(id)? {
                    Binding::Reg(v) => Some(v.ty.clone()),
                    Binding::Slot { ty, .. } => Some(ty.clone()),
                    // A place read as a value has no value type here — decline the inference. (#275)
                    Binding::Place { .. } => None,
                }
            }
            // A bare array literal is a rank-1 tensor of scalar elements, and a nested
            // initializer list has one dimension per level. This mirrors `lower_array`, so a
            // match arm's array value names the buffer type it lowers to.
            Expr::Array(arr) => {
                let first = arr.initializer_values().first().copied()?;
                let LoweredTy::Scalar(elem) = self.infer_expr_ty_in(first, locals)? else {
                    return None;
                };
                let shape = arr
                    .initializer_shape()
                    .unwrap_or_else(|| vec![arr.elements.len()])
                    .into_iter()
                    .map(|n| n.to_string())
                    .collect();
                Some(LoweredTy::Tensor { elem, shape })
            }
            Expr::BinaryOp(b) if b.op == BinaryOp::MatMul => {
                let LoweredTy::Tensor { elem, shape: ls } =
                    self.infer_expr_ty_in(&b.lhs, locals)?
                else {
                    return None;
                };
                let LoweredTy::Tensor { shape: rs, .. } = self.infer_expr_ty_in(&b.rhs, locals)?
                else {
                    return None;
                };
                if ls.len() == 2 && rs.len() == 2 {
                    Some(LoweredTy::Tensor {
                        elem,
                        shape: vec![ls[0].clone(), rs[1].clone()],
                    })
                } else {
                    None
                }
            }
            Expr::BinaryOp(b) => {
                // For a vector, `operand_ty` gives only the type of one lane.
                let l = self.infer_expr_ty_in(&b.lhs, locals);
                if matches!(l, Some(LoweredTy::Tensor { .. } | LoweredTy::Vector { .. })) {
                    return l;
                }
                let r = self.infer_expr_ty_in(&b.rhs, locals);
                if matches!(r, Some(LoweredTy::Tensor { .. } | LoweredTy::Vector { .. })) {
                    return r;
                }
                match (l, r) {
                    (Some(l), Some(_)) => Some(l),
                    (None, _) => b.operand_ty.clone().map(LoweredTy::Scalar),
                    (Some(_), None) => None,
                }
            }
            Expr::UnaryOp(u) => self.infer_expr_ty_in(&u.expr, locals),
            // A comparison of two vectors or two tensors gives a `bool` for each element.
            Expr::RelationalOp(r) => match self.infer_expr_ty_in(&r.lhs, locals) {
                Some(LoweredTy::Vector { lanes, .. }) => Some(LoweredTy::Vector {
                    elem: ElementType::Bool,
                    lanes,
                }),
                Some(LoweredTy::Tensor { shape, .. }) if !shape.is_empty() => {
                    Some(LoweredTy::Tensor {
                        elem: ElementType::Bool,
                        shape,
                    })
                }
                _ => Some(LoweredTy::Scalar(ElementType::Bool)),
            },
            Expr::LogicalOp(_) => Some(LoweredTy::Scalar(ElementType::Bool)),
            Expr::StructInit(si) => self.lower_ty_synth(&struct_literal_ty(si)),
            Expr::Topology(_) => Some(LoweredTy::Scalar(ElementType::I32)),
            // A cast of a vector or a tensor keeps its shape.
            Expr::AsCast(c) => {
                let elem = scalar_of(&c.target_ty)?;
                Some(match self.infer_expr_ty_in(&c.expr, locals) {
                    Some(LoweredTy::Vector { lanes, .. }) => LoweredTy::Vector { elem, lanes },
                    Some(LoweredTy::Tensor { shape, .. }) => LoweredTy::Tensor { elem, shape },
                    _ => LoweredTy::Scalar(elem),
                })
            }
            // `Tensor::new`, `Tensor::uninit` and `Tensor::fill` write the whole result type,
            // placement included, so a match arm can name the buffer type it produces.
            Expr::FunctionCall(fc)
                if matches!(
                    fc.name.as_ref(),
                    "Tensor::new" | "Tensor::uninit" | "Tensor::fill"
                ) =>
            {
                self.lower_ty_synth(fc.type_args.as_ref()?.first()?)
            }
            Expr::FunctionCall(fc) => {
                if let Some(h) = crate::syntax::task_join_handle(e) {
                    return self.infer_expr_ty_in(h, locals);
                }
                if let Some((elem, lanes, _)) = crate::syntax::expr::builtin_splat_call(
                    fc,
                    self.registry.fn_sigs.contains_key("splat"),
                ) {
                    return self.lower_ty_synth(&Type::Simd(elem.clone(), lanes));
                }
                if fc.local.is_some() {
                    return None;
                }
                let ret_ty = self.registry.fn_sigs.get(&fc.name)?.ret_ty.clone();
                self.lower_ty_synth(&ret_ty)
            }
            Expr::Match(m) => {
                let subj_ast = self.infer_ast_type_in(&m.expr, locals);
                let subj_lty = self.infer_expr_ty_in(&m.expr, locals);
                for arm in &m.arms {
                    let mark = locals.mark();
                    self.infer_bind_pattern(
                        &arm.pattern,
                        m.binds_references,
                        subj_ast.as_ref(),
                        subj_lty.as_ref(),
                        locals,
                    );
                    let ty = self.infer_block_ty_in(&arm.body, locals);
                    locals.truncate(mark);
                    if ty.is_some() {
                        return ty;
                    }
                }
                None
            }
            Expr::If(iff) => self.infer_if_ty_in(iff, locals),
            // `t.extent(k)`, as the checker rewrites it: an `i32`, as `lower_expr` emits it.
            Expr::IndexAccess(ix) if matches!(&*ix.base, Expr::MemberAccess(ma) if ma.member.as_ref() == "$extent") => {
                Some(LoweredTy::Scalar(ElementType::I32))
            }
            // `t[i]`: as `lower_expr` gives it, one dimension fewer, or the element at rank 1.
            Expr::IndexAccess(ix) => match self.infer_expr_ty_in(&ix.base, locals)? {
                LoweredTy::Tensor { elem, shape } if !shape.is_empty() => {
                    Some(if shape.len() == 1 {
                        LoweredTy::Scalar(elem)
                    } else {
                        LoweredTy::Tensor {
                            elem,
                            shape: shape[1..].to_vec(),
                        }
                    })
                }
                _ => None,
            },
            // An inline `mlir!` block's value is its declared result.
            Expr::InlineMlir(im) => lowered_ty(im.returns.as_ref()?, self.registry),
            Expr::UnsafeBlock(ub) => self.infer_tail_ty_in(&ub.stmts, ub.ret.as_deref(), locals),
            Expr::ComptimeBlock(cb) => self.infer_tail_ty_in(&cb.stmts, cb.ret.as_deref(), locals),
            Expr::MemberAccess(_)
            | Expr::Dereference(_)
            | Expr::Borrow(_)
            | Expr::StringLiteral(_)
            | Expr::MethodCall(_) => self
                .infer_ast_type_in(e, locals)
                .and_then(|t| self.lower_ty_synth(&t)),
            _ => None,
        }
    }

    fn infer_tail_ty_in(
        &mut self,
        stmts: &[Statement],
        ret: Option<&Expr>,
        locals: &mut InferLocals,
    ) -> Option<LoweredTy> {
        let ret = ret?;
        let mark = locals.mark();
        self.infer_bind_stmts(stmts, locals);
        let ty = self.infer_expr_ty_in(ret, locals);
        locals.truncate(mark);
        ty
    }

    fn infer_bind_stmts(&mut self, stmts: &[Statement], locals: &mut InferLocals) {
        for stmt in stmts {
            if let Statement::LetDecl(l) = stmt {
                let ast_ty = l
                    .ty_ann
                    .clone()
                    .or_else(|| self.infer_ast_type_in(&l.expr, locals));
                let lty = match &l.ty_ann {
                    Some(ann) => self.lower_ty_synth(ann),
                    None => self
                        .infer_expr_ty_in(&l.expr, locals)
                        .or_else(|| ast_ty.as_ref().and_then(|t| self.lower_ty_synth(t))),
                };
                locals.push(l.name.clone(), l.local, lty, ast_ty);
            }
        }
    }

    fn infer_bind_pattern(
        &mut self,
        pattern: &crate::syntax::Pattern,
        binds_references: bool,
        subj_ast: Option<&Type>,
        subj_lty: Option<&LoweredTy>,
        locals: &mut InferLocals,
    ) {
        match pattern {
            crate::syntax::Pattern::Wildcard
            | crate::syntax::Pattern::Literal(_)
            | crate::syntax::Pattern::EnumVariant { payload: None, .. } => {}
            crate::syntax::Pattern::Identifier(n, l) => {
                locals.push(n.clone(), *l, subj_lty.cloned(), subj_ast.cloned());
            }
            crate::syntax::Pattern::Tuple(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    let ast = subj_ast.and_then(|ty| ty.tuple_element_binding_type(i, 0));
                    let lty = ast.as_ref().and_then(|ty| self.lower_ty_synth(ty));
                    self.infer_bind_pattern(
                        part,
                        binds_references,
                        ast.as_ref(),
                        lty.as_ref(),
                        locals,
                    );
                }
            }
            crate::syntax::Pattern::EnumVariant {
                enum_name,
                type_args,
                variant_name: variant,
                payload: Some(pats),
            } => {
                let enum_ty = subj_ast
                    .cloned()
                    .unwrap_or_else(|| pattern_enum_type(enum_name, type_args));
                let payload_types: Option<Vec<Type>> = (|| {
                    let (name, args) = nominal_name_and_args(deref_to_pointee(&enum_ty))?;
                    let data = self.registry.enum_data.get(name.as_ref())?;
                    let (_, payload) = data
                        .variants
                        .iter()
                        .find(|(n, _)| n.as_ref() == variant.as_ref())?;
                    Some(
                        payload
                            .iter()
                            .map(|p| substitute_generics(p, &data.generics, &args))
                            .collect(),
                    )
                })();
                for (idx, pat) in pats.iter().enumerate() {
                    let raw_ast = payload_types.as_ref().and_then(|ps| ps.get(idx)).cloned();
                    let (payload_lty, payload_ast) = if binds_references {
                        let (mem_space, is_mut, region_id) = match subj_ast {
                            Some(Type::Borrow {
                                mem_space,
                                is_mut,
                                region_id,
                                ..
                            }) => (mem_space.clone(), *is_mut, *region_id),
                            _ => (None, false, 0),
                        };
                        let ast = raw_ast.map(|inner| Type::Borrow {
                            inner: Box::new(inner),
                            mem_space,
                            is_mut,
                            region_id,
                        });
                        (Some(LoweredTy::Ptr), ast)
                    } else {
                        // A payload struct with an enum field may have no layout in the
                        // registry yet, so synthesize it here.
                        let lty = raw_ast.as_ref().and_then(|ty| self.lower_ty_synth(ty));
                        (lty, raw_ast)
                    };
                    self.infer_bind_pattern(
                        pat,
                        binds_references,
                        payload_ast.as_ref(),
                        payload_lty.as_ref(),
                        locals,
                    );
                }
            }
        }
    }

    /// The type of a value `if`: its `then` branch's value, or its `else` branch's when the
    /// `then` branch gives none, as in `if c { continue; } else { x }`.
    fn infer_if_ty(&mut self, iff: &crate::syntax::IfExpr) -> Option<LoweredTy> {
        let mut locals = InferLocals::default();
        self.infer_if_ty_in(iff, &mut locals)
    }

    fn infer_if_ty_in(
        &mut self,
        iff: &crate::syntax::IfExpr,
        locals: &mut InferLocals,
    ) -> Option<LoweredTy> {
        if let Some(block) = comptime_survivor(iff) {
            return self.infer_block_ty_in(block, locals);
        }
        self.infer_block_ty_in(&iff.then_block, locals)
            .or_else(|| self.infer_block_ty_in(iff.else_block.as_deref()?, locals))
    }

    /// The inferred type of a block's trailing semicolon-less value expression (a branch's value).
    fn infer_block_ty_in(
        &mut self,
        stmts: &[Statement],
        locals: &mut InferLocals,
    ) -> Option<LoweredTy> {
        let (last, prefix) = stmts.split_last()?;
        let Statement::ExprStmt(es) = last else {
            return None;
        };
        if es.has_semi {
            return None;
        }
        self.infer_tail_ty_in(prefix, Some(&es.expr), locals)
    }

    /// Recover the concrete AST `Type` of an expression from the scope's `ast_types` + the registry's
    /// base struct fields — the flat-path port of the AST codegen's `infer_ast_type`, restricted to
    /// the forms a *pointer element type* flows through (`self.data`, an identifier, an `unsafe`/`as`
    /// wrapper). The load-bearing case is a member access through a monomorphized generic aggregate:
    /// substitute the instance's type arguments into the base struct's declared field type, so
    /// `self.data` on `self : &mut Vec<i32>` resolves to `*mut i32`. `None` for an unhandled form —
    /// the caller then declines the construct, keeping the AST path the oracle. (#242)
    fn infer_ast_type(&self, e: &Expr) -> Option<Type> {
        let mut locals = InferLocals::default();
        self.infer_ast_type_in(e, &mut locals)
    }

    fn infer_bind_ast_stmts(&self, stmts: &[Statement], locals: &mut InferLocals) {
        for stmt in stmts {
            if let Statement::LetDecl(l) = stmt {
                let ty = l
                    .ty_ann
                    .clone()
                    .or_else(|| self.infer_ast_type_in(&l.expr, locals));
                locals.push(l.name.clone(), l.local, None, ty);
            }
        }
    }

    fn infer_ast_tail_in(
        &self,
        stmts: &[Statement],
        ret: Option<&Expr>,
        locals: &mut InferLocals,
    ) -> Option<Type> {
        let ret = ret?;
        let mark = locals.mark();
        self.infer_bind_ast_stmts(stmts, locals);
        let ty = self.infer_ast_type_in(ret, locals);
        locals.truncate(mark);
        ty
    }

    fn infer_ast_block_in(&self, stmts: &[Statement], locals: &mut InferLocals) -> Option<Type> {
        let (last, prefix) = stmts.split_last()?;
        let Statement::ExprStmt(es) = last else {
            return None;
        };
        if es.has_semi {
            return None;
        }
        self.infer_ast_tail_in(prefix, Some(&es.expr), locals)
    }

    fn infer_ast_type_in(&self, e: &Expr, locals: &mut InferLocals) -> Option<Type> {
        match e {
            Expr::Identifier(id) => {
                if let Some(ty) = locals.lookup_ast(&id.name, id.local) {
                    return ty.cloned();
                }
                self.ast_type_of(id).cloned()
            }
            Expr::StringLiteral(_) => Some(Type::Pointer(
                Box::new(Type::Scalar(ElementType::I8)),
                None,
                false,
            )),
            Expr::EnumVariant(ev) => Some(ev.ty()),
            // A numeric literal's own scalar type (`let x = 5` -> `i32`), so an unannotated `let`
            // records its type in `ast_types` and a later chain resolves — `&x : &i32`, `&&x : &&i32`,
            // and a nested `**rr` can recover the pointee element. Without this the chain breaks at the
            // literal and only single-level refs (which take the place shortcut) worked. (#275 nested refs)
            Expr::Number(n) => Some(Type::Scalar(number_elem(n)?)),
            // `t.as_ptr()` on a tensor: a pointer to its elements, in the tensor's memory, as the
            // checker types it. Through a borrow of the tensor as well.
            Expr::MethodCall(mc) if matches!(mc.method_name.as_ref(), "as_ptr" | "as_mut_ptr") => {
                let base_ty = self.infer_ast_type_in(&mc.base, locals)?;
                let tensor = match &base_ty {
                    Type::Borrow { inner, .. } => inner.as_ref(),
                    other => other,
                };
                let is_mut = mc.method_name.as_ref() == "as_mut_ptr";
                // `(&mut t[i]).as_mut_ptr()`: a pointer to the borrowed element.
                if let (Type::Borrow { .. }, Type::Scalar(_)) = (&base_ty, tensor) {
                    return Some(Type::Pointer(Box::new(tensor.clone()), None, is_mut));
                }
                let Type::Tensor(el, _, place) = tensor else {
                    return None;
                };
                Some(Type::Pointer(
                    Box::new(Type::Scalar(el.clone())),
                    place.clone(),
                    is_mut,
                ))
            }
            // `transfer(t, Memory::X)`: the same tensor, placed in `X`.
            Expr::Transfer(t) => match self.infer_ast_type_in(&t.expr, locals)? {
                Type::Tensor(el, dims, _) => Some(Type::Tensor(
                    el,
                    dims,
                    Some(crate::syntax::Placement::at(t.space.clone())),
                )),
                _ => None,
            },
            // `t[i]` on a tensor: the row, a tensor of the remaining extents, or the element
            // when there is one extent.
            Expr::IndexAccess(ix) => match self.infer_ast_type_in(&ix.base, locals) {
                Some(Type::Tensor(el, dims, place)) if dims.len() > 1 => {
                    Some(Type::Tensor(el, dims[1..].to_vec(), place))
                }
                Some(Type::Tensor(el, dims, _)) if dims.len() == 1 => Some(Type::Scalar(el)),
                // A tensor local has no AST type, but its binding gives the element.
                None => self.tensor_number_at_in(ix, locals).map(Type::Scalar),
                _ => None,
            },
            Expr::MemberAccess(m) => {
                let base_ty = self.infer_ast_type_in(&m.base, locals)?;
                let pointee = deref_to_pointee(&base_ty);
                let (_base_name, args) = nominal_name_and_args(pointee)?;
                // GID-routed since #291 (attached GID, else unambiguous bare name) — an ambiguous
                // name declines here, keeping the AST path the oracle.
                let decl = self.registry.struct_fields_of(pointee)?;
                let (_, fty) = decl
                    .fields
                    .iter()
                    .find(|(n, _)| n.as_ref() == m.member.as_ref())?;
                Some(substitute_generics(fty, &decl.generics, &args))
            }
            // A struct literal has its named type (`let adder = |x| ..` -> the generated
            // `Closure_N` struct), so a closure local passed to `.map` is recognized as a closure. (#242)
            Expr::StructInit(si) => Some(struct_literal_ty(si)),
            Expr::UnsafeBlock(u) => self.infer_ast_tail_in(&u.stmts, u.ret.as_deref(), locals),
            Expr::ComptimeBlock(cb) => self.infer_ast_tail_in(&cb.stmts, cb.ret.as_deref(), locals),
            // The value of a `spawn` region is its tail.
            Expr::SpawnOn(sp) => self.infer_ast_tail_in(&sp.stmts, sp.ret.as_deref(), locals),
            Expr::If(iff) => {
                if let Some(block) = comptime_survivor(iff) {
                    return self.infer_ast_block_in(block, locals);
                }
                self.infer_ast_block_in(&iff.then_block, locals)
                    .or_else(|| self.infer_ast_block_in(iff.else_block.as_deref()?, locals))
            }
            // A value match: the type of an arm's trailing expression, using the
            // names the arm's pattern and lets bind. A name those bind again must
            // not take the type of an outer variable of the same name.
            Expr::Match(m) => self.infer_ast_type_match(m, locals),
            Expr::AsCast(c) => Some(c.target_ty.clone()),
            // `&e` has a borrow type over `e`'s type (`&x` where `x : i32` -> `&i32`), so an
            // unannotated `let r = &x` types `r` as `&i32` and a later `*r` recovers `i32`. (#230)
            Expr::Borrow(b) => Some(Type::Borrow {
                inner: Box::new(self.infer_ast_type_in(&b.expr, locals)?),
                mem_space: None,
                is_mut: false,
                region_id: 0,
            }),
            // `*p` has the pointee type (`p : *mut i32` -> `i32`).
            Expr::Dereference(d) => {
                Some(deref_to_pointee(&self.infer_ast_type_in(&d.expr, locals)?).clone())
            }
            // A call's type is its callee's return type (`v.iter()` -> `Vec$iter`'s `VecIter<i32>`),
            // for typing a `for x in v.iter()` iterable.
            // A named function's return type, else a function-typed local's (`let f = probe;`).
            Expr::FunctionCall(_) if crate::syntax::task_join_handle(e).is_some() => {
                self.infer_ast_type_in(crate::syntax::task_join_handle(e)?, locals)
            }
            // `Tensor<f32, [4], Memory::GPU_HBM>::uninit()` writes the whole type, placement
            // included. A transfer home of the tensor needs the placement.
            Expr::FunctionCall(fc)
                if matches!(
                    fc.name.as_ref(),
                    "Tensor::new" | "Tensor::uninit" | "Tensor::fill"
                ) =>
            {
                fc.type_args.as_ref().and_then(|a| a.first()).cloned()
            }
            // A call of a local, a function pointer or a closure, hides a function of its name.
            Expr::FunctionCall(fc) => {
                let Some(local) = fc.local else {
                    return (self.registry.fn_sigs.get(fc.name.as_ref())).map(|s| s.ret_ty.clone());
                };
                let ty = match locals.lookup_ast(&fc.name, fc.local) {
                    Some(t) => t?,
                    None => self.ast_types.get(&local)?,
                };
                match ty {
                    Type::Function(_, ret, _) | Type::Closure(_, ret) => Some(ret.as_ref().clone()),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The type of a match: the first arm whose trailing value has a type.
    /// Each arm's pattern binds its names first, so a payload name does not
    /// take the type of an outer variable of the same name.
    fn infer_ast_type_match(
        &self,
        m: &crate::syntax::MatchExpr,
        locals: &mut InferLocals,
    ) -> Option<Type> {
        let subj_ast = self.infer_ast_type_in(&m.expr, locals);
        for arm in &m.arms {
            let mark = locals.mark();
            self.infer_bind_pattern_ast(
                &arm.pattern,
                m.binds_references,
                subj_ast.as_ref(),
                locals,
            );
            let ty = self.infer_ast_block_in(&arm.body, locals);
            locals.truncate(mark);
            if ty.is_some() {
                return ty;
            }
        }
        None
    }

    /// Bind the names of a match arm's pattern in `locals`. A name with no type
    /// still hides an outer variable.
    fn infer_bind_pattern_ast(
        &self,
        pattern: &crate::syntax::Pattern,
        binds_references: bool,
        subj_ast: Option<&Type>,
        locals: &mut InferLocals,
    ) {
        match pattern {
            crate::syntax::Pattern::Wildcard
            | crate::syntax::Pattern::Literal(_)
            | crate::syntax::Pattern::EnumVariant { payload: None, .. } => {}
            crate::syntax::Pattern::Identifier(n, l) => {
                locals.push(n.clone(), *l, None, subj_ast.cloned());
            }
            crate::syntax::Pattern::Tuple(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    let ast = subj_ast.and_then(|ty| ty.tuple_element_binding_type(i, 0));
                    self.infer_bind_pattern_ast(part, binds_references, ast.as_ref(), locals);
                }
            }
            crate::syntax::Pattern::EnumVariant {
                enum_name,
                type_args,
                variant_name: variant,
                payload: Some(pats),
            } => {
                let enum_ty = subj_ast
                    .cloned()
                    .unwrap_or_else(|| pattern_enum_type(enum_name, type_args));
                let payload_types: Option<Vec<Type>> = (|| {
                    let (name, args) = nominal_name_and_args(deref_to_pointee(&enum_ty))?;
                    let data = self.registry.enum_data.get(name.as_ref())?;
                    let (_, payload) = data
                        .variants
                        .iter()
                        .find(|(n, _)| n.as_ref() == variant.as_ref())?;
                    Some(
                        payload
                            .iter()
                            .map(|p| substitute_generics(p, &data.generics, &args))
                            .collect(),
                    )
                })();
                for (idx, pat) in pats.iter().enumerate() {
                    let raw_ast = payload_types.as_ref().and_then(|ps| ps.get(idx)).cloned();
                    let payload_ast = if binds_references {
                        let (mem_space, is_mut, region_id) = match subj_ast {
                            Some(Type::Borrow {
                                mem_space,
                                is_mut,
                                region_id,
                                ..
                            }) => (mem_space.clone(), *is_mut, *region_id),
                            _ => (None, false, 0),
                        };
                        raw_ast.map(|inner| Type::Borrow {
                            inner: Box::new(inner),
                            mem_space,
                            is_mut,
                            region_id,
                        })
                    } else {
                        raw_ast
                    };
                    self.infer_bind_pattern_ast(
                        pat,
                        binds_references,
                        payload_ast.as_ref(),
                        locals,
                    );
                }
            }
        }
    }

    /// Resolve a member-access base to the `!llvm.ptr` register addressing the aggregate plus its
    /// layout GID: either a local bound to an aggregate *slot* (`let p = Point { .. }`, #215) or a
    /// *pointer to* an aggregate (`self : &mut Vec<i32>`, #242). Both are an `!llvm.ptr` to the
    /// struct, so a `FieldLoad`/`FieldStore` addresses them identically. `None` for any other base.
    fn lower_agg_base(&mut self, base: &Expr) -> Lowered<(Register, TypeId)> {
        let (reg, gid) = self.lower_agg_base_value(base)?;
        self.emit_typed(
            Opcode::CheckAggregate,
            reg,
            Register(0),
            LoweredTy::Aggregate(gid),
            0,
        );
        Ok((reg, gid))
    }

    fn lower_agg_base_value(&mut self, base: &Expr) -> Lowered<(Register, TypeId)> {
        if let Expr::Identifier(id) = base {
            if let Some(Binding::Slot {
                reg,
                ty: LoweredTy::Aggregate(gid),
            }) = self.binding_of(id).cloned()
            {
                return Ok((reg, gid));
            }
        }
        // `(*p).field`: a field access through a *dereferenced* pointer (`(*self.vec).len` in
        // `VecIter::next`). The deref is transparent in field-access position — yield the pointer `p`
        // itself (loading `p`, e.g. `self.vec`, a `*const Vec<T>` field, to an `!llvm.ptr`) plus the
        // pointee aggregate's layout GID, so the following field op GEPs through it. (#242)
        if let Expr::Dereference(d) = base {
            // `(*r).field` with `r` kept as the place that it borrows: the field of that place.
            if let Expr::Identifier(id) = &*d.expr {
                if let Some(Binding::Place { place }) = self.binding_of(id).cloned() {
                    return self.lower_agg_base_value(&place);
                }
            }
            let gid = self.agg_base_gid(base)?; // the pointee (Vec<T>)
            let v = self.lower_expr(&d.expr)?; // lower the pointer, not the deref
            if !matches!(v.ty, LoweredTy::Ptr) {
                return Err(Decline::TypeNotModelled {
                    what: "an aggregate base that is not a pointer",
                });
            }
            // A pointer loaded from a local does not say what it points to. The cast tells the
            // emitter, so the field op can address the field.
            let tagged = self.emit_typed(
                Opcode::Cast,
                v.reg,
                Register(0),
                LoweredTy::Aggregate(gid),
                0,
            );
            return Ok((tagged.reg, gid));
        }
        // `p[i].field` with `p : *mut S`: address the element in place, so a write reaches it.
        if let Expr::IndexAccess(ix) = base {
            if let Some(ptr_ty @ Type::Pointer(..)) = self.infer_ast_type(&ix.base) {
                let Some(LoweredTy::Aggregate(gid)) = self.pointer_elem_synth(&ptr_ty) else {
                    return Err(Decline::TypeNotModelled {
                        what: "a field of a pointer element that is not a struct",
                    });
                };
                let place = self.lower_place(base)?;
                let tagged = self.emit_typed(
                    Opcode::Cast,
                    place.reg,
                    Register(0),
                    LoweredTy::Aggregate(gid),
                    0,
                );
                return Ok((tagged.reg, gid));
            }
        }
        // A field as a base. A by-value nested-aggregate field (`outer.inner.a`) is addressed with a
        // `FieldAddr`, and a pointer field (`make(p).p.x`) is loaded. `m.base` is lowered only here:
        // lowering `base` again would run a call in it twice.
        if let Expr::MemberAccess(m) = base {
            let (parent_reg, parent_gid) = self.lower_agg_base(&m.base)?;
            let (access, fty) = self.field_of(&parent_gid, m.member.as_ref())?;
            if let FieldTy::Nominal(nested_gid) = fty {
                return Ok((
                    self.emit_field_addr(parent_reg, nested_gid, access),
                    nested_gid,
                ));
            }
            let gid = self.agg_base_gid(base)?;
            let v = self.load_field(parent_reg, &parent_gid, m.member.as_ref())?;
            return match v.ty {
                LoweredTy::Ptr => Ok((v.reg, gid)),
                _ => Err(Decline::TypeNotModelled {
                    what: "an aggregate base that is not a pointer",
                }),
            };
        }
        // A pointer to an aggregate: the base lowers to a pointer value; its pointee layout GID comes
        // from the base's AST type (the layout the frozen registry keyed under the base nominal).
        let gid = self.agg_base_gid(base)?;
        let v = self.lower_expr(base)?;
        match v.ty {
            // A reference in a local, such as a capture of `self` in a closure, does not say what
            // it points to. The cast tells the emitter, as for `(*p).field` above.
            LoweredTy::Ptr => Ok((
                self.emit_typed(
                    Opcode::Cast,
                    v.reg,
                    Register(0),
                    LoweredTy::Aggregate(gid),
                    0,
                )
                .reg,
                gid,
            )),
            // A construction (a closure literal the checker rewrote to `Closure_1 { k }`) already
            // sits in a slot, whose address this is.
            LoweredTy::Aggregate(value_gid) if construction_tail(base) => Ok((v.reg, value_gid)),
            // A by-value aggregate -- a struct-returning call used directly as a base
            // (`Vec::with_capacity(4).data`): spill it to a fresh slot so the field op has an
            // address to GEP. The emitter's Store already writes a struct value into a slot.
            LoweredTy::Aggregate(value_gid) => {
                let slot = self.emit_alloca(LoweredTy::Aggregate(value_gid));
                self.emit_effect(Opcode::Store, slot.reg, v.reg, 0);
                Ok((slot.reg, value_gid))
            }
            _ => Err(Decline::TypeNotModelled {
                what: "an aggregate base that is not a pointer",
            }),
        }
    }

    /// The layout of the aggregate that `base` is, or points to, from its AST type.
    fn agg_base_gid(&mut self, base: &Expr) -> Lowered<TypeId> {
        let base_ty = self.infer_ast_type(base).ok_or(Decline::TypeNotModelled {
            what: "a base whose type cannot be inferred",
        })?;
        self.agg_gid_synth(&base_ty)
            .ok_or(Decline::TypeNotModelled {
                what: "an aggregate with no GID",
            })
    }

    /// The encoded index and type of field `member` in the aggregate whose layout is `gid`.
    fn field_of(&self, gid: &TypeId, member: &str) -> Lowered<(u64, FieldTy)> {
        let (index, field) = self
            .layout_of(gid)
            .ok_or(Decline::TypeNotModelled {
                what: "a struct with no modelled layout",
            })?
            .fields
            .iter()
            .enumerate()
            .find(|(_, f)| f.name.as_ref() == member)
            .ok_or(Decline::TypeNotModelled {
                what: "a field not in the modelled layout",
            })?;
        Ok((encode_field_index(index), field.ty.clone()))
    }

    /// Read the field `member` of the aggregate that `base_reg` points to. A scalar field gives its
    /// element, a pointer field an opaque `!llvm.ptr`, and a by-value nested-aggregate field the
    /// whole `!llvm.struct` value.
    fn load_field(&mut self, base_reg: Register, gid: &TypeId, member: &str) -> Lowered<Val> {
        let (access, fty) = self.field_of(gid, member)?;
        let result_ty = match fty {
            FieldTy::Scalar(e) => LoweredTy::Scalar(e),
            FieldTy::Opaque => LoweredTy::Ptr,
            // The code generator stores an enum with no payloads as its `i32` tag.
            FieldTy::Nominal(n) if self.registry.is_payload_free_enum(n) => {
                LoweredTy::Scalar(ElementType::I32)
            }
            FieldTy::Nominal(nested_gid) => LoweredTy::Aggregate(nested_gid),
            FieldTy::Vector(elem, lanes) => LoweredTy::Vector { elem, lanes },
            // The layout holds the element and rank; the shape is in the declaration.
            FieldTy::Tensor(..) => {
                self.declared_field_ty(gid, member)
                    .ok_or(Decline::TypeNotModelled {
                        what: "a tensor field whose declared type is not modelled",
                    })?
            }
        };
        Ok(self.emit_typed(Opcode::FieldLoad, base_reg, Register(0), result_ty, access))
    }

    /// A `FieldAddr`: the address of the field selected by its encoded index.
    /// `gid` is the type of the field, which codegen uses to track the pointer.
    fn emit_field_addr(&mut self, base_reg: Register, gid: TypeId, access: u64) -> Register {
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(gid);
        let reg = Register(self.code.len() as u32);
        self.code.push(HirInstruction::new(
            Opcode::FieldAddr,
            base_reg,
            Register(0),
            type_idx,
            access,
        ));
        reg
    }

    /// Lower an `if`/`else` statement to basic blocks + branches (memory mode only, so mutated or
    /// cross-block locals are already in slots). Early `return` in a branch is honored: the trailing
    /// `Br` to the merge is skipped when the branch already terminated.
    fn lower_if(&mut self, e: &crate::syntax::IfExpr) -> Lowered<()> {
        // A folded `comptime` `if` is its surviving statements; the condition, which may be a
        // predicate only the checker decides (`Reachable<..>`), is not lowered.
        if let Some(block) = comptime_survivor(e) {
            return self.lower_block(block);
        }
        let cond = self.lower_expr(&e.cond)?;
        let then_b = self.new_block();
        let (else_b, merge_b) = match &e.else_block {
            Some(_) => (self.new_block(), self.new_block()),
            None => {
                let m = self.new_block();
                (m, m) // no else: the "else" edge goes straight to the merge block
            }
        };
        self.emit_effect(
            Opcode::CondBr,
            cond.reg,
            Register(0),
            pack_targets(then_b, else_b),
        );

        // then block
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), then_b as u64);
        self.lower_block(&e.then_block)?;
        if !self.block_terminated() {
            self.emit_effect(Opcode::Br, Register(0), Register(0), merge_b as u64);
        }

        // else block (only when distinct from the merge)
        if let Some(else_stmts) = &e.else_block {
            self.emit_effect(Opcode::BlockStart, Register(0), Register(0), else_b as u64);
            self.lower_block(else_stmts)?;
            if !self.block_terminated() {
                self.emit_effect(Opcode::Br, Register(0), Register(0), merge_b as u64);
            }
        }

        // merge block — subsequent statements continue here
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), merge_b as u64);
        Ok(())
    }

    /// One guarded arm of a statement `match`: branch on `cond` to the arm's body, which goes on
    /// to `merge`, or to the next arm's test, which continues in the else block.
    fn lower_guarded_arm(
        &mut self,
        cond: Register,
        arm: &crate::syntax::MatchArm,
        merge: u32,
        result: Option<Register>,
    ) -> Lowered<()> {
        let body_b = self.new_block();
        let next_b = self.new_block();
        self.emit_effect(
            Opcode::CondBr,
            cond,
            Register(0),
            pack_targets(body_b, next_b),
        );
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), body_b as u64);
        self.lower_match_arm(&arm.body, result)?;
        if !self.block_terminated() {
            self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
        }
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), next_b as u64);
        Ok(())
    }

    // The checker makes every value match exhaustive, so no path reaches this guard.
    fn emit_missing_match_value_guard(&mut self) {
        let cond = self.emit_value(
            Opcode::Const,
            Register(0),
            Register(0),
            ElementType::Bool,
            0,
        );
        let message = self.strings.len() as u64;
        self.strings
            .push("no match arm produced a value".to_string());
        self.emit_effect(Opcode::Abort, cond.reg, Register(0), message);
    }

    fn lower_match_arm(&mut self, body: &[Statement], result: Option<Register>) -> Lowered<()> {
        // In a drop, the slots that the pattern of this arm bound end with the arm. In the body
        // of a `spawn`, a slot is made where it is bound, so the end after the `match` would not
        // be in a block under it.
        let bound = match self.statement_slots.last_mut() {
            Some(slots) => std::mem::take(slots),
            None => Vec::new(),
        };
        match result {
            Some(slot) => self.lower_statements_into_slot(body, slot)?,
            None => self.lower_block(body)?,
        }
        if !self.block_terminated() {
            for slot in bound {
                self.emit_effect(Opcode::LifetimeEnd, slot, Register(0), 0);
            }
        }
        Ok(())
    }

    /// Lower a *statement-form* `match <subject> { <arms> }` over a payload-free enum (#227). The
    /// subject is an `i32` discriminant; each `EnumVariant` arm becomes a `cmp subject == ordinal` +
    /// conditional branch to the arm body (taken) or the next arm's test (else) — the same eq-compare
    /// chain the AST codegen emits; a literal arm over an integer subject is the same chain. A
    /// `Wildcard` arm is the unconditional default, and so is an identifier arm, with the subject
    /// bound under the name.
    fn lower_match(&mut self, m: &crate::syntax::MatchExpr) -> Lowered<()> {
        self.lower_match_with_result(m, None)
    }

    fn lower_match_with_result(
        &mut self,
        m: &crate::syntax::MatchExpr,
        result: Option<Register>,
    ) -> Lowered<()> {
        // A data-carrying enum match (`match o { Option<i32>::Some(v) => .. None => .. }`, #242): the
        // subject is a `{ tag, payload }` aggregate, dispatched on its tag field. Detected from the
        // first `EnumVariant` pattern naming an enum with a payload-carrying variant.
        if let Some(pattern_ty) = match_data_enum_type(m, self.registry) {
            // The subject retains concrete type arguments even when patterns still name generic parameters.
            // Else the pattern's own type, which can carry the arguments (`Option<i32>::None()`).
            let enum_ty = self.infer_ast_type(&m.expr).unwrap_or(pattern_ty);
            return self.lower_data_match(m, deref_to_pointee(&enum_ty), result);
        }
        let mut subj = self.lower_expr(&m.expr)?;
        // A reference to an enum with no payloads (`match self` with `self : &Op`) points to its
        // `i32` tag. Load the tag, as `*self` would.
        let through_a_reference = matches!(
            self.infer_ast_type(&m.expr),
            Some(Type::Borrow { ref inner, .. } | Type::Ref(ref inner, _) | Type::Pointer(ref inner, ..))
                if matches!(lowered_ty(inner, self.registry), Some(LoweredTy::Scalar(ElementType::I32)))
        );
        if matches!(subj.ty, LoweredTy::Ptr) && through_a_reference {
            let zero =
                self.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I32, 0);
            subj = self.emit_typed(
                Opcode::PtrIndex,
                subj.reg,
                zero.reg,
                LoweredTy::Scalar(ElementType::I32),
                0,
            );
        }
        // A match whose arms only bind the subject, as the checker writes for a `match` on a
        // string, compares nothing, so the subject can be of any type.
        let binds_only = m.arms.iter().all(|arm| {
            matches!(
                arm.pattern,
                crate::syntax::Pattern::Wildcard | crate::syntax::Pattern::Identifier(_, _)
            )
        });
        // The arms compare the subject with `==`: an enum tag, a number, or a `bool`.
        let subj_elem = match &subj.ty {
            LoweredTy::Scalar(e)
                if e.int_bits().is_some() || e.is_float() || *e == ElementType::Bool =>
            {
                e.clone()
            }
            _ if binds_only => ElementType::I32,
            _ => {
                return Err(Decline::Unsupported {
                    what: "a match subject that is not a number or a bool",
                })
            }
        };
        let merge = self.new_block();
        // Each arm is a block: its pattern's names and its `let`s end with it.
        let depth = self.block_frames.len();
        for arm in &m.arms {
            self.close_blocks_to(depth);
            self.open_block();
            match &arm.pattern {
                crate::syntax::Pattern::EnumVariant {
                    enum_name,
                    variant_name: variant,
                    payload,
                    ..
                } => {
                    if payload.as_ref().is_some_and(|p| !p.is_empty()) {
                        return Err(Decline::Unsupported {
                            what: "a tagged-union payload binding",
                        }); // tagged-union payload binding not modelled
                    }
                    // Absent from `enum_variants` => a data-carrying (or generic) enum: decline.
                    let variants = self.registry.enum_variants.get(enum_name).ok_or(
                        Decline::TypeNotModelled {
                            what: "an enum with no registered variants",
                        },
                    )?;
                    let ordinal = variants.iter().position(|v| v == variant).ok_or(
                        Decline::TypeNotModelled {
                            what: "a variant not in the enum",
                        },
                    )? as u64;
                    let tag = self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        ordinal,
                    );
                    let cond = self.emit_value(
                        Opcode::Cmp,
                        subj.reg,
                        tag.reg,
                        ElementType::Bool,
                        rel_code(&RelationalOp::Eq),
                    );
                    self.lower_guarded_arm(cond.reg, arm, merge, result)?;
                }
                // A literal arm (`0 => ..`): the same chain, with the literal as the tag.
                crate::syntax::Pattern::Literal(lit) => {
                    let mut lit_v = match &**lit {
                        // A number arm of a float `match` has the float's type: `0.1` read as
                        // an `f32` and then widened is not the `f64` 0.1. A number with no
                        // suffix has the type of the integer it is compared with: `2^127` read
                        // as an `i128` and then widened to a `u256` would turn negative.
                        Expr::Number(n)
                            if subj_elem.is_float()
                                || (n.ty.is_none()
                                    && subj_elem.int_bits().is_some()
                                    && subj_elem != ElementType::Bool) =>
                        {
                            self.lower_number_literal(n.value.as_ref(), &subj_elem)?
                        }
                        _ => self.lower_expr(lit)?,
                    };
                    match &lit_v.ty {
                        LoweredTy::Scalar(e) if *e == subj_elem => {}
                        // A literal with no suffix, at the width of the subject.
                        LoweredTy::Scalar(e)
                            if e.int_bits().is_some() && subj_elem.int_bits().is_some() =>
                        {
                            lit_v = self.emit_value(
                                Opcode::Cast,
                                lit_v.reg,
                                Register(0),
                                subj_elem.clone(),
                                0,
                            );
                        }
                        _ => {
                            return Err(Decline::TypeNotModelled {
                                what: "a literal match pattern of another type than the subject",
                            })
                        }
                    }
                    let cond = self.emit_value(
                        Opcode::Cmp,
                        subj.reg,
                        lit_v.reg,
                        ElementType::Bool,
                        rel_code(&RelationalOp::Eq),
                    );
                    self.lower_guarded_arm(cond.reg, arm, merge, result)?;
                }
                crate::syntax::Pattern::Tuple(_) => {
                    return Err(Decline::Unsupported {
                        what: "a tuple pattern on a scalar",
                    });
                }
                crate::syntax::Pattern::Wildcard => {
                    self.lower_match_arm(&arm.body, result)?;
                    if !self.block_terminated() {
                        self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
                    }
                    // A wildcard is the default; any later arm is unreachable.
                    break;
                }
                // An identifier arm is the default with the subject bound under the name.
                crate::syntax::Pattern::Identifier(name, local) => {
                    let local = self.declare(name, *local, None);
                    self.scope.insert(local, Binding::Reg(subj.clone()));
                    self.lower_match_arm(&arm.body, result)?;
                    if !self.block_terminated() {
                        self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
                    }
                    break;
                }
            }
        }
        self.close_blocks_to(depth);
        // No wildcard matched: the final else block falls through to the merge.
        if !self.block_terminated() {
            if result.is_some() {
                self.emit_missing_match_value_guard();
            }
            self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
        }
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), merge as u64);
        Ok(())
    }

    /// Bind the leaves of a payload pattern, projecting through borrows of a tuple.
    fn bind_payload_pattern(
        &mut self,
        pattern: &crate::syntax::Pattern,
        value: Val,
        ty: Type,
    ) -> Lowered<()> {
        match pattern {
            crate::syntax::Pattern::Wildcard => {}
            crate::syntax::Pattern::Identifier(name, local) => {
                let tensor = matches!(value.ty, LoweredTy::Tensor { .. });
                let local = self.declare(name, *local, Some(ty));
                self.bind_local(local, value, false, false);
                if tensor {
                    let reg = match self.scope.get(&local) {
                        Some(Binding::Reg(v)) => Some(v.reg),
                        Some(Binding::Slot { reg, .. }) => Some(*reg),
                        _ => None,
                    };
                    if let Some(reg) = reg {
                        self.payload_tensors.insert(reg.0);
                    }
                }
            }
            crate::syntax::Pattern::Tuple(parts) => {
                let LoweredTy::Aggregate(gid) =
                    self.lower_ty_synth(ty.behind_refs())
                        .ok_or(Decline::TypeNotModelled {
                            what: "a tuple payload with no layout",
                        })?
                else {
                    return Err(Decline::TypeNotModelled {
                        what: "a tuple payload that is not an aggregate",
                    });
                };
                let borrowed = matches!(ty, Type::Borrow { .. });
                let base = if borrowed {
                    let mut base = value.reg;
                    let mut current = &ty;
                    // The first reference is already a pointer. Each further reference lives
                    // in the slot that the previous one points at.
                    while let Type::Borrow { inner, .. } = current {
                        if !matches!(**inner, Type::Borrow { .. }) {
                            break;
                        }
                        let zero = self.emit_value(
                            Opcode::Const,
                            Register(0),
                            Register(0),
                            ElementType::I32,
                            0,
                        );
                        base = self
                            .emit_typed(Opcode::PtrIndex, base, zero.reg, LoweredTy::Ptr, 0)
                            .reg;
                        current = inner;
                    }
                    self.emit_typed(
                        Opcode::Cast,
                        base,
                        Register(0),
                        LoweredTy::Aggregate(gid),
                        0,
                    )
                    .reg
                } else {
                    let slot = self.emit_alloca(LoweredTy::Aggregate(gid));
                    self.emit_effect(Opcode::Store, slot.reg, value.reg, 0);
                    slot.reg
                };
                for (i, part) in parts.iter().enumerate() {
                    if matches!(part, crate::syntax::Pattern::Wildcard) {
                        continue;
                    }
                    let binding_ty =
                        ty.tuple_element_binding_type(i, 0)
                            .ok_or(Decline::TypeNotModelled {
                                what: "a tuple pattern with wrong arity",
                            })?;
                    let member = format!("_{i}");
                    let field = match &binding_ty {
                        // A tensor's borrow uses its descriptor, so read the field as a tensor.
                        Type::Borrow { inner, .. }
                            if borrowed && !matches!(inner.as_ref(), Type::Tensor(..)) =>
                        {
                            let (access, _) = self.field_of(&gid, &member)?;
                            let lty =
                                self.lower_ty_synth(inner).ok_or(Decline::TypeNotModelled {
                                    what: "a tuple field with no lowered type",
                                })?;
                            Val {
                                reg: self.emit_field_addr(base, lty.gid(), access),
                                ty: LoweredTy::Ptr,
                            }
                        }
                        _ => self.load_field(base, &gid, &member)?,
                    };
                    self.bind_payload_pattern(part, field, binding_ty)?;
                }
            }
            _ => {
                return Err(Decline::Unsupported {
                    what: "a refutable payload pattern",
                })
            }
        }
        Ok(())
    }

    /// Resolve the subject of a data-carrying-enum `match` to a pointer addressing its `{ tag, payload }`
    /// aggregate. Three shapes: `match o` (a local aggregate slot, via `lower_agg_base`); `match *self`
    /// (an `&Option<T>` receiver in an `Option` method — the pointer value *is* the slot, and the emitter
    /// tags the pointer param's pointee with the synthetic enum GID); and `match <value>` (a by-value
    /// enum — a call result or a by-value `self` — spilled to a fresh slot so its fields are addressable).
    /// The `*self`/by-value forms are what let `Option::is_none`/`is_some`/`unwrap` lower on flat. (#242)
    fn lower_data_match_slot(&mut self, subj: &Expr, gid: TypeId) -> Lowered<Register> {
        // `match *self`: the dereferenced pointer *is* the aggregate slot.
        if let Expr::Dereference(d) = subj {
            let v = self.lower_expr(&d.expr)?;
            return matches!(v.ty, LoweredTy::Ptr).then_some(v.reg).ok_or(
                Decline::TypeNotModelled {
                    what: "a match subject that is not a pointer",
                },
            );
        }
        // `match o`: a local aggregate slot (or a self-pointer to one).
        if let Ok((slot, _)) = self.lower_agg_base(subj) {
            return Ok(slot);
        }
        // `match &o` or `match &mut o`: the slot of the local, as for `match o`. This needs no AST
        // type of `o`, which a `let` of a `match` or an `if` value does not record.
        if let Expr::Borrow(b) = subj {
            if let Expr::Identifier(id) = &*b.expr {
                if let Some(Binding::Slot {
                    reg,
                    ty: LoweredTy::Aggregate(_),
                }) = self.binding_of(id).cloned()
                {
                    return Ok(reg);
                }
            }
        }
        // `match <value>`: a by-value enum aggregate — spill it to a slot to address its fields.
        let v = self.lower_expr(subj)?;
        if matches!(v.ty, LoweredTy::Aggregate(_)) {
            let slot = self.emit_alloca(LoweredTy::Aggregate(gid));
            self.emit_effect(Opcode::Store, slot.reg, v.reg, 0);
            return Ok(slot.reg);
        }
        Err(Decline::TypeNotModelled {
            what: "a match subject that is not an aggregate slot",
        })
    }

    /// Lower a statement-form `match` over a *data-carrying* enum aggregate (`Option<i32>`): resolve
    /// the subject to its `{ tag, payload }` slot, then for each `EnumVariant` arm compare the loaded
    /// tag against the variant's ordinal and, in the taken block, bind each payload pattern to the
    /// loaded payload field before running the arm body — the same tag-dispatch + `extractvalue` the
    /// AST codegen emits, but through the flat aggregate machinery. (#242)
    fn lower_data_match(
        &mut self,
        m: &crate::syntax::MatchExpr,
        enum_ty: &Type,
        result: Option<Register>,
    ) -> Lowered<()> {
        let (nominal, args) = match enum_ty {
            Type::GenericInstance(base, args) => (base.as_ref(), args.as_slice()),
            other => (other, &[][..]),
        };
        let (base, declaration) = self
            .registry
            .aggregate_identities()
            .resolve_base(nominal.into())
            .ok_or(Decline::TypeNotModelled {
                what: "a match subject with no concrete enum type",
            })?;
        let gid =
            self.enum_instance_layout_of(declaration, args)
                .ok_or(Decline::TypeNotModelled {
                    what: "an enum with no modelled instance layout",
                })?;
        let slot = self.lower_data_match_slot(&m.expr, gid)?;
        let subject_is_mut = matches!(
            self.infer_ast_type(&m.expr),
            Some(Type::Borrow { is_mut: true, .. })
        );
        let registry = self.registry;
        let data = registry
            .enum_data
            .get(base.as_ref())
            .ok_or(Decline::TypeNotModelled {
                what: "an enum with no registered data",
            })?;
        let layout_index = *self
            .agg_layout_indices
            .get(&gid)
            .expect("a generated enum layout exists after successful layout resolution");
        // Maps the enum's generic names to this instance's types, to find each payload's type.
        let generic_args: HashMap<_, _> = data
            .generics
            .iter()
            .cloned()
            .zip(args.iter().cloned())
            .collect();
        let merge = self.new_block();
        // The variants that no earlier arm takes. An arm that takes the last of them needs no test:
        // the tag of a value is always one of its variants.
        let mut untaken = vec![true; data.variants.len()];
        // Each arm is a block: its pattern's names and its `let`s end with it.
        let depth = self.block_frames.len();
        for arm in &m.arms {
            self.close_blocks_to(depth);
            self.open_block();
            match &arm.pattern {
                crate::syntax::Pattern::EnumVariant {
                    variant_name: variant,
                    payload: payload_pats,
                    ..
                } => {
                    let ordinal = data
                        .variants
                        .iter()
                        .position(|(n, _)| n.as_ref() == variant.as_ref())
                        .ok_or(Decline::TypeNotModelled {
                            what: "a variant not in the enum",
                        })? as u64;
                    let takes_variant = payload_pats
                        .iter()
                        .flatten()
                        .all(crate::syntax::Pattern::is_binding_pattern);
                    let last_variant = takes_variant
                        && untaken[ordinal as usize]
                        && untaken.iter().filter(|&&u| u).count() == 1;
                    if takes_variant {
                        untaken[ordinal as usize] = false;
                    }
                    let next_b = if last_variant {
                        None
                    } else {
                        let cond = self.emit_variant_test(slot, gid, ordinal)?;
                        let body_b = self.new_block();
                        let next_b = self.new_block();
                        self.emit_effect(
                            Opcode::CondBr,
                            cond.reg,
                            Register(0),
                            pack_targets(body_b, next_b),
                        );
                        self.emit_effect(
                            Opcode::BlockStart,
                            Register(0),
                            Register(0),
                            body_b as u64,
                        );
                        Some(next_b)
                    };
                    // Void payloads have names but occupy no storage fields.
                    if let Some(pats) = payload_pats {
                        let mut field = 0;
                        for (i, pat) in pats.iter().enumerate() {
                            let payload_type = data.variants[ordinal as usize]
                                .1
                                .get(i)
                                .ok_or(Decline::Unsupported {
                                    what: "an enum pattern with too many payload patterns",
                                })?
                                .substitute(&generic_args);
                            if crate::syntax::is_void_ty(&payload_type) {
                                if !matches!(pat, crate::syntax::Pattern::Wildcard) {
                                    let placeholder = self.emit_value(
                                        Opcode::Const,
                                        Register(0),
                                        Register(0),
                                        ElementType::I32,
                                        0,
                                    );
                                    self.bind_payload_pattern(pat, placeholder, payload_type)?;
                                }
                                continue;
                            }
                            let payload_field = field;
                            field += 1;
                            if !matches!(pat, crate::syntax::Pattern::Wildcard) {
                                let payloads = self.agg_layouts[layout_index]
                                    .variant_payloads
                                    .get(ordinal as usize)
                                    .ok_or(Decline::TypeNotModelled {
                                        what: "an enum payload type that is not laid out",
                                    })?;
                                // This variant's payload type, not the slot's.
                                let payload_type = payloads[payload_field].ty.clone();
                                let lty = self.payload_lowered_ty(&payload_type).ok_or(
                                    Decline::TypeNotModelled {
                                        what: "an enum payload type that is not modelled",
                                    },
                                )?;
                                if m.binds_references {
                                    let addr_gid =
                                        match &lty {
                                            LoweredTy::Aggregate(gid) => *gid,
                                            LoweredTy::Scalar(e) => scalar_gid(e),
                                            LoweredTy::Ptr => ptr_gid(),
                                            _ => return Err(Decline::TypeNotModelled {
                                                what: "a reference to an enum payload of this type",
                                            }),
                                        };
                                    let access = self.enum_payload_field(gid, payload_field)?;
                                    let reg = self.emit_field_addr(slot, addr_gid, access);
                                    self.bind_payload_pattern(
                                        pat,
                                        Val {
                                            reg,
                                            ty: LoweredTy::Ptr,
                                        },
                                        Type::Borrow {
                                            inner: Box::new(payload_type),
                                            mem_space: None,
                                            is_mut: subject_is_mut,
                                            region_id: 0,
                                        },
                                    )?;
                                    continue;
                                }
                                let pval = self.emit_typed(
                                    Opcode::EnumPayloadLoad,
                                    slot,
                                    Register(0),
                                    lty,
                                    EnumPayloadIndex {
                                        variant: u32::try_from(ordinal)
                                            .expect("enum variant fits in u32"),
                                        field: u32::try_from(payload_field)
                                            .expect("enum payload field fits in u32"),
                                    }
                                    .encode(),
                                );
                                self.bind_payload_pattern(pat, pval, payload_type)?;
                            }
                        }
                    }
                    self.lower_match_arm(&arm.body, result)?;
                    if !self.block_terminated() {
                        self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
                    }
                    match next_b {
                        Some(next_b) => self.emit_effect(
                            Opcode::BlockStart,
                            Register(0),
                            Register(0),
                            next_b as u64,
                        ),
                        // Every variant is taken, so any later arm is unreachable.
                        None => break,
                    }
                }
                crate::syntax::Pattern::Wildcard => {
                    self.lower_match_arm(&arm.body, result)?;
                    if !self.block_terminated() {
                        self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
                    }
                    break;
                }
                // The default with the subject under the name. The checker writes one for a `_`
                // that must drop the payloads that the other arms did not take.
                crate::syntax::Pattern::Identifier(name, local) => {
                    let local = self.declare(name, *local, Some(enum_ty.clone()));
                    self.scope.insert(
                        local,
                        Binding::Slot {
                            reg: slot,
                            ty: LoweredTy::Aggregate(gid),
                        },
                    );
                    self.lower_match_arm(&arm.body, result)?;
                    if !self.block_terminated() {
                        self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
                    }
                    break;
                }
                _ => {
                    return Err(Decline::Unsupported {
                        what: "this match arm shape",
                    })
                }
            }
        }
        self.close_blocks_to(depth);
        if !self.block_terminated() {
            if result.is_some() {
                self.emit_missing_match_value_guard();
            }
            self.emit_effect(Opcode::Br, Register(0), Register(0), merge as u64);
        }
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), merge as u64);
        Ok(())
    }

    /// Lower a value-position `if` into `slot`: each branch stores its trailing value into `slot`,
    /// then the merge block continues (a following `SlotLoad` yields the result). A value `if` must be
    /// total, so an `else` is required. (#201)
    fn lower_if_into_slot(&mut self, e: &crate::syntax::IfExpr, slot: Register) -> Lowered<()> {
        // A folded `comptime` `if` is its surviving block; the condition is not evaluated.
        if let Some(block) = comptime_survivor(e) {
            return self.lower_block_into_slot(block, slot);
        }
        let else_stmts = e.else_block.as_ref().ok_or(Decline::Unsupported {
            what: "an if with no else in value position",
        })?;
        let cond = self.lower_expr(&e.cond)?;
        let then_b = self.new_block();
        let else_b = self.new_block();
        let merge_b = self.new_block();
        self.emit_effect(
            Opcode::CondBr,
            cond.reg,
            Register(0),
            pack_targets(then_b, else_b),
        );

        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), then_b as u64);
        self.lower_block_into_slot(&e.then_block, slot)?;
        if !self.block_terminated() {
            self.emit_effect(Opcode::Br, Register(0), Register(0), merge_b as u64);
        }

        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), else_b as u64);
        self.lower_block_into_slot(else_stmts, slot)?;
        if !self.block_terminated() {
            self.emit_effect(Opcode::Br, Register(0), Register(0), merge_b as u64);
        }

        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), merge_b as u64);
        Ok(())
    }

    /// Lower a branch block whose trailing semicolon-less expression is the branch's value, stored into
    /// `slot`. Leading statements lower normally; declines if the block has no trailing value. Both
    /// branches of a value-`if` already agree on the result type — the checker reconciles them and
    /// types a literal branch to the result (no implicit conversion, #240) — so the value is stored
    /// directly.
    fn lower_block_into_slot(&mut self, stmts: &[Statement], slot: Register) -> Lowered<()> {
        self.scoped(|me| me.lower_statements_into_slot(stmts, slot))
    }

    fn lower_statements_into_slot(&mut self, stmts: &[Statement], slot: Register) -> Lowered<()> {
        let n = stmts.len();
        for (i, s) in stmts.iter().enumerate() {
            if i + 1 == n {
                if let Statement::ExprStmt(es) = s {
                    if !es.has_semi {
                        let mut v = self.lower_block_value(&es.expr)?;
                        // Construction gives an address. Store the struct value, not its address.
                        if construction_tail(&es.expr) && matches!(v.ty, LoweredTy::Aggregate(_)) {
                            v = self.emit_typed(
                                Opcode::SlotLoad,
                                v.reg,
                                Register(0),
                                v.ty.clone(),
                                0,
                            );
                        }
                        self.emit_effect(Opcode::Store, slot, v.reg, 0);
                        self.drop_temps_here(None);
                        return self.run_queued_drops();
                    }
                    // A call that never returns, `todo()`, ends the branch: no value is stored,
                    // and control never reaches the merge.
                    if self.is_never_call(&es.expr) {
                        return self.lower_stmt(s);
                    }
                }
                // A `return`, `break` or `continue` leaves the branch with no value.
                if matches!(
                    s,
                    Statement::Return(_) | Statement::Break(_) | Statement::Continue(_)
                ) {
                    return self.lower_stmt(s);
                }
                return Err(Decline::Unsupported {
                    what: "a branch whose last statement is not a value",
                }); // last stmt isn't a trailing value expression
            }
            self.lower_stmt(s)?;
        }
        Err(Decline::Unsupported {
            what: "an empty branch in value position",
        }) // empty branch has no value
    }

    /// Whether `e` is a call that never returns: `abort()`, `panic(msg)`, or a function declared
    /// `-> !`.
    fn is_never_call(&self, e: &Expr) -> bool {
        let Expr::FunctionCall(fc) = e else {
            return false;
        };
        crate::syntax::is_abort_or_panic(fc)
            || (fc.local.is_none()
                && (self.registry.fn_sigs.get(fc.name.as_ref()))
                    .is_some_and(|sig| crate::syntax::is_never_ty(&sig.ret_ty)))
    }

    /// Lower a short-circuit logical op (`a && b`, `a || b`) to the same branch skeleton the AST
    /// codegen uses (#239): evaluate the left operand, and only evaluate the right when it can change
    /// the result — otherwise take the short-circuit constant. The `bool` result flows through a slot
    /// (as the value-`if` does), so this needs the memory model; `body_has_control_flow` forces a
    /// function containing a logical op into it, so the `!self.memory` guard is a defensive decline.
    fn lower_logical(&mut self, e: &crate::syntax::LogicalOpExpr) -> Lowered<Val> {
        if !self.memory {
            return Err(Decline::NeedsMemoryMode {
                construct: "a logical operator",
            });
        }
        let slot = self.emit_alloca(LoweredTy::Scalar(ElementType::Bool));
        let lhs = self.lower_expr(&e.lhs)?;
        let lhs = self.read_rank0(lhs);
        let rhs_b = self.new_block();
        let short_b = self.new_block();
        let merge_b = self.new_block();
        // `&&`: left true -> evaluate right; left false -> short-circuit to `false`.
        // `||`: left true -> short-circuit to `true`; left false -> evaluate right.
        let (then_b, else_b) = match e.op {
            LogicalOp::And => (rhs_b, short_b),
            LogicalOp::Or => (short_b, rhs_b),
        };
        self.emit_effect(
            Opcode::CondBr,
            lhs.reg,
            Register(0),
            pack_targets(then_b, else_b),
        );

        // The right operand determines the result.
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), rhs_b as u64);
        let rhs = self.lower_expr(&e.rhs)?;
        let rhs = self.read_rank0(rhs);
        self.emit_effect(Opcode::Store, slot.reg, rhs.reg, 0);
        self.emit_effect(Opcode::Br, Register(0), Register(0), merge_b as u64);

        // The short-circuit constant: `false` for `&&`, `true` for `||`.
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), short_b as u64);
        let imm = match e.op {
            LogicalOp::And => 0,
            LogicalOp::Or => 1,
        };
        let konst = self.emit_value(
            Opcode::Const,
            Register(0),
            Register(0),
            ElementType::Bool,
            imm,
        );
        self.emit_effect(Opcode::Store, slot.reg, konst.reg, 0);
        self.emit_effect(Opcode::Br, Register(0), Register(0), merge_b as u64);

        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), merge_b as u64);
        Ok(self.emit_value(
            Opcode::SlotLoad,
            slot.reg,
            Register(0),
            ElementType::Bool,
            0,
        ))
    }

    /// Lower an infinite `loop { body }`: a header block the body branches back to, plus an exit
    /// block that `break` targets. `continue` re-enters the header.
    fn lower_loop(&mut self, body: &[Statement]) -> Lowered<()> {
        let header = self.new_block();
        let exit = self.new_block();
        self.emit_effect(Opcode::Br, Register(0), Register(0), header as u64);
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), header as u64);
        self.loop_stack.push((header, exit)); // continue -> header, break -> exit
        self.lower_block(body)?;
        self.loop_stack.pop();
        // Back-edge, unless the body already terminated every path (e.g. ended in `break`/`return`).
        if !self.block_terminated() {
            self.emit_effect(Opcode::Br, Register(0), Register(0), header as u64);
        }
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), exit as u64);
        Ok(())
    }

    /// Lower `for i in a..b { body }` over a scalar exclusive range. The induction variable and the
    /// (once-evaluated) bound live in slots so they cross blocks; `continue` targets the increment
    /// latch (so it doesn't skip the step), `break` the exit.
    /// The loop variable is a binding of its own: an outer variable of the same name is out of
    /// sight in the body and means what it did before once the loop ends, as in Rust.
    fn lower_for(&mut self, f: &crate::syntax::ForLoopStmt) -> Lowered<()> {
        let kind = f.across.as_ref().and_then(|a| a.kind);
        self.across.kinds.extend(kind);
        let lowered = match kind {
            Some(kind) if self.across.lanes > 0 => self.lower_across_for(f, kind),
            _ => self.lower_plain_for(f),
        };
        if kind.is_some() {
            self.across.kinds.pop();
        }
        lowered
    }

    fn declare_loop_variable(
        &mut self,
        f: &crate::syntax::ForLoopStmt,
        ty: Option<Type>,
    ) -> LocalId {
        self.declare(&f.iter.as_str().into(), f.local, ty)
    }

    fn lower_plain_for(&mut self, f: &crate::syntax::ForLoopStmt) -> Lowered<()> {
        let range = self.overlap_range(f);
        self.range_loops.extend(range);
        let lowered = self.scoped(|me| me.lower_for_loop(f));
        if range.is_some() {
            self.range_loops.pop();
        }
        lowered
    }

    /// `(i, n)` for `for i in k..n` with a number `k` of at least 0: in the body, `i` is in the
    /// first `n` elements.
    fn overlap_range(&self, f: &crate::syntax::ForLoopStmt) -> Option<(LocalId, LocalId)> {
        let Expr::Range(range) = &*f.iterable else {
            return None;
        };
        let (Expr::Number(start), Expr::Identifier(end)) = (&*range.start, &*range.end) else {
            return None;
        };
        if !start.value.parse::<i64>().is_ok_and(|v| v >= 0) {
            return None;
        }
        let i = f.local.expect("a `for` variable has an ID");
        Some((i, self.local_of(end)?))
    }

    /// The `!overlaps` clause that covers the access `base[index]`, and whether `base` is its
    /// second pointer: `index` is the variable of a `for index in 0..n` around the access, with
    /// the clause's `n`.
    fn overlap_access(&self, ix: &crate::syntax::IndexAccessExpr) -> Option<(usize, bool)> {
        let (Expr::Identifier(base), Expr::Identifier(index)) = (&*ix.base, &*ix.index) else {
            return None;
        };
        let (base, index) = (self.local_of(base)?, self.local_of(index)?);
        self.overlap_clauses
            .iter()
            .enumerate()
            .find_map(|(k, (p, q, n))| {
                let second = if base == *p {
                    false
                } else if base == *q {
                    true
                } else {
                    return None;
                };
                let in_range = self
                    .range_loops
                    .iter()
                    .any(|(i, len)| *i == index && len == n);
                in_range.then_some((k, second))
            })
    }

    fn lower_for_loop(&mut self, f: &crate::syntax::ForLoopStmt) -> Lowered<()> {
        // Taken (not read) so the tag cannot leak into the nested loops this body lowers.
        let stride = std::mem::take(&mut self.stride_next_for);
        let across = self.across.next_loop.take();
        // The checker's two-level plan names its loops by source position, which is exact and
        // nesting-proof: the block loop and each thread loop pick up their own tag kind, and
        // every other loop -- including sequential loops BETWEEN the two levels -- gets none.
        let plan_kind = match &self.stride_plan {
            Some(p) if p.block == f.span => Some((IMM_BLOCK_INIT, IMM_BLOCK_STEP)),
            Some(p) if p.threads.contains(&f.span) => Some((IMM_THREAD_INIT, IMM_THREAD_STEP)),
            _ => None,
        };
        let Expr::Range(range) = &*f.iterable else {
            // A non-range iterable is an iterator (`for x in v.iter()`): the sugar over
            // `loop { match it.next() { Some(x) => body, None => break } }`. (#242)
            return self.lower_for_iterator(f);
        };
        let start = self.lower_expr(&range.start)?;
        if let Some((lo, hi)) = f.unroll {
            let LoweredTy::Scalar(elem) = start.ty else {
                return Err(Decline::TypeNotModelled {
                    what: "a range over a non-scalar",
                });
            };
            return self.lower_unrolled_for(f, elem, lo, hi);
        }
        let end = self.lower_expr(&range.end)?;
        let elem = match &start.ty {
            LoweredTy::Scalar(e) => e.clone(),
            // ranges are over scalars
            LoweredTy::Aggregate(_)
            | LoweredTy::Tensor { .. }
            | LoweredTy::Ptr
            | LoweredTy::Vector { .. } => {
                return Err(Decline::TypeNotModelled {
                    what: "a range over a non-scalar",
                })
            }
        };
        if plan_kind.is_none()
            && !stride
            && across.is_none()
            && self.affine_loop(f, &start, &end, &elem)
        {
            return self.lower_affine_for(f, start, end, elem);
        }
        // Induction variable `i` and the loop bound both need to survive across blocks -> slots.
        let i_slot = self.bind_for_slot(f, &elem);
        // An `across` loop starts at its own pass and steps over the passes of the others.
        let (start, step) = match across {
            Some((offset, step)) => {
                if elem.int_bits().is_none() || elem == ElementType::Bool {
                    return Err(Decline::Unsupported {
                        what: "an `across` loop over a range that is not of integers",
                    });
                }
                let offset = self.widen_index(offset, &elem);
                let step = self.widen_index(step, &elem);
                let first = self.emit_value(Opcode::Add, start.reg, offset.reg, elem.clone(), 0);
                (first, Some(step))
            }
            None => (start, None),
        };
        // The bound tag rides alongside the init/step pair, but only for the two loop kinds a
        // host worker can own whole: the single-level stridable loop, and the block loop of a
        // two-level region. A thread-mapped loop gets none -- see `IMM_BLOCK_BOUND`.
        let (init_imm, step_imm, bound_imm) = match plan_kind {
            Some((IMM_BLOCK_INIT, IMM_BLOCK_STEP)) => {
                (IMM_BLOCK_INIT, IMM_BLOCK_STEP, IMM_BLOCK_BOUND)
            }
            Some((init, step)) => (init, step, 0),
            None if stride => (IMM_PARALLEL_INIT, IMM_PARALLEL_STEP, IMM_PARALLEL_BOUND),
            None => (0, 0, 0),
        };
        self.emit_effect(Opcode::Store, i_slot.reg, start.reg, init_imm);
        let end_slot = self.emit_alloca(LoweredTy::Scalar(elem.clone()));
        self.emit_effect(Opcode::Store, end_slot.reg, end.reg, bound_imm);

        let header = self.new_block();
        let body_b = self.new_block();
        let latch = self.new_block();
        let exit = self.new_block();

        self.emit_effect(Opcode::Br, Register(0), Register(0), header as u64);
        // header: cond = i < end
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), header as u64);
        let i_val = self.emit_value(Opcode::SlotLoad, i_slot.reg, Register(0), elem.clone(), 0);
        let end_val = self.emit_value(Opcode::SlotLoad, end_slot.reg, Register(0), elem.clone(), 0);
        let cond = self.emit_value(
            Opcode::Cmp,
            i_val.reg,
            end_val.reg,
            ElementType::Bool,
            rel_code(&RelationalOp::Lt),
        );
        self.emit_effect(
            Opcode::CondBr,
            cond.reg,
            Register(0),
            pack_targets(body_b, exit),
        );

        // body
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), body_b as u64);
        self.loop_stack.push((latch, exit)); // continue -> latch, break -> exit
        self.lower_block(&f.body)?;
        self.loop_stack.pop();
        if !self.block_terminated() {
            self.emit_effect(Opcode::Br, Register(0), Register(0), latch as u64);
        }

        // latch: i = i + 1; back to header
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), latch as u64);
        let i2 = self.emit_value(Opcode::SlotLoad, i_slot.reg, Register(0), elem.clone(), 0);
        let one = match step {
            Some(step) => step,
            None => self.emit_value(Opcode::Const, Register(0), Register(0), elem.clone(), 1),
        };
        let inc = self.emit_value(Opcode::Add, i2.reg, one.reg, elem, step_imm);
        self.emit_effect(Opcode::Store, i_slot.reg, inc.reg, 0);
        if let Some(kind) = f
            .across
            .as_ref()
            .filter(|a| a.auto_schedule)
            .and_then(|a| a.kind)
        {
            let hint = match kind {
                crate::arch::LevelKind::Blocks => crate::bytecode::LOOP_HINT_BLOCKS,
                crate::arch::LevelKind::Subgroups => crate::bytecode::LOOP_HINT_SUBGROUPS,
                crate::arch::LevelKind::Lanes => crate::bytecode::LOOP_HINT_LANES,
            };
            self.emit_effect(Opcode::LoopHint, Register(0), Register(0), hint);
        }
        self.emit_effect(Opcode::Br, Register(0), Register(0), header as u64);

        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), exit as u64);
        Ok(())
    }

    /// Bind the variable of a `for` loop to a slot of its own, and return the slot.
    fn bind_for_slot(&mut self, f: &crate::syntax::ForLoopStmt, elem: &ElementType) -> Val {
        let ty = LoweredTy::Scalar(elem.clone());
        let local = self.declare_loop_variable(f, None);
        let slot = self.emit_local_slot(Some(local), ty.clone());
        self.scope
            .insert(local, Binding::Slot { reg: slot.reg, ty });
        slot
    }

    /// A loop whose variable indexes a register tensor: the body once for each pass, with the
    /// variable a constant in each, so every index into the tensor is a constant. `continue`
    /// goes to the next pass and `break` to the end.
    fn lower_unrolled_for(
        &mut self,
        f: &crate::syntax::ForLoopStmt,
        elem: ElementType,
        lo: i64,
        hi: i64,
    ) -> Lowered<()> {
        let i_slot = self.bind_for_slot(f, &elem);
        let exit = self.new_block();
        for pass in lo..hi {
            let value = self.emit_value(
                Opcode::Const,
                Register(0),
                Register(0),
                elem.clone(),
                pass as u64,
            );
            self.emit_effect(Opcode::Store, i_slot.reg, value.reg, 0);
            let next = self.new_block();
            self.loop_stack.push((next, exit));
            self.lower_block(&f.body)?;
            self.loop_stack.pop();
            if !self.block_terminated() {
                self.emit_effect(Opcode::Br, Register(0), Register(0), next as u64);
            }
            self.emit_effect(Opcode::BlockStart, Register(0), Register(0), next as u64);
        }
        self.emit_effect(Opcode::Br, Register(0), Register(0), exit as u64);
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), exit as u64);
        Ok(())
    }

    /// Lower `for x in <iterator> { body }` — the sugar over
    /// `loop { match it.next() { Some(x) => body; None => break } }`. The iterator is spilled to a
    /// slot (so `next(&mut it)` can mutate it across iterations); each round calls the monomorphized
    /// `next`, spills its `Option<Element>` result, loads the tag, and dispatches: on `Some` it binds
    /// `x` to the payload and runs the body (branching back to the header), on `None` it exits. This is
    /// the flat-model counterpart of the AST codegen's generic-iterator loop (#242).
    fn lower_for_iterator(&mut self, f: &crate::syntax::ForLoopStmt) -> Lowered<()> {
        // The iterator value (`v.iter()` -> `VecIter<i32>`) and its monomorphized `next`.
        let iter_ast_ty = self
            .infer_ast_type(&f.iterable)
            .ok_or(Decline::TypeNotModelled {
                what: "an iterable whose type cannot be inferred",
            })?;
        let (next_gid, opt_ty) = self.find_iterator_next(&iter_ast_ty)?;
        // `next` returns `Option<T>`, which the checker hands over as a `GenericInstance` carrying
        // its base and argument. Take them from the type rather than from its rendering.
        let (base, args) = match &opt_ty {
            Type::GenericInstance(b, a) => match b.as_ref() {
                Type::Enum(n, _) | Type::Struct(n, _) => (n.as_ref(), a.as_slice()),
                _ => {
                    return Err(Decline::TypeNotModelled {
                        what: "an iterator whose next returns an unnamed instance",
                    })
                }
            },
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "an iterator whose next does not return a generic instance",
                })
            }
        };
        let enum_gid =
            self.enum_instance_layout_of(base, args)
                .ok_or(Decline::TypeNotModelled {
                    what: "an enum with no modelled instance layout",
                })?;
        // `Some`'s discriminant ordinal (the payload-carrying variant).
        let data = self
            .registry
            .enum_data
            .get(base)
            .ok_or(Decline::TypeNotModelled {
                what: "an enum with no registered data",
            })?;
        let some_ord = data
            .variants
            .iter()
            .position(|(_, p)| !p.is_empty())
            .ok_or(Decline::TypeNotModelled {
                what: "an option-like enum with no payload variant",
            })? as u64;
        let payload_type = self
            .generated_layout(enum_gid)
            .and_then(|layout| layout.variant_payloads.get(some_ord as usize))
            .and_then(|payloads| payloads.first())
            .map(|payload| payload.ty.clone())
            .ok_or(Decline::TypeNotModelled {
                what: "an enum payload type that is not laid out",
            })?;

        // A loop over a variable advances that variable, so what it has not handed out is
        // still there for its drop after the loop. Any other iterator gets a slot of its own.
        let in_place = match &*f.iterable {
            Expr::Identifier(id) => match self.binding_of(id) {
                Some(Binding::Slot { reg, .. }) => Some(*reg),
                _ => None,
            },
            _ => None,
        };
        let it_slot = match in_place {
            Some(reg) => Val {
                reg,
                ty: LoweredTy::Ptr,
            },
            None => {
                let iter_val = self.lower_expr(&f.iterable)?;
                if !matches!(iter_val.ty, LoweredTy::Aggregate(_)) {
                    return Err(Decline::TypeNotModelled {
                        what: "a for-loop iterator that is not an aggregate",
                    });
                }
                let it_slot = self.emit_alloca(iter_val.ty.clone());
                self.emit_effect(Opcode::Store, it_slot.reg, iter_val.reg, 0);
                it_slot
            }
        };

        let header = self.new_block();
        let body_b = self.new_block();
        let exit = self.new_block();
        self.emit_effect(Opcode::Br, Register(0), Register(0), header as u64);
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), header as u64);

        // `opt = next(&mut it)`: the iterator slot pointer is the `&mut self` argument.
        self.emit_effect(Opcode::Arg, it_slot.reg, Register(0), 0);
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(next_gid);
        let call_reg = Register(self.code.len() as u32);
        self.code.push(HirInstruction::new(
            Opcode::Call,
            Register(0),
            Register(0),
            type_idx,
            1,
        ));
        // Spill the returned `Option` to a slot so its tag/payload fields are addressable.
        let opt_slot = self.emit_alloca(LoweredTy::Aggregate(enum_gid));
        self.emit_effect(Opcode::Store, opt_slot.reg, call_reg, 0);

        // Dispatch on the variant: `Some` -> body, else -> exit.
        let cond = self.emit_variant_test(opt_slot.reg, enum_gid, some_ord)?;
        self.emit_effect(
            Opcode::CondBr,
            cond.reg,
            Register(0),
            pack_targets(body_b, exit),
        );

        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), body_b as u64);
        // Bind the loop variable to the payload. An instance payload, such as the
        // `Tuple2<i64, i64>` that `zip` gives, gets its own layout, as in a `match`.
        let lty = self
            .payload_lowered_ty(&payload_type)
            .ok_or(Decline::TypeNotModelled {
                what: "an enum payload type that is not modelled",
            })?;
        let x = self.emit_typed(
            Opcode::EnumPayloadLoad,
            opt_slot.reg,
            Register(0),
            lty,
            EnumPayloadIndex {
                variant: u32::try_from(some_ord).expect("enum variant fits in u32"),
                field: 0,
            }
            .encode(),
        );
        // The loop variable has the item type, so `*x` knows what it points to when the item
        // is a reference (`Vec::iter` hands out `&T`).
        let item = match args {
            [item] => Some(item.clone()),
            _ => None,
        };
        let local = self.declare_loop_variable(f, item);
        self.bind_local(local, x, false, false);
        self.loop_stack.push((header, exit)); // continue -> header, break -> exit
        self.lower_block(&f.body)?;
        self.loop_stack.pop();
        if !self.block_terminated() {
            self.emit_effect(Opcode::Br, Register(0), Register(0), header as u64);
        }
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), exit as u64);
        Ok(())
    }

    /// Find the monomorphized `next` for an iterator type (`VecIter<i32>` -> `VecIter$i32$next$i32`):
    /// its callee GID and `Option<Element>` return type. The name starts with the whole mangled
    /// type, so `Take<Map<.., Closure1<i64, i64>>>` and `Take<Map<.., Closure1<i64, i32>>>` find
    /// their own `next`. Matching on the base name alone picked either one.
    fn find_iterator_next(&self, iter_ty: &Type) -> Lowered<(TypeId, Type)> {
        let pointee = deref_to_pointee(iter_ty);
        nominal_name_and_args(pointee).ok_or(Decline::TypeNotModelled {
            what: "an iterator that is not a nominal type",
        })?;
        let method = format!("{}$next", crate::syntax::types::Mangle::mangle(pointee));
        let instance = format!("{method}$");
        let mut found =
            self.registry.fn_sigs.iter().filter(|(name, _)| {
                name.as_ref() == method || name.as_ref().starts_with(&instance)
            });
        let (_, sig) = found.next().ok_or(Decline::TypeNotModelled {
            what: "an iterator type with no next function",
        })?;
        if found.next().is_some() {
            return Err(Decline::TypeNotModelled {
                what: "an iterator type with more than one next function",
            });
        }
        Ok((sig.gid, sig.ret_ty.clone()))
    }

    /// Lower `spawn on (<topology>) { body }` into a `Spawn`/`SpawnEnd`-delimited region carrying the
    /// topology dispatch id. The body may use control flow (`for`/`loop`/`if`) and the enclosing
    /// function may be in memory mode — the flat emitter materializes the body as the `vx.spawn` op's
    /// nested MLIR region, so the region's blocks are self-contained (#226). A value-producing spawn
    /// yields its tail expression as the `SpawnEnd` value.
    ///
    /// The region's outermost loop may also have been proved to have disjoint iterations, which
    /// the checker recorded on the statement: the loop is then tagged for the device pipeline to
    /// grid-stride. Whether the proof was declined or accepted, the lowered body is
    /// identical apart from two inert `imm` bits and the `SpawnEnd`'s trip count — the host path
    /// never changes.
    ///
    /// In expression position the region's tail is its value: the `SpawnEnd` carries it as
    /// `operand1` and is typed with it, so the end instruction's register is the value. In
    /// statement position a tail is the last thing the region does -- a trailing `if` with no
    /// semicolon, or a nested spawn -- and lowers as the statement it is.
    fn lower_spawn(
        &mut self,
        s: &crate::syntax::SpawnOnExpr,
        want_value: bool,
    ) -> Lowered<Option<Val>> {
        if want_value && s.ret.is_none() {
            return Err(Decline::Unsupported {
                what: "a spawn expression whose region has no value",
            });
        }
        let top_id = crate::arch::topology_dispatch_id(&s.top) as u32 as u64;
        let name = self.strings.len() as u64 + 1;
        self.strings.push(s.top.display_name());
        // The string after the name is the line of the `spawn`. A runtime error names it.
        self.strings.push(s.span.line.to_string());
        // The host computes the launch shape before the region starts, from the loops of blocks
        // of a region with `across` loops (#252), whose block has a number of lanes.
        let lanes = across_block_lanes(&s.stmts);
        let mut shape = Vec::new();
        if let Some(lanes) = lanes {
            let mut axis = 0;
            let mut level = Some(s.stmts.as_slice());
            while let Some(f) = level.and_then(blocks_loop) {
                let Expr::Range(range) = &*f.iterable else {
                    return Err(crate::emitter_gap!());
                };
                let size = match f.across.as_ref().and_then(|a| a.share.as_deref()) {
                    Some(n) => self.lower_expr(n)?,
                    None if matches!(&*range.start, Expr::Number(n) if n.value.as_ref() == "0") => {
                        self.lower_expr(&range.end)?
                    }
                    None => {
                        let end = self.lower_expr(&range.end)?;
                        let start = self.lower_expr(&range.start)?;
                        self.emit_value(Opcode::Sub, end.reg, start.reg, ElementType::I32, 0)
                    }
                };
                let size = self.read_rank0(size);
                let size = self.launch_count(size, f.span.line)?;
                shape.push((axis, size));
                axis += 1;
                level = Some(f.body.as_slice());
            }
            let block = self.emit_value(
                Opcode::Const,
                Register(0),
                Register(0),
                ElementType::I32,
                lanes,
            );
            shape.push((3, block));
        }
        let tail = match (&s.arrivals, lanes) {
            (Some((space, Some(shared))), Some(_)) => {
                Some(self.lower_arrivals(&s.stmts, space, shared)?)
            }
            (Some(_), Some(_)) => {
                return Err(Decline::Unsupported {
                    what: "code after a nest of blocks on a topology with no shared memory",
                })
            }
            _ => None,
        };
        let count = tail.as_ref().map(|t| t.count.reg);
        let outer = std::mem::replace(
            &mut self.across,
            AcrossState {
                lanes: lanes.unwrap_or(0),
                tail,
                ..AcrossState::default()
            },
        );
        let lowered = self.lower_region(
            top_id | (name << 32),
            RegionLaunch {
                shape: &shape,
                across: lanes.is_some(),
                max_registers: s.max_registers.unwrap_or(0),
            },
            &s.split,
            &s.stmts,
            s.ret.as_deref(),
            want_value,
        );
        self.across = outer;
        if let (Ok(_), Some(count)) = (&lowered, count) {
            self.emit_effect(Opcode::TensorDrop, count, Register(0), 0);
        }
        lowered
    }

    /// The count of the passes of a nest of blocks that ended, zeroed in `space`, and the code
    /// that runs after them. That code is after the nest, or in the outer loop of blocks after the
    /// inner one: the code of a group, one for each pass of the outer loop. The host counts the
    /// passes and the groups.
    fn lower_arrivals(
        &mut self,
        stmts: &[Statement],
        space: &crate::syntax::MemorySpace,
        shared: &crate::syntax::MemorySpace,
    ) -> Lowered<across::Tail> {
        let across::Arrivals {
            counted,
            after,
            outer,
            length,
        } = across::arrivals(stmts).ok_or(crate::emitter_gap!())?;
        let range = |f: &crate::syntax::ForLoopStmt| match &*f.iterable {
            Expr::Range(r) => Ok(r.clone()),
            _ => Err(crate::emitter_gap!()),
        };
        let counted_range = range(counted)?;
        let one = self.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I32, 1);
        let group = match outer {
            Some(o) => {
                let (_, groups) = self.lower_trip(o)?;
                Some((o.index_use(), range(o)?, groups))
            }
            None => None,
        };
        let groups = group.as_ref().map_or(one.clone(), |(_, _, g)| g.clone());
        // An element for each group counts the passes of it that ended.
        let ty = LoweredTy::Tensor {
            elem: ElementType::U32,
            shape: vec!["?".to_string()],
        };
        self.emit_effect(Opcode::Arg, groups.reg, Register(0), 0);
        let host = self.emit_typed(Opcode::TensorAlloc, Register(0), Register(0), ty.clone(), 0);
        self.emit_effect(Opcode::TensorZero, host.reg, Register(0), 0);
        let mem_id = crate::arch::memory_space_dispatch_id(space) as u32 as u64;
        // `--emit-ptx` names the count by its length.
        self.strings.push(length.to_string());
        let length = Register(self.strings.len() as u32);
        let count = self.emit_typed(Opcode::Transfer, host.reg, length, ty, mem_id);
        self.emit_effect(Opcode::TensorDrop, host.reg, Register(0), 0);
        let shared_id = crate::arch::memory_space_dispatch_id(shared) as u32 as u64;
        Ok(across::Tail {
            stmts: after.iter().map(|s| (*s).clone()).collect(),
            skip: after
                .iter()
                .map(|s| *s as *const Statement as usize)
                .collect(),
            counted: counted as *const crate::syntax::ForLoopStmt as usize,
            outer_body: outer.map(|o| o.body.as_ptr() as usize),
            group: group.map(|(name, range, _)| (name, range)),
            range: counted_range,
            count,
            shared: shared_id,
            flag: None,
        })
    }

    /// The first index and the number of passes of the loop `f`, which goes over a range.
    fn lower_trip(&mut self, f: &crate::syntax::ForLoopStmt) -> Lowered<(Val, Val)> {
        let Expr::Range(range) = &*f.iterable else {
            return Err(crate::emitter_gap!());
        };
        let end = self.lower_expr(&range.end)?;
        let start = self.lower_expr(&range.start)?;
        let passes = self.emit_value(Opcode::Sub, end.reg, start.reg, ElementType::I32, 0);
        Ok((start, passes))
    }

    /// A `tasks` block or a task body: a `vx.spawn` region with the topology id of its kind.
    /// `VxLowering` runs each task on a thread of its own.
    fn lower_task_region(
        &mut self,
        u: &crate::syntax::UnsafeBlockExpr,
        kind: crate::syntax::TaskBlockKind,
        want_value: bool,
    ) -> Lowered<Option<Val>> {
        if want_value && u.ret.is_none() {
            return Err(Decline::Unsupported {
                what: "a task block whose region has no value",
            });
        }
        let id = match kind {
            crate::syntax::TaskBlockKind::Tasks => crate::arch::TASKS_BLOCK_DISPATCH_ID,
            crate::syntax::TaskBlockKind::Spawn => crate::arch::TASK_DISPATCH_ID,
        };
        let launch = RegionLaunch {
            shape: &[],
            across: false,
            max_registers: 0,
        };
        let exits = kind == crate::syntax::TaskBlockKind::Tasks
            && has_tasks_exit(&u.stmts, u.ret.as_deref());
        if !exits {
            self.region_cancels_on_err = u.cancels_on_err.clone();
            let task = kind == crate::syntax::TaskBlockKind::Spawn;
            if task {
                self.region_takes = u.takes.clone();
                self.task_bodies.push(TaskBody {
                    spawn_depth: self.spawn_depth + 1,
                    want_value,
                    fails: u.cancels_on_err.clone(),
                });
            }
            // A task has no topology name, so the high half holds the line of its `spawn`.
            let line = if task { (u.span.line as u64) << 32 } else { 0 };
            let lowered = self.lower_region(
                id as u32 as u64 | line,
                launch,
                &crate::syntax::SpawnSplit::NotOffered,
                &u.stmts,
                u.ret.as_deref(),
                want_value,
            );
            if task {
                self.task_bodies.pop();
            }
            return lowered;
        }
        // The value of a block that can fail is in a slot: its last value, or the failure of a
        // join that leaves it. When nothing uses the value, nothing reads the failure either.
        let value = match (&u.fails_as, &u.ret) {
            (Some(ty), _) => {
                let lty = self.lower_ty_synth(ty).ok_or(Decline::TypeNotModelled {
                    what: "the type of a tasks block that can fail",
                })?;
                Some((ty.clone(), lty))
            }
            _ if want_value => {
                let ty = u.value_ty.as_ref().ok_or(Decline::Unsupported {
                    what: "a tasks block with a value of no recorded type and an exit inside",
                })?;
                let lty = self.lower_ty_synth(ty).ok_or(Decline::TypeNotModelled {
                    what: "the type of a tasks block with a value and an exit inside",
                })?;
                Some((ty.clone(), lty))
            }
            _ => None,
        };
        if !self.memory {
            return Err(Decline::NeedsMemoryMode {
                construct: "a return, break or continue inside a tasks block",
            });
        }
        let value = value.map(|(ty, lty)| (self.emit_alloca(lty.clone()).reg, ty, lty));
        let code = self.emit_alloca(LoweredTy::Scalar(ElementType::I32));
        let zero = self.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I32, 0);
        self.emit_effect(Opcode::Store, code.reg, zero.reg, 0);
        let ret = match self.ret_ty.clone() {
            // A tensor waits as its memref, in a tensor slot, and a struct or an enum in a slot
            // of its type.
            Some(
                ty @ (LoweredTy::Scalar(_)
                | LoweredTy::Ptr
                | LoweredTy::Tensor { .. }
                | LoweredTy::Aggregate(_)),
            ) if !self.ret_void => Some(self.emit_alloca(ty)),
            _ => None,
        };
        self.tasks_exits.push(TasksExits {
            spawn_depth: self.spawn_depth + 1,
            loops: self.loop_stack.len(),
            code: code.reg,
            ret: ret.clone(),
            value: value.clone().map(|(slot, ty, _)| (slot, ty)),
            exits: Vec::new(),
        });
        self.region_tail_slot = value.as_ref().map(|(slot, _, _)| *slot);
        let lowered = self.lower_region(
            id as u32 as u64,
            launch,
            &crate::syntax::SpawnSplit::NotOffered,
            &u.stmts,
            u.ret.as_deref(),
            false,
        );
        let exits = self.tasks_exits.pop().expect("pushed above").exits;
        lowered?;
        // The tasks ended. Each exit that left the region goes on here.
        for (i, kind) in exits.into_iter().enumerate() {
            let taken = self.emit_typed(
                Opcode::SlotLoad,
                code.reg,
                Register(0),
                LoweredTy::Scalar(ElementType::I32),
                0,
            );
            let number = self.emit_value(
                Opcode::Const,
                Register(0),
                Register(0),
                ElementType::I32,
                i as u64 + 1,
            );
            let cond = self.emit_value(
                Opcode::Cmp,
                taken.reg,
                number.reg,
                ElementType::Bool,
                rel_code(&RelationalOp::Eq),
            );
            let exit_b = self.new_block();
            let next_b = self.new_block();
            self.emit_effect(
                Opcode::CondBr,
                cond.reg,
                Register(0),
                pack_targets(exit_b, next_b),
            );
            self.emit_effect(Opcode::BlockStart, Register(0), Register(0), exit_b as u64);
            match kind {
                TasksExitKind::Return => {
                    let v = ret.clone().map(|slot| {
                        let ty = slot.ty.clone();
                        self.emit_typed(Opcode::SlotLoad, slot.reg, Register(0), ty, 0)
                    });
                    self.emit_ret(v)?;
                }
                // The failure is in the value slot, and the code after the block reads it.
                TasksExitKind::Leave => {
                    self.emit_effect(Opcode::Br, Register(0), Register(0), next_b as u64)
                }
                loop_exit => self.lower_loop_exit(loop_exit)?,
            }
            self.emit_effect(Opcode::BlockStart, Register(0), Register(0), next_b as u64);
        }
        match value {
            // A block whose last value is a construction gives a slot, as the construction does.
            Some((slot, _, lty)) if want_value && construction_tail(u.ret.as_deref().unwrap()) => {
                Ok(Some(Val { reg: slot, ty: lty }))
            }
            Some((slot, _, lty)) if want_value => Ok(Some(self.emit_typed(
                Opcode::SlotLoad,
                slot,
                Register(0),
                lty,
                0,
            ))),
            _ => Ok(None),
        }
    }

    /// At the end of a task that can fail: when its value `v`, of the `Result` type `ty`, is an
    /// `Err`, call `vx_task_failed`, which cancels the task's `tasks` block (F3).
    fn cancel_on_err(&mut self, ty: &Type, tail: &Expr, v: &Val) -> Lowered<()> {
        let (nominal, args) = match ty {
            Type::GenericInstance(base, args) => (base.as_ref(), args.as_slice()),
            other => (other, &[][..]),
        };
        let not_modelled = |what| Decline::TypeNotModelled { what };
        let (base, declaration) = self
            .registry
            .aggregate_identities()
            .resolve_base(nominal.into())
            .ok_or(not_modelled("the Result of a task that can fail"))?;
        let gid = self
            .enum_instance_layout_of(declaration, args)
            .ok_or(not_modelled("the layout of the Result of a task"))?;
        let err =
            self.registry
                .enum_data
                .get(base.as_ref())
                .and_then(|d| d.variants.iter().position(|(n, _)| n.as_ref() == "Err"))
                .ok_or(not_modelled("the Err variant of the Result of a task"))? as u64;
        // A construction is a slot already. Any other value goes to a slot, to read its tag.
        let slot = match v.ty {
            LoweredTy::Aggregate(_) if construction_tail(tail) => v.reg,
            LoweredTy::Aggregate(_) => {
                let slot = self.emit_alloca(LoweredTy::Aggregate(gid));
                self.emit_effect(Opcode::Store, slot.reg, v.reg, 0);
                slot.reg
            }
            _ => return Err(not_modelled("a Result of a task that is not an aggregate")),
        };
        let cond = self.emit_variant_test(slot, gid, err)?;
        let failed_b = self.new_block();
        let next_b = self.new_block();
        self.emit_effect(
            Opcode::CondBr,
            cond.reg,
            Register(0),
            pack_targets(failed_b, next_b),
        );
        self.emit_effect(
            Opcode::BlockStart,
            Register(0),
            Register(0),
            failed_b as u64,
        );
        self.emit_effect(Opcode::TaskFailed, Register(0), Register(0), 0);
        self.emit_effect(Opcode::Br, Register(0), Register(0), next_b as u64);
        self.emit_effect(Opcode::BlockStart, Register(0), Register(0), next_b as u64);
        Ok(())
    }

    /// The `Err` arm of the join of a task that failed: the block's value is `Err(value)`, and
    /// the code leaves the block.
    fn lower_tasks_leave(&mut self, value: &Expr, span: crate::syntax::Span) -> Lowered<()> {
        // A `?` in a task: the task ends with `Err(value)`.
        if self.leaving_task() {
            let ty = self
                .task_bodies
                .last()
                .and_then(|t| t.fails.clone())
                .expect("the checker passes an error up only to a task that can fail");
            let failure = Expr::EnumVariant(crate::syntax::failure_of(&ty, value.clone(), span));
            let v = self.lower_expr(&failure)?;
            return self.emit_task_exit(Some(v), Some(&failure));
        }
        assert!(
            self.leaving_tasks(false),
            "the checker leaves only a tasks block"
        );
        let (slot, ty) = self
            .tasks_exits
            .last()
            .and_then(|t| t.value.clone())
            .expect("a tasks block that can fail has a slot for its failure");
        let failure = Expr::EnumVariant(crate::syntax::failure_of(&ty, value.clone(), span));
        let v = self.lower_expr(&failure)?;
        let v = self.emit_typed(Opcode::SlotLoad, v.reg, Register(0), v.ty.clone(), 0);
        self.emit_effect(Opcode::Store, slot, v.reg, 0);
        self.emit_tasks_exit(TasksExitKind::Leave);
        Ok(())
    }

    /// The `Spawn`/`SpawnEnd` region of `lower_spawn` and `lower_task_region`. `imm` is the
    /// `Spawn` immediate. `split` is how the checker decided the region's loop runs, recorded
    /// on the statement; this lowers that decision and never decides again.
    fn lower_region(
        &mut self,
        imm: u64,
        launch: RegionLaunch<'_>,
        split: &crate::syntax::SpawnSplit,
        stmts: &[Statement],
        ret: Option<&Expr>,
        want_value: bool,
    ) -> Lowered<Option<Val>> {
        // The checker records how every region's loop runs before a code generator sees it. A
        // region with no record was never checked, which is a compiler bug: stop in a debug
        // build, and in a release build run it on one thread like any other answer with no split.
        if matches!(split, crate::syntax::SpawnSplit::NotRecorded) {
            debug_assert!(
                false,
                "a `spawn` region was lowered without the checker recording its split"
            );
        }
        let tail_slot = self.region_tail_slot.take();
        let cancels_on_err = self.region_cancels_on_err.take();
        let takes = std::mem::take(&mut self.region_takes);
        let on_device = !matches!(
            imm as u32 as i32,
            crate::arch::TASK_DISPATCH_ID | crate::arch::TASKS_BLOCK_DISPATCH_ID
        );
        // A device cannot read a stack slot of the host. So in the region, a name in a slot whose
        // value cannot change means that value.
        let fixed: Vec<_> = if on_device {
            self.scope
                .iter()
                .filter_map(|(local, b)| match b {
                    Binding::Slot { reg, .. } => {
                        Some((*local, self.fixed_slots.get(&reg.0)?.clone()))
                    }
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        self.emit_effect(
            Opcode::Spawn,
            Register(launch.max_registers as u32),
            Register(0),
            imm,
        );
        for name in &takes {
            match self.binding_named(name) {
                Some(Binding::Slot { reg, .. }) => {
                    let reg = *reg;
                    self.emit_effect(Opcode::TaskTakes, reg, Register(0), 0);
                }
                // A value in a register is copied into the task anyway. A struct value in a
                // register is in a slot, and the code generator finds it.
                Some(Binding::Reg(v)) => {
                    let reg = v.reg;
                    self.emit_effect(Opcode::TaskTakes, reg, Register(0), 0);
                }
                // A reference that has no address in memory: the task reads what it names.
                Some(Binding::Place { .. }) => {}
                None => panic!("the task takes '{name}', which has no binding"),
            }
        }
        if launch.across {
            self.emit_effect(Opcode::AcrossRegion, Register(0), Register(0), 0);
        }
        // The flag that tells the lanes of a pass whether it was the last, in shared memory.
        if let Some(space) = self.across.tail.as_ref().map(|t| t.shared) {
            let ty = LoweredTy::Tensor {
                elem: ElementType::U32,
                shape: vec!["1".to_string()],
            };
            let flag = self.emit_typed(
                Opcode::TensorAlloc,
                Register(0),
                Register(space as u32),
                ty,
                4,
            );
            if let Some(t) = self.across.tail.as_mut() {
                t.flag = Some(flag);
            }
        }
        for (axis, v) in launch.shape {
            self.emit_effect(Opcode::LaunchDim, v.reg, Register(0), *axis);
        }
        // The checker decided between the flat grid-stride and two-level shapes, in that order,
        // and recorded the answer. Reading it here is what keeps this code generator and the
        // W1033 warning from disagreeing. A region with `across` loops maps its work to lanes
        // itself, and the checker records no split for it.
        // The region is a block: its `let`s end with it.
        let depth = self.open_block();
        for (local, v) in fixed {
            self.rebind_in_block(local, Binding::Reg(v));
        }
        self.spawn_depth += 1;
        self.device_depth += on_device as u32;
        let par = match split {
            crate::syntax::SpawnSplit::Flat { index, trip } => Some((*index, *trip)),
            _ => None,
        };
        let two_level = match split {
            crate::syntax::SpawnSplit::TwoLevel {
                block,
                threads,
                trip,
            } => Some((
                *trip,
                TwoLevelPlan {
                    block: *block,
                    threads: threads.clone(),
                    trip: *trip,
                },
            )),
            _ => None,
        };
        let end_imm = if par.is_some() {
            for (i, stmt) in stmts.iter().enumerate() {
                self.stride_next_for = matches!(par, Some((idx, _)) if idx == i);
                self.lower_stmt(stmt)?;
            }
            self.stride_next_for = false;
            match par {
                Some((_, crate::hir::check::parallel::RUN_TIME_TRIP)) => SPAWN_RUN_TIME_TRIP,
                Some((_, trip)) => trip,
                None => 0,
            }
        } else if let Some((btrip, plan)) = two_level {
            self.stride_plan = Some(plan);
            for stmt in stmts {
                self.lower_stmt(stmt)?;
            }
            self.stride_plan = None;
            btrip | SPAWN_TWO_LEVEL
        } else {
            for stmt in stmts {
                // The last pass of the nest of blocks runs the code after the nest.
                let after = self
                    .across
                    .tail
                    .as_ref()
                    .is_some_and(|t| t.skip.contains(&(stmt as *const Statement as usize)));
                if !after {
                    self.lower_stmt(stmt)?;
                }
            }
            0
        };
        if want_value {
            let tail = ret.ok_or(Decline::Unsupported {
                what: "a spawn expression whose region has no value",
            })?;
            // The drops that wait for the value, as in a plain block.
            let waiting = std::mem::take(&mut self.queued_drops);
            let v = self.lower_expr(tail)?;
            if let Some(ty) = &cancels_on_err {
                self.cancel_on_err(ty, tail, &v)?;
            }
            self.queued_drops.extend(waiting);
            self.run_queued_drops()?;
            self.close_blocks_to(depth);
            self.spawn_depth -= 1;
            self.device_depth -= on_device as u32;
            let ty = v.ty.clone();
            let ended = self.emit_typed(Opcode::SpawnEnd, v.reg, Register(0), ty.clone(), end_imm);
            // The region gives the value of a construction. The code after it takes a slot, as
            // from the construction itself.
            if construction_tail(tail) && matches!(ty, LoweredTy::Aggregate(_)) {
                let slot = self.emit_alloca(ty);
                self.emit_effect(Opcode::Store, slot.reg, ended.reg, 0);
                return Ok(Some(slot));
            }
            return Ok(Some(ended));
        }
        match ret {
            // The value of a block that can fail goes to its slot, as the value of a branch does.
            Some(tail) if tail_slot.is_some() && !self.block_terminated() => {
                let slot = tail_slot.expect("matched above");
                let mut v = self.lower_block_value(tail)?;
                if construction_tail(tail) && matches!(v.ty, LoweredTy::Aggregate(_)) {
                    v = self.emit_typed(Opcode::SlotLoad, v.reg, Register(0), v.ty.clone(), 0);
                }
                self.emit_effect(Opcode::Store, slot, v.reg, 0);
            }
            Some(Expr::If(iff)) => self.lower_if(iff)?,
            Some(Expr::Match(m)) => self.lower_match(m)?,
            Some(Expr::SpawnOn(inner)) => {
                self.lower_spawn(inner, false)?;
            }
            Some(r) => {
                self.lower_expr(r)?;
            }
            None => {}
        }
        self.run_queued_drops()?;
        self.close_blocks_to(depth);
        self.spawn_depth -= 1;
        self.device_depth -= on_device as u32;
        self.emit_effect(Opcode::SpawnEnd, Register(0), Register(0), end_imm);
        Ok(None)
    }

    /// The storage field of payload `payload` of an enum.
    fn enum_payload_field(&self, gid: TypeId, payload: usize) -> Lowered<u64> {
        let index = self
            .generated_layout(gid)
            .map(|layout| layout.payload_field(payload))
            .ok_or(Decline::TypeNotModelled {
                what: "an enum payload offset that is not laid out",
            })?;
        self.enum_field_index(gid, index)
    }

    /// A `Bool` that is true when the enum in `slot` holds the variant `ordinal`. An enum with no
    /// tag holds its null variant when its pointer is null.
    fn emit_variant_test(&mut self, slot: Register, gid: TypeId, ordinal: u64) -> Lowered<Val> {
        let null_variant = self
            .generated_layout(gid)
            .ok_or(Decline::TypeNotModelled {
                what: "an enum with no modelled instance layout",
            })?
            .null_variant;
        let (ty, value, op) = match null_variant {
            None => (ElementType::I32, ordinal, RelationalOp::Eq),
            Some(null) if u64::from(null) == ordinal => (ElementType::I64, 0, RelationalOp::Eq),
            Some(_) => (ElementType::I64, 0, RelationalOp::NotEq),
        };
        let field = self.enum_field_index(gid, 0)?;
        let stored = self.emit_value(Opcode::FieldLoad, slot, Register(0), ty.clone(), field);
        let expected = self.emit_value(Opcode::Const, Register(0), Register(0), ty, value);
        Ok(self.emit_value(
            Opcode::Cmp,
            stored.reg,
            expected.reg,
            ElementType::Bool,
            rel_code(&op),
        ))
    }

    fn enum_field_index(&self, gid: TypeId, index: usize) -> Lowered<u64> {
        self.layout_of(&gid)
            .and_then(|layout| layout.fields.get(index))
            .ok_or(Decline::TypeNotModelled {
                what: "an enum payload offset that is not laid out",
            })?;
        Ok(encode_field_index(index))
    }

    /// Construct a data-carrying enum value (`Option<i32>::Some(30)` / `::None`) as a `{ i32 tag,
    /// payload }` aggregate: `Alloca` the instance's synthesized layout, `FieldStore` the variant's
    /// discriminant ordinal into the tag, then `FieldStore` each payload value into its field (a
    /// payload-free variant like `None` stores only the tag, leaving the payload undefined — as the AST
    /// codegen does). Returns the slot as an aggregate `Val`. (#242)
    fn lower_enum_construct(
        &mut self,
        ev: &crate::syntax::EnumVariantExpr,
        starts_lifetime: bool,
    ) -> Lowered<Val> {
        let base = ev.enum_name.as_ref();
        let data = self
            .registry
            .enum_data
            .get(base)
            .ok_or(Decline::TypeNotModelled {
                what: "an enum with no registered data",
            })?;
        let ordinal = data
            .variants
            .iter()
            .position(|(n, _)| n.as_ref() == ev.variant_name.as_ref())
            .ok_or(Decline::TypeNotModelled {
                what: "a variant not in the enum",
            })? as u64;
        let ty = ev.ty();
        let (_, args) =
            nominal_name_and_args(&ty).expect("an enum construction has a nominal type");
        // The declared payload types, as the `match` side and the layout see them.
        let payload_types: Vec<Type> = data.variants[ordinal as usize]
            .1
            .iter()
            .map(|t| substitute_generics(t, &data.generics, &args))
            .collect();
        let gid = self
            .enum_instance_layout_of(base, &args)
            .ok_or(Decline::TypeNotModelled {
                what: "an enum with no modelled instance layout",
            })?;
        let slot = self.emit_alloca(LoweredTy::Aggregate(gid));
        if starts_lifetime {
            self.start_lifetime(&slot);
        }
        // An enum with no tag stores a null pointer for its null variant, and nothing else.
        let tag = match self.generated_layout(gid).and_then(|l| l.null_variant) {
            None => Some((ElementType::I32, ordinal)),
            Some(null) if u64::from(null) == ordinal => Some((ElementType::I64, 0)),
            Some(_) => None,
        };
        if let Some((ty, value)) = tag {
            let tag = self.emit_value(Opcode::Const, Register(0), Register(0), ty, value);
            self.emit_effect(
                Opcode::FieldStore,
                slot.reg,
                tag.reg,
                self.enum_field_index(gid, 0)?,
            );
        }
        if let Some(payload) = &ev.payload {
            // The layout leaves out `void` payloads, so a payload's field counts only the
            // non-void payloads before it.
            let mut field = 0;
            for (i, pexpr) in payload.iter().enumerate() {
                let mut v = self.lower_expr(pexpr)?;
                // A `void` payload (`Ok(nothing())`) has no storage. The call still runs, and
                // its placeholder result is not stored.
                let payload_type = payload_types
                    .get(i)
                    .expect("the construction has more payloads than the variant declares");
                if crate::syntax::is_void_ty(payload_type) {
                    continue;
                }
                // A struct built in place is its slot's address; the payload takes its value,
                // as a struct literal's field does.
                if construction_tail(pexpr) && matches!(v.ty, LoweredTy::Aggregate(_)) {
                    v = self.emit_typed(Opcode::SlotLoad, v.reg, Register(0), v.ty.clone(), 0);
                }
                self.emit_effect(
                    Opcode::FieldStore,
                    slot.reg,
                    v.reg,
                    self.enum_payload_field(gid, field)?,
                );
                field += 1;
            }
            let stored_payloads = payload_types
                .iter()
                .filter(|t| !crate::syntax::is_void_ty(t))
                .count();
            assert_eq!(
                field, stored_payloads,
                "an enum construction stored a different number of payloads than the layout has"
            );
        }
        Ok(slot)
    }

    /// Like the free `lowered_ty`, but for a *data-carrying enum instance* (`Option<i32>`) it
    /// synthesizes and records the instance's `{ tag, payload }` layout (which the free function can't,
    /// lacking `&mut self`) and returns `Aggregate(gid)`. Used where a type may be such an enum — a
    /// call's return (`VecIter::next -> Option<i32>`), a `let` binding. Falls back to `lowered_ty`
    /// for everything else. (#242)
    fn lower_ty_synth(&mut self, ty: &Type) -> Option<LoweredTy> {
        // A checker-level wrapper stores its inner value, as in `lowered_ty`.
        if let Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Ref(inner, _)
        | Type::Pinned(inner, _) = ty
        {
            return self.lower_ty_synth(inner);
        }
        if matches!(ty, Type::Closure(..)) {
            return Some(LoweredTy::Aggregate(self.closure_pair_layout()));
        }
        let (base, args) = match ty {
            Type::GenericInstance(base, args) => (base.as_ref(), args.as_slice()),
            _ => (ty, &[][..]),
        };
        if let Some((name, _)) = self
            .registry
            .aggregate_identities()
            .resolve_base(base.into())
        {
            if self
                .registry
                .enum_data
                .get(&name)
                .is_some_and(|data| data.variants.iter().any(|(_, fields)| !fields.is_empty()))
            {
                let gid = self.enum_instance_layout_of(base, args)?;
                return Some(LoweredTy::Aggregate(gid));
            }
            if matches!(base, Type::Struct(..)) && self.registry.nominal_layout_id(base).is_none() {
                let gid = self.resolve_concrete_layout(ty)?;
                return Some(LoweredTy::Aggregate(gid));
            }
        }
        lowered_ty(ty, self.registry)
    }

    /// The element type behind a pointer, with an instance layout when the element needs one:
    /// `*mut Option<i32>` is a `Vec<Option<i32>>`'s storage, and its element is the enum
    /// instance's `{ tag, payload }`. A pointer to a pointer (`&&T`) has a bare `!llvm.ptr`
    /// element.
    fn pointer_elem_synth(&mut self, ty: &Type) -> Option<LoweredTy> {
        let inner = match ty {
            Type::Pointer(inner, ..) | Type::Borrow { inner, .. } | Type::Ref(inner, ..) => {
                inner.as_ref()
            }
            _ => return None,
        };
        match self.lower_ty_synth(inner)? {
            e @ (LoweredTy::Scalar(_)
            | LoweredTy::Aggregate(_)
            | LoweredTy::Ptr
            | LoweredTy::Vector { .. }) => Some(e),
            // A raw pointer to tensors, a channel's buffer, holds their descriptors. A reference to
            // a tensor is the descriptor itself, so its elements are the tensor's numbers.
            e @ LoweredTy::Tensor { .. } if matches!(ty, Type::Pointer(..)) => Some(e),
            _ => None,
        }
    }

    /// The lowered type of a tensor field, from the struct's declaration: the layout carries
    /// only the element and rank, the extents are in the declared field type.
    /// The element type when `t[i]..[k]` picks one number out of a tensor: its root names a
    /// tensor of exactly as many dimensions as there are indices. A tensor local has no AST type
    /// here, so the root's binding decides.
    fn tensor_number_at(&self, ix: &crate::syntax::IndexAccessExpr) -> Option<ElementType> {
        self.tensor_number_at_in(ix, &InferLocals::default())
    }

    fn tensor_number_at_in(
        &self,
        ix: &crate::syntax::IndexAccessExpr,
        locals: &InferLocals,
    ) -> Option<ElementType> {
        // `a[0..3]` is a view, also when it has one index for each dimension of `a`.
        let is_a_range = |e: &Expr| matches!(e, Expr::Range(_));
        if is_a_range(&ix.index) {
            return None;
        }
        let mut indices = 1;
        let mut root = &*ix.base;
        while let Expr::IndexAccess(inner) = root {
            if is_a_range(&inner.index) {
                return None;
            }
            indices += 1;
            root = &*inner.base;
        }
        let Expr::Identifier(id) = root else {
            return None;
        };
        let ty = if let Some(lty) = locals.lookup_lowered(&id.name, id.local) {
            lty?.clone()
        } else {
            match self.binding_of(id)? {
                Binding::Reg(v) => v.ty.clone(),
                Binding::Slot { ty, .. } => ty.clone(),
                Binding::Place { .. } => return None,
            }
        };
        match ty {
            LoweredTy::Tensor { elem, shape } if shape.len() == indices => Some(elem),
            _ => None,
        }
    }

    /// The declared type of field `member` of the struct `name`, as written in the declaration.
    fn declared_struct_field_ty(&self, name: &Symbol, member: &Symbol) -> Option<Type> {
        crate::syntax::types::assert_no_type_args_in_name(name);
        let base = Type::Struct(name.clone(), None);
        let (_, declaration) = self
            .registry
            .aggregate_identities()
            .resolve_base((&base).into())?;
        self.registry
            .structs
            .get(&declaration)?
            .fields
            .iter()
            .find(|(n, _)| n == member)
            .map(|(_, ty)| ty.clone())
    }

    fn declared_field_ty(&mut self, gid: &TypeId, member: &str) -> Option<LoweredTy> {
        // A generic instance, `SendError<Tensor<..>>`, has its declaration's fields with its
        // type arguments put in.
        let (declaration, args) = match self.registry.structs.get(gid) {
            Some(_) => (*gid, Vec::new()),
            None => {
                let identity = self.completed_layout_identities.get(gid)?;
                (identity.declaration, identity.arguments.clone())
            }
        };
        let decl = self.registry.structs.get(&declaration)?;
        let mapping: HashMap<_, _> = decl.generics.iter().cloned().zip(args).collect();
        let ty = decl
            .fields
            .iter()
            .find(|(n, _)| n.as_ref() == member)?
            .1
            .substitute(&mapping);
        self.lower_ty_synth(&ty)
    }

    /// Whether `base.member` is a tensor that a closure's body moves. The closure holds such a
    /// tensor itself, not a reference to it, and the call of the closure takes it.
    fn closure_moves_field(&mut self, base: &Expr, gid: &TypeId, member: &str) -> bool {
        let closure = matches!(
            self.infer_ast_type(base).as_ref().map(deref_to_pointee),
            Some(Type::Struct(name, _)) if name.as_ref().starts_with("Closure_")
        );
        closure
            && self.registry.structs.get(gid).is_some_and(|decl| {
                decl.fields
                    .iter()
                    .any(|(n, ty)| n.as_ref() == member && matches!(ty, Type::Tensor(..)))
            })
    }

    /// The layout GID behind an aggregate base's type, synthesizing a generic struct instance's
    /// (`self : &Pair<i32>`, whose base layout is a stub) the way `lower_ty_synth` does.
    fn agg_gid_synth(&mut self, ty: &Type) -> Option<TypeId> {
        if let Some(gid) = agg_gid_of_ty(ty, self.registry) {
            return Some(gid);
        }
        self.resolve_concrete_layout(deref_to_pointee(ty))
    }

    /// Resolve storage from declarations without changing the frozen registry.
    fn resolve_concrete_layout(&mut self, ty: &Type) -> Option<TypeId> {
        let (base, mut args) = match ty {
            Type::GenericInstance(base, args) => (base.as_ref(), args.clone()),
            other => (other, Vec::new()),
        };
        let (name, declaration) = self
            .registry
            .aggregate_identities()
            .resolve_base(base.into())?;
        for arg in &mut args {
            self.registry.aggregate_identities().normalize_type(arg)?;
        }
        let is_enum = self.registry.enum_data.contains_key(&name);
        let gid = if is_enum {
            if self.registry.enum_data.get(&name)?.generics.len() != args.len() {
                return None;
            }
            enum_instance_gid(declaration, &args, self.registry.aggregate_identities())?
        } else {
            let decl = self.registry.structs.get(&declaration)?;
            if decl.generics.len() != args.len() {
                return None;
            }
            if args.is_empty() {
                declaration
            } else {
                struct_instance_gid(declaration, &args, self.registry.aggregate_identities())?
            }
        };
        let identity = ConcreteLayoutIdentity {
            declaration,
            arguments: args.clone(),
        };
        if let Some(existing) = self.completed_layout_identities.get(&gid) {
            assert!(
                existing.semantically_eq(&identity, self.registry.aggregate_identities()),
                "a cached layout ID must keep the same declaration and type arguments for {gid:?}: cached {existing:#?}, requested {identity:#?}"
            );
        }
        let mut cycle = false;
        for (active_id, active) in &self.resolving_layouts {
            if *active_id == gid {
                assert!(
                    active.semantically_eq(&identity, self.registry.aggregate_identities()),
                    "a layout ID being resolved must keep the same declaration and type arguments for {gid:?}: current {active:#?}, requested {identity:#?}"
                );
            }
            // The same declaration and type arguments form a value cycle, even with different IDs.
            cycle |= active.semantically_eq(&identity, self.registry.aggregate_identities());
        }
        if cycle {
            return None;
        }
        if self.instance_layouts.contains_key(&gid) || self.generated_layout(gid).is_some() {
            assert!(
                self.completed_layout_identities.contains_key(&gid),
                "a cached layout must keep its declaration and type arguments"
            );
            return Some(gid);
        }
        if !is_enum && args.is_empty() && self.registry.nominal_layout_id(base).is_some() {
            self.completed_layout_identities.insert(gid, identity);
            return Some(gid);
        }
        if self.resolving_layouts.len() >= MAX_LAYOUT_RESOLUTION_DEPTH {
            return None;
        }
        self.resolving_layouts.push((gid, identity.clone()));
        let result = if is_enum {
            self.build_enum_instance_layout(declaration, &args)
        } else {
            self.build_struct_instance_layout(declaration, &args, gid)
        };
        self.resolving_layouts.pop();
        if let Some(id) = result {
            assert_eq!(id, gid, "building a layout must keep the requested ID");
            self.completed_layout_identities.insert(gid, identity);
        }
        result
    }

    /// The `impl Transfer` bodies that the transfer sites in `stmts` copy in.
    fn transfer_bodies_in(&self, stmts: &[Statement]) -> Lowered<Vec<Function>> {
        let mut keys = Vec::new();
        crate::syntax::visit_exprs(stmts, &mut |e| {
            if let Expr::Transfer(t) = e {
                if let Some(key) = &t.lowering {
                    keys.push(key.clone());
                }
            }
        });
        keys.iter().map(|key| self.transfer_body(key)).collect()
    }

    /// The body of the `impl Transfer` lowering that the checker matched to a transfer site.
    fn transfer_body(
        &self,
        (from, to, topology): &(
            crate::syntax::MemorySpace,
            crate::syntax::MemorySpace,
            String,
        ),
    ) -> Lowered<Function> {
        let body = self
            .transfer_lowerings
            .get(&(from.name(), to.name(), topology.clone()))
            .ok_or(Decline::Unsupported {
                what: "a user transfer lowering whose body this compile did not supply",
            })?;
        if body.params.len() != 2 {
            return Err(Decline::Unsupported {
                what: "a user transfer lowering without two parameters",
            });
        }
        Ok(body.clone())
    }

    /// Copy the body of a user transfer lowering into the transfer site, as the AST path does.
    /// `src` is the value moved and `dst` the placed tile. The body's names do not reach the
    /// site: the bindings are restored after it. Its `return` ends the body, so it is left out.
    /// The IDs of the body's locals are the IDs of another function, so they can be the IDs of
    /// locals here too.
    fn inline_transfer_body(&mut self, body: &Function, src: Val, dst: Val) -> Lowered<()> {
        let saved_scope = self.scope.clone();
        let saved_types = self.ast_types.clone();
        let saved_names = self.names.clone();
        // The body has no reference that is a place (see `try_lower`).
        let saved_places = std::mem::take(&mut self.place_bindings);
        // The facts of the loops around the site are about locals of this function.
        let saved_ranges = std::mem::take(&mut self.range_loops);
        let saved_clauses = std::mem::take(&mut self.overlap_clauses);
        let saved_lane = self.across.lane_element.take();
        let saved_row = self
            .across
            .subgroup_row
            .take_if(|row| matches!(row, across::SubgroupRow::Index(_)));
        let depth = self.open_block();
        let mut lowered = Ok(());
        for (i, ((name, ty), val)) in body.params.iter().zip([src, dst]).enumerate() {
            if !matches!(val.ty, LoweredTy::Tensor { .. }) {
                lowered = Err(Decline::Unsupported {
                    what: "a user transfer lowering of something that is not a tensor",
                });
                break;
            }
            let local = self.declare(name, body.param_local(i), Some(ty.clone()));
            self.scope.insert(local, Binding::Reg(val));
        }
        if lowered.is_ok() {
            lowered = body
                .body
                .iter()
                .filter(|stmt| !matches!(stmt, Statement::Return(_)))
                .try_for_each(|stmt| self.lower_stmt(stmt));
        }
        // The saved tables already hold what the end of the block would give back.
        self.block_frames.truncate(depth);
        self.scope = saved_scope;
        self.ast_types = saved_types;
        self.names = saved_names;
        self.place_bindings = saved_places;
        self.range_loops = saved_ranges;
        self.overlap_clauses = saved_clauses;
        self.across.lane_element = saved_lane;
        if saved_row.is_some() {
            self.across.subgroup_row = saved_row;
        }
        lowered
    }

    /// A `raw::` primitive. A tile is indexed by one flat number at the surface, and the flat
    /// index becomes one index for each dimension, in row-major order.
    fn lower_raw_primitive(&mut self, prim: &str, args: &[Expr]) -> Lowered<Val> {
        let unit = |lw: &mut Self| {
            lw.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I32, 0)
        };
        match (prim, args) {
            ("extent", [tile]) => {
                let (_, dims) = self.raw_tile(tile)?;
                let n: u64 = dims.iter().product();
                Ok(self.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I64, n))
            }
            ("load", [tile, index]) => self.raw_element(tile, index, false),
            ("store", [tile, index, value]) => {
                let place = self.raw_element(tile, index, true)?;
                let v = self.lower_expr(value)?;
                self.emit_effect(Opcode::TensorStore, place.reg, v.reg, 0);
                Ok(unit(self))
            }
            ("async_copy", [dst, src, index]) => {
                let v = self.raw_element(src, index, false)?;
                let place = self.raw_element(dst, index, true)?;
                self.emit_effect(Opcode::TensorStore, place.reg, v.reg, 0);
                Ok(unit(self))
            }
            ("async_wait", _) => Ok(unit(self)),
            ("barrier", []) => {
                self.emit_effect(
                    Opcode::Barrier,
                    Register(0),
                    Register(0),
                    crate::bytecode::BARRIER_GPU,
                );
                Ok(unit(self))
            }
            ("lane", []) | ("lanes", []) => {
                let which = if prim == "lane" {
                    crate::bytecode::ACROSS_LANE
                } else {
                    crate::bytecode::ACROSS_EVERY_LANE
                };
                let id = self.emit_value(
                    Opcode::AcrossId,
                    Register(0),
                    Register(0),
                    ElementType::I32,
                    which,
                );
                Ok(self.emit_value(Opcode::Cast, id.reg, Register(0), ElementType::I64, 0))
            }
            _ => Err(Decline::Unsupported {
                what: "a raw primitive the flat path does not lower",
            }),
        }
    }

    /// A tile of a `raw::` primitive: its value and its static dimensions.
    fn raw_tile(&mut self, tile: &Expr) -> Lowered<(Val, Vec<u64>)> {
        let v = self.lower_expr(tile)?;
        let LoweredTy::Tensor { shape, .. } = &v.ty else {
            return Err(Decline::TypeNotModelled {
                what: "a raw primitive on something that is not a tensor",
            });
        };
        let dims = shape
            .iter()
            .map(|d| d.parse::<u64>().ok())
            .collect::<Option<Vec<_>>>()
            .ok_or(Decline::TypeNotModelled {
                what: "a raw primitive on a tile with a run-time extent",
            })?;
        Ok((v, dims))
    }

    /// The element `index` of `tile`, by its flat index: the scalar for a read, or the place for
    /// a store (`place`).
    fn raw_element(&mut self, tile: &Expr, index: &Expr, place: bool) -> Lowered<Val> {
        let (t, dims) = self.raw_tile(tile)?;
        let LoweredTy::Tensor { elem, shape } = t.ty.clone() else {
            unreachable!("raw_tile gives a tensor");
        };
        let lin = self.lower_expr(index)?;
        let LoweredTy::Scalar(index_ty) = lin.ty.clone() else {
            return Err(Decline::TypeNotModelled {
                what: "a raw primitive index that is not a scalar",
            });
        };
        // idx_k = (i / stride_k) % d_k. The leading digit needs no `%`: the checker proved
        // i < extent.
        let mut stride: u64 = dims.iter().product();
        let mut cur = t.reg;
        for (k, d) in dims.iter().enumerate() {
            stride /= d;
            let mut digit = lin.reg;
            if dims.len() > 1 {
                let sv = self.emit_value(
                    Opcode::Const,
                    Register(0),
                    Register(0),
                    index_ty.clone(),
                    stride,
                );
                digit = self
                    .emit_value(Opcode::Div, lin.reg, sv.reg, index_ty.clone(), 0)
                    .reg;
                if k > 0 {
                    let dv = self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        index_ty.clone(),
                        *d,
                    );
                    digit = self
                        .emit_value(Opcode::Rem, digit, dv.reg, index_ty.clone(), 0)
                        .reg;
                }
            }
            let last = k + 1 == dims.len();
            let ty = if last {
                LoweredTy::Scalar(elem.clone())
            } else {
                LoweredTy::Tensor {
                    elem: elem.clone(),
                    shape: shape[k + 1..].to_vec(),
                }
            };
            cur = self
                .emit_typed(Opcode::TensorIndex, cur, digit, ty, (last && place) as u64)
                .reg;
        }
        let ty = LoweredTy::Scalar(elem);
        Ok(Val { reg: cur, ty })
    }

    /// The layout of a closure value (`||->i32`): the pair `{ env, func }` of two pointers, as on
    /// the AST path. A program need not declare `Closure1`, so the lowerer makes this layout.
    fn closure_pair_layout(&mut self) -> TypeId {
        let gid = closure_pair_gid();
        if self.generated_layout(gid).is_none() {
            let layout = crate::layout::closure_pair_layout();
            self.instance_layouts.insert(gid, layout.type_definition());
            self.record_generated_layout(layout);
        }
        gid
    }

    fn generated_layout(&self, gid: TypeId) -> Option<&crate::layout::GeneratedAggregateLayout> {
        self.agg_layout_indices
            .get(&gid)
            .map(|&index| &self.agg_layouts[index])
    }

    fn record_generated_layout(&mut self, layout: crate::layout::GeneratedAggregateLayout) {
        if let Some(existing) = self.generated_layout(layout.type_id) {
            assert!(
                existing.semantically_eq(&layout, self.registry.aggregate_identities()),
                "a layout ID must keep the same fields, size, and alignment: existing {existing:#?}, requested {layout:#?}"
            );
            return;
        }
        self.agg_layout_indices
            .insert(layout.type_id, self.agg_layouts.len());
        self.agg_layouts.push(layout);
    }

    /// A layout by GID: a synthesized struct instance's, else the frozen registry's.
    fn layout_of(&self, gid: &TypeId) -> Option<&crate::registry::TypeDefinition> {
        self.instance_layouts
            .get(gid)
            .or_else(|| self.registry.layouts.get(gid))
    }

    /// Recover an aggregate ID without resolving a pointer target's layout.
    fn known_aggregate_id(&self, ty: &Type) -> Option<TypeId> {
        let (base, args) = match ty {
            Type::GenericInstance(base, args) => (base.as_ref(), args.as_slice()),
            other => (other, &[][..]),
        };
        let identities = self.registry.aggregate_identities();
        let (name, declaration) = identities.resolve_base(base.into())?;
        if let Some(data) = self.registry.enum_data.get(name.as_ref()) {
            return data
                .variants
                .iter()
                .any(|(_, p)| !p.is_empty())
                .then(|| enum_instance_gid(declaration, args, identities))
                .flatten();
        }
        self.registry.structs.get(&declaration)?;
        if let Some(id) = self.registry.nominal_layout_id(base) {
            return Some(id);
        }
        // Pointers need a declaration identity even when its storage is incomplete.
        if matches!(ty, Type::GenericInstance(..)) {
            struct_instance_gid(declaration, args, identities)
        } else {
            Some(declaration)
        }
    }

    /// The lowered type of an enum payload. A generic struct instance, such as `SendError<i64>`,
    /// has no registry layout of its own, so it gets its concrete layout here.
    fn payload_lowered_ty(&mut self, ty: &Type) -> Option<LoweredTy> {
        // An enum with data, generic or not, has an instance layout of its own.
        if let Some(lty) = self.lower_ty_synth(ty) {
            return Some(lty);
        }
        match ty {
            // A generic instance, or an enum whose variants carry data.
            Type::GenericInstance(..) | Type::Enum(..) | Type::Struct(..) => {
                self.resolve_concrete_layout(ty).map(LoweredTy::Aggregate)
            }
            _ => None,
        }
    }

    fn payload_metadata(&self, mut ty: Type) -> Option<crate::layout::GeneratedPayloadLayout> {
        self.registry
            .aggregate_identities()
            .normalize_type(&mut ty)?;
        let (aggregate_id, pointer_target_id) = match &ty {
            Type::Pointer(inner, ..) | Type::Borrow { inner, .. } | Type::Ref(inner, ..) => {
                (None, self.known_aggregate_id(inner))
            }
            _ => (self.known_aggregate_id(&ty), None),
        };
        Some(crate::layout::GeneratedPayloadLayout {
            ty,
            aggregate_id,
            pointer_target_id,
        })
    }

    /// Record a concrete generic struct layout. Reuse complete registry storage when available.
    /// Otherwise, substitute the declared fields and use the registry's structural storage rules.
    /// Nested aggregates resolve their own storage layouts.
    /// An ambiguous bare name cannot select a declaration.
    fn struct_instance_layout_of<'a>(
        &mut self,
        base: impl Into<crate::layout::identity::AggregateBase<'a>>,
        args: &[Type],
    ) -> Option<TypeId> {
        let (name, declaration) = self
            .registry
            .aggregate_identities()
            .resolve_base(base.into())?;
        self.registry.structs.get(&declaration)?;
        let base = Type::Struct(name, Some(declaration));
        let ty = if args.is_empty() {
            base
        } else {
            Type::GenericInstance(Box::new(base), args.to_vec())
        };
        self.resolve_concrete_layout(&ty)
    }

    fn build_struct_instance_layout(
        &mut self,
        declaration: TypeId,
        args: &[Type],
        gid: TypeId,
    ) -> Option<TypeId> {
        let base = self
            .registry
            .aggregate_identities()
            .resolve_base(declaration.into())?
            .0;
        if self.instance_layouts.contains_key(&gid) {
            return Some(gid);
        }
        let decl = self.registry.structs.get(&declaration)?;
        let storage = self
            .registry
            .layouts
            .get(&gid)
            .filter(|def| def.align_bytes != 0)
            .or_else(|| {
                self.registry
                    .layouts
                    .get(&declaration)
                    .filter(|def| def.align_bytes != 0)
            })
            .map(|def| {
                let mut storage = def.clone();
                storage.id = gid;
                storage
            });
        if storage
            .as_ref()
            .is_some_and(|def| def.fields.len() != decl.fields.len())
        {
            return None;
        }
        let mut mapping = HashMap::new();
        for (g, a) in decl.generics.iter().zip(args) {
            mapping.insert(g.clone(), a.clone());
        }
        let mut fields = Vec::with_capacity(decl.fields.len());
        let (mut off, mut align) = (0u64, 1u64);
        let decl_fields = decl.fields.clone();
        for (index, (name, ty)) in decl_fields.iter().enumerate() {
            let fty = ty.substitute(&mapping);
            // Registry fields fix storage. Declared types retain metadata erased from storage.
            let (field_layout, mlir) = if let Some(def) = &storage {
                let field = &def.fields[index];
                if field.name != *name {
                    return None;
                }
                let mlir = crate::codegen::flat::registry_field_storage_type(
                    &field.ty,
                    self.registry,
                    &mut Vec::new(),
                )
                .ok()?;
                (field.clone(), mlir)
            } else {
                let (sz, al, mlir, kind) = match &fty {
                    _ if self.is_tag_only_enum(&fty) => {
                        let i32_ty =
                            crate::mlir_ty::MlirTy::Scalar(crate::mlir_ty::ScalarTy::Int(32));
                        (4, 4, i32_ty, FieldTy::Scalar(ElementType::I32))
                    }
                    // A struct or an enum instance held by value, `Peek<T> { peeked : Option<T> }`.
                    // The type may spell an enum as a struct, so the layout is found by name.
                    Type::GenericInstance(..) | Type::Struct(..) => {
                        let inner = self.resolve_concrete_layout(&fty)?;
                        let (sz, al, mlir) = self.aggregate_storage(inner)?;
                        (sz, al, mlir, FieldTy::Nominal(inner))
                    }
                    _ => self.undeclared_storage(&fty)?,
                };
                off = crate::layout::checked_align_up(off, al)?;
                let field = crate::layout::FieldLayout {
                    name: name.clone(),
                    offset: usize::try_from(off).ok()?,
                    size: usize::try_from(sz).ok()?,
                    ty: kind,
                };
                off = off.checked_add(sz)?;
                align = align.max(al);
                (field, mlir)
            };
            let metadata = self.payload_metadata(fty)?;
            // A nested value uses the storage ID already resolved for this field.
            let aggregate_id = match &field_layout.ty {
                FieldTy::Nominal(id) if !self.registry.is_payload_free_enum(*id) => Some(*id),
                _ => None,
            };
            fields.push(crate::layout::GeneratedFieldLayout {
                layout: field_layout,
                mlir_type: mlir,
                aggregate_id,
                pointer_target_id: metadata.pointer_target_id,
            });
        }
        let size = if let Some(def) = &storage {
            align = def.align_bytes as u64;
            def.size_bytes
        } else {
            usize::try_from(crate::layout::checked_align_up(off, align)?).ok()?
        };
        if !self.agg_layout_indices.contains_key(&gid) {
            let layout = crate::layout::GeneratedAggregateLayout {
                type_id: gid,
                name: base.to_string(),
                size_bytes: size as u64,
                align_bytes: align,
                fields,
                variant_payloads: Vec::new(),
                null_variant: None,
            };
            self.instance_layouts
                .insert(gid, storage.unwrap_or_else(|| layout.type_definition()));
            self.record_generated_layout(layout);
        }
        Some(gid)
    }

    /// Whether a pointer parameter targets an aggregate completed by this worker.
    fn borrows_a_struct_instance(&mut self, ty: &Type) -> bool {
        let (Type::Borrow { inner, .. } | Type::Pointer(inner, ..)) = ty else {
            return false;
        };
        agg_gid_of_ty(ty, self.registry).is_none() && self.resolve_concrete_layout(inner).is_some()
    }

    /// The size, alignment and MLIR storage type of a completed aggregate: the layout this worker
    /// built, else the registry's. The registry's layout counts only if each field has an MLIR type.
    fn aggregate_storage(&self, gid: TypeId) -> Option<(u64, u64, crate::mlir_ty::MlirTy)> {
        if let Some(layout) = self.generated_layout(gid) {
            return Some((
                layout.size_bytes,
                layout.align_bytes,
                crate::codegen::flat::generated_storage_type(layout),
            ));
        }
        let def = self.registry.layouts.get(&gid)?;
        let mlir =
            crate::codegen::flat::agg_struct_ty_of(gid, self.registry, &mut Vec::new()).ok()?;
        Some((def.size_bytes as u64, def.align_bytes as u64, mlir))
    }

    /// The size and alignment of a completed aggregate, as `aggregate_storage` gives them.
    fn aggregate_size_align(&self, gid: TypeId) -> Option<(u64, u64)> {
        if let Some(layout) = self.generated_layout(gid) {
            return Some((layout.size_bytes, layout.align_bytes));
        }
        // Build the MLIR type of a registry layout only to check that it has one.
        let (size, align, _) = self.aggregate_storage(gid)?;
        Some((size, align))
    }

    /// The size and alignment of a value held in an enum payload: a number, a pointer, a
    /// tensor, a struct, an instance of a generic struct, or another enum.
    fn payload_size_align(&mut self, ty: &Type) -> Option<(u64, u64)> {
        if self.is_tag_only_enum(ty) {
            return Some((4, 4));
        }
        match ty {
            // The registry leaves the layout of a struct with an enum field incomplete. This
            // worker completes it, as it does for a generic instance or an enum with data.
            Type::Struct(..) | Type::Enum(..) | Type::GenericInstance(..) => {
                let gid = self.resolve_concrete_layout(ty)?;
                self.aggregate_size_align(gid)
            }
            _ => self
                .undeclared_storage(ty)
                .map(|(size, align, ..)| (size, align)),
        }
    }

    /// Whether a type is an enum whose variants carry nothing, such as `Ordering`. Such an enum is
    /// stored as its `i32` tag, both in a struct field and in an enum payload.
    fn is_tag_only_enum(&self, ty: &Type) -> bool {
        matches!(ty, Type::Struct(..) | Type::Enum(..))
            && matches!(
                lowered_ty(ty, self.registry),
                Some(LoweredTy::Scalar(ElementType::I32))
            )
    }

    /// The size, alignment, MLIR storage type and field type of a value whose type has no
    /// declaration: a number, a pointer, a function, a closure, a tensor or a vector. A struct
    /// field and an enum payload store such a value in the same way.
    fn undeclared_storage(
        &mut self,
        ty: &Type,
    ) -> Option<(u64, u64, crate::mlir_ty::MlirTy, FieldTy)> {
        let (size, align, kind) = crate::layout::structural_field_info(ty)?;
        // The registry has the closure pair only when a declared type holds a closure, not for
        // an instance such as `Option<|i32| -> i32>`.
        if kind == FieldTy::Nominal(closure_pair_gid()) {
            let pair = self.closure_pair_layout();
            let mlir = crate::codegen::flat::generated_storage_type(self.generated_layout(pair)?);
            return Some((size as u64, align as u64, mlir, kind));
        }
        let mlir = crate::codegen::flat::registry_field_storage_type(
            &kind,
            self.registry,
            &mut Vec::new(),
        )
        .ok()?;
        Some((size as u64, align as u64, mlir, kind))
    }

    fn enum_instance_layout_of<'a>(
        &mut self,
        base: impl Into<crate::layout::identity::AggregateBase<'a>>,
        args: &[Type],
    ) -> Option<TypeId> {
        let (name, declaration) = self
            .registry
            .aggregate_identities()
            .resolve_base(base.into())?;
        let base = Type::Enum(name, Some(declaration));
        let ty = if args.is_empty() {
            base
        } else {
            Type::GenericInstance(Box::new(base), args.to_vec())
        };
        let gid = self.resolve_concrete_layout(&ty)?;
        self.generated_layout(gid)?;
        Some(gid)
    }

    fn build_enum_instance_layout(&mut self, declaration: TypeId, args: &[Type]) -> Option<TypeId> {
        let base = self
            .registry
            .aggregate_identities()
            .resolve_base(declaration.into())?
            .0;
        let gid = enum_instance_gid(declaration, args, self.registry.aggregate_identities())?;
        if self.generated_layout(gid).is_some() {
            return Some(gid);
        }
        let data = self.registry.enum_data.get(&base)?;
        if data.generics.len() != args.len() {
            return None;
        }
        let mut mapping = HashMap::new();
        for (g, a) in data.generics.iter().zip(args) {
            mapping.insert(g.clone(), a.clone());
        }
        // A `void` payload, as in `Ok` of `Result<void, E>`, holds nothing.
        let payload_types: Vec<Vec<Type>> = data
            .variants
            .iter()
            .map(|(_, types)| {
                types
                    .iter()
                    .map(|ty| ty.substitute(&mapping))
                    .filter(|ty| !crate::syntax::types::is_void_ty(ty))
                    .collect()
            })
            .collect();
        let mut variants = Vec::new();
        for types in &payload_types {
            let mut payloads = Vec::new();
            for ty in types {
                payloads.push(self.payload_size_align(ty)?);
            }
            variants.push(payloads);
        }
        // `Option<&T>` and `Option<Box<T>>` need no tag: their `None` is a null pointer.
        let null_variant = match payload_types.as_slice() {
            [none, some] | [some, none] if none.is_empty() => match some.as_slice() {
                [pointer] if self.is_never_null_pointer(pointer) => {
                    u32::try_from(payload_types.iter().position(Vec::is_empty)?).ok()
                }
                _ => None,
            },
            _ => None,
        };
        let mut storage = crate::layout::enum_storage_layout(&variants)?;
        if null_variant.is_some() {
            storage = crate::layout::EnumStorageLayout {
                size: 8,
                align: 8,
                slots: vec![crate::layout::EnumPayloadSlot {
                    offset: 0,
                    size: 8,
                    align: 8,
                }],
            };
        }
        let tag = (null_variant.is_none()).then(|| crate::layout::GeneratedFieldLayout {
            layout: crate::layout::FieldLayout {
                name: "tag".into(),
                offset: 0,
                size: 4,
                ty: FieldTy::Scalar(ElementType::I32),
            },
            mlir_type: crate::mlir_ty::MlirTy::Scalar(crate::mlir_ty::ScalarTy::Int(32)),
            aggregate_id: None,
            pointer_target_id: None,
        });
        let mut fields: Vec<_> = tag.into_iter().collect();
        for (index, slot) in storage.slots.iter().enumerate() {
            // Payload types can contain padding or sub-byte fields. Copy the slot's storage words instead.
            let mlir = crate::layout::enum_slot_storage(slot)?;
            fields.push(crate::layout::GeneratedFieldLayout {
                layout: crate::layout::FieldLayout {
                    name: format!("payload_{index}").into(),
                    offset: usize::try_from(slot.offset).ok()?,
                    size: usize::try_from(slot.size).ok()?,
                    ty: FieldTy::Opaque,
                },
                mlir_type: mlir,
                aggregate_id: None,
                pointer_target_id: None,
            });
        }
        if !self.agg_layout_indices.contains_key(&gid) {
            let variant_payloads = data
                .variants
                .iter()
                .map(|(_, types)| {
                    types
                        .iter()
                        .map(|ty| ty.substitute(&mapping))
                        .filter(|ty| !crate::syntax::types::is_void_ty(ty))
                        .map(|ty| self.payload_metadata(ty))
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>()?;
            let layout = crate::layout::GeneratedAggregateLayout {
                type_id: gid,
                name: base.to_string(),
                size_bytes: storage.size,
                align_bytes: storage.align,
                fields,
                variant_payloads,
                null_variant,
            };
            self.instance_layouts.insert(gid, layout.type_definition());
            self.record_generated_layout(layout);
        }
        self.generated_layout(gid)?;
        Some(gid)
    }

    /// Whether a value of this type is a pointer that is never null: a host reference, a `Box` or
    /// a `NonNull`. A reference in GPU memory can be null, since its memory starts at address 0.
    fn is_never_null_pointer(&self, ty: &Type) -> bool {
        match ty {
            Type::Borrow {
                mem_space: None, ..
            } => matches!(
                crate::layout::structural_field_info(ty),
                Some((8, 8, FieldTy::Opaque))
            ),
            Type::GenericInstance(base, args) if args.len() == 1 => {
                let declaration = |module: &str, name: &str| {
                    TypeId::new(
                        crate::hash::compute_module_hash(module),
                        crate::hash::DefPath::Named(name).compute_symbol_hash(),
                        0,
                        0,
                    )
                };
                self.registry
                    .aggregate_identities()
                    .resolve_base((&**base).into())
                    .is_some_and(|(_, id)| {
                        id == declaration("std::box", "Box")
                            || id == declaration("core::ptr", "NonNull")
                    })
            }
            _ => false,
        }
    }

    /// Construct a struct literal into a fresh stack slot: `Alloca` the aggregate (sized from its
    /// layout) then store each field by its index. Returns the slot as an aggregate
    /// `Val`. First cut: scalar fields only, and the struct's GID must be annotated (by the type
    /// checker) and its layout computed — otherwise the construction is declined.
    fn lower_struct_init(
        &mut self,
        si: &crate::syntax::StructInitExpr,
        starts_lifetime: bool,
    ) -> Lowered<Val> {
        // The struct's layout GID: the checker-attached `type_id` when present, else resolved by
        // name. A *monomorphized generic* construction (`Vec<i32> { .. }`) carries no `type_id` (the
        // instance identity isn't a plain module symbol), so fall back to the base nominal's layout
        // by name — its layout is instance-independent (every generic parameter is behind a pointer),
        // exactly the `lowered_ty(GenericInstance)` rule (#242).
        let gid = match si.type_id {
            Some(g) => g,
            None => match self.struct_gid_by_name(&si.name) {
                Some(g) => g,
                // A generic struct whose layout depends on its arguments: the base is a stub,
                // so the layout of the instance is synthesized from the literal's arguments.
                None => self
                    .struct_instance_layout_of(si.name.as_ref(), &si.type_args)
                    .ok_or(Decline::TypeNotModelled {
                        what: "a struct with no GID",
                    })?,
            },
        };
        // Zero alignment marks an incomplete layout that this worker must resolve before construction.
        let gid = if self.layout_of(&gid).is_some_and(|def| def.align_bytes == 0) {
            let ty = Type::Struct(si.name.clone(), Some(gid));
            self.resolve_concrete_layout(&ty)
                .ok_or(Decline::TypeNotModelled {
                    what: "a struct layout that is not modelled yet",
                })?
        } else {
            gid
        };
        let def = self.layout_of(&gid).ok_or(Decline::TypeNotModelled {
            what: "a struct with no modelled layout",
        })?;
        if def.align_bytes == 0 {
            return Err(Decline::TypeNotModelled {
                what: "a struct layout that is not modelled yet",
            }); // layout not modelled yet
        }
        // Save each field's name and index before generating its initializer.
        let field_layouts: Vec<(Symbol, u64)> = def
            .fields
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), encode_field_index(i)))
            .collect();

        let not_in_layout = Decline::TypeNotModelled {
            what: "a field not in the modelled layout",
        };
        if field_layouts
            .iter()
            .any(|(name, _)| !si.fields.iter().any(|(n, _)| n == name))
        {
            return Err(not_in_layout);
        }
        let slot = self.emit_alloca(LoweredTy::Aggregate(gid));
        if starts_lifetime {
            self.start_lifetime(&slot);
        }
        // The fields are evaluated in the order the source writes them, not in declaration order.
        for (name, init_expr) in &si.fields {
            // Scalar, pointer, or by-value nested-aggregate fields — a nested aggregate is stored as a
            // whole `!llvm.struct` value (`VecMap { iter: VecIter, f: Closure1 }`), the store type coming
            // from the layout's `field_tys` at emit (#242).
            let access = field_layouts
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, access)| *access)
                .ok_or(not_in_layout.clone())?;
            // The initializer already carries the field's declared type — the checker infers a literal
            // to the field type and rejects a genuine mismatch (no implicit conversion, #240).
            let field_ty = self.declared_struct_field_ty(&si.name, name);
            let converted = field_ty
                .as_ref()
                .is_some_and(|t| self.converts_closure(init_expr, t));
            let mut v = match &field_ty {
                Some(t) => self.lower_expr_for(init_expr, t)?,
                None => self.lower_expr(init_expr)?,
            };
            // A by-value nested-aggregate field (`Outer { inner : Inner { .. } }`): the initializer
            // yields the inner construction *slot* (a pointer), but the field must hold the struct
            // *value*. Load it so the `FieldStore` stores the value, not the address (#277) — the same
            // fix `lower_assign` applies to an aggregate-construction RHS. First cut per §16.1 option 1;
            // constructing in place (option 2) is the destination-passing follow-up.
            if !converted && construction_tail(init_expr) && matches!(v.ty, LoweredTy::Aggregate(_))
            {
                v = self.emit_typed(Opcode::SlotLoad, v.reg, Register(0), v.ty.clone(), 0);
            }
            self.emit_effect(Opcode::FieldStore, slot.reg, v.reg, access);
        }
        Ok(slot)
    }

    /// The layout GID of a struct by name — the fallback for a monomorphized generic construction
    /// (`Vec<i32> { .. }`, whose name is `Vec`) whose `StructInit` carries no checker-attached
    /// `type_id`. Declines if the name is ambiguous (two distinct GIDs) so a wrong layout is never
    /// chosen.
    fn struct_gid_by_name(&self, name: &Symbol) -> Option<TypeId> {
        self.registry.layout_gid_by_base_name(name.as_ref())
    }

    /// Lower a tensor allocation `Tensor<T>([d0, d1, ...])` (or `Tensor<T>(d0, d1)`): a `TensorAlloc`
    /// whose `imm` is the static byte size, so the buffer has room for every element. A run-time
    /// extent is an `Arg` immediately before the `TensorAlloc`, one per `?` in the shape and in
    /// order, and the byte size is then 0: the emitter reads the extents off those. Declines a
    /// dimension it cannot lower or a non-scalar element.
    fn lower_tensor_alloc(&mut self, fc: &crate::syntax::FunctionCallExpr) -> Option<Val> {
        let written = fc.type_args.as_ref()?.first()?;
        // `Tensor<T, [d0, d1]>::uninit()` writes the element and shape in the type and takes no
        // arguments, so there is nothing to recover from the call. With a `?` in the type the
        // first argument is the full shape, and the `?` positions take their extents from it.
        // `::fill` takes the value as its last argument: `::fill(v)` or `::fill([n, 2], v)`.
        let fills = fc.name.as_ref() == "Tensor::fill";
        if let crate::syntax::Type::Tensor(el, dims, placement) = written {
            if matches!(el, ElementType::Generic(_)) {
                return None;
            }
            // A dimension that names a local variable, as `n` in `[n, n]`, is a run-time extent
            // too: its value is the extent.
            let local_dim = |d: &Dim| match d {
                Dim::Static(Expr::Identifier(id)) => self.binding_of(id).is_some(),
                _ => false,
            };
            let local_dims: Vec<bool> = dims.iter().map(local_dim).collect();
            let dynamic =
                local_dims.iter().any(|l| *l) || dims.iter().any(|d| matches!(d, Dim::Dyn(_)));
            let mut extents: Vec<Register> = Vec::new();
            let mut shape: Vec<String> = Vec::with_capacity(dims.len());
            let bytes = if dynamic {
                let written_shape = match fc.args.first() {
                    Some(Expr::Array(arr)) if fc.args.len() == 1 + usize::from(fills) => {
                        Some(&arr.elements)
                    }
                    _ => None,
                };
                for (i, d) in dims.iter().enumerate() {
                    let extent = match d {
                        Dim::Dyn(_) => written_shape
                            .filter(|s| s.len() == dims.len())
                            .map(|s| &s[i])?,
                        Dim::Static(e) if local_dims[i] => e,
                        _ => {
                            shape.push(tensor_dim_string(d)?);
                            continue;
                        }
                    };
                    extents.push(self.lower_scalar_extent(extent)?);
                    shape.push(DYN_DIM.to_string());
                }
                0
            } else {
                shape = dims.iter().map(tensor_dim_string).collect::<Option<_>>()?;
                if dims.is_empty() {
                    crate::hir::memory::element_bits(el)?.div_ceil(8)
                } else {
                    crate::hir::memory::static_tensor_bytes(el, dims)?
                }
            };
            let ty = LoweredTy::Tensor {
                elem: el.clone(),
                shape,
            };
            for r in extents {
                self.emit_effect(Opcode::Arg, r, Register(0), 0);
            }
            // The placement's space rides out on the alloc's spare operand, which is where
            // `.with_memory(Memory::X)` put it before it was removed: a `scope: sm` space is a
            // alloca the device pipeline materializes as `.shared` storage.
            let space = placement
                .as_ref()
                .map(|p| crate::arch::memory_space_dispatch_id(&p.space))
                .filter(|id| *id > 0)
                .unwrap_or(0);
            // `aligned(N)` rides on the first operand, 0 for none.
            let align = placement.as_ref().and_then(|p| p.alignment).unwrap_or(0);
            let buf = self.emit_typed(
                Opcode::TensorAlloc,
                Register(align as u32),
                Register(space as u32),
                ty,
                bytes,
            );
            // `::new()` zeroes what `::uninit()` leaves as it was found. A separate instruction,
            // so the allocation is the same one either way and only the fill is conditional.
            if fc.name.as_ref().ends_with("::new") {
                self.emit_effect(Opcode::TensorZero, buf.reg, Register(0), 0);
            }
            // `::fill(v)` writes `v` into every element, where `::new()` writes a zero.
            if fills {
                let v = self.lower_expr(fc.args.last()?).ok()?;
                self.emit_effect(Opcode::TensorFill, buf.reg, v.reg, 0);
            }
            return Some(buf);
        }
        let elem = scalar_of(written)?;
        // An initializer list `Tensor<T>([[..],[..]])`: the nesting is the shape and the leaves
        // are the contents. The checker draws the same line -- `initializer_shape` answers only
        // for genuine nesting, so a flat `[d0, d1]` stays a shape below.
        if let Some(Expr::Array(arr)) = fc.args.first() {
            if fc.args.len() == 1 {
                if let Some(shape) = arr.initializer_shape() {
                    return self.lower_tensor_initializer(&elem, &shape, arr);
                }
            }
        }
        // `Tensor<T>([d0, d1])` passes the shape as one array arg; `Tensor<T>(d0, d1)` as bare args.
        let dims: &[Expr] = match fc.args.first() {
            Some(Expr::Array(arr)) if fc.args.len() == 1 => &arr.elements,
            _ => &fc.args,
        };
        // `Tensor<T>()` is the dims-less default construction: a rank-0 buffer, one element.
        // This older spelling starts at zero, as `::new()` does; only `::uninit()`, which
        // belongs inside `unsafe`, leaves storage as it was found.
        if dims.is_empty() {
            let bytes = crate::hir::memory::element_bits(&elem)?.div_ceil(8);
            let ty = LoweredTy::Tensor {
                elem,
                shape: vec![],
            };
            let buf = self.emit_typed(Opcode::TensorAlloc, Register(0), Register(0), ty, bytes);
            self.emit_effect(Opcode::TensorZero, buf.reg, Register(0), 0);
            return Some(buf);
        }
        // A literal is a static extent; anything else is a run-time one, lowered to a value the
        // alloc reads. The checker typed the result the same way, per position.
        let mut shape = Vec::with_capacity(dims.len());
        let mut extents: Vec<Register> = Vec::new();
        for d in dims {
            if let Expr::Number(n) = d {
                shape.push(n.value.as_ref().to_string());
            } else {
                extents.push(self.lower_scalar_extent(d)?);
                shape.push(DYN_DIM.to_string());
            }
        }
        let bytes = if extents.is_empty() {
            let dims: Vec<Dim> = dims.iter().cloned().map(Dim::Static).collect();
            crate::hir::memory::static_tensor_bytes(&elem, &dims)?
        } else {
            0
        };
        let ty = LoweredTy::Tensor { elem, shape };
        for r in extents {
            self.emit_effect(Opcode::Arg, r, Register(0), 0);
        }
        let buf = self.emit_typed(Opcode::TensorAlloc, Register(0), Register(0), ty, bytes);
        self.emit_effect(Opcode::TensorZero, buf.reg, Register(0), 0);
        Some(buf)
    }

    /// `tensor_view_1d(ptr, len)` and `tensor_view_2d(ptr, rows, cols)`: the pointer is the view's
    /// `operand1`, a run-time extent rides on an `Arg` the way an allocation's does, and a
    /// literal one is the type's. The element is the pointer's pointee when its type is
    /// recorded, `f32` otherwise, which is the oracle's default too.
    fn lower_tensor_view(
        &mut self,
        fc: &crate::syntax::FunctionCallExpr,
        rank: usize,
    ) -> Lowered<Val> {
        let ptr = self.lower_expr(&fc.args[0])?;
        if !matches!(ptr.ty, LoweredTy::Ptr) {
            return Err(Decline::TypeNotModelled {
                what: "a tensor view over something that is not a pointer",
            });
        }
        let elem = match self.infer_ast_type(&fc.args[0]) {
            Some(Type::Pointer(inner, _, _)) => match *inner {
                Type::Scalar(e) => e,
                _ => ElementType::F32,
            },
            _ => ElementType::F32,
        };
        let mut shape = Vec::with_capacity(rank);
        let mut extents: Vec<Register> = Vec::new();
        for a in &fc.args[1..rank + 1] {
            if let Expr::Number(n) = a {
                shape.push(n.value.as_ref().to_string());
            } else {
                let r = self
                    .lower_scalar_extent(a)
                    .ok_or(Decline::TypeNotModelled {
                        what: "a tensor view extent that is not an integer",
                    })?;
                extents.push(r);
                shape.push(DYN_DIM.to_string());
            }
        }
        let ty = LoweredTy::Tensor { elem, shape };
        for r in extents {
            self.emit_effect(Opcode::Arg, r, Register(0), 0);
        }
        Ok(self.emit_typed(Opcode::TensorView, ptr.reg, Register(0), ty, 0))
    }

    /// An inline `mlir!` block: each named input lowered and passed as an `Arg`, then one
    /// `InlineMlir` whose `imm` indexes the function's block table and whose type is the block's
    /// declared result. A void block gets the placeholder a void call gets: a type never read.
    /// `t.reshape([dims..])` and `t.transpose([perm..])` on a statically shaped tensor: a view
    /// with the new sizes over the same buffer, or the axes permuted, which the emitter copies
    /// into a fresh contiguous buffer, as the oracle does. The extents and the permutation are
    /// literals. `PadMode::Trim` is a view like any reshape; `PadMode::Pad` and `t.pad([dims..])`
    /// make a new tensor. `t.broadcast([dims..])` is a view too, and `t` may have a run-time
    /// extent, which the emitter checks.
    fn lower_tensor_reshape(&mut self, mc: &crate::syntax::MethodCallExpr) -> Lowered<Val> {
        let src = self.lower_expr(&mc.base)?;
        let LoweredTy::Tensor { elem, shape } = &src.ty else {
            return Err(Decline::TypeNotModelled {
                what: "a reshape of something that is not a tensor",
            });
        };
        let broadcast = mc.method_name.as_ref() == "broadcast";
        if !broadcast && shape.iter().any(|d| d == DYN_DIM) {
            return Err(Decline::TypeNotModelled {
                what: "a reshape of a tensor with a run-time extent",
            });
        }
        let Some(Expr::Array(arr)) = mc.args.first() else {
            return Err(Decline::TypeNotModelled {
                what: "a reshape whose shape is not an array literal",
            });
        };
        let mut vals: Vec<usize> = Vec::with_capacity(arr.elements.len());
        for el in &arr.elements {
            let Expr::Number(n) = el else {
                return Err(Decline::TypeNotModelled {
                    what: "a reshape extent that is not a literal",
                });
            };
            vals.push(
                n.value
                    .as_ref()
                    .parse()
                    .map_err(|_| Decline::TypeNotModelled {
                        what: "a reshape extent that is not an integer",
                    })?,
            );
        }
        let (elem, shape) = (elem.clone(), shape.clone());
        if broadcast {
            let shape = vals.iter().map(|v| v.to_string()).collect();
            let ty = LoweredTy::Tensor { elem, shape };
            return Ok(self.emit_typed(
                Opcode::TensorReshape,
                src.reg,
                Register(0),
                ty,
                crate::bytecode::TENSOR_RESHAPE_BROADCAST,
            ));
        }
        if mc.method_name.as_ref() == "pad" {
            if vals.len() != shape.len() {
                return Err(Decline::TypeNotModelled {
                    what: "a pad that changes the number of axes",
                });
            }
            let shape = vals.iter().map(|v| v.to_string()).collect();
            let ty = LoweredTy::Tensor { elem, shape };
            return Ok(self.emit_typed(
                Opcode::TensorPad,
                src.reg,
                Register(0),
                ty,
                crate::bytecode::TENSOR_PAD_EACH_AXIS,
            ));
        }
        if mc.method_name.as_ref() != "transpose" {
            let shape = vals.iter().map(|v| v.to_string()).collect();
            let ty = LoweredTy::Tensor { elem, shape };
            let op = if mc.is_padding_reshape() {
                Opcode::TensorPad
            } else {
                Opcode::TensorReshape
            };
            return Ok(self.emit_typed(op, src.reg, Register(0), ty, 0));
        }
        let rank = shape.len();
        let mut seen = vec![false; rank];
        for &p in &vals {
            if p >= rank || seen[p] {
                return Err(Decline::TypeNotModelled {
                    what: "a transpose whose permutation does not fit the rank",
                });
            }
            seen[p] = true;
        }
        if vals.len() != rank || rank > 16 {
            return Err(Decline::TypeNotModelled {
                what: "a transpose whose permutation does not fit the rank",
            });
        }
        let permuted = vals.iter().map(|&p| shape[p].clone()).collect();
        let imm = vals
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &p)| acc | ((p as u64) << (4 * i)));
        let ty = LoweredTy::Tensor {
            elem,
            shape: permuted,
        };
        Ok(self.emit_typed(Opcode::TensorTranspose, src.reg, Register(0), ty, imm))
    }

    /// `t.clone()`: a fresh tensor holding a copy of `t`'s elements. `t` may be a row.
    /// `t.as_ptr()`: the address of the tensor's first element. The checker typed it as a pointer
    /// into the tensor's memory; here it is one bare pointer value, host or device alike, which
    /// is what a C function takes.
    fn lower_tensor_as_ptr(&mut self, mc: &crate::syntax::MethodCallExpr) -> Lowered<Val> {
        let src = self.lower_expr(&mc.base)?;
        // `(&mut t[i]).as_mut_ptr()`: the borrow of an element already is its address.
        if matches!(src.ty, LoweredTy::Ptr) && matches!(&*mc.base, Expr::Borrow(_)) {
            return Ok(src);
        }
        if !matches!(src.ty, LoweredTy::Tensor { .. }) {
            return Err(Decline::TypeNotModelled {
                what: "as_ptr() on something that is not a tensor",
            });
        }
        Ok(self.emit_typed(
            Opcode::TensorDataPtr,
            src.reg,
            Register(0),
            LoweredTy::Ptr,
            0,
        ))
    }

    fn lower_tensor_clone(&mut self, mc: &crate::syntax::MethodCallExpr) -> Lowered<Val> {
        let src = self.lower_expr(&mc.base)?;
        let ty @ LoweredTy::Tensor { .. } = src.ty.clone() else {
            return Err(Decline::TypeNotModelled {
                what: "a clone of something that is not a tensor",
            });
        };
        Ok(self.emit_typed(Opcode::TensorClone, src.reg, Register(0), ty, 0))
    }

    /// `t.map(f)` and `v.map(f)`: a fresh tensor or vector of the source's shape and `f`'s result
    /// type, each element `f` of the source's. `f` is a closure or the name of a function. On a
    /// tensor it is one `TensorMap`, whose `linalg.generic` calls the closure's adapter with the
    /// closure's environment, or the function with the element alone. On a vector it calls `f`
    /// once for each lane.
    fn lower_tensor_map(&mut self, mc: &crate::syntax::MethodCallExpr) -> Lowered<Val> {
        let src = self.lower_expr(&mc.base)?;
        let [arg] = mc.args.as_slice() else {
            return Err(Decline::TypeNotModelled {
                what: "a map with no function",
            });
        };
        // The callee, and the closure's environment when `f` is a closure.
        let (call_name, env) = match (self.infer_ast_type(arg), arg) {
            (Some(Type::Struct(name, _)), _) if name.as_ref().starts_with("Closure_") => {
                let (env_ptr, _) = self.lower_agg_base(arg)?;
                (format!("{name}_call"), Some(env_ptr))
            }
            (None | Some(Type::Function(..)), Expr::Identifier(id))
                if id.local.is_none() && self.registry.fn_sigs.contains_key(id.name.as_ref()) =>
            {
                (id.name.to_string(), None)
            }
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "a map whose argument is not a closure or a function name",
                })
            }
        };
        let (gid, ret_ty) = self
            .registry
            .fn_sigs
            .get(call_name.as_str())
            .map(|sig| (sig.gid, sig.ret_ty.clone()))
            .ok_or(Decline::TypeNotModelled {
                what: "a map whose function is not a known function",
            })?;
        let Some(LoweredTy::Scalar(elem)) = self.lower_ty_synth(&ret_ty) else {
            return Err(Decline::TypeNotModelled {
                what: "a map whose function does not return a number",
            });
        };
        match src.ty.clone() {
            // The result has the source's shape and the function's result type. A function has
            // no environment, so the emitter calls it with the element alone and reads nothing
            // from `operand2`.
            LoweredTy::Tensor { shape, .. } => {
                let ty = LoweredTy::Tensor { elem, shape };
                let imm = self.types.len() as u64;
                self.types.push(gid);
                let env = env.unwrap_or(src.reg);
                Ok(self.emit_typed(Opcode::TensorMap, src.reg, env, ty, imm))
            }
            LoweredTy::Vector { elem: lane, lanes } => {
                let ty = LoweredTy::Vector { elem, lanes };
                let mut vector: Option<Val> = None;
                for k in 0..lanes {
                    let index = self.emit_value(
                        Opcode::Const,
                        Register(0),
                        Register(0),
                        ElementType::I32,
                        k as u64,
                    );
                    let x = self.emit_typed(
                        Opcode::TensorIndex,
                        src.reg,
                        index.reg,
                        LoweredTy::Scalar(lane.clone()),
                        0,
                    );
                    let args: Vec<Register> = env.into_iter().chain([x.reg]).collect();
                    for reg in &args {
                        self.emit_effect(Opcode::Arg, *reg, Register(0), 0);
                    }
                    let type_idx = TypeIdx(self.types.len() as u32);
                    self.types.push(gid);
                    let call = Register(self.code.len() as u32);
                    self.code.push(HirInstruction::new(
                        Opcode::Call,
                        Register(0),
                        Register(0),
                        type_idx,
                        args.len() as u64,
                    ));
                    vector = Some(match vector {
                        None => self.emit_typed(
                            Opcode::VectorSplat,
                            call,
                            Register(0),
                            ty.clone(),
                            lanes as u64,
                        ),
                        Some(v) => {
                            self.emit_typed(Opcode::VectorInsert, v.reg, call, ty.clone(), k as u64)
                        }
                    });
                }
                vector.ok_or(Decline::TypeNotModelled {
                    what: "a map over a vector with no lanes",
                })
            }
            _ => Err(Decline::TypeNotModelled {
                what: "a map over something that is not a tensor or a vector",
            }),
        }
    }

    /// `t.reduce(init, |acc, x| ..)`: every element combined with the closure into one value of
    /// the element type, starting from `init`. The emitter's `linalg.generic` calls the closure's
    /// adapter, as for `map`. The initial value is passed as an `Arg` just before the instruction.
    fn lower_tensor_reduce(&mut self, mc: &crate::syntax::MethodCallExpr) -> Lowered<Val> {
        let src = self.lower_expr(&mc.base)?;
        let LoweredTy::Tensor { elem, .. } = src.ty.clone() else {
            return Err(Decline::TypeNotModelled {
                what: "a reduce over something that is not a tensor",
            });
        };
        let [init_expr, closure] = mc.args.as_slice() else {
            return Err(Decline::TypeNotModelled {
                what: "a reduce without an initial value and a closure",
            });
        };
        let init = self.lower_expr(init_expr)?;
        if !matches!(&init.ty, LoweredTy::Scalar(e) if *e == elem) {
            return Err(Decline::TypeNotModelled {
                what: "a reduce whose initial value is not of the element type",
            });
        }
        let cn_name = match self.infer_ast_type(closure) {
            Some(Type::Struct(name, _)) if name.as_ref().starts_with("Closure_") => {
                name.as_ref().to_string()
            }
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "a reduce whose argument is not a closure",
                })
            }
        };
        let (env_ptr, _) = self.lower_agg_base(closure)?;
        let call_name = format!("{cn_name}_call");
        let gid = self
            .registry
            .fn_sigs
            .get(call_name.as_str())
            .ok_or(Decline::TypeNotModelled {
                what: "a closure adapter that is not a known function",
            })?
            .gid;
        let imm = self.types.len() as u64;
        self.types.push(gid);
        self.emit_effect(Opcode::Arg, init.reg, Register(0), 0);
        Ok(self.emit_value(Opcode::TensorReduce, src.reg, env_ptr, elem, imm))
    }

    fn lower_inline_mlir(&mut self, im: &crate::syntax::expr::InlineMlirExpr) -> Lowered<Val> {
        let mut regs = Vec::with_capacity(im.inputs.len());
        for (_, e, _) in &im.inputs {
            regs.push(self.lower_expr(e)?.reg);
        }
        let ty = match &im.returns {
            Some(t) => self.lower_ty_synth(t).ok_or(Decline::TypeNotModelled {
                what: "an mlir! block's result type",
            })?,
            None => LoweredTy::Scalar(ElementType::I32),
        };
        for r in regs {
            self.emit_effect(Opcode::Arg, r, Register(0), 0);
        }
        let imm = self.inline_blocks.len() as u64;
        self.inline_blocks.push(InlineBlock {
            inputs: im
                .inputs
                .iter()
                .map(|(n, _, t)| (n.as_ref().to_string(), t.clone()))
                .collect(),
            body: im.block_str.clone(),
            void: im.returns.is_none(),
            line: im.span.line,
            column: im.span.column,
            threads: im.threads.is_some(),
        });
        Ok(self.emit_typed(Opcode::InlineMlir, Register(0), Register(0), ty, imm))
    }

    /// A run-time extent for an allocation: the expression lowered to an integer register.
    fn lower_scalar_extent(&mut self, e: &Expr) -> Option<Register> {
        let v = self.lower_expr(e).ok()?;
        match v.ty {
            LoweredTy::Scalar(ref s)
                if !matches!(
                    s,
                    ElementType::F16
                        | ElementType::BF16
                        | ElementType::F32
                        | ElementType::F64
                        | ElementType::Bool
                ) =>
            {
                Some(v.reg)
            }
            _ => None,
        }
    }

    /// Allocate a tensor shaped by an initializer list's nesting and store every leaf at its
    /// row-major position. Each element chains `TensorIndex` the way a written-out `m[i][j] = v`
    /// does: a sub-view per leading dimension, then the element place the store writes.
    fn lower_tensor_initializer(
        &mut self,
        elem: &ElementType,
        shape: &[usize],
        arr: &crate::syntax::ArrayExpr,
    ) -> Option<Val> {
        let count: usize = shape.iter().product();
        let values = arr.initializer_values();
        // A ragged literal (rows of unequal length) has fewer leaves than the shape implies;
        // storing it would misplace every element after the short row.
        if values.len() != count || count == 0 {
            return None;
        }
        let bytes = crate::hir::memory::element_bytes(elem)? * count as u64;
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        let buf = self.emit_typed(
            Opcode::TensorAlloc,
            Register(0),
            Register(0),
            LoweredTy::Tensor {
                elem: elem.clone(),
                shape: shape_s.clone(),
            },
            bytes,
        );
        for (k, v) in values.iter().enumerate() {
            let val = self.lower_expr(v).ok()?;
            // Row-major digits of `k`, most significant first.
            let mut digits = vec![0usize; shape.len()];
            let mut rem = k;
            for (i, d) in shape.iter().enumerate().rev() {
                digits[i] = rem % d;
                rem /= d;
            }
            let mut place = buf.reg;
            for (i, digit) in digits.iter().enumerate() {
                let idx = self.emit_value(
                    Opcode::Const,
                    Register(0),
                    Register(0),
                    ElementType::I32,
                    *digit as u64,
                );
                let last = i + 1 == digits.len();
                let ty = if last {
                    LoweredTy::Scalar(elem.clone())
                } else {
                    LoweredTy::Tensor {
                        elem: elem.clone(),
                        shape: shape_s[i + 1..].to_vec(),
                    }
                };
                let step = self.emit_typed(Opcode::TensorIndex, place, idx.reg, ty, last as u64);
                place = step.reg;
            }
            self.emit_effect(Opcode::TensorStore, place, val.reg, 0);
        }
        Some(buf)
    }

    /// Lower a *value* array literal `[a, b, c]` (#239): allocate a rank-1 tensor buffer and store
    /// each element at its index, yielding the tensor. This is the flat path's memref analogue of the
    /// AST codegen's `tensor.from_elements`; every element is a scalar of one type (the checker
    /// reconciles them), so a following `arr[i]` reads through the same `TensorIndex` path as any
    /// tensor. Declines an empty literal or a non-scalar element. (A `Tensor<T>([…])` shape argument
    /// never reaches here — `lower_tensor_alloc` reads it as dimensions directly.)
    fn lower_array(&mut self, arr: &crate::syntax::ArrayExpr) -> Lowered<Val> {
        if arr.elements.is_empty() {
            return Err(Decline::Unsupported {
                what: "an empty array literal",
            }); // an empty array has no element type to size the buffer
        }
        // A nested literal `[[1, 2], [3, 4]]` is a tensor with one dimension per level.
        if let Some(shape) = arr.initializer_shape() {
            let first = arr
                .initializer_values()
                .first()
                .and_then(|v| self.infer_ast_type(v));
            let Some(Type::Scalar(elem)) = first else {
                return Err(Decline::TypeNotModelled {
                    what: "a nested array literal of non-scalar values",
                });
            };
            return self
                .lower_tensor_initializer(&elem, &shape, arr)
                .ok_or(Decline::Unsupported {
                    what: "a nested array literal",
                });
        }
        let mut vals = Vec::with_capacity(arr.elements.len());
        for el in &arr.elements {
            vals.push(self.lower_expr(el)?);
        }
        let elem = match &vals[0].ty {
            LoweredTy::Scalar(e) => e.clone(),
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "an array of non-scalar elements",
                })
            } // only scalar-element arrays are modelled
        };
        let n = vals.len();
        let bytes = crate::hir::memory::element_bytes(&elem).ok_or(Decline::TypeNotModelled {
            what: "an element type with no known width",
        })? * n as u64;
        let buf = self.emit_typed(
            Opcode::TensorAlloc,
            Register(0),
            Register(0),
            LoweredTy::Tensor {
                elem: elem.clone(),
                shape: vec![n.to_string()],
            },
            bytes,
        );
        for (k, v) in vals.iter().enumerate() {
            let idx = self.emit_value(
                Opcode::Const,
                Register(0),
                Register(0),
                ElementType::I32,
                k as u64,
            );
            let place = self.emit_typed(
                Opcode::TensorIndex,
                buf.reg,
                idx.reg,
                LoweredTy::Scalar(elem.clone()),
                1,
            );
            self.emit_effect(Opcode::TensorStore, place.reg, v.reg, 0);
        }
        Ok(buf)
    }

    /// Lower an ordinary fixed-arity call `f(a, b, ...)`: resolve the callee via the frozen registry
    /// (its GID + return type), lower each argument, mark them with `Arg` instructions in order, then
    /// emit `Call` (callee GID in `type_idx`, arg count in `imm`). Declines an unknown callee (or one
    /// ambiguous across modules) and a void/unmodelled return -- for now only value-returning calls.
    /// Lower `e` for a place of type `target`. A closure literal is its environment struct
    /// (`Closure_N`), so where a `ClosureK` is expected it becomes the `{ env, func }` value, as
    /// it does for a call argument. Any other value lowers unchanged.
    /// The result is a value, never a construction slot, so a caller must not load it again.
    fn lower_expr_for(&mut self, e: &Expr, target: &Type) -> Lowered<Val> {
        self.lower_call_arg(e, Some(target)).map(|(value, _)| value)
    }

    /// Infer a closure argument's type once before converting its capture record.
    fn lower_call_arg(&mut self, arg: &Expr, target: Option<&Type>) -> Lowered<(Val, bool)> {
        if target.is_some_and(is_nominal_closure) {
            if let Some(Type::Struct(name, _)) = self.infer_ast_type(arg) {
                if name.as_ref().starts_with("Closure_") {
                    let value = self.try_adapt_closure_arg(arg, name.as_ref())?;
                    return Ok((value, true));
                }
            }
        }
        self.lower_expr(arg).map(|value| (value, false))
    }

    /// Whether `lower_expr_for(e, target)` turns a closure literal into a `ClosureK` value.
    fn converts_closure(&mut self, e: &Expr, target: &Type) -> bool {
        is_nominal_closure(target)
            && matches!(
                self.infer_ast_type(e),
                Some(Type::Struct(name, _)) if name.as_ref().starts_with("Closure_")
            )
    }

    /// Whether the value stored into `place` is a closure literal that becomes a `ClosureK`.
    fn converts_closure_for(&mut self, place: &Expr, value: &Expr) -> bool {
        match self.infer_ast_type(place) {
            Some(target) => self.converts_closure(value, &target),
            None => false,
        }
    }

    /// Lower the value stored into `place`, for the type of that place.
    fn lower_value_for(&mut self, place: &Expr, value: &Expr) -> Lowered<Val> {
        match self.infer_ast_type(place) {
            Some(target) => self.lower_expr_for(value, &target),
            None => self.lower_expr(value),
        }
    }

    /// Convert a checked closure capture record to the library's `{ env, func }` pair.
    fn try_adapt_closure_arg(&mut self, arg: &Expr, name: &str) -> Lowered<Val> {
        // Target `ClosureK` layout `{ env: ptr, func: ptr }` — structurally identical for every arity.
        let ck_gid =
            self.registry
                .layout_gid_by_base_name("Closure1")
                .ok_or(Decline::TypeNotModelled {
                    what: "the Closure1 layout",
                })?;
        self.closure_value_named(arg, ck_gid, name)
    }

    /// The `{ env, func }` value of the closure literal `arg`, in the pair layout `ck_gid`.
    fn closure_value(&mut self, arg: &Expr, ck_gid: TypeId) -> Lowered<Val> {
        let cn_name = match self.infer_ast_type(arg).ok_or(Decline::TypeNotModelled {
            what: "an argument whose type cannot be inferred",
        })? {
            Type::Struct(name, _) if name.as_ref().starts_with("Closure_") => name,
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "an argument that is not a closure",
                })
            }
        };
        self.closure_value_named(arg, ck_gid, cn_name.as_ref())
    }

    /// Build the closure pair with a capture type that the caller already checked.
    fn closure_value_named(&mut self, arg: &Expr, ck_gid: TypeId, cn_name: &str) -> Lowered<Val> {
        // env = the address of the closure's environment aggregate (its captured variables).
        let (env_ptr, _cn_gid) = self.lower_agg_base(arg)?;
        // func = a pointer to the closure's generated call function `Closure_N_call`.
        let call_name: Symbol = format!("{cn_name}_call").into();
        let fnptr = self
            .lower_func_const(&call_name)
            .ok_or(Decline::TypeNotModelled {
                what: "a closure callee that is not a function constant",
            })?;
        let closure_layout = self.layout_of(&ck_gid).ok_or(Decline::TypeNotModelled {
            what: "the Closure1 layout",
        })?;
        if closure_layout.fields.len() < 2 {
            return Err(Decline::TypeNotModelled {
                what: "a Closure1 layout with fewer than two fields",
            });
        }
        let slot = self.emit_alloca(LoweredTy::Aggregate(ck_gid));
        self.emit_effect(Opcode::FieldStore, slot.reg, env_ptr, encode_field_index(0));
        self.emit_effect(
            Opcode::FieldStore,
            slot.reg,
            fnptr.reg,
            encode_field_index(1),
        );
        // Passed by value: load the completed fat struct.
        Ok(self.emit_typed(
            Opcode::SlotLoad,
            slot.reg,
            Register(0),
            LoweredTy::Aggregate(ck_gid),
            0,
        ))
    }

    /// Materialize a function pointer for a registered function name (`FuncConst`): the result is an
    /// opaque `!llvm.ptr`, and `type_idx` carries the target's GID so codegen can emit
    /// `func.constant @name : sig`. Declines for a name that isn't a registered function. (#242)
    fn lower_func_const(&mut self, name: &Symbol) -> Option<Val> {
        let gid = self.registry.fn_sigs.get(name.as_ref())?.gid;
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(gid);
        let reg = Register(self.code.len() as u32);
        self.code.push(HirInstruction::new(
            Opcode::FuncConst,
            Register(0),
            Register(0),
            type_idx,
            0,
        ));
        Some(Val {
            reg,
            ty: LoweredTy::Ptr,
        })
    }

    /// Lower an indirect call `f(args)` where `f` is a local (a fn-pointer parameter or a `Closure1`'s
    /// loaded `func` field), not a registered function. The callee's function type — hence the
    /// return type — comes from `f`'s AST type; args are emitted as `Arg`s exactly like a direct call,
    /// and a `CallIndirect` carries the callee pointer register + arg count + return type. A struct
    /// or enum comes back by value, as from a direct call. A `void` callee sets
    /// `CALL_INDIRECT_VOID` in `imm` and gives no value. Declines for an unknown callee type.
    fn lower_indirect_call(
        &mut self,
        fc: &crate::syntax::FunctionCallExpr,
        callee: Binding,
    ) -> Lowered<Val> {
        // A closure pair `{ env, func }` (`let f = c as ||->i32; f()`): call `func` with `env`
        // as its first argument.
        let mut env = None;
        let fnptr = match callee {
            Binding::Slot {
                reg,
                ty: LoweredTy::Aggregate(gid),
            } if matches!(self.ast_type_of_call(fc), Some(Type::Closure(..))) => {
                env = Some(self.load_field(reg, &gid, "env")?.reg);
                self.load_field(reg, &gid, "func")?
            }
            Binding::Reg(v) => v,
            Binding::Slot { reg, ty } => self.emit_typed(Opcode::SlotLoad, reg, Register(0), ty, 0),
            // A place-bound reference is not a function pointer — decline. (#275)
            Binding::Place { .. } => {
                return Err(Decline::TypeNotModelled {
                    what: "a place-bound reference used as a function pointer",
                })
            }
        };
        let callee_ty = self
            .ast_type_of_call(fc)
            .ok_or(Decline::TypeNotModelled {
                what: "an indirect callee with no recorded AST type",
            })?
            .clone();
        self.emit_call_indirect(fnptr, env, &callee_ty, &fc.args)
    }

    /// Lower `(*f)(args)` or `(s.op)(args)`, a call of a value. The checker gave the callee's
    /// type: a closure value, which holds `{ env, func }`, or a plain function.
    fn lower_indirect_call_expr(
        &mut self,
        ic: &crate::syntax::expr::IndirectCallExpr,
    ) -> Lowered<Val> {
        let callee_ty = ic.target_func_ty.clone().ok_or(Decline::TypeNotModelled {
            what: "an indirect callee with no recorded AST type",
        })?;
        let callee = self.lower_expr(&ic.callee)?;
        let (fnptr, env) = match (&callee_ty, &callee.ty) {
            (Type::Closure(..), LoweredTy::Aggregate(gid)) => {
                let gid = *gid;
                let slot = self.emit_alloca(callee.ty.clone());
                self.emit_effect(Opcode::Store, slot.reg, callee.reg, 0);
                let env = self.load_field(slot.reg, &gid, "env")?.reg;
                (self.load_field(slot.reg, &gid, "func")?, Some(env))
            }
            (Type::Function(..), LoweredTy::Ptr) => (callee, None),
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "an indirect callee that is not a function type",
                })
            }
        };
        self.emit_call_indirect(fnptr, env, &callee_ty, &ic.args)
    }

    /// Call the function pointer `fnptr` of type `callee_ty` with `args`, after `env` for a
    /// closure.
    fn emit_call_indirect(
        &mut self,
        fnptr: Val,
        env: Option<Register>,
        callee_ty: &Type,
        args: &[Expr],
    ) -> Lowered<Val> {
        if !matches!(fnptr.ty, LoweredTy::Ptr) {
            return Err(Decline::TypeNotModelled {
                what: "a callee that is not a function pointer",
            });
        }
        // The return type comes from the callee's AST function type: a scalar, a struct, a
        // tensor, or a pointer for a borrow, reference or raw pointer.
        let (params, ty) = match callee_ty {
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                (params, ret.as_ref().clone())
            }
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "an indirect callee that is not a function type",
                })
            }
        };
        let mut owned = 0u64;
        for (i, param) in params.iter().enumerate() {
            if matches!(crate::codegen::generator::owned_tensor(param), Some(None)) {
                let bit = CALL_INDIRECT_OWNED as usize + usize::from(env.is_some()) + i;
                if bit >= 64 {
                    return Err(Decline::Unsupported {
                        what: "a tensor taken by value late in a long list of arguments",
                    });
                }
                owned |= 1 << bit;
            }
        }
        let void = crate::syntax::is_void_ty(&ty);
        let reference = crate::codegen::flat::borrowed_tensor_memref(&ty).is_some();
        if crate::codegen::generator::owned_tensor(crate::codegen::flat::runtime_ty(&ty))
            .is_some_and(|placed| placed.is_some())
        {
            return Err(Decline::TypeNotModelled {
                what: "an indirect callee returning a placed tensor",
            });
        }
        // A `void` callee gives no value, and its statement drops the placeholder type. A
        // reference to a tensor comes back as the memref of the tensor.
        let ty = match &ty {
            _ if void => LoweredTy::Scalar(ElementType::I32),
            Type::Borrow { .. } | Type::Ref(..) | Type::Pointer(..) if !reference => LoweredTy::Ptr,
            other => match self.lower_ty_synth(if reference {
                crate::codegen::flat::runtime_ty(other)
            } else {
                other
            }) {
                Some(
                    lowered @ (LoweredTy::Scalar(_)
                    | LoweredTy::Aggregate(_)
                    | LoweredTy::Tensor { .. }),
                ) => lowered,
                _ => {
                    return Err(Decline::TypeNotModelled {
                        what: "an indirect callee returning a type with no layout",
                    })
                }
            },
        };
        if let LoweredTy::Tensor { elem, shape } = &ty {
            self.tensor_types
                .push((ty.gid(), elem.clone(), shape.clone()));
        }
        let mut arg_regs: Vec<Register> = env.into_iter().collect();
        for arg in args {
            let reg = self.lower_expr(arg)?.reg;
            // The callee frees it, so the end of the statement must not.
            if owned >> (CALL_INDIRECT_OWNED as usize + arg_regs.len()) & 1 == 1 {
                self.moved_args.insert(reg.0);
            }
            arg_regs.push(reg);
        }
        let argc = arg_regs.len() as u64;
        for reg in arg_regs {
            self.emit_effect(Opcode::Arg, reg, Register(0), 0);
        }
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(ty.gid());
        let reg = Register(self.code.len() as u32);
        let imm = argc
            | if void { CALL_INDIRECT_VOID } else { 0 }
            | if reference {
                CALL_INDIRECT_REFERENCE
            } else {
                0
            }
            | owned;
        self.code.push(HirInstruction::new(
            Opcode::CallIndirect,
            fnptr.reg,
            Register(0),
            type_idx,
            imm,
        ));
        // A returned reference names a tensor that the caller does not own.
        if matches!(ty, LoweredTy::Tensor { .. }) && !reference {
            self.note_temp(reg);
        }
        Ok(Val { reg, ty })
    }

    /// Lower `grad(f, x)`, `vjp(f, x, v)` and `jvp(f, x, v)`.
    ///
    /// All three become a call to an Enzyme wrapper around `f`, so they share one opcode; codegen
    /// materializes `f` as a function constant and passes it first. Forward mode differentiates
    /// along a direction, which Enzyme takes as a trailing argument. `vjp` needs no mode of its
    /// own: it is reverse mode scaled by the cotangent, and that is an ordinary multiply.
    fn lower_autodiff(
        &mut self,
        target: &crate::symbol::Symbol,
        args: &[Expr],
        forward: bool,
        seed: Option<&Expr>,
    ) -> Lowered<Val> {
        let sig = self
            .registry
            .fn_sigs
            .get(target.as_ref())
            .cloned()
            .ok_or_else(|| Decline::UnresolvedCallee(target.as_ref().to_string()))?;
        let ret = self
            .lower_ty_synth(&sig.ret_ty)
            .ok_or(Decline::TypeNotModelled {
                what: "an autodiff target's return type",
            })?;
        // The seed multiplies the result, and Enzyme's wrapper returns the target's own type, so a
        // target returning anything but a scalar has no lowering here.
        let LoweredTy::Scalar(ret_elem) = ret.clone() else {
            return Err(Decline::TypeNotModelled {
                what: "an autodiff target that does not return a scalar",
            });
        };
        let mut arg_regs = Vec::with_capacity(args.len() + 1);
        for arg in args {
            arg_regs.push(self.lower_expr(arg)?.reg);
        }
        if forward {
            if let Some(tangent) = seed {
                arg_regs.push(self.lower_expr(tangent)?.reg);
            }
        }
        let argc = arg_regs.len() as u64;
        for reg in arg_regs {
            self.emit_effect(Opcode::Arg, reg, Register(0), 0);
        }
        let mode = if forward {
            crate::bytecode::AUTODIFF_FORWARD
        } else {
            crate::bytecode::AUTODIFF_REVERSE
        };
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(sig.gid);
        let reg = Register(self.code.len() as u32);
        self.code.push(HirInstruction::new(
            Opcode::AutoDiff,
            Register(0),
            Register(0),
            type_idx,
            argc | (mode << crate::bytecode::AUTODIFF_MODE_SHIFT),
        ));
        let diff = Val { reg, ty: ret };
        // Enzyme seeds a reverse-mode gradient with 1.0, so `vjp`'s own seed is applied here.
        match seed {
            Some(cotangent) if !forward => {
                let c = self.lower_expr(cotangent)?;
                Ok(self.emit_value(Opcode::Mul, diff.reg, c.reg, ret_elem, 0))
            }
            _ => Ok(diff),
        }
    }

    /// A shaped tensor reaching a parameter with `?` extents forgets them. MLIR spells that as a
    /// cast between two memref types, so the argument needs one before the call — the value is not
    /// already of the parameter's type the way a subtype would be.
    ///
    /// Only the widening direction, and only at equal rank. A rank-0 tensor has no dimensions to
    /// erase into a rank-2 memref, and the flat path declines rather than emitting a cast MLIR
    /// rejects.
    fn forget_extents_for_param(&mut self, v: Val, param_ty: Option<&Type>) -> Lowered<Val> {
        let Some(param_ty) = param_ty else {
            return Ok(v);
        };
        let Some(want) = lowered_ty(param_ty, self.registry) else {
            return Ok(v);
        };
        self.forget_extents(v, &want, ExtentSite::Argument)
    }

    /// The same at the return: a shaped value leaving a function declared to return `?` extents
    /// forgets its extents, so the `Ret` carries the type the signature announces.
    fn forget_extents_for_return(&mut self, v: Val) -> Lowered<Val> {
        let Some(want) = self.ret_ty.clone() else {
            return Ok(v);
        };
        self.forget_extents(v, &want, ExtentSite::Return)
    }

    fn forget_extents(&mut self, v: Val, want: &LoweredTy, site: ExtentSite) -> Lowered<Val> {
        let (
            LoweredTy::Tensor {
                elem: want_elem,
                shape: want_shape,
            },
            LoweredTy::Tensor {
                elem: have_elem,
                shape: have_shape,
            },
        ) = (want, &v.ty)
        else {
            return Ok(v);
        };
        if want_elem != have_elem || want_shape == have_shape {
            return Ok(v);
        }
        if want_shape.len() != have_shape.len() {
            return Err(Decline::TypeNotModelled {
                what: site.rank_mismatch(),
            });
        }
        // Every position the two disagree on has to be one the destination leaves open. An
        // argument can also bring a run-time extent to a fixed one: the type of the argument names
        // a variable, and the checker gave the `const` extent of the callee its value.
        for (w, h) in want_shape.iter().zip(have_shape) {
            let narrows = matches!(site, ExtentSite::Argument) && h == DYN_DIM;
            if w != h && w != DYN_DIM && !narrows {
                return Err(Decline::TypeNotModelled {
                    what: site.extent_mismatch(),
                });
            }
        }
        Ok(self.emit_typed(Opcode::Cast, v.reg, Register(0), want.clone(), 0))
    }

    fn lower_call(&mut self, fc: &crate::syntax::FunctionCallExpr) -> Lowered<Val> {
        // `Verified(x)` is the checker-level wrapper in value position -- the identity at
        // runtime, exactly as the AST path erases it. Lower the wrapped value directly.
        if matches!(fc.name.as_ref(), "Verified" | "Distinct" | "DisjointRanges")
            && fc.args.len() == 1
        {
            return self.lower_expr(&fc.args[0]);
        }
        // An indirect call: the call holds the local of its callee, which holds a function
        // pointer (a fn-pointer parameter, or a `Closure1`'s loaded `func` field). Such a local
        // hides a function of the same name, as it does in the checker.
        if let Some(local) = fc.local {
            let binding = self
                .scope
                .get(&local)
                .cloned()
                .ok_or(Decline::TypeNotModelled {
                    what: "a call of a local that has no value here",
                })?;
            return self.lower_indirect_call(fc, binding);
        }
        let sig = match self.registry.fn_sigs.get(fc.name.as_ref()) {
            Some(s) => s.clone(),
            None => {
                // An unresolved callee (an ambiguous-across-modules name dropped from `fn_sigs`, or an
                // unregistered symbol) — decline, so the AST path stays the oracle for the call.
                if std::env::var("VX_FLAT_DBG").is_ok() {
                    eprintln!("[flat-dbg]   call: no fn_sig for {}", fc.name.as_ref());
                }
                return Err(Decline::UnresolvedCallee(fc.name.as_ref().to_string()));
            }
        };
        // A void callee (`bump(&mut x) -> void`, a `&mut` mutator) has no result value; it appears only
        // in statement position, where the returned `Val` is discarded. Give it a placeholder scalar
        // type — never read — rather than declining the call. (#230)
        let void_ret = crate::syntax::is_void_ty(&sig.ret_ty);
        let ret_ty = if void_ret {
            LoweredTy::Scalar(ElementType::I32)
        } else {
            self.lower_ty_synth(&sig.ret_ty)
                .ok_or(Decline::TypeNotModelled {
                    what: "a callee return type",
                })?
        };
        let mut arg_regs = Vec::with_capacity(fc.args.len());
        for (n, arg) in fc.args.iter().enumerate() {
            // A closure literal passed where a nominal `ClosureK` is expected (`.map(adder)`) is
            // adapted to the `{ env, func }` fat struct; any other argument lowers normally. (#242)
            // The adapted value is already loaded, although the checker wrote the closure as a
            // struct literal (`Closure_1 { k }`).
            let (v, adapted) = self.lower_call_arg(arg, sig.params.get(n))?;
            // A construction (`Option<i32>::Some(7)`, `Pair { .. }`) lowers to its slot, and the
            // callee takes the aggregate by value: load it off the slot here, the load a nested
            // construction gets in `lower_struct_init`.
            let v = if !adapted && construction_tail(arg) && matches!(v.ty, LoweredTy::Aggregate(_))
            {
                let ty = v.ty.clone();
                self.emit_typed(Opcode::SlotLoad, v.reg, Register(0), ty, 0)
            } else {
                v
            };
            // A tensor taken by value belongs to the function it is given to, so a number for one
            // goes into a new buffer, which that function frees.
            let v = match sig.params.get(n) {
                Some(param @ Type::Tensor(..)) => {
                    let want = lowered_ty(param, self.registry);
                    self.wrap_scalar_in_rank0(v, want.as_ref())?
                }
                _ => v,
            };
            let v = self.forget_extents_for_param(v, sig.params.get(n))?;
            if matches!(sig.params.get(n), Some(Type::Tensor(..))) {
                self.moved_args.insert(v.reg.0);
            }
            arg_regs.push(v.reg);
        }
        for reg in arg_regs {
            self.emit_effect(Opcode::Arg, reg, Register(0), 0);
        }
        let type_idx = TypeIdx(self.types.len() as u32);
        self.types.push(sig.gid);
        let reg = Register(self.code.len() as u32);
        self.code.push(HirInstruction::new(
            Opcode::Call,
            Register(0),
            Register(0),
            type_idx,
            fc.args.len() as u64,
        ));
        // A returned reference names a tensor that the caller does not own.
        if matches!(ret_ty, LoweredTy::Tensor { .. }) && !matches!(sig.ret_ty, Type::Borrow { .. })
        {
            self.note_temp(reg);
        }
        Ok(Val { reg, ty: ret_ty })
    }

    /// Lower an assignable tensor place `base[index]` (an lvalue for a following `TensorStore`). The
    /// outer indices produce sub-view tensors exactly as a read does, but the *final scalar* index
    /// yields an element **place** — a `TensorIndex` with `imm = 1` — so codegen addresses the element
    /// and stores into it instead of loading its value. A still-nonempty shape yields a row/sub-view
    /// place (`imm = 0`, identical to the read form; a slice store writes through it). `None` for any
    /// non-tensor-index place.
    /// Lower `*p` as `p[0]`: a `PtrIndex` at a constant zero index — a value read (`is_place=false`)
    /// or an element place (`is_place=true`, consumed by a `PtrStore`). The pointee element type comes
    /// from `p`'s AST type. Backs `let v = *p` / `*p = val` (`Box`'s heap cell). An element that is
    /// a generic struct instance, such as `Pair<i64>`, gets the layout of that instance. A
    /// non-pointer, or a pointer whose element isn't a scalar/aggregate, declines. (#242)
    fn lower_ptr_deref(&mut self, ptr_expr: &Expr, is_place: bool) -> Lowered<Val> {
        let base = self.lower_expr(ptr_expr)?;
        if !matches!(base.ty, LoweredTy::Ptr) {
            return Err(Decline::TypeNotModelled {
                what: "a dereference of something that is not a pointer",
            });
        }
        let ptr_ty = self
            .infer_ast_type(ptr_expr)
            .ok_or(Decline::TypeNotModelled {
                what: "a pointer whose type cannot be inferred",
            })?;
        let elem = self
            .pointer_elem_synth(&ptr_ty)
            .ok_or(Decline::TypeNotModelled {
                what: "a pointer element type that is not modelled",
            })?;
        let zero = self.emit_value(Opcode::Const, Register(0), Register(0), ElementType::I32, 0);
        Ok(self.emit_typed(
            Opcode::PtrIndex,
            base.reg,
            zero.reg,
            elem,
            if is_place { 1 } else { 0 },
        ))
    }

    /// `q[a..b]`: rows `a` to `b - 1` of the tensor `base`, a view that shares its memory. With
    /// literal ends, the type holds the number of rows. With other ends, the rows are `?`, and an
    /// `Arg` just before the view gives `b - a`. Then `imm` is 1.
    fn lower_tensor_range(
        &mut self,
        base: Register,
        elem: ElementType,
        mut shape: Vec<String>,
        range: &crate::syntax::expr::RangeExpr,
    ) -> Lowered<Val> {
        let start = self.lower_expr(&range.start)?;
        let rows = match range.literal_ends() {
            Some((a, b)) => {
                assert!(a < b, "the checker refuses a range with no rows");
                shape[0] = (b - a).to_string();
                None
            }
            None => {
                let end = self.lower_expr(&range.end)?;
                let LoweredTy::Scalar(et) = start.ty.clone() else {
                    return Err(Decline::TypeNotModelled {
                        what: "a range index whose ends are not numbers",
                    });
                };
                shape[0] = DYN_DIM.to_string();
                Some(self.emit_value(Opcode::Sub, end.reg, start.reg, et, 0))
            }
        };
        if let Some(rows) = &rows {
            self.emit_effect(Opcode::Arg, rows.reg, Register(0), 0);
        }
        Ok(self.emit_typed(
            Opcode::TensorRange,
            base,
            start.reg,
            LoweredTy::Tensor { elem, shape },
            rows.is_some().into(),
        ))
    }

    fn lower_place(&mut self, e: &Expr) -> Lowered<Val> {
        // A raw-pointer dereference place `*p = val`: `p[0]`.
        if let Expr::Dereference(d) = e {
            return self.lower_ptr_deref(&d.expr, true);
        }
        let Expr::IndexAccess(ix) = e else {
            return Err(Decline::TypeNotModelled {
                what: "an index of something that is not a pointer",
            });
        };
        let base = self.lower_expr(&ix.base)?;
        // A raw-pointer place (`self.data[i] = val`): a `PtrIndex` with `imm = 1` (an element
        // pointer), consumed by a `PtrStore`. The element type comes from the base's AST type (#242).
        if matches!(base.ty, LoweredTy::Ptr) {
            let elem = self
                .pointer_elem_synth(&self.infer_ast_type(&ix.base).ok_or(
                    Decline::TypeNotModelled {
                        what: "an index base whose type cannot be inferred",
                    },
                )?)
                .ok_or(Decline::TypeNotModelled {
                    what: "an index whose element type is not modelled",
                })?;
            let index = self.lower_expr(&ix.index)?;
            if !matches!(index.ty, LoweredTy::Scalar(_)) {
                return Err(Decline::TypeNotModelled {
                    what: "an index whose element type is not modelled",
                });
            }
            return Ok(self.emit_typed(Opcode::PtrIndex, base.reg, index.reg, elem, 1));
        }
        let (elem, shape) = match &base.ty {
            LoweredTy::Tensor { elem, shape } => (elem.clone(), shape.clone()),
            _ => {
                return Err(Decline::TypeNotModelled {
                    what: "an index base that is not a pointer",
                })
            }
        };
        if shape.is_empty() {
            return Err(Decline::TypeNotModelled {
                what: "an index of a rank-0 value",
            }); // cannot index a rank-0 value
        }
        // `q[1..3] = w` writes `w` into the rows of the range.
        if let Expr::Range(range) = &*ix.index {
            return self.lower_tensor_range(base.reg, elem, shape, range);
        }
        let index = self.lower_expr(&ix.index)?;
        if !matches!(index.ty, LoweredTy::Scalar(_)) {
            return Err(Decline::TypeNotModelled {
                what: "an index that is not a scalar",
            }); // the index must be a scalar
        }
        let reduced: Vec<String> = shape[1..].to_vec();
        if reduced.is_empty() {
            // A scalar element place: the final index, marked `imm = 1` so codegen stores into the
            // element rather than loading it (`q[i][j] = <scalar>`).
            Ok(self.emit_typed(
                Opcode::TensorIndex,
                base.reg,
                index.reg,
                LoweredTy::Scalar(elem),
                1,
            ))
        } else {
            // A row/sub-view place: an addressable sub-view, same shape as the read form
            // (`o[i] = <slice>`).
            Ok(self.emit_typed(
                Opcode::TensorIndex,
                base.reg,
                index.reg,
                LoweredTy::Tensor {
                    elem,
                    shape: reduced,
                },
                0,
            ))
        }
    }

    /// Lower `c = a @ b` into `c`'s own buffer, which the checker chose
    /// (`AssignStmt::in_place`): `c` is neither operand, and every extent is a number.
    ///
    /// `matmul_into(&mut c, &a, &b)` is the same operation with a name, and emits the same op.
    fn lower_matmul_assign(&mut self, dst: &Expr, a: &Expr, b: &Expr) -> Lowered<()> {
        let dst = self.lower_expr(dst)?;
        let a = self.lower_expr(a)?;
        let b = self.lower_expr(b)?;
        let (
            LoweredTy::Tensor { shape: ds, .. },
            LoweredTy::Tensor { shape: as_, .. },
            LoweredTy::Tensor { shape: bs, .. },
        ) = (&dst.ty, &a.ty, &b.ty)
        else {
            return Err(Decline::TypeNotModelled {
                what: "a matmul assignment whose operands are not all tensors",
            });
        };
        if ds.len() != 2
            || as_.len() != 2
            || bs.len() != 2
            || !extents_agree(&as_[1], &bs[0])
            || !extents_agree(&ds[0], &as_[0])
            || !extents_agree(&ds[1], &bs[1])
        {
            return Err(Decline::Unsupported {
                what: "a matmul assignment whose shapes are not agreeing matrices",
            });
        }
        self.emit_effect(Opcode::MatmulInto, a.reg, b.reg, dst.reg.0 as u64);
        Ok(())
    }

    /// Lower `c = a + b` (or `-`, `*`, `/`) or `c op= b` into `c`'s own buffer, which the
    /// checker chose (`AssignStmt::in_place`, `CompoundAssignStmt::in_place`). Each operand is a
    /// tensor of the shape of `c`, or for `c op= b` a number in `b`.
    fn lower_elementwise_assign(
        &mut self,
        dst: &Expr,
        bin: &crate::syntax::expr::BinaryOpExpr,
    ) -> Lowered<()> {
        let op = binop_opcode(&bin.op)
            .filter(|op| *op != Opcode::Matmul)
            .expect("the checker writes only an elementwise operator in place");
        let dst = self.lower_expr(dst)?;
        let a = self.lower_expr(&bin.lhs)?;
        let b = self.lower_expr(&bin.rhs)?;
        let fits = |ty: &LoweredTy| match (ty, &dst.ty) {
            (LoweredTy::Tensor { shape, .. }, LoweredTy::Tensor { shape: ds, .. }) => shape == ds,
            (ty, _) => matches!(ty, LoweredTy::Scalar(_)),
        };
        let same_shape = matches!(a.ty, LoweredTy::Tensor { .. }) && fits(&a.ty) && fits(&b.ty);
        if !same_shape {
            return Err(Decline::Unsupported {
                what: "an elementwise assignment whose operands are not tensors of its shape",
            });
        }
        self.emit_effect(
            Opcode::ElementwiseInto,
            a.reg,
            b.reg,
            crate::bytecode::elementwise_into_imm(dst.reg, op),
        );
        Ok(())
    }

    /// Lower an assignment `lhs = rhs`, dispatching on the place kind. Factored out of `lower_stmt` so a
    /// write through a symbolic place (`*r = v` where `r` is a `Binding::Place`) re-dispatches as a
    /// write to the borrowed place expression itself (§5 Example C). (#242/#275)
    fn lower_assign(&mut self, lhs: &Expr, rhs: &Expr, in_place: bool) -> Lowered<()> {
        // `*r = v` where `r` is a non-escaping place: re-lower as a write to the borrowed lvalue —
        // `p.x = v` `FieldStore`s the field, `x = v` rebinds the local. No pointer is materialized. (#275)
        if let Expr::Dereference(d) = lhs {
            if let Expr::Identifier(id) = &*d.expr {
                if let Some(Binding::Place { place }) = self.binding_of(id).cloned() {
                    // Tag the write with the borrowed place so its `FieldStore` records alias-scope
                    // metadata (M2b-2): a set of simultaneously live `&mut o.field` borrows the checker
                    // admitted is pairwise disjoint, which the store carries as `noalias` scopes.
                    // Restore the prior tag afterwards so a nested/adjacent write isn't mis-tagged. (#275)
                    let prev = self.pending_place_write.take();
                    let root = place_root(&place).and_then(|id| self.local_of(id));
                    self.pending_place_write = crate::hir::places::base_and_path(&place)
                        .zip(root)
                        .map(|((_, path), root)| (root, path));
                    let r = self.lower_assign(&place, rhs, false);
                    self.pending_place_write = prev;
                    return r;
                }
            }
        }
        // `v[2] = x` on a vector local: a new vector with lane 2 replaced, which `v` then holds.
        // The checker made sure that the index is a number below the count of lanes.
        if let Expr::IndexAccess(ix) = lhs {
            if let (Some(Type::Simd(elem, lanes)), Some(id)) =
                (self.infer_ast_type(&ix.base), simple_ident(&ix.base))
            {
                let lane = match &*ix.index {
                    Expr::Number(n) => n.value.as_ref().parse::<u64>().ok(),
                    _ => None,
                }
                .ok_or(Decline::Unsupported {
                    what: "a lane index that is not a number",
                })?;
                // In a function with branches or loops, the new vector must reach code in other
                // blocks, and only a slot carries it there.
                debug_assert!(
                    !self.has_control_flow || !matches!(self.binding_of(id), Some(Binding::Reg(_))),
                    "the vector `{}` has a lane write in a function with control flow, \
                     but it is held in a register and not in a slot",
                    id.name.as_ref()
                );
                let old = self.lower_expr(&ix.base)?;
                let x = self.lower_value_for(lhs, rhs)?;
                let new = self.emit_typed(
                    Opcode::VectorInsert,
                    old.reg,
                    x.reg,
                    LoweredTy::Vector { elem, lanes },
                    lane,
                );
                return self
                    .local_of(id)
                    .and_then(|local| self.assign_local(local, new))
                    .ok_or(Decline::Unsupported {
                        what: "an assignment to a local the flat path does not track",
                    });
            }
        }
        // An indexed place store `place[i] = value`. A *tensor* place is a `TensorIndex` (a row/sub-view
        // `o[i] = <slice>` or a scalar element `q[i][j] = <scalar>`, the final index marked `imm = 1`)
        // written by a `TensorStore`; a *raw-pointer* place (`self.data[i] = val`) is a `PtrIndex` place
        // written by a `PtrStore` (#242). The base's AST type selects the store — a tensor local isn't
        // in `ast_types`, so it reads as non-pointer.
        if let Expr::IndexAccess(ix) = lhs {
            let is_ptr = match self.infer_ast_type(&ix.base) {
                Some(t) => self.pointer_elem_synth(&t).is_some(),
                None => false,
            };
            // The stored scalar already matches the place's element type (the checker types a literal
            // RHS to the element and rejects a genuine mismatch, #240).
            //
            // A tensor in a slot is read at the write, because the value can give it a new tensor.
            // The value then runs first, which is only the same when no index can change.
            let (place, value) = if self.index_root_is_tensor_slot(ix) {
                if !self.indexes_cannot_change(lhs) {
                    return Err(Decline::Unsupported {
                        what: "a store into a tensor in a slot with an index that may change",
                    });
                }
                let value = self.lower_value_for(lhs, rhs)?;
                (self.lower_place(lhs)?, value)
            } else {
                let place = self.lower_place(lhs)?;
                (place, self.lower_value_for(lhs, rhs)?)
            };
            let store = if is_ptr {
                Opcode::PtrStore
            } else {
                Opcode::TensorStore
            };
            if is_ptr {
                if let Some((clause, second)) = self.overlap_access(ix) {
                    self.overlap_accesses
                        .push((self.code.len(), clause, second));
                }
            }
            let imm = if is_ptr {
                0
            } else {
                self.lane_element_store(ix) | self.lane_own(ix)
            };
            self.emit_effect(store, place.reg, value.reg, imm);
            return Ok(());
        }
        // `*t = v` with `t : &mut Tensor<..>`: the new tensor's elements are written into the one
        // `t` refers to, as a row store writes into its row.
        if let Expr::Dereference(d) = lhs {
            if matches!(
                self.infer_ast_type(&d.expr),
                Some(Type::Borrow { ref inner, .. }) if matches!(**inner, Type::Tensor(..))
            ) {
                let place = self.lower_expr(&d.expr)?;
                let value = self.lower_value_for(lhs, rhs)?;
                self.emit_effect(Opcode::TensorStore, place.reg, value.reg, 0);
                return Ok(());
            }
        }
        // A raw-pointer dereference store `*p = val` (`Box`'s `*p = val`): the place is `p[0]` (always a
        // pointer, so always a `PtrStore`). (#242)
        if let Expr::Dereference(_) = lhs {
            let place = self.lower_place(lhs)?;
            let converted = self.converts_closure_for(lhs, rhs);
            let mut value = self.lower_value_for(lhs, rhs)?;
            // A struct or enum built in place yields its slot; the place holds the value.
            if !converted && construction_tail(rhs) && matches!(value.ty, LoweredTy::Aggregate(_)) {
                value = self.emit_typed(
                    Opcode::SlotLoad,
                    value.reg,
                    Register(0),
                    value.ty.clone(),
                    0,
                );
            }
            // The old value's drops run now that the new value is computed, before it is stored.
            self.run_value_drops()?;
            self.emit_effect(Opcode::PtrStore, place.reg, value.reg, 0);
            return Ok(());
        }
        // A field store `base.member = value` through an aggregate slot or a `self` pointer
        // (`self.len = self.len + 1`, `self.data = grow(..)`, #242). A by-value nested-aggregate field
        // store isn't modelled.
        if let Expr::MemberAccess(m) = lhs {
            let (base_reg, gid) = self.lower_agg_base(&m.base)?;
            let (field_index, field) = self
                .layout_of(&gid)
                .ok_or(Decline::TypeNotModelled {
                    what: "a struct with no modelled layout",
                })?
                .fields
                .iter()
                .enumerate()
                .find(|(_, f)| f.name.as_ref() == m.member.as_ref())
                .ok_or(Decline::TypeNotModelled {
                    what: "a field not in the modelled layout",
                })?;
            let access = encode_field_index(field_index);
            let nested =
                matches!(field.ty, FieldTy::Nominal(n) if !self.registry.is_payload_free_enum(n));
            // A local or a call gives the struct as a value, and a construction gives its slot,
            // which is loaded below. Other shapes, such as an `if` used as a value, may give a
            // slot too, so they decline.
            let gives_value = matches!(
                rhs,
                Expr::Identifier(_) | Expr::FunctionCall(_) | Expr::MethodCall(_)
            );
            if nested && !construction_tail(rhs) && !gives_value {
                return Err(Decline::TypeNotModelled {
                    what: "a store to a nested nominal field",
                });
            }
            let converted = self.converts_closure_for(lhs, rhs);
            let mut v = self.lower_value_for(lhs, rhs)?;
            // A struct or enum built in place yields its slot; the field holds the value.
            if !converted
                && nested
                && construction_tail(rhs)
                && matches!(v.ty, LoweredTy::Aggregate(_))
            {
                v = self.emit_typed(Opcode::SlotLoad, v.reg, Register(0), v.ty.clone(), 0);
            }
            self.run_value_drops()?;
            let pos = self.code.len();
            self.emit_effect(Opcode::FieldStore, base_reg, v.reg, access);
            // A place-write field store (`*r = v` through a `&mut o.field` place): record it for
            // alias-scope metadata. A direct `p.x = v` leaves `pending_place_write` unset. (#275, §5.4)
            if let Some((root, path)) = self.pending_place_write.take() {
                self.place_field_stores.push((pos, root, path));
            }
            return Ok(());
        }
        // `c = a @ b` or `c = a + b` where the checker chose to write into the buffer `c`
        // holds, rather than to make a second buffer and give `c` that one (Vx#391).
        if in_place {
            let Expr::BinaryOp(bin) = rhs else {
                unreachable!("the checker writes only an operator's value in place")
            };
            return if matches!(bin.op, BinaryOp::MatMul) {
                self.lower_matmul_assign(lhs, &bin.lhs, &bin.rhs)
            } else {
                self.lower_elementwise_assign(lhs, bin)
            };
        }
        // `name = expr` (simple identifier target). The value already matches the slot's type (the
        // checker types a literal RHS to the target and rejects a mismatch, #240).
        let id = simple_ident(lhs).ok_or(Decline::Unsupported {
            what: "an assignment to something other than a simple name",
        })?;
        let converted = self.converts_closure_for(lhs, rhs);
        let mut v = self.lower_value_for(lhs, rhs)?;
        // An aggregate *construction* RHS (`ret = Some(val)`, `p = Point { .. }`) yields the
        // construction *slot* (a pointer), but the assignment must copy the struct *value* into the
        // target slot — load it first, else the slot pointer is stored as a struct (#242).
        if !converted
            && matches!(rhs, Expr::EnumVariant(_) | Expr::StructInit(_))
            && matches!(v.ty, LoweredTy::Aggregate(_))
        {
            v = self.emit_typed(Opcode::SlotLoad, v.reg, Register(0), v.ty.clone(), 0);
        }
        let local = self.local_of(id);
        if local.is_some_and(|local| self.tensor_reassigned_deeper(local)) {
            return Err(Decline::Unsupported {
                what: "a tensor given a new value inside a branch or loop",
            });
        }
        // The old value's drops run now that the new value is computed, before it is stored.
        self.run_value_drops()?;
        local
            .and_then(|local| self.assign_local(local, v))
            .ok_or(Decline::Unsupported {
                what: "an assignment to a local the flat path does not track",
            })
    }

    /// Lower a statement. `None` aborts the whole function's lowering.
    fn lower_stmt(&mut self, s: &Statement) -> Lowered<()> {
        if self.block_terminated() {
            return Ok(());
        }
        if let Statement::Drop(d) = s {
            return self.lower_drop(d);
        }
        let mine = std::mem::take(&mut self.queued_drops);
        let outer = std::mem::replace(&mut self.value_drops, mine);
        let outer_temps = std::mem::take(&mut self.temps);
        let lowered = self.lower_stmt_inner(s);
        let mut left = std::mem::replace(&mut self.value_drops, outer);
        lowered?;
        // `return <block>` whose every path returns, as in the call function of a closure: each
        // inner `return` left the function. The end of a slot's lifetime adds nothing then.
        if self.block_terminated() {
            left.retain(|d| !matches!(d, PendingDrop::LifetimeEnd { .. }));
        }
        if !left.is_empty() {
            assert!(
                !self.block_terminated(),
                "a statement ended its block before its drops ran"
            );
            for d in left {
                self.emit_drop(d)?;
            }
        }
        if !self.block_terminated() {
            self.drop_temps_here(None);
        }
        self.temps = outer_temps;
        Ok(())
    }

    fn note_temp(&mut self, r: Register) {
        self.temps.push(r);
    }

    /// Drop the statement's fresh tensors that nothing took, which were made in the block being
    /// emitted: one made in another block may not be visible here, and is left unfreed. `keep`
    /// is a value about to be returned.
    fn drop_temps_here(&mut self, keep: Option<Register>) {
        let temps = std::mem::take(&mut self.temps);
        for r in temps {
            if self.temp_is_dead(r, keep) && self.in_this_block(r) {
                self.emit_effect(Opcode::TensorDrop, r, Register(0), 0);
            } else {
                self.temps.push(r);
            }
        }
    }

    /// Whether nothing after `r` crosses into another block or region.
    fn in_this_block(&self, r: Register) -> bool {
        !self.code[r.0 as usize + 1..].iter().any(|i| {
            matches!(
                i.opcode,
                Opcode::BlockStart | Opcode::Spawn | Opcode::SpawnEnd
            )
        })
    }

    /// Whether every use of the fresh tensor `r` only reads it, through views of it too, and no
    /// name holds it or a view of it.
    fn temp_is_dead(&self, r: Register, keep: Option<Register>) -> bool {
        // Register 0 also means "no operand", so its uses cannot be told apart.
        if r.0 == 0 || Some(r) == keep || self.moved_args.contains(&r.0) {
            return false;
        }
        let named = self.scope.values().any(|b| match b {
            Binding::Reg(v) => v.reg == r,
            Binding::Slot { reg, .. } => *reg == r,
            Binding::Place { .. } => false,
        });
        if named {
            return false;
        }
        for (i, ins) in self.code.iter().enumerate().skip(r.0 as usize + 1) {
            // `Spawn`'s `operand1` carries the register budget, not a register (bytecode.rs).
            let uses = (ins.operand1 == r && ins.opcode != Opcode::Spawn)
                || ins.operand2 == r
                || (ins.opcode == Opcode::MatmulInto && ins.imm == r.0 as u64)
                || (ins.opcode == Opcode::ElementwiseInto
                    && crate::bytecode::elementwise_into_parts(ins.imm).0 == r);
            if !uses {
                continue;
            }
            match ins.opcode {
                // A view of `r` or `r` under another type: dead when that is.
                Opcode::Cast
                | Opcode::TensorIndex
                | Opcode::TensorRange
                | Opcode::TensorReshape => {
                    if !self.temp_is_dead(Register(i as u32), keep) {
                        return false;
                    }
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Rem
                | Opcode::BitAnd
                | Opcode::BitOr
                | Opcode::BitXor
                | Opcode::Shl
                | Opcode::Shr
                | Opcode::Neg
                | Opcode::Not
                | Opcode::Cmp
                | Opcode::Matmul
                | Opcode::MatmulInto
                | Opcode::ElementwiseInto
                | Opcode::TensorClone
                | Opcode::TensorTranspose
                | Opcode::TensorPad
                | Opcode::TensorMap
                | Opcode::TensorCast
                | Opcode::TensorReduce
                | Opcode::TensorDim
                | Opcode::TensorLoad
                | Opcode::TensorStore
                | Opcode::TensorZero
                | Opcode::TensorFill
                | Opcode::Print => {}
                Opcode::Arg if !self.moved_args.contains(&r.0) => {}
                _ => return false,
            }
        }
        true
    }

    fn lower_stmt_inner(&mut self, s: &Statement) -> Lowered<()> {
        if self.in_drop == 0 {
            return self.lower_one_stmt(s);
        }
        self.statement_slots.push(Vec::new());
        let lowered = self.lower_one_stmt(s);
        let slots = self
            .statement_slots
            .pop()
            .expect("each statement of a drop has a list");
        lowered?;
        if !self.block_terminated() {
            for slot in slots {
                self.emit_effect(Opcode::LifetimeEnd, slot, Register(0), 0);
            }
        }
        Ok(())
    }

    fn lower_one_stmt(&mut self, s: &Statement) -> Lowered<()> {
        // A statement after a terminator in the same block is unreachable -- `return x;` followed
        // by more code, common in a synthesized closure body whose value-position block carries
        // its own `return`. Lowering it appended a second `func.return` to a block that already
        // ends, which MLIR rejects. The AST path skips dead statements via `has_returned`; this
        // is the flat path's equivalent, at the one place every statement passes through.
        if self.block_terminated() {
            return Ok(());
        }
        match s {
            Statement::LetDecl(l) => {
                // `let z = todo();` has no value to bind, and the flat path has no register for
                // one: the AST code generator lowers it.
                if self.is_never_call(&l.expr) {
                    return Err(Decline::Unsupported {
                        what: "a let whose value never finishes",
                    });
                }
                let fn_value_ty = match &l.expr {
                    // `let f = probe;`: a function used as a value has the function's type.
                    Expr::Identifier(id) if self.binding_of(id).is_none() => {
                        self.registry.fn_sigs.get(id.name.as_ref()).map(|sig| {
                            Type::Function(
                                sig.params.clone(),
                                Box::new(sig.ret_ty.clone()),
                                sig.is_unsafe,
                            )
                        })
                    }
                    _ => None,
                };
                // Update `self.ast_types` after lowering `l.expr` so the initializer sees any outer binding.
                let let_ast_ty = l
                    .ty_ann
                    .clone()
                    .or_else(|| self.infer_ast_type(&l.expr))
                    .or(fn_value_ty);
                // `let r = &<lvalue>` the escape analysis realized as a place (§5): bind `r` to the
                // borrowed *place expression* itself, so `*r` re-lowers it (a bare local reads directly
                // — Example A; a field access `FieldLoad`s — Example B/C) and no address is
                // materialized. Escaping / disqualified borrows are absent from `place_bindings` and
                // fall through to the general path (a real pointer). (#275)
                if l.local
                    .is_some_and(|local| self.place_bindings.contains(&local))
                {
                    if let Expr::Borrow(b) = &l.expr {
                        let local = self.declare(&l.name, l.local, let_ast_ty);
                        self.scope.insert(
                            local,
                            Binding::Place {
                                place: b.expr.clone(),
                            },
                        );
                        return Ok(());
                    }
                }
                // A closure literal in a `let` typed `ClosureK` becomes a `{ env, func }` value below.
                let converted = match l.ty_ann.clone() {
                    Some(ann) => self.converts_closure(&l.expr, &ann),
                    None => false,
                };
                // A struct literal is constructed *in place* into its own slot; the local is that
                // slot (binding it directly avoids re-`Alloca`ing and storing the slot handle).
                if let (false, Expr::StructInit(si)) = (converted, &l.expr) {
                    let slot = self.lower_struct_init(si, true)?;
                    let local = self.declare(&l.name, l.local, let_ast_ty);
                    self.scope.insert(
                        local,
                        Binding::Slot {
                            reg: slot.reg,
                            ty: slot.ty,
                        },
                    );
                    return Ok(());
                }
                // A data-carrying enum construction (`let o = Option<i32>::Some(30)`) also builds its
                // aggregate in place; bind the local to that slot directly (else `bind_local` would
                // re-`Alloca` and store the slot *pointer*, not the value). A payload-free variant is a
                // scalar and falls through to the general path. (#242)
                if let Expr::EnumVariant(ev) = &l.expr {
                    if is_data_enum(ev.enum_name.as_ref(), self.registry) {
                        let slot = self.lower_enum_construct(ev, true)?;
                        let local = self.declare(&l.name, l.local, let_ast_ty);
                        self.scope.insert(
                            local,
                            Binding::Slot {
                                reg: slot.reg,
                                ty: slot.ty,
                            },
                        );
                        return Ok(());
                    }
                }
                // A value-position `if` (`let v: T = if c { .. } else { .. }`): allocate a result slot,
                // have each branch store its trailing value into it, and bind the local to the slot
                // (the merge block loads it). The slot type comes from the `let`'s annotation, else
                // from a branch's trailing value.
                if let Expr::If(if_expr) = &l.expr {
                    // `let _v = if c { f(); } else { g(); };`: no branch gives a value, so the
                    // `if` runs as a statement and the name holds nothing.
                    let no_value = match self.infer_ast_type(&l.expr) {
                        Some(t) => crate::syntax::is_void_ty(&t),
                        None => if_gives_no_value(if_expr),
                    };
                    if no_value && l.ty_ann.as_ref().is_none_or(crate::syntax::is_void_ty) {
                        self.lower_if(if_expr)?;
                        self.declare(&l.name, l.local, let_ast_ty);
                        return Ok(());
                    }
                    let result_ty = match l.ty_ann.as_ref() {
                        Some(ann) => {
                            lowered_ty(ann, self.registry).ok_or(Decline::TypeNotModelled {
                                what: "a let whose annotated type is not modelled",
                            })?
                        }
                        None => self.infer_if_ty(if_expr).ok_or(Decline::TypeNotModelled {
                            what: "a let with no type annotation",
                        })?,
                    };
                    let slot = self.emit_local_slot(l.local, result_ty.clone());
                    self.start_lifetime(&slot);
                    self.lower_if_into_slot(if_expr, slot.reg)?;
                    let local = self.declare(&l.name, l.local, let_ast_ty);
                    self.scope.insert(
                        local,
                        Binding::Slot {
                            reg: slot.reg,
                            ty: result_ty,
                        },
                    );
                    return Ok(());
                }
                let v = match &l.ty_ann {
                    Some(ann) => self.lower_expr_for(&l.expr, ann)?,
                    None => self.lower_expr(&l.expr)?,
                };
                let local = self.declare(&l.name, l.local, let_ast_ty);
                // A construction reached through a block's tail (`let w = unsafe { .. W { .. } }`)
                // already sits in a slot: bind the local to it, as the bare form above does.
                if !converted
                    && construction_tail(&l.expr)
                    && matches!(v.ty, LoweredTy::Aggregate(_))
                {
                    self.scope.insert(
                        local,
                        Binding::Slot {
                            reg: v.reg,
                            ty: v.ty,
                        },
                    );
                    return Ok(());
                }
                // `let t : Tensor<el, [?, ?]> = <scalar>` wraps the value as a rank-0 tensor: materialize
                // the buffer (alloc + store) so tensor consumers (transfer, spawn) receive a real
                // tensor. The checker admits identical elements only (Vx#396).
                if let (Some(Type::Tensor(el, dims, _)), LoweredTy::Scalar(se)) =
                    (l.ty_ann.as_ref(), &v.ty)
                {
                    if dims.is_empty() && el == se {
                        let bytes = crate::hir::memory::element_bits(se)
                            .ok_or(Decline::TypeNotModelled {
                                what: "a rank-0 tensor of this element",
                            })?
                            .div_ceil(8);
                        let se = se.clone();
                        let buf = self.emit_typed(
                            Opcode::TensorAlloc,
                            Register(0),
                            Register(0),
                            LoweredTy::Tensor {
                                elem: se,
                                shape: vec![],
                            },
                            bytes,
                        );
                        self.emit_effect(Opcode::TensorStore, buf.reg, v.reg, 0);
                        self.scope.insert(local, Binding::Reg(buf));
                        return Ok(());
                    }
                }
                // A tensor local is a reference (memref) — bind it as an SSA register, not a slot;
                // stores write through the descriptor to the buffer. A tensor given a new value in a
                // function with branches keeps its memref in a slot, so the new value can leave the
                // branch.
                if matches!(v.ty, LoweredTy::Tensor { .. }) {
                    // `let h = b`, with `b` a tensor out of an enum payload: `h` owns it now, and
                    // its drop frees it as the drop of `b` would.
                    let from_payload = matches!(&l.expr, Expr::Identifier(id)
                        if self.payload_binding(id));
                    if from_payload {
                        self.payload_tensors.insert(v.reg.0);
                    }
                    if self.has_control_flow && self.mutated.contains(&local) {
                        // `let mut t : Tensor<i32, [?]> = Tensor<i32>([4000])`: the slot has the
                        // declared shape, so a later value of another length keeps its length.
                        let slot_ty = match l.ty_ann.as_ref() {
                            Some(ann @ Type::Tensor(..)) => match lowered_ty(ann, self.registry) {
                                Some(declared) if shape_fits(&v.ty, &declared) => declared,
                                _ => v.ty.clone(),
                            },
                            _ => v.ty.clone(),
                        };
                        let slot = self.emit_alloca(slot_ty.clone());
                        self.emit_effect(Opcode::Store, slot.reg, v.reg, 0);
                        if from_payload {
                            self.payload_tensors.insert(slot.reg.0);
                        }
                        self.scope.insert(
                            local,
                            Binding::Slot {
                                reg: slot.reg,
                                ty: slot_ty,
                            },
                        );
                    } else {
                        self.scope.insert(local, Binding::Reg(v));
                    }
                } else {
                    // The initializer already carries the local's type: an annotated `let` types its
                    // literal initializer to the annotation, and a genuine mismatch is rejected (no
                    // implicit conversion, #240), so the value is bound directly.
                    // A task writes its result into the slot while the code goes on, so the
                    // slot's lifetime cannot start after the `spawn`.
                    let from_a_task = matches!(&l.expr, Expr::UnsafeBlock(u) if u.task.is_some());
                    self.bind_local(local, v, !from_a_task, l.is_mut);
                }
                Ok(())
            }
            Statement::Return(r) if self.leaving_task() => self.lower_task_return(r.expr.as_ref()),
            // A `void` function that returns a block with a last expression, as the call function
            // of a `void` closure does: the block and its last expression are statements.
            Statement::Return(crate::syntax::ReturnStmt {
                expr: Some(Expr::UnsafeBlock(b)),
                ..
            }) if self.ret_void && b.ret.is_some() => {
                let mut b = b.clone();
                let tail = b.ret.take().expect("checked above");
                b.stmts
                    .push(Statement::ExprStmt(crate::syntax::ExprStmtStmt::new(
                        *tail, true, b.span,
                    )));
                let span = b.span;
                self.lower_stmt(&Statement::ExprStmt(crate::syntax::ExprStmtStmt::new(
                    Expr::UnsafeBlock(b),
                    true,
                    span,
                )))?;
                self.finish_return(None)
            }
            Statement::Return(r) => {
                // `return <match>` (a value-position match whose arms `return` themselves, e.g.
                // `Option::unwrap`): lower the match as a statement — each arm emits its own `Ret` — then
                // give the fall-through merge block a terminator: a default (zero) return of the
                // function's type, or for a struct or enum, an abort. (#242)
                if let Some(Expr::Match(m)) = r.expr.as_ref().filter(|expr| {
                    matches!(expr, Expr::Match(m) if !crate::syntax::expr::match_yields_a_value(m))
                }) {
                    // A `void` function that ends in a `match`: its arms give no value.
                    if self.ret_void {
                        self.lower_match(m)?;
                        return self.finish_return(None);
                    }
                    // Each arm returns, so nothing runs after the match. A slot whose lifetime
                    // does not end lives to the end of the call, which is correct. The checker
                    // drops each owner before each `return` in the arms, so the drops that wait
                    // for the value of the match never run.
                    self.value_drops.clear();
                    self.lower_match(m)?;
                    if !self.block_terminated() {
                        let rty = self.ret_ty.clone().ok_or(Decline::TypeNotModelled {
                            what: "a function with no recorded return type",
                        })?;
                        let zero = match &rty {
                            LoweredTy::Scalar(e) => self.emit_value(
                                Opcode::Const,
                                Register(0),
                                Register(0),
                                e.clone(),
                                0,
                            ),
                            // A struct or enum has no zero to return. Stop the program instead,
                            // and give `Ret` an unwritten slot, which is never read.
                            LoweredTy::Aggregate(_) => {
                                let never = self.emit_value(
                                    Opcode::Const,
                                    Register(0),
                                    Register(0),
                                    ElementType::Bool,
                                    0,
                                );
                                let imm = self.strings.len() as u64;
                                self.strings
                                    .push("no arm of the match returned a value".to_string());
                                self.emit_effect(Opcode::Abort, never.reg, Register(0), imm);
                                self.emit_alloca(rty.clone())
                            }
                            // A null pointer, as `0 as *mut T` makes it.
                            LoweredTy::Ptr => {
                                let zero = self.emit_value(
                                    Opcode::Const,
                                    Register(0),
                                    Register(0),
                                    ElementType::I64,
                                    0,
                                );
                                self.emit_typed(
                                    Opcode::Cast,
                                    zero.reg,
                                    Register(0),
                                    LoweredTy::Ptr,
                                    0,
                                )
                            }
                            _ => {
                                return Err(Decline::TypeNotModelled {
                                    what: "a non-scalar default return",
                                })
                            } // a non-scalar default return isn't modelled
                        };
                        self.emit_ret(Some(Val { reg: zero.reg, ty: rty }))?;
                    }
                    return Ok(());
                }
                // The returned value already carries the function's declared return type — the checker
                // types a literal to it and rejects a genuine mismatch (#240).
                // A bare `return;` in a `void` function: nothing to lower, just the terminator.
                let Some(ret_expr) = &r.expr else {
                    return self.finish_return(None);
                };
                // A `void` function that ends in an `if` returns it, but its branches give no value.
                if let (true, Expr::If(iff)) = (self.ret_void, ret_expr) {
                    self.lower_if(iff)?;
                    return self.finish_return(None);
                }
                let ret_decl_ty = self.ret_decl_ty.clone();
                let v = self.lower_expr_for(ret_expr, &ret_decl_ty)?;
                if self.ret_void || self.block_terminated() {
                    return self.finish_return(None);
                }
                let ret_ty = self.ret_ty.clone();
                let v = self.wrap_scalar_in_rank0(v, ret_ty.as_ref())?;
                let v = self.forget_extents_for_return(v)?;
                self.finish_return(Some(v))
            }
            Statement::Assign(a) => {
                if self.across.level == Some(across::AcrossLevel::Subgroup)
                    || self.across.level == Some(across::AcrossLevel::Block)
                {
                    if let Some(m) = crate::hir::check::lanes::lane_matmul(a) {
                        return self.lower_lane_matmul(&m);
                    }
                }
                self.lower_assign(&a.lhs, &a.rhs, a.in_place)
            }
            // Read the place, combine its value with the right side, and store the result back.
            Statement::CompoundAssign(a) => {
                // `t op= x` on a whole tensor writes into the elements of `t`, as the checker
                // chose (`CompoundAssignStmt::in_place`).
                if a.in_place {
                    let bin = crate::syntax::expr::BinaryOpExpr {
                        lhs: Box::new(a.lhs.clone()),
                        op: a.op.clone(),
                        rhs: Box::new(a.rhs.clone()),
                        span: a.span,
                        operand_ty: a.operand_ty.clone(),
                    };
                    return self.lower_elementwise_assign(&a.lhs, &bin);
                }
                // `p.x += n` and `*r += n` are `p.x = p.x + n` and `*r = *r + n`, which
                // `lower_assign` already handles. The place is named twice, so only a variable
                // followed by fields and `*`, where naming it twice cannot run anything twice.
                if matches!(&a.lhs, Expr::MemberAccess(_) | Expr::Dereference(_))
                    && named_without_side_effects(&a.lhs)
                {
                    let value = Expr::BinaryOp(crate::syntax::expr::BinaryOpExpr {
                        lhs: Box::new(a.lhs.clone()),
                        op: a.op.clone(),
                        rhs: Box::new(a.rhs.clone()),
                        span: a.span,
                        operand_ty: a.operand_ty.clone(),
                    });
                    return self.lower_assign(&a.lhs, &value, false);
                }
                // `v[i].n += x` is `(*v.index_mut(i)).n += x`. The call runs once, and the field
                // is read and written at the one address it gives.
                if let Expr::MemberAccess(m) = &a.lhs {
                    let (base_reg, gid) = self.lower_agg_base(&m.base)?;
                    let (access, field) = self.field_of(&gid, m.member.as_ref())?;
                    if !matches!(field, FieldTy::Scalar(_)) {
                        return Err(Decline::Unsupported {
                            what: "a compound assignment to a field that is not a number",
                        });
                    }
                    let cur = self.load_field(base_reg, &gid, m.member.as_ref())?;
                    let rhs = self.lower_expr(&a.rhs)?;
                    let op = binop_opcode(&a.op).ok_or(Decline::Unsupported {
                        what: "this compound-assignment operator",
                    })?;
                    let combined = self.emit_typed(op, cur.reg, rhs.reg, cur.ty.clone(), 0);
                    self.emit_effect(Opcode::FieldStore, base_reg, combined.reg, access);
                    return Ok(());
                }
                // Save the base and index registers so the read and write share one evaluation.
                let indexed_place = if matches!(&a.lhs, Expr::IndexAccess(_)) {
                    Some(self.lower_place(&a.lhs)?)
                } else {
                    None
                };
                let cur = if let Some(place) = &indexed_place {
                    let index = &self.code[place.reg.0 as usize];
                    self.emit_typed(
                        index.opcode,
                        index.operand1,
                        index.operand2,
                        place.ty.clone(),
                        0,
                    )
                } else {
                    self.lower_expr(&a.lhs)?
                };
                let rhs = self.lower_expr(&a.rhs)?;
                let op = binop_opcode(&a.op).ok_or(Decline::Unsupported {
                    what: "this compound-assignment operator",
                })?;
                // Elementwise if either side is a tensor (the arith opcode carries the tensor result
                // type), else the scalar result type — mirroring `BinaryOp` in `lower_expr`.
                let result_ty = match (&cur.ty, &rhs.ty) {
                    (LoweredTy::Tensor { .. }, _) => cur.ty.clone(),
                    (_, LoweredTy::Tensor { .. }) => rhs.ty.clone(),
                    _ => cur.ty.clone(),
                };
                // Both scalar operands already share a type (`x += 1` types `1` to `x`'s type; a
                // genuine mismatch is rejected, #240), so they combine directly.
                let combined = self.emit_typed(op, cur.reg, rhs.reg, result_ty, 0);
                if let Some(place) = indexed_place {
                    let store = match self.code[place.reg.0 as usize].opcode {
                        Opcode::PtrIndex => Opcode::PtrStore,
                        Opcode::TensorIndex => Opcode::TensorStore,
                        _ => unreachable!("an indexed place comes from a tensor or pointer index"),
                    };
                    self.emit_effect(store, place.reg, combined.reg, 0);
                    Ok(())
                } else {
                    let id = simple_ident(&a.lhs).ok_or(Decline::Unsupported {
                        what: "a compound assignment to something other than a simple name",
                    })?;
                    let local = self.local_of(id);
                    if local.is_some_and(|local| self.tensor_reassigned_deeper(local)) {
                        return Err(Decline::Unsupported {
                            what: "a tensor given a new value inside a branch or loop",
                        });
                    }
                    local
                        .and_then(|local| self.assign_local(local, combined))
                        .ok_or(Decline::Unsupported {
                            what: "an assignment to a local the flat path does not track",
                        })
                }
            }
            // `assert(cond, msg)` IS a conditional abort, so it is one `Abort` carrying the
            // condition and the message -- not a hand-written branch onto a call.
            //
            // The distinction is not cosmetic: `Abort` emits `cf.assert`, which MLIR lowers
            // for whichever target the code lands on -- `puts` + `abort` on the host,
            // `__assertfail` inside a kernel. The hand-desugared form emitted `func` calls,
            // which are not device-lowerable, so a kernel containing an assert was silently
            // dropped from GPU compilation and the assert had to be skipped there to avoid it
            // (Vx#362). Emitting the portable op instead means kernels get real assertions.
            Statement::Assert(a) => {
                let cond = self.lower_expr(&a.expr)?;
                let imm = self.strings.len() as u64;
                self.strings.push(a.failure_message());
                self.emit_effect(Opcode::Abort, cond.reg, Register(0), imm);
                Ok(())
            }
            Statement::ExprStmt(e) => match &e.expr {
                Expr::If(iff) => self.lower_if(iff),
                Expr::Match(m) => self.lower_match(m),
                Expr::SpawnOn(sp) => self.lower_spawn(sp, false).map(|_| ()),
                Expr::UnsafeBlock(ub) if ub.task.is_some() => self
                    .lower_task_region(ub, ub.task.unwrap(), false)
                    .map(|_| ()),
                // A statement-position `unsafe { … }` (an FFI program's `unsafe { … }` wrapper with no
                // trailing value): safety was checked upstream, so `unsafe` is transparent — lower the
                // inner statements, and its trailing value expression if any. (The value-position form,
                // `return unsafe { … }`, is the `Expr::UnsafeBlock` arm in `lower_expr`.)
                Expr::UnsafeBlock(ub) => self.scoped(|me| {
                    for s in &ub.stmts {
                        me.lower_stmt(s)?;
                    }
                    // A trailing block-`if` (or match) here is the parser's reading of
                    // `if c { .. }` with no semicolon: in statement position nothing consumes a
                    // value, so lower it as the statement it is rather than through the
                    // value-position arm, which would demand a branch type it does not have.
                    match ub.ret.as_deref() {
                        Some(Expr::If(iff)) => me.lower_if(iff)?,
                        Some(Expr::Match(m)) => me.lower_match(m)?,
                        Some(r) => {
                            me.lower_expr(r)?;
                        }
                        None => {}
                    }
                    Ok(())
                }),
                // `print(x)` is a statement-level effect (no result): lower its one argument and emit
                // a `Print`, whose `type_idx` carries the argument's type (scalar or tensor) so codegen
                // routes to the right `vx_print_*`/`printMemref*` runtime helper.
                // `abort()` -- terminate unconditionally, expressed as a conditional abort
                // whose condition is `false`. One form serves both, and it inherits the same
                // target portability: on the host it becomes `abort()`, inside a kernel
                // `__assertfail`. Safe to call; ending a process violates no memory-safety
                // property.
                //
                // `panic(msg)` on the CPU is one call to the runtime's `$vx_panic_at`, which prints
                // `panic: <msg>` and `  at <file>:<line>` and stops the program. The checker added
                // the file and the line. An `Abort` with an empty message follows, to end the block.
                expr if crate::syntax::is_tasks_wait(expr) => {
                    assert!(
                        self.leaving_tasks(false),
                        "the checker waits for tasks only in a tasks block"
                    );
                    self.emit_effect(Opcode::TasksWait, Register(0), Register(0), 0);
                    Ok(())
                }
                expr if crate::syntax::is_tasks_join(expr) => {
                    self.emit_effect(Opcode::TasksWait, Register(0), Register(0), 1);
                    Ok(())
                }
                Expr::FunctionCall(fc) if crate::syntax::is_abort_or_panic(fc) => {
                    let mut abort_msg = "abort() called";
                    if fc.name.as_ref() == "panic" {
                        abort_msg = "panic";
                        if self.device_depth == 0 {
                            let [msg, file, line] = &fc.args[..] else {
                                panic!("the checker gives each panic its file and line");
                            };
                            let msg = self.lower_expr(msg)?.reg;
                            let file = self.lower_expr(file)?.reg;
                            let line = self.lower_expr(line)?.reg;
                            self.emit_effect(Opcode::Panic, msg, file, line.0 as u64);
                            abort_msg = "";
                        }
                    }
                    let never = self
                        .emit_value(
                            Opcode::Const,
                            Register(0),
                            Register(0),
                            ElementType::Bool,
                            0,
                        )
                        .reg;
                    let imm = self.strings.len() as u64;
                    self.strings.push(abort_msg.to_string());
                    self.emit_effect(Opcode::Abort, never, Register(0), imm);
                    Ok(())
                }
                Expr::FunctionCall(fc) if fc.name.as_ref() == "print" && fc.args.len() == 1 => {
                    let v = self.lower_expr(Self::print_operand(&fc.args[0]))?;
                    self.emit_print(v)?;
                    Ok(())
                }
                // The `print!` macro form (`Expr::Print`): prints each argument in sequence via the same
                // `vx_print_*` / `vx_print_str` helpers, no separators — matching the AST codegen. A
                // `StringLiteral` arg emits a `PrintStr`; any other arg is lowered and `print`ed.
                Expr::Print(p) => self.lower_print(&p.args, &p.precisions, false, p.to_stderr),
                // The `println!` macro form (`Expr::Println`): print each argument (as `print!`), then a
                // trailing newline. The AST path calls a `vx_println()` runtime helper for the newline;
                // printing a `"\n"` string is byte-identical, so reuse `PrintStr` and add no new helper.
                Expr::Println(p) => self.lower_print(&p.args, &p.precisions, true, p.to_stderr),
                other => {
                    self.lower_expr(other)?;
                    Ok(())
                }
            },
            Statement::Loop(l) => self.lower_loop(&l.body),
            Statement::ForLoop(f) => self.lower_for(f),
            Statement::Break(b) => match &b.tasks_value {
                Some(value) => self.lower_tasks_leave(value, b.span),
                None => self.lower_loop_exit(TasksExitKind::Break),
            },
            Statement::Continue(_) => self.lower_loop_exit(TasksExitKind::Continue),
            Statement::Drop(_) => unreachable!("lower_stmt lowers a drop"),
            other => {
                if std::env::var("VX_FLAT_DBG").is_ok() {
                    eprintln!("[flat-dbg]   unsupported stmt: {}", stmt_kind(other));
                }
                Err(Decline::UnsupportedStmt(stmt_kind(other)))
            }
        }
    }

    /// Append the built stream onto the worker: body types extend `local_type_stream` (after any
    /// signature types already there), and each value instruction's local `type_idx` is rebased to
    /// the absolute index in that stream (effect instructions keep the [`NO_TYPE`] sentinel).
    fn commit(self, worker: &mut LocalWorkerState) {
        let base = worker.local_type_stream.len() as u32;
        worker.local_type_stream.extend(self.types);
        // The tensor side table is keyed by (content-hash) GID, which `commit` does not rebase, so it
        // transfers as-is.
        worker.local_tensor_types.extend(self.tensor_types);
        // Synthetic enum-instance layouts (keyed by content-hash GID, not rebased) transfer as-is.
        worker.local_agg_layouts.extend(self.agg_layouts);
        // The string side table is indexed by each `PrintStr`'s `imm`; a fresh worker lowers exactly
        // one function, so the indices need no rebasing (they start at 0 per function).
        worker.local_string_table.extend(self.strings);
        worker.local_inline_blocks.extend(self.inline_blocks);
        // Place-write alias table (M2b-2): reduce collected field stores to `(position, group, siblings)`.
        // Positions are stream-relative; a fresh worker lowers one function, so they need no rebasing.
        let mut alias_table = reduce_place_alias(&self.place_field_stores);
        // Each `!overlaps` clause gets two groups after the field groups, one for the accesses
        // through each of its pointers. An access does not alias the other pointer's group.
        let first = alias_table
            .iter()
            .flat_map(|(_, own, sibs)| std::iter::once(own).chain(sibs))
            .max()
            .map_or(0, |g| g + 1);
        for &(pos, clause, second) in &self.overlap_accesses {
            let own = first + 2 * clause + usize::from(second);
            let other = first + 2 * clause + usize::from(!second);
            alias_table.push((pos, own, vec![other]));
        }
        worker.local_place_alias_stores.extend(alias_table);
        for mut ins in self.code {
            if ins.type_idx.0 != NO_TYPE {
                ins.type_idx = TypeIdx(ins.type_idx.0 + base);
            }
            worker.local_hir_stream.push(ins);
        }
    }
}

/// Lower a whole function body to flat HIR bytecode on `worker`. **Atomic**: returns `false` and
/// leaves the worker untouched if any construct is outside the current subset, so
/// `local_hir_stream` is only ever a complete, correct lowering or empty (keep-green). `Ok(())`
/// when the full body lowered; otherwise the reason the flat path gave up.
pub fn lower_function_to_hir(func: &Function, worker: &mut LocalWorkerState) -> Lowered<()> {
    // For the tests of the fallback to the AST code generator, which need a function that the
    // flat code generator does not take.
    if std::env::var("VX_FLAT_DECLINE").is_ok_and(|name| func.name.as_ref() == name.as_str()) {
        return Err(Decline::Unsupported {
            what: "the function that VX_FLAT_DECLINE names",
        });
    }
    // Cheap `Arc` clone so the borrow of the registry doesn't collide with the later `&mut worker`
    // in `commit`; the frozen registry is immutable, so this is a pure reference bump.
    let registry = worker.global.registry.clone();
    match try_lower(func, &registry, worker.transfer_lowerings.clone()) {
        Ok(lw) => {
            lw.commit(worker);
            Ok(())
        }
        Err(why) => Err(why),
    }
}

fn try_lower<'r>(
    func: &Function,
    registry: &'r ImmutableGlobalRegistry,
    transfer_lowerings: std::sync::Arc<crate::session::TransferLowerings>,
) -> Lowered<Lowerer<'r>> {
    let mut lw = Lowerer::new(registry);
    lw.transfer_lowerings = transfer_lowerings;
    // Local-usage pre-pass (#230): one syntactic walk collecting the locals whose address is taken
    // (`&x`) and those reassigned (`x = ..`), so `bind_local` can slot exactly the locals that need it.
    // Must run before params bind, since a param can be address-taken or reassigned too.
    let uses = analyze_local_uses(&func.body, &func.locals, registry);
    lw.materialized = uses.materialized;
    lw.mutated = uses.mutated;
    lw.index_written = uses.index_written;
    lw.place_bindings = uses.place_bindings;
    lw.overlap_clauses = overlap_clauses(func, &lw.mutated);
    // A transfer site copies in the body of its `impl Transfer` lowering. That body's locals live
    // in this function, so they need the same slots they would get here.
    let bodies = lw.transfer_bodies_in(&func.body)?;
    for body in &bodies {
        let body_uses = analyze_local_uses(&body.body, &body.locals, registry);
        if !body_uses.place_bindings.is_empty() {
            return Err(Decline::Unsupported {
                what: "a reference local in a user transfer lowering",
            });
        }
        lw.materialized.extend(body_uses.materialized);
        lw.mutated.extend(body_uses.mutated);
        lw.index_written.extend(body_uses.index_written);
    }
    // Control flow drives the block model (entry block + branch skeletons) and is the precondition for
    // slotting a *mutated* scalar (it must cross a block boundary). An aggregate param or a struct
    // construction also turns on the memory model (an aggregate must live in an addressable slot), but
    // *not* the per-scalar rule — a mutated scalar in a straight-line function stays a pure-SSA rebind.
    lw.has_control_flow =
        body_has_control_flow(&func.body) || bodies.iter().any(|b| body_has_control_flow(&b.body));
    let has_aggregate_param = func
        .params
        .iter()
        .any(|(_, ty)| matches!(lw.lower_ty_synth(ty), Some(LoweredTy::Aggregate(_))));
    lw.memory = lw.has_control_flow || has_aggregate_param || body_constructs_struct(&func.body);
    lw.ret_ty = lw.lower_ty_synth(&func.return_type);
    lw.ret_decl_ty = func.return_type.clone();
    lw.ret_void = crate::syntax::is_void_ty(&func.return_type);
    if lw.memory {
        lw.emit_effect(Opcode::BlockStart, Register(0), Register(0), 0); // entry block
    }
    // Parameters: materialize the incoming value (`Load` imm = index), then bind (a slot in memory
    // mode, an SSA register otherwise). A tensor is a reference value (memref), so it always binds
    // as an SSA register — never `Alloca`'d into a slot.
    for (i, (name, ty)) in func.params.iter().enumerate() {
        // `lower_ty_synth` (not the free `lowered_ty`) so a by-value data-carrying enum parameter
        // (`self : Option<T>` in `Option::unwrap`) synthesizes its `{ tag, payload }` instance layout
        // and binds as an aggregate rather than declining. (#242)
        let lty = lw.lower_ty_synth(ty).ok_or(Decline::TypeNotModelled {
            what: if is_dyn_tensor(ty) {
                "a dynamic tensor parameter"
            } else {
                "a parameter type"
            },
        })?;
        // Record the param's concrete AST type so `infer_ast_type` can recover a pointer field's
        // pointee element (`self : &mut Vec<i32>` -> `self.data : *mut i32`, #242).
        let local = lw.declare(name, func.param_local(i), Some(ty.clone()));
        let incoming = lw.emit_typed(Opcode::Load, Register(0), Register(0), lty, i as u64);
        // A tensor (memref) or a pointer to a modelled aggregate (`self : &mut Vec`) is a reference
        // value that binds as an SSA register even in memory mode: it is a block argument that
        // dominates every block, and mutation flows through the pointer to the pointee, not to the
        // register (so it never needs a slot). (#242)
        if matches!(incoming.ty, LoweredTy::Tensor { .. })
            || is_ptr_to_agg(ty, registry)
            || lw.borrows_a_struct_instance(ty)
        {
            lw.scope.insert(local, Binding::Reg(incoming));
        } else {
            let may_change = func.mut_params.contains(name);
            lw.bind_local(local, incoming, false, may_change);
        }
    }
    for (si, stmt) in func.body.iter().enumerate() {
        if let Err(why) = lw.lower_stmt(stmt) {
            if std::env::var("VX_FLAT_DBG").is_ok() {
                eprintln!(
                    "[flat-dbg] fn {} declined at stmt #{si}: {why}",
                    func.name.as_ref()
                );
            }
            return Err(why);
        }
    }
    Ok(lw)
}

/// The flat-HIR type of an AST type: a scalar, or an aggregate nominal (struct/enum) whose layout
/// the frozen registry has actually computed. Returns `None` for a type outside the modelled subset
/// (generic, tensor, pointer, closure) or an aggregate whose layout is the not-yet-computed 0/0 stub
/// (`align_bytes == 0`) — the caller then aborts, keeping the lowering atomic.
/// Whether a tensor of type `value` can be held as a tensor of type `declared`: the same element
/// and rank, and each extent of `declared` is `?` or the extent of `value`.
fn shape_fits(value: &LoweredTy, declared: &LoweredTy) -> bool {
    match (value, declared) {
        (
            LoweredTy::Tensor { elem, shape },
            LoweredTy::Tensor {
                elem: want_elem,
                shape: want_shape,
            },
        ) => {
            elem == want_elem
                && shape.len() == want_shape.len()
                && shape
                    .iter()
                    .zip(want_shape)
                    .all(|(have, want)| want == DYN_DIM || have == want)
        }
        _ => false,
    }
}

fn lowered_ty(ty: &Type, registry: &ImmutableGlobalRegistry) -> Option<LoweredTy> {
    if let Type::Struct(name, _) | Type::Enum(name, _) = ty {
        crate::syntax::types::assert_no_type_args_in_name(name);
    }
    // A token of `transfer_async` is its tensor: the copy is done when it is made. A token of a
    // lane copy is a number.
    if let Some(inner) = crate::syntax::types::transfer_token_inner(ty) {
        if crate::syntax::types::is_copy_token(ty) {
            return Some(LoweredTy::Scalar(ElementType::I32));
        }
        return lowered_ty(inner, registry);
    }
    if let Some(elem) = scalar_of(ty) {
        return Some(LoweredTy::Scalar(elem));
    }
    if let Some((elem, shape)) = tensor_elem_shape(ty) {
        return Some(LoweredTy::Tensor { elem, shape });
    }
    // `<N x T>` is a register value: `vector<NxT>`. Declines on an element with no MLIR spelling
    // (fp8, a generic), the same condition that makes a scalar of it decline.
    if let Type::Simd(elem, lanes) = ty {
        return crate::mlir_ty::mlir_scalar(elem).map(|_| LoweredTy::Vector {
            elem: elem.clone(),
            lanes: *lanes,
        });
    }
    // A borrowed tensor is the tensor: a memref is already a reference, and a call site hands over
    // the memref itself. Reading it as an opaque pointer gave a function body a parameter type its
    // own signature contradicts (Vx#417).
    if let Type::Borrow { inner, .. } = ty {
        if let Some((elem, shape)) = tensor_elem_shape(inner) {
            return Some(LoweredTy::Tensor { elem, shape });
        }
    }
    // A raw pointer (`*const T`/`*mut T`, `&T`) is an opaque `!llvm.ptr` — the ABI of the string-value
    // and FFI-pointer programs (`vx_stdout_write(buffer: *const u8, …)`, an extern returning
    // `*mut i8`). Matches the AST codegen's `lower_type` for `Type::Pointer`/`Type::Borrow`. (#231/#235)
    // A function type (`fn(i32)->i32`, a `Closure1`'s `func` field) is also an opaque
    // `!llvm.ptr` — a materialized function pointer, called via `CallIndirect`. (#242)
    if matches!(
        ty,
        Type::Pointer(..) | Type::Borrow { .. } | Type::Function(..)
    ) {
        return Some(LoweredTy::Ptr);
    }
    match ty {
        // A payload-free (C-like) enum is a bare `i32` discriminant, not an aggregate (#227). The
        // resolver may spell an enum as `Type::Enum` or `Type::Struct`. Resolve its declaration
        // before consulting the enum table.
        Type::Enum(..) | Type::Struct(..)
            if registry
                .aggregate_identities()
                .resolve_base(ty.into())
                .is_some_and(|(name, _)| registry.enum_variants.contains_key(&name)) =>
        {
            Some(LoweredTy::Scalar(ElementType::I32))
        }
        Type::Struct(..) | Type::Enum(..) => {
            registry.nominal_layout_id(ty).map(LoweredTy::Aggregate)
        }
        // A monomorphized generic struct instance (`Vec<i32>`): its layout is the base nominal's when
        // that layout is *instance-independent* — every generic parameter appears only behind a
        // pointer (a pointer field is 8 bytes for any `T`), as in `Vec<T> { data: *mut T, len, cap }`.
        // A by-value generic field (`Box<T> { value: T }`) leaves the base layout the 0/0 stub, so
        // this resolves exactly the pointer-backed containers and declines the rest. The base may be
        // an unresolved `Struct(_, None)` (a cross-module mono), handled by the nominal arm's
        // name fallback.
        Type::GenericInstance(base, _) => lowered_ty(base, registry),
        // `Verified<T>`, `Ref<T, Memory>`, `Pinned<T, Topology>` are checker-level wrappers; the
        // runtime value is the inner type, exactly as the AST codegen's `lower_type` peels them.
        Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Ref(inner, _)
        | Type::Pinned(inner, _) => lowered_ty(inner, registry),
        _ => None,
    }
}

/// Whether a tensor type has a run-time extent, under the checker-level wrappers. The flat
/// lowerer carries shapes as static strings, so it has nothing to index such a tensor with
/// and declines (Vx#409). Named separately from the generic parameter/return bucket so the
/// corpus sweep's histogram measures the gap.
fn is_dyn_tensor(ty: &Type) -> bool {
    match ty {
        Type::Tensor(_, dims, _) => dims.iter().any(|d| matches!(d, Dim::Dyn(_))),
        Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Ref(inner, _)
        | Type::Pinned(inner, _) => is_dyn_tensor(inner),
        Type::Borrow { inner, .. } => is_dyn_tensor(inner),
        _ => false,
    }
}

fn body_has_control_flow(stmts: &[Statement]) -> bool {
    stmts.iter().any(|s| match s {
        Statement::Loop(_) | Statement::ForLoop(_) => true,
        Statement::ExprStmt(e) => expr_has_control_flow(&e.expr),
        // A value-position `if` (`let v = if .. { .. } else { .. }`, #201) lowers to blocks + a result
        // slot, which needs the memory model too — as does a short-circuit `&&`/`||` (#239).
        Statement::LetDecl(l) => expr_has_control_flow(&l.expr),
        Statement::Return(r) => r.expr.as_ref().is_some_and(expr_has_control_flow),
        Statement::Assign(a) => expr_has_control_flow(&a.rhs),
        // An assert's condition is an expression like any other; `assert(a && b, ..)` was the
        // one statement this scan skipped, so the logical op reached `lower_logical` in
        // register mode and hit its defensive decline.
        Statement::Assert(a) => expr_has_control_flow(&a.expr),
        Statement::CompoundAssign(a) => expr_has_control_flow(&a.rhs),
        _ => false,
    })
}

/// Whether an expression brings control flow of its own: an `if`/`match`, a short-circuit
/// logical op, or a transparent block whose statements -- or trailing expression -- do. The
/// trailing expression matters: `unsafe { ...; if c { x = v; } }` parses the `if` as the block's
/// trailing value, and missing it left `has_control_flow` false for exactly the functions whose
/// only branches sit there.
fn expr_has_control_flow(e: &Expr) -> bool {
    if matches!(e, Expr::If(_) | Expr::Match(_)) || expr_has_logical(e) {
        return true;
    }
    match e {
        // The transparent blocks lower inline: their statements and their trailing expression
        // are this body's.
        // A `tasks` block and a task body are regions, as a spawn body is.
        Expr::UnsafeBlock(u) if u.task.is_some() => true,
        Expr::UnsafeBlock(u) => {
            body_has_control_flow(&u.stmts) || u.ret.as_deref().is_some_and(expr_has_control_flow)
        }
        Expr::ComptimeBlock(c) => {
            body_has_control_flow(&c.stmts) || c.ret.as_deref().is_some_and(expr_has_control_flow)
        }
        // A spawn body is a separate MLIR region. A value assigned in it is not visible after
        // it, so an outer variable it assigns must live in a stack slot.
        Expr::SpawnOn(_) => true,
        // Everything below only forwards the question to its operands: a value-`if` nested in a
        // call argument (`g(if c { y = 7; 1 } else { 0 })`) creates blocks exactly as a bare one
        // does, and not recursing here left the function looking straight-line -- the branch's
        // rebind of `y` then escaped the block that defined it.
        Expr::BinaryOp(b) => expr_has_control_flow(&b.lhs) || expr_has_control_flow(&b.rhs),
        Expr::RelationalOp(r) => expr_has_control_flow(&r.lhs) || expr_has_control_flow(&r.rhs),
        Expr::UnaryOp(u) => expr_has_control_flow(&u.expr),
        Expr::AsCast(c) => expr_has_control_flow(&c.expr),
        Expr::Borrow(b) => expr_has_control_flow(&b.expr),
        Expr::Dereference(d) => expr_has_control_flow(&d.expr),
        Expr::FunctionCall(fc) => fc.args.iter().any(expr_has_control_flow),
        Expr::MethodCall(mc) => {
            expr_has_control_flow(&mc.base) || mc.args.iter().any(expr_has_control_flow)
        }
        Expr::MemberAccess(m) => expr_has_control_flow(&m.base),
        Expr::IndexAccess(ix) => {
            expr_has_control_flow(&ix.base) || expr_has_control_flow(&ix.index)
        }
        Expr::Array(arr) => arr.elements.iter().any(expr_has_control_flow),
        Expr::StructInit(si) => si.fields.iter().any(|(_, e)| expr_has_control_flow(e)),
        Expr::EnumVariant(ev) => ev.payload.iter().flatten().any(expr_has_control_flow),
        // `print!("{}", a && b)`: an argument can branch like any other operand.
        Expr::Print(p) => p.args.iter().any(expr_has_control_flow),
        Expr::Println(p) => p.args.iter().any(expr_has_control_flow),
        _ => false,
    }
}

/// Whether an expression contains a short-circuit logical op (`&&`/`||`) that forces the memory
/// model — the operator lowers to a branch skeleton with a cross-block result slot (#239). Recurses
/// the compound forms a logical op realistically nests in; a leaf (or an unhandled variant) is
/// `false`, so at worst such a function declines rather than lowering incorrectly.
fn expr_has_logical(e: &Expr) -> bool {
    match e {
        Expr::LogicalOp(_) => true,
        Expr::BinaryOp(b) => expr_has_logical(&b.lhs) || expr_has_logical(&b.rhs),
        Expr::RelationalOp(r) => expr_has_logical(&r.lhs) || expr_has_logical(&r.rhs),
        Expr::UnaryOp(u) => expr_has_logical(&u.expr),
        Expr::AsCast(c) => expr_has_logical(&c.expr),
        _ => false,
    }
}

/// Whether the (top-level) body constructs a struct into a local (`let x = S { .. }`) — the trigger
/// for the memory model, since the constructed aggregate must live in an addressable slot.
fn body_constructs_struct(stmts: &[Statement]) -> bool {
    stmts.iter().any(|s| match s {
        Statement::LetDecl(l) => expr_constructs_struct(&l.expr),
        Statement::ExprStmt(e) => expr_constructs_struct(&e.expr),
        Statement::Return(r) => r.expr.as_ref().is_some_and(expr_constructs_struct),
        Statement::Assign(a) => expr_constructs_struct(&a.rhs),
        _ => false,
    })
}

/// Whether an expression constructs a struct literal anywhere a body would lower it inline: the
/// literal itself, a transparent block's statements or trailing expression, or an `if`/`match`
/// branch. The same blind spots `expr_has_control_flow` had, closed the same way.
fn expr_constructs_struct(e: &Expr) -> bool {
    match e {
        Expr::StructInit(_) => true,
        Expr::UnsafeBlock(u) => {
            body_constructs_struct(&u.stmts) || u.ret.as_deref().is_some_and(expr_constructs_struct)
        }
        Expr::ComptimeBlock(c) => {
            body_constructs_struct(&c.stmts) || c.ret.as_deref().is_some_and(expr_constructs_struct)
        }
        Expr::SpawnOn(sp) => {
            body_constructs_struct(&sp.stmts)
                || sp.ret.as_deref().is_some_and(expr_constructs_struct)
        }
        Expr::If(i) => {
            body_constructs_struct(&i.then_block)
                || i.else_block
                    .as_ref()
                    .is_some_and(|b| body_constructs_struct(b))
        }
        Expr::Match(m) => m.arms.iter().any(|arm| body_constructs_struct(&arm.body)),
        _ => false,
    }
}

/// Per-body local-usage facts driving slot allocation (#230/#275): which base locals must have their
/// address **materialized** (a borrow of them escapes — §5), and which are reassigned (need a memory
/// slot to carry the value across a block boundary under control flow — §3.2 step 2).
///
/// The place-vs-materialize split is the #275 refinement of the old "any `&x` slots x" rule: a `&x`
/// that only feeds value reads `*r` needs no real address, so its base stays a register and the
/// reference is a symbolic `Binding::Place` (Example A). A borrow that *escapes* still materializes:
/// a call argument, a return, a struct field, or a reference local used as `RefUseScan` describes.
///
/// Both passes share one walker that matches every statement and expression exhaustively, so a new
/// AST form cannot skip the walk silently. Body-local, with no fixpoint across functions (§3.4).
#[derive(Default)]
struct LocalUses {
    materialized: HashSet<LocalId>,
    mutated: HashSet<LocalId>,
    /// Locals written through an index, `x[i] = ..`. The scan does not know types, so this holds
    /// tensors and pointers too. Only a vector needs a slot for it.
    index_written: HashSet<LocalId>,
    /// Ref-locals realized as symbolic `Binding::Place`s — a `let r = &<lvalue>` whose reference does
    /// not escape. A scalar place (`&x`, empty path — Example A) additionally requires immutability,
    /// read-only use, and an un-materialized base; a field place (`&[mut] p.x` — Example B/C) has no
    /// such restriction (`*r`/`*r = v` resolve to a field load/store). (#275)
    place_bindings: HashSet<LocalId>,
}

/// The locals that a use can read: its own, or for a use with no ID, each local of its name.
struct UseLocals {
    by_name: HashMap<Symbol, Vec<LocalId>>,
}

impl UseLocals {
    fn new(locals: &[LocalInfo]) -> Self {
        let mut by_name: HashMap<Symbol, Vec<LocalId>> = HashMap::new();
        for (i, l) in locals.iter().enumerate() {
            let id = LocalId(u32::try_from(i).expect("fewer than 2^32 locals"));
            by_name.entry(l.name.clone()).or_default().push(id);
        }
        UseLocals { by_name }
    }

    fn of(&self, id: &IdentifierExpr) -> Vec<LocalId> {
        match id.local {
            Some(local) => vec![local],
            None => self.by_name.get(&id.name).cloned().unwrap_or_default(),
        }
    }
}

/// A `let r = &[mut] <lvalue>` place candidate: the root local of the borrowed lvalue, whether the
/// lvalue is a field access (a member chain) or the bare local, and the borrow's mutability. (#275)
struct Candidate {
    base: LocalId,
    is_field: bool,
    is_mut: bool,
}

/// The root local of an lvalue path — the local a `&x` / `&p.x.y` ultimately borrows. `None` for a
/// non-lvalue (a call result, an index, …), which is therefore never a place candidate. (#275)
fn place_root(e: &Expr) -> Option<&IdentifierExpr> {
    match e {
        Expr::Identifier(id) => Some(id),
        Expr::MemberAccess(m) => place_root(&m.base),
        _ => None,
    }
}

/// The `requires !overlaps(p, q, n)` clauses of `func`, whose `p` and `q` are raw pointer
/// parameters and `n` a parameter. A call in safe code proves each one, and the author of `unsafe`
/// code keeps the promise. A parameter that the body changes is left out, since then `p[i]` might
/// not read the pointer or the length that the clause is about.
fn overlap_clauses(
    func: &Function,
    mutated: &HashSet<LocalId>,
) -> Vec<(LocalId, LocalId, LocalId)> {
    let param = |e: &Expr, pointer: bool| -> Option<LocalId> {
        let Expr::Identifier(id) = e else {
            return None;
        };
        let i = func.params.iter().position(|(n, _)| n == &id.name)?;
        let ty = &func.params[i].1;
        let local = func
            .param_local(i)
            .expect("the locals of the function are numbered");
        let fixed = !mutated.contains(&local) && !func.mut_params.contains(&id.name);
        (fixed && (!pointer || matches!(ty, Type::Pointer(..)))).then_some(local)
    };
    func.requires
        .iter()
        .filter_map(|e| {
            let Expr::UnaryOp(u) = e else {
                return None;
            };
            let Expr::FunctionCall(fc) = &*u.expr else {
                return None;
            };
            if u.op != UnaryOp::Not || fc.name.as_ref() != "overlaps" {
                return None;
            }
            let [p, q, n] = fc.args.as_slice() else {
                return None;
            };
            let (p, q, n) = (param(p, true)?, param(q, true)?, param(n, false)?);
            (p != q).then_some((p, q, n))
        })
        .collect()
}

/// Index of the `(root, path)` key in `keys`, or `None` if absent — the group-id lookup for the alias
/// reduction. (#275)
fn place_group_of(
    keys: &[(LocalId, Vec<Symbol>)],
    root: &LocalId,
    path: &[Symbol],
) -> Option<usize> {
    keys.iter()
        .position(|(r, p)| r == root && p.as_slice() == path)
}

/// Reduce collected place-write field stores to codegen's numeric alias table: assign each distinct
/// `(root, path)` a group id (first-appearance order) and, per store, the group ids of its disjoint
/// siblings (same root, non-overlapping path). Codegen turns a group into a `distinct[]` alias scope
/// and its siblings into `noalias_scopes`. Stores to the *same* field share a group (they alias); to
/// disjoint fields become mutual `noalias` siblings. (#275, §5.4)
fn reduce_place_alias(stores: &[(usize, LocalId, Vec<Symbol>)]) -> Vec<(usize, usize, Vec<usize>)> {
    let mut keys: Vec<(LocalId, Vec<Symbol>)> = Vec::new();
    for (_, root, path) in stores {
        if place_group_of(&keys, root, path).is_none() {
            keys.push((*root, path.clone()));
        }
    }
    stores
        .iter()
        .map(|(pos, root, path)| {
            let own = place_group_of(&keys, root, path).unwrap();
            let siblings = keys
                .iter()
                .enumerate()
                .filter(|(gi, (r, p))| {
                    *gi != own && r == root && !crate::hir::places::paths_may_alias(path, p)
                })
                .map(|(gi, _)| gi)
                .collect();
            (*pos, own, siblings)
        })
        .collect()
}

/// `locals` are the locals of the function of `stmts`.
fn analyze_local_uses(
    stmts: &[Statement],
    locals: &[LocalInfo],
    registry: &ImmutableGlobalRegistry,
) -> LocalUses {
    let uses = UseLocals::new(locals);
    // Pass 1: direct reassignments, `let r = &<lvalue>` place candidates, and every *other* (raw)
    // borrow base.
    let mut scan = BorrowScan {
        uses: &uses,
        mutated: HashSet::new(),
        index_written: HashSet::new(),
        place_candidates: HashMap::new(),
        raw_borrowed: HashSet::new(),
    };
    walk_block(&mut scan, stmts);
    // Pass 2: which candidate ref-locals escape (used as anything but `*r`) or are written through.
    let mut refs = RefUseScan {
        uses: &uses,
        candidates: &scan.place_candidates,
        registry,
        escaping: HashSet::new(),
        written: HashSet::new(),
    };
    walk_block(&mut refs, stmts);
    // A base is materialized if it is raw-borrowed, or if a *scalar* candidate over it cannot be a
    // place (mutable, escaping, or written — Example A is immutable read-only). A field candidate's base
    // is an aggregate that is already addressable, so it never forces materialization this way.
    let mut materialized = scan.raw_borrowed;
    for (r, c) in &scan.place_candidates {
        let cannot_place = c.is_mut || refs.escaping.contains(r) || refs.written.contains(r);
        if !c.is_field && cannot_place {
            materialized.insert(c.base);
        }
    }
    // Realize the places: a field candidate whenever it does not escape (writes are fine — they resolve
    // to field stores); a scalar candidate under the Example A restrictions.
    let mut place_bindings = HashSet::new();
    for (r, c) in &scan.place_candidates {
        let realized = if c.is_field {
            !refs.escaping.contains(r)
        } else {
            !c.is_mut
                && !refs.escaping.contains(r)
                && !refs.written.contains(r)
                && !materialized.contains(&c.base)
        };
        if realized {
            place_bindings.insert(*r);
        }
    }
    LocalUses {
        materialized,
        mutated: scan.mutated,
        index_written: scan.index_written,
        place_bindings,
    }
}

/// One pass of `analyze_local_uses` over a function body. `walk_block` visits every statement and
/// expression. The pass itself acts only in the hooks.
trait LocalScan {
    /// Called for each `let`. Returns true when the hook scanned the value of the `let`.
    fn on_let(&mut self, _l: &crate::syntax::LetDeclStmt) -> bool {
        false
    }

    /// Called for `lhs = rhs` and, with `compound`, for `lhs += rhs` and the like. Returns true when
    /// the hook scanned `lhs`.
    fn on_assign(&mut self, lhs: &Expr, rhs: &Expr, compound: bool) -> bool;

    /// Called for each expression before its parts. Returns true when the walk must skip the parts.
    fn on_expr(&mut self, e: &Expr) -> bool;
}

fn walk_block(scan: &mut impl LocalScan, stmts: &[Statement]) {
    for s in stmts {
        match s {
            Statement::LetDecl(l) => {
                if !scan.on_let(l) {
                    walk_expr(scan, &l.expr);
                }
            }
            Statement::Assign(a) => {
                if !scan.on_assign(&a.lhs, &a.rhs, false) {
                    walk_expr(scan, &a.lhs);
                }
                walk_expr(scan, &a.rhs);
            }
            Statement::CompoundAssign(a) => {
                if !scan.on_assign(&a.lhs, &a.rhs, true) {
                    walk_expr(scan, &a.lhs);
                }
                walk_expr(scan, &a.rhs);
            }
            Statement::Return(r) => {
                if let Some(e) = &r.expr {
                    walk_expr(scan, e);
                }
            }
            Statement::ExprStmt(e) => walk_expr(scan, &e.expr),
            Statement::ForLoop(f) => {
                walk_expr(scan, &f.iterable);
                walk_block(scan, &f.body);
            }
            Statement::Loop(l) => walk_block(scan, &l.body),
            Statement::Assert(a) => walk_expr(scan, &a.expr),
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::MacroCall(_)
            | Statement::Drop(_)
            | Statement::Error(_) => {}
        }
    }
}

fn walk_expr(scan: &mut impl LocalScan, e: &Expr) {
    if scan.on_expr(e) {
        return;
    }
    match e {
        Expr::Borrow(b) => walk_expr(scan, &b.expr),
        Expr::Dereference(d) => walk_expr(scan, &d.expr),
        Expr::BinaryOp(b) => {
            walk_expr(scan, &b.lhs);
            walk_expr(scan, &b.rhs);
        }
        Expr::RelationalOp(r) => {
            walk_expr(scan, &r.lhs);
            walk_expr(scan, &r.rhs);
        }
        Expr::LogicalOp(l) => {
            walk_expr(scan, &l.lhs);
            walk_expr(scan, &l.rhs);
        }
        Expr::UnaryOp(un) => walk_expr(scan, &un.expr),
        Expr::AsCast(c) => walk_expr(scan, &c.expr),
        Expr::FunctionCall(fc) => fc.args.iter().for_each(|a| walk_expr(scan, a)),
        Expr::IndirectCall(ic) => {
            walk_expr(scan, &ic.callee);
            ic.args.iter().for_each(|a| walk_expr(scan, a));
        }
        Expr::MethodCall(mc) => {
            walk_expr(scan, &mc.base);
            mc.args.iter().for_each(|a| walk_expr(scan, a));
        }
        Expr::MemberAccess(m) => walk_expr(scan, &m.base),
        Expr::IndexAccess(ix) => {
            walk_expr(scan, &ix.base);
            walk_expr(scan, &ix.index);
        }
        Expr::Array(arr) => arr.elements.iter().for_each(|el| walk_expr(scan, el)),
        // A `for` bound can assign a local or use `*r`.
        Expr::Range(r) => {
            walk_expr(scan, &r.start);
            walk_expr(scan, &r.end);
        }
        Expr::If(i) => {
            walk_expr(scan, &i.cond);
            walk_block(scan, &i.then_block);
            if let Some(eb) = &i.else_block {
                walk_block(scan, eb);
            }
        }
        Expr::Match(m) => {
            walk_expr(scan, &m.expr);
            m.arms.iter().for_each(|arm| walk_block(scan, &arm.body));
        }
        Expr::UnsafeBlock(ub) => {
            walk_block(scan, &ub.stmts);
            if let Some(r) = &ub.ret {
                walk_expr(scan, r);
            }
        }
        Expr::ComptimeBlock(c) => {
            walk_block(scan, &c.stmts);
            if let Some(r) = &c.ret {
                walk_expr(scan, r);
            }
        }
        // A `spawn on(..) { .. }` body lowers *inline*, into the same basic blocks as the
        // rest of the function (`lower_spawn`), so a local reassigned in there is reassigned
        // here -- and needs a slot for exactly the same reason. Not descending was a
        // miscompile: `spawn on(NPU[0]) { for i { let mut sum = 0.0; for k { sum += ..; } o[i] = sum; } }`
        // left `sum` a register, the accumulation rebound it inside the inner loop, and the
        // store after that loop read a value defined in a block it is not dominated by.
        // tests/backend/pass/npu_fusion_overhead.vx is that program.
        Expr::SpawnOn(sp) => {
            walk_block(scan, &sp.stmts);
            if let Some(r) = &sp.ret {
                walk_expr(scan, r);
            }
        }
        Expr::TaskBlock(tb) => {
            walk_block(scan, &tb.stmts);
            if let Some(r) = &tb.ret {
                walk_expr(scan, r);
            }
        }
        // A borrow inside an aggregate literal (`Holder { r : &x }`, a reference-typed field — #275)
        // escapes into the aggregate, so its base must materialize. A reference local named there
        // escapes too. The walk descends into the field and payload values to find both.
        Expr::StructInit(si) => si.fields.iter().for_each(|(_, e)| walk_expr(scan, e)),
        Expr::EnumVariant(ev) => {
            if let Some(p) = &ev.payload {
                p.iter().for_each(|e| walk_expr(scan, e));
            }
        }
        Expr::Print(p) => p.args.iter().for_each(|a| walk_expr(scan, a)),
        Expr::Println(p) => p.args.iter().for_each(|a| walk_expr(scan, a)),
        Expr::Transfer(t) => walk_expr(scan, &t.expr),
        Expr::Grad(g) => g.args.iter().for_each(|a| walk_expr(scan, a)),
        Expr::Vjp(v) => {
            v.args.iter().for_each(|a| walk_expr(scan, a));
            walk_expr(scan, &v.cotangent);
        }
        Expr::Jvp(j) => {
            j.args.iter().for_each(|a| walk_expr(scan, a));
            walk_expr(scan, &j.tangent);
        }
        Expr::InlineMlir(m) => {
            m.inputs.iter().for_each(|(_, e, _)| walk_expr(scan, e));
            m.clobbers.iter().for_each(|e| walk_expr(scan, e));
        }
        Expr::VecMacro(v) => v.elements.iter().for_each(|e| walk_expr(scan, e)),
        Expr::Closure(c) => walk_expr(scan, &c.body),
        Expr::Identifier(_)
        | Expr::Number(_)
        | Expr::StringLiteral(_)
        | Expr::TransferPredicate(_)
        | Expr::MemorySpace(_)
        | Expr::Topology(_)
        | Expr::MacroCall(_)
        | Expr::SizeOf(_) => {}
    }
}

/// Pass-1 accumulator: reassigned locals, `let r = &<lvalue>` place candidates, and the root bases of
/// every *other* borrow (which forces materialization).
struct BorrowScan<'a> {
    uses: &'a UseLocals,
    mutated: HashSet<LocalId>,
    index_written: HashSet<LocalId>,
    place_candidates: HashMap<LocalId, Candidate>,
    raw_borrowed: HashSet<LocalId>,
}

impl LocalScan for BorrowScan<'_> {
    // `let r = &[mut] <lvalue>` is a place candidate — record it and do *not* count the borrow as
    // raw. The lvalue is an identifier (scalar place) or a member chain rooted at one (field place).
    fn on_let(&mut self, l: &crate::syntax::LetDeclStmt) -> bool {
        let Expr::Borrow(b) = &l.expr else {
            return false;
        };
        // A base with no ID can be one of several locals, so it is not a candidate.
        let Some(base) = place_root(&b.expr).and_then(|id| id.local) else {
            return false;
        };
        self.place_candidates.insert(
            l.local.expect("a `let` has an ID"),
            Candidate {
                base,
                is_field: matches!(&*b.expr, Expr::MemberAccess(_)),
                is_mut: b.is_mut,
            },
        );
        true
    }

    fn on_assign(&mut self, lhs: &Expr, rhs: &Expr, compound: bool) -> bool {
        // `c = a @ b` fills the tensor `c` in place, and gives `c` no new value.
        let fills =
            !compound && matches!(rhs, Expr::BinaryOp(b) if matches!(b.op, BinaryOp::MatMul));
        if let (Expr::Identifier(id), false) = (lhs, fills) {
            self.mutated.extend(self.uses.of(id));
        }
        if !compound {
            if let Expr::IndexAccess(ix) = lhs {
                if let Expr::Identifier(id) = &*ix.base {
                    self.index_written.extend(self.uses.of(id));
                }
            }
        }
        false
    }

    fn on_expr(&mut self, e: &Expr) -> bool {
        // A borrow reached here (not a `let r = &<lvalue>` candidate) is a raw/escaping borrow: its
        // root base must be materialized.
        if let Expr::Borrow(b) = e {
            if let Some(base) = place_root(&b.expr) {
                self.raw_borrowed.extend(self.uses.of(base));
            }
        }
        false
    }
}

/// Pass-2 scan: classify each place-candidate ref-local. A ref `r` **escapes** if it appears as
/// anything but the operand of a `*r` (a call arg, a return, an rvalue). `*r` escapes too when it is
/// the operand of a borrow or the subject of a `match` on a data enum. `r` is **written** if
/// `*r = ..`. Either disqualifies its base from staying a register.
struct RefUseScan<'a> {
    uses: &'a UseLocals,
    candidates: &'a HashMap<LocalId, Candidate>,
    registry: &'a ImmutableGlobalRegistry,
    escaping: HashSet<LocalId>,
    written: HashSet<LocalId>,
}

impl RefUseScan<'_> {
    /// The candidates that the use `id` can read.
    fn candidates_of(&self, id: &IdentifierExpr) -> Vec<LocalId> {
        let mut found = self.uses.of(id);
        found.retain(|l| self.candidates.contains_key(l));
        found
    }

    fn mark_escape(&mut self, id: &IdentifierExpr) {
        let found = self.candidates_of(id);
        self.escaping.extend(found);
    }

    /// The lowerer cannot use a place as the whole of `e`, so `r` escapes when `e` is `*r`.
    fn mark_deref_escape(&mut self, e: &Expr) {
        if let Some(id) = deref_ident(e) {
            self.mark_escape(id);
        }
    }
}

impl LocalScan for RefUseScan<'_> {
    /// `*r = v` and `*r += v` write through the candidate `r`, which is not an escape.
    fn on_assign(&mut self, lhs: &Expr, _rhs: &Expr, _compound: bool) -> bool {
        if let Some(id) = deref_ident(lhs) {
            let found = self.candidates_of(id);
            if !found.is_empty() {
                self.written.extend(found);
                return true;
            }
        }
        false
    }

    fn on_expr(&mut self, e: &Expr) -> bool {
        match e {
            // `*r` does not escape when it is only a value read, so the walk skips `r`. Any other
            // mention of a ref-local is an escape. The arms below handle `*r` as a whole value.
            Expr::Dereference(_) => {
                return deref_ident(e).is_some_and(|id| !self.candidates_of(id).is_empty());
            }
            Expr::Identifier(id) => self.mark_escape(id),
            Expr::Borrow(b) => self.mark_deref_escape(&b.expr),
            // A `match` on a data enum reads the tag and the payload through a pointer. A `match`
            // on a number or on an enum without data reads only the value.
            Expr::Match(m) if match_data_enum_type(m, self.registry).is_some() => {
                self.mark_deref_escape(&m.expr);
            }
            _ => {}
        }
        false
    }
}

/// `*r` -> `Some(r)` when the dereferenced expression is a plain identifier (a ref-local write target).
fn deref_ident(e: &Expr) -> Option<&IdentifierExpr> {
    match e {
        Expr::Dereference(d) => match &*d.expr {
            Expr::Identifier(id) => Some(id),
            _ => None,
        },
        _ => None,
    }
}

fn simple_ident(e: &Expr) -> Option<&IdentifierExpr> {
    match e {
        Expr::Identifier(id) => Some(id),
        _ => None,
    }
}

/// A variable followed by fields and `*`, like `p.x` or `*r` or `(*self).pos.x`: naming it
/// evaluates nothing, so it can be named twice.
fn named_without_side_effects(e: &Expr) -> bool {
    match e {
        Expr::Identifier(_) => true,
        Expr::MemberAccess(m) => named_without_side_effects(&m.base),
        Expr::Dereference(d) => named_without_side_effects(&d.expr),
        _ => false,
    }
}

/// The name before the type arguments: `"Option<i32>"` -> `"Option"`.
///
/// Deliberately not a type parse. Most callers want the enum's own name to look up its registered
/// data, and parsing the arguments to a `Type` only to drop them invites the mistake of believing
/// the round-trip preserved something.
/// The enum type that a variant pattern names: `Option<i32>` for `Option<i32>::Some(x)`.
fn pattern_enum_type(enum_name: &Symbol, type_args: &Option<Vec<Type>>) -> Type {
    let nominal = Type::Enum(enum_name.clone(), None);
    match type_args {
        Some(args) if !args.is_empty() => Type::GenericInstance(Box::new(nominal), args.clone()),
        _ => nominal,
    }
}

/// The MLIR scalar type string for an element type (`i32`, `f32`, `i1` for bool, …) — the flat-lowerer
/// counterpart of codegen's `mlir_scalar`, used to spell a synthesized enum-instance field. (#242)
/// Strip one borrow/pointer/ref wrapper, yielding the pointee (or the type itself if not a
/// reference) — used to look through `self : &mut Vec<i32>` to the `Vec<i32>` it points at. (#242)
fn deref_to_pointee(ty: &Type) -> &Type {
    match ty {
        Type::Borrow { inner, .. } | Type::Pointer(inner, ..) | Type::Ref(inner, ..) => inner,
        other => other,
    }
}

/// The type of a struct literal, with the ID of the struct when the checker found one.
fn struct_literal_ty(si: &crate::syntax::StructInitExpr) -> Type {
    if si.type_args.is_empty() {
        Type::Struct(si.name.clone(), si.type_id)
    } else {
        si.ty()
    }
}

/// The base struct name + type-argument list of a nominal type, looking through a `GenericInstance`
/// (`Vec<i32>` -> `("Vec", [i32])`) or a plain nominal (`Point` -> `("Point", [])`). `None` for a
/// non-nominal. The name keys the registry's base struct fields (#242).
fn nominal_name_and_args(ty: &Type) -> Option<(Symbol, Vec<Type>)> {
    match ty {
        Type::GenericInstance(base, args) => {
            let (name, _) = nominal_name_and_args(base)?;
            Some((name, args.clone()))
        }
        Type::Struct(name, _) | Type::Enum(name, _) => {
            crate::syntax::types::assert_no_type_args_in_name(name);
            Some((name.clone(), Vec::new()))
        }
        _ => None,
    }
}

/// Substitute an instance's type arguments into a base struct's generic field type: build
/// `{param -> arg}` from the generic parameter names (declaration order) and apply it. With no
/// arguments (a non-generic struct) the field type passes through unchanged. This is how
/// `Vec<T>`'s `data : *mut T` becomes `*mut i32` for a `Vec<i32>` access (#242).
fn substitute_generics(fty: &Type, generics: &[Symbol], args: &[Type]) -> Type {
    if args.is_empty() {
        return fty.clone();
    }
    let mut mapping = HashMap::new();
    for (g, a) in generics.iter().zip(args) {
        mapping.insert(g.clone(), a.clone());
    }
    fty.substitute(&mapping)
}

/// Whether the enum `name` has a variant that carries data. A value of such an enum is a
/// `{ tag, payload }` aggregate, and a value of any other enum is its `i32` tag.
fn is_data_enum(name: &str, registry: &ImmutableGlobalRegistry) -> bool {
    registry
        .enum_data
        .get(name)
        .is_some_and(|d| d.variants.iter().any(|(_, p)| !p.is_empty()))
}

/// The enum type of `m` when any arm matches a variant of an enum that carries data.
fn match_data_enum_type(
    m: &crate::syntax::MatchExpr,
    registry: &ImmutableGlobalRegistry,
) -> Option<Type> {
    m.arms.iter().find_map(|a| match &a.pattern {
        crate::syntax::Pattern::EnumVariant {
            enum_name,
            type_args,
            ..
        } => is_data_enum(enum_name.as_ref(), registry)
            .then(|| pattern_enum_type(enum_name, type_args)),
        _ => None,
    })
}

/// The layout GID of the aggregate a (borrow/pointer-to-)nominal type names, resolving a
/// monomorphized generic instance to its base nominal (`&mut Vec<i32>` / `Vec<i32>` -> the `Vec`
/// layout GID). Uses the attached GID when name resolution modelled it, else resolves by name (a
/// monomorphized cross-module instance's base may carry no GID). Requires a modelled (non-stub)
/// layout. (#242)
fn agg_gid_of_ty(ty: &Type, registry: &ImmutableGlobalRegistry) -> Option<TypeId> {
    let pointee = deref_to_pointee(ty);
    // A data-carrying enum instance (`Option<i32>`, as `self : &Option<T>` in an `Option` method) has a
    // *synthesized* per-instance `{ tag, payload }` layout keyed by `enum_instance_gid`, not a registry
    // layout — resolve it directly so the pointer binds as an aggregate reference (`match *self`). (#242)
    if let Type::GenericInstance(base, args) = pointee {
        if let Some((name, declaration)) = registry
            .aggregate_identities()
            .resolve_base(base.as_ref().into())
        {
            if is_data_enum(&name, registry) {
                return enum_instance_gid(declaration, args, registry.aggregate_identities());
            }
        }
    }
    base_nominal_layout_id(pointee, registry)
}

/// The registry layout ID of `ty`, or of `base` for `GenericInstance(base, _)`.
fn base_nominal_layout_id(ty: &Type, registry: &ImmutableGlobalRegistry) -> Option<TypeId> {
    let nominal = match ty {
        Type::GenericInstance(base, _) => base.as_ref(),
        other => other,
    };
    registry.nominal_layout_id(nominal)
}

/// Whether a parameter type is a pointer/borrow to a modelled aggregate (`self : &mut Vec<i32>`) —
/// such a param binds as an SSA register even in memory mode (a block argument that dominates all
/// blocks; mutation flows through the pointer to the pointee, not to the register). (#242)
fn is_ptr_to_agg(ty: &Type, registry: &ImmutableGlobalRegistry) -> bool {
    matches!(ty, Type::Borrow { .. } | Type::Pointer(..)) && agg_gid_of_ty(ty, registry).is_some()
}

/// Whether neither branch of an `if` ends in a value: each one's last statement is not an
/// expression without a semicolon.
fn if_gives_no_value(e: &crate::syntax::IfExpr) -> bool {
    let ends_in_a_value =
        |block: &[Statement]| matches!(block.last(), Some(Statement::ExprStmt(x)) if !x.has_semi);
    !ends_in_a_value(&e.then_block) && !e.else_block.as_deref().is_some_and(ends_in_a_value)
}

/// Whether `e` names a place that a borrow must point at: a local, a field, an element or a
/// dereference. The parser keeps no parentheses, so `&(x)` is `&x` here.
fn names_a_place(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Identifier(_) | Expr::MemberAccess(_) | Expr::IndexAccess(_) | Expr::Dereference(_)
    )
}

/// Whether `ty` is a nominal closure type, `Closure0` to `Closure3`, which holds `{ env, func }`.
fn is_nominal_closure(ty: &Type) -> bool {
    let base = match ty {
        Type::GenericInstance(base, _) => base.as_ref(),
        other => other,
    };
    matches!(
        base,
        Type::Struct(name, _) if name
            .as_ref()
            .strip_prefix("Closure")
            .and_then(|rest| rest.chars().next())
            .is_some_and(|c| c.is_ascii_digit())
    )
}

/// Pack an `if`'s two branch targets into `CondBr`'s `imm`: `then | (else << 32)`.
fn pack_targets(then_b: u32, else_b: u32) -> u64 {
    (then_b as u64) | ((else_b as u64) << 32)
}

/// The byte size a `sizeof<T>()` folds to, matching the AST codegen (`SizeOfExpr`) for the scalar and
/// pointer types they agree on. Returns `None` for anything else (struct/enum/tensor), so the
/// enclosing `comptime` block declines to the AST path rather than risk a divergent size. (#228)
fn sizeof_bytes(ty: &Type) -> Option<u64> {
    Some(match ty {
        // The AST code generator reads the same table.
        Type::Scalar(e) => crate::layout::scalar_size_align(e)?.0 as u64,
        // A reference to a tensor is the tensor's descriptor, as in a struct field.
        Type::Borrow { inner, .. }
            if matches!(**inner, Type::Tensor(..)) && sizeof_bytes(inner).is_some() =>
        {
            sizeof_bytes(inner)?
        }
        Type::Pointer(..) | Type::Borrow { .. } | Type::Ref(..) => 8,
        // A tensor is held as its memref descriptor. A rank-0 tensor is a plain number.
        Type::Tensor(_, dims, _) if !dims.is_empty() => {
            crate::layout::tensor_descriptor_bytes(dims.len()) as u64
        }
        Type::Simd(e, lanes) => crate::layout::vector_size_align(e, *lanes)?.0 as u64,
        _ => return None,
    })
}

fn binop_opcode(op: &BinaryOp) -> Option<Opcode> {
    Some(match op {
        BinaryOp::Add => Opcode::Add,
        BinaryOp::Sub => Opcode::Sub,
        BinaryOp::Mul => Opcode::Mul,
        BinaryOp::Div => Opcode::Div,
        BinaryOp::Rem => Opcode::Rem,
        BinaryOp::BitAnd => Opcode::BitAnd,
        BinaryOp::BitOr => Opcode::BitOr,
        BinaryOp::BitXor => Opcode::BitXor,
        BinaryOp::Shl => Opcode::Shl,
        BinaryOp::Shr => Opcode::Shr,
        BinaryOp::MatMul => Opcode::Matmul,
    })
}

/// The `Cmp` relation code stored in `imm` (kept in sync with codegen's decoding).
fn rel_code(op: &RelationalOp) -> u64 {
    match op {
        RelationalOp::Eq => 0,
        RelationalOp::NotEq => 1,
        RelationalOp::Lt => 2,
        RelationalOp::Gt => 3,
        RelationalOp::Le => 4,
        RelationalOp::Ge => 5,
    }
}

/// The element type of a numeric literal: its checked annotation when concrete, else inferred from
/// the spelling.
fn number_elem(n: &NumberExpr) -> Option<ElementType> {
    match &n.ty {
        Some(ElementType::Generic(_)) | None => infer_elem(n.value.as_ref()),
        Some(e) => Some(e.clone()),
    }
}

/// The default element type for an *untyped* literal reaching the flat lowerer — shares the type
/// checker's fallback so both backends agree on an un-annotated literal (#240). In practice the
/// checker types every value-position literal before lowering, so this is only exercised by the
/// checker-less flat unit tests.
fn infer_elem(s: &str) -> Option<ElementType> {
    Some(crate::parser::expr::default_number_elem(s))
}

/// Encode a literal's raw 64-bit `imm`: float bit-pattern for float types, else the integer value.
fn encode_imm(s: &str, elem: &ElementType) -> Option<u64> {
    if elem.is_float() {
        Some(s.parse::<f64>().ok()?.to_bits())
    } else if *elem == ElementType::Bool {
        match s {
            "true" => Some(1),
            "false" => Some(0),
            _ => s.parse::<u64>().ok(),
        }
    } else if let Ok(i) = s.parse::<i64>() {
        Some(i as u64)
    } else if elem.is_signed_int() && elem.int_bits().is_some_and(|b| b > 64) {
        // The emitter widens these 64 bits as signed, so an `i128` above `i64::MAX` would
        // turn negative.
        None
    } else {
        s.parse::<u64>().ok()
    }
}

/// Debug-only structural check on a worker's flat HIR: every value `type_idx` is in-bounds (effect
/// instructions carry the [`NO_TYPE`] sentinel), every operand an opcode reads names a
/// strictly-earlier instruction (temporaries are block-local, so the linear check still captures SSA
/// dominance), and every branch targets a declared block. One worker holds exactly one function's
/// stream.
///
/// Gated on `any(debug_assertions, test)`, not `debug_assertions` alone: the production callers in
/// `pipeline.rs` are `#[cfg(debug_assertions)]`, but the `#[cfg(test)]` unit tests below call it
/// directly, so it must also exist under `cargo test --release` (test on, debug-assertions off).
#[cfg(any(debug_assertions, test))]
pub fn verify_hir_stream(worker: &LocalWorkerState) {
    let n_types = worker.local_type_stream.len() as u32;
    // Declared basic blocks (a `BlockStart` per block id) — branch targets must land in this set.
    let blocks: std::collections::HashSet<u64> = worker
        .local_hir_stream
        .iter()
        .filter(|ins| ins.opcode == Opcode::BlockStart)
        .map(|ins| ins.imm)
        .collect();

    for (i, ins) in worker.local_hir_stream.iter().enumerate() {
        let i = i as u32;
        if ins.type_idx.0 != NO_TYPE {
            assert!(
                ins.type_idx.0 < n_types,
                "HIR type_idx {} out of bounds ({}) at instruction {i}",
                ins.type_idx.0,
                n_types
            );
        }
        if matches!(
            ins.opcode,
            Opcode::FieldLoad | Opcode::EnumPayloadLoad | Opcode::FieldAddr
        ) {
            assert_eq!(
                ins.operand2.0, 0,
                "HIR field access has an unexpected second operand at instruction {i}"
            );
        }
        if matches!(
            ins.opcode,
            Opcode::FieldLoad | Opcode::FieldStore | Opcode::FieldAddr
        ) {
            assert_ne!(
                ins.imm & crate::bytecode::FIELD_INDEX_FLAG,
                0,
                "HIR field instruction is missing FIELD_INDEX_FLAG at instruction {i}"
            );
        }
        match ins.opcode {
            // Binary: both operands read.
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::Shr
            | Opcode::Matmul
            | Opcode::Cmp
            | Opcode::Store
            | Opcode::FieldStore
            | Opcode::TensorIndex
            | Opcode::TensorRange
            | Opcode::TensorStore
            | Opcode::TensorDim
            // `PtrIndex` reads base+index; `PtrStore` reads place+value (#242).
            | Opcode::PtrIndex
            | Opcode::PtrStore => {
                assert!(
                    ins.operand1.0 < i && ins.operand2.0 < i,
                    "HIR operand not dominated at instruction {i}"
                );
            }
            // Unary: operand1 read.
            Opcode::Ret
            | Opcode::Cast
            | Opcode::Neg
            | Opcode::Not
            | Opcode::SlotLoad
            | Opcode::FieldLoad
            | Opcode::EnumPayloadLoad
            | Opcode::FieldAddr
            | Opcode::CheckAggregate
            | Opcode::TensorLoad
            | Opcode::TensorDataPtr
            | Opcode::Transfer
            | Opcode::Print
            | Opcode::Arg => assert!(
                ins.operand1.0 < i,
                "HIR operand not dominated at instruction {i}"
            ),
            Opcode::TensorDrop => assert!(
                ins.operand1.0 < i
                    && (ins.imm & crate::bytecode::TENSOR_DROP_FLAG == 0 || ins.operand2.0 < i),
                "HIR operand not dominated at instruction {i}"
            ),
            Opcode::CondBr => {
                assert!(
                    ins.operand1.0 < i,
                    "HIR cond not dominated at instruction {i}"
                );
                let then_b = ins.imm & 0xFFFF_FFFF;
                let else_b = ins.imm >> 32;
                assert!(
                    blocks.contains(&then_b) && blocks.contains(&else_b),
                    "HIR CondBr targets undeclared block(s) at instruction {i}"
                );
            }
            Opcode::Br => assert!(
                blocks.contains(&ins.imm),
                "HIR Br targets an undeclared block at instruction {i}"
            ),
            _ => {}
        }
    }
}

/// Whether `opcode` builds a new tensor, when its result is one, that its statement owns until
/// something takes it.
fn makes_a_fresh_tensor(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::TensorAlloc
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::Shr
            | Opcode::Neg
            | Opcode::Not
            | Opcode::Matmul
            | Opcode::TensorClone
            | Opcode::TensorTranspose
            | Opcode::TensorPad
            | Opcode::TensorMap
            | Opcode::TensorCast
    )
}

/// The `SpawnEnd` imm bit that says "the trip count below is a BLOCK count and the region uses
/// the two-level mapping" (Vx#379). The low 32 bits stay the trip.
pub const SPAWN_TWO_LEVEL: u64 = 1 << 62;

/// The `SpawnEnd` imm bit that says "the two-level region contains a COOPERATIVE thread loop"
/// (Vx#379 stage C) -- barriers INSIDE the thread loop. Such a kernel has NO serial schedule:
/// the 1x1 degeneracy that keeps every other proved region host-correct runs one thread's
/// whole walk before the next thread stages its rows, which is a different program. The
/// runtime must refuse to run it on the host rather than compute confidently wrong numbers.
pub const SPAWN_COOP: u64 = 1 << 61;

/// The `SpawnEnd` imm bit that says "the outermost loop runs in parallel, and its trip count is
/// known only at run time". The low 32 bits are then 0.
pub const SPAWN_RUN_TIME_TRIP: u64 = 1 << 60;

pub(crate) mod across;
mod affine;
use across::{across_block_lanes, blocks_loop, AcrossState};

#[cfg(test)]
mod tests;
