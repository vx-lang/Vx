//===- decl.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Abstract Syntax Tree nodes for declarations, including traits, structs, and functions.
//
//===----------------------------------------------------------------------===//

use super::*;
use crate::symbol::Symbol;

#[derive(Debug, PartialEq, Clone)]
pub enum GenericParam {
    /// A type parameter and the traits it is constrained by. Several are written
    /// `T : A + B`, and all of them have to hold; an unconstrained parameter has none.
    Type {
        name: Symbol,
        bounds: Vec<TraitBound>,
    },
    Const {
        name: Symbol,
        ty: Type,
    },
}

/// One bound on a type parameter: the trait, with the type arguments it is given and what its
/// associated types must be. `Sum<i64>` has one argument, `Iterator<Item = i64>` one binding,
/// and a plain `Ord` neither.
#[derive(Debug, PartialEq, Clone)]
pub struct TraitBound {
    pub trait_name: Symbol,
    pub args: Vec<Type>,
    pub bindings: Vec<(Symbol, Type)>,
}

impl TraitBound {
    /// A bound that names a trait and nothing more.
    pub fn named(trait_name: &str) -> Self {
        Self {
            trait_name: trait_name.into(),
            args: Vec::new(),
            bindings: Vec::new(),
        }
    }
}

impl std::fmt::Display for TraitBound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.trait_name)?;
        if self.args.is_empty() && self.bindings.is_empty() {
            return Ok(());
        }
        let args = self.args.iter().map(|a| a.to_string());
        let bindings = self.bindings.iter().map(|(n, t)| format!("{n} = {t}"));
        write!(
            f,
            "<{}>",
            args.chain(bindings).collect::<Vec<_>>().join(", ")
        )
    }
}

impl GenericParam {
    pub fn name(&self) -> &str {
        match self {
            GenericParam::Type { name, .. } => name,
            GenericParam::Const { name, .. } => name,
        }
    }
}

/// One side of a `where Reachable<A, B>` clause, as the program wrote it.
#[derive(Debug, PartialEq, Clone)]
pub struct ReachableSide {
    pub topology: Topology,
    /// The side is a bare name (`D`), not a `Topology::D` reference. A bare name must be a
    /// topology parameter of the function.
    pub bare: bool,
}

impl std::fmt::Display for ReachableSide {
    /// The side as the program wrote it: `D` or `Topology::CPU`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.bare {
            f.write_str(&self.topology.display_name())
        } else {
            write!(f, "{}", self.topology)
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct Function {
    pub name: Symbol,
    pub generics: Vec<GenericParam>,
    pub params: Vec<(Symbol, Type)>,
    /// Each local variable of the function, indexed by [`LocalId`]: the parameters first, in
    /// order. Empty until `number_locals` runs.
    pub locals: Vec<LocalInfo>,
    /// The parameters written `mut x : T`. The others, like a `let` without `mut`, cannot be
    /// assigned or borrowed `&mut`.
    pub mut_params: Vec<Symbol>,
    pub topology: Topology,
    pub return_type: Type,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    /// `where Reachable<S, D>` constraints: pairs of topologies that must have a transfer path
    /// in the cost graph. A side is a topology parameter (`D`) or a fixed topology
    /// (`Topology::CPU`). A clause with a parameter is checked at each call, and a clause with
    /// two fixed topologies is checked once, at the declaration.
    pub where_transfers: Vec<(ReachableSide, ReachableSide)>,
    /// `unsafe fn`: the function states a contract its caller must discharge, so a call needs an
    /// unsafe context. The body is not itself one (Rust 2024): an unsafe operation inside still
    /// needs its own `unsafe` block.
    pub is_unsafe: bool,
    /// `without invariant`: a helper of the file of a type with an invariant, which gets and gives
    /// back values whose invariant may not hold. Only code in that file can call it.
    pub without_invariant: bool,
    /// `pub fn` (any file can call the function), `pkg fn` (any file of its package) or
    /// neither (only its own file). docs/discussions/private_functions.md has the rules.
    pub visibility: crate::gid::Visibility,
    /// `extern fn`: the object file exports the function under its own name. A private function
    /// has internal linkage, and any other function is hidden (docs/lang/abi.md, section 4).
    pub exported: bool,
    pub body: Vec<Statement>,
    pub doc_comment: Option<String>,
    /// Where the function's name is written. A diagnostic about the function as a whole, such
    /// as an unused parameter, points here.
    pub span: Span,
    /// The file the function is written in, as the compiler was given it. Every diagnostic
    /// found while checking the function names it, wherever the check runs from: a generic
    /// instance checked from its caller still names the file it was written in. `None` for a
    /// function built in memory.
    pub file: Option<Symbol>,
    /// The package of `file`, as [`Program::package`] says.
    pub package: Option<Symbol>,
}

impl Function {
    /// Whether `name` is a topology parameter of the function (`<D : Topology>`).
    pub fn is_topology_param(&self, name: &str) -> bool {
        self.generics.iter().any(|g| match g {
            GenericParam::Type { name: n, bounds } => {
                n.as_ref() == name && bounds.iter().any(|b| b.trait_name.as_ref() == "Topology")
            }
            _ => false,
        })
    }

    pub fn clone_signature(&self, preserve_body: bool) -> Self {
        Self {
            locals: Vec::new(),
            name: self.name.clone(),
            generics: self.generics.clone(),
            params: self.params.clone(),
            mut_params: self.mut_params.clone(),
            topology: self.topology.clone(),
            return_type: self.return_type.clone(),
            requires: self.requires.clone(),
            ensures: self.ensures.clone(),
            where_transfers: self.where_transfers.clone(),
            is_unsafe: self.is_unsafe,
            visibility: self.visibility,
            exported: self.exported,
            without_invariant: self.without_invariant,
            body: if preserve_body || !self.generics.is_empty() {
                self.body.clone()
            } else {
                Vec::new()
            },
            doc_comment: self.doc_comment.clone(),
            span: self.span,
            file: self.file.clone(),
            package: self.package.clone(),
        }
    }
}

/// Where a declaration is written: its file, and the place of its name there. A diagnostic about
/// the declaration points at it. Two declarations compare equal whatever their places: one
/// machine file that a program reaches twice declares one memory space.
#[derive(Debug, Clone, Default)]
pub struct DeclPlace {
    pub file: Option<Symbol>,
    pub span: Span,
}

impl PartialEq for DeclPlace {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for DeclPlace {}

/// The fields that name the elements of a struct: `#[elements(data, len)]`. The elements are
/// `data[0..len]`, and the other fields of the struct are its header. Each index in that range
/// names a different memory location.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct StructElements {
    /// The field that points to the elements.
    pub data: Symbol,
    /// The field that holds the number of elements.
    pub len: Symbol,
}

impl StructElements {
    /// The step in a place path that names the elements apart from the fields.
    pub const PATH: &'static str = "elements";
}

#[derive(Debug, PartialEq, Clone)]
pub struct StructDecl {
    pub name: Symbol,
    pub generics: Vec<GenericParam>,
    pub fields: Vec<(Symbol, Type)>,
    /// The fields that give the elements, when the type names them with
    /// `#[elements(data, len)]`. The elements are a place apart from the fields.
    pub elements: Option<StructElements>,
    /// The `invariant` clauses, in which `self` is a value of the type. Only the module that
    /// declares a type with an invariant can change its fields.
    pub invariants: Vec<crate::syntax::Expr>,
    /// `pub`, `pkg` or neither, as for [`Function::visibility`]. A file that the level does not
    /// reach cannot name the struct.
    pub visibility: crate::gid::Visibility,
    /// The level of each field, in the order of `fields`.
    pub field_levels: Vec<FieldLevel>,
    pub place: DeclPlace,
    pub doc_comment: Option<String>,
}

/// The level to read a field and the level to change it, as in `pub get pkg set len : u64`. The
/// level to change is never more than the level to read.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct FieldLevel {
    pub read: crate::gid::Visibility,
    pub write: crate::gid::Visibility,
}

impl FieldLevel {
    /// A field that each file can read and change, as a field of a struct that the compiler
    /// makes.
    pub const PUBLIC: FieldLevel = FieldLevel {
        read: crate::gid::Visibility::Public,
        write: crate::gid::Visibility::Public,
    };

    /// The level as the program writes it before the field name, such as `pub get pkg set`.
    pub fn written(&self) -> String {
        use crate::gid::Visibility::*;
        let word = |v| match v {
            Private => "",
            Package => "pkg",
            Public => "pub",
        };
        match (self.read, self.write) {
            (Private, _) => "private".to_string(),
            (read, write) if read == write => format!("`{}`", word(read)),
            (read, Private) => format!("`{} get`", word(read)),
            (read, write) => format!("`{} get {} set`", word(read), word(write)),
        }
    }
}

impl StructDecl {
    /// The level of the field `name`, when the struct has that field.
    pub fn field_level(&self, name: &str) -> Option<FieldLevel> {
        assert_eq!(
            self.fields.len(),
            self.field_levels.len(),
            "the struct `{}` has a level for each field",
            self.name
        );
        let i = self.fields.iter().position(|(f, _)| f.as_ref() == name)?;
        Some(self.field_levels[i])
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct EnumDecl {
    pub name: Symbol,
    pub generics: Vec<GenericParam>,
    pub variants: Vec<(Symbol, Option<Vec<Type>>)>,
    /// `pub`, `pkg` or neither, as for [`Function::visibility`]. A file that the level does not
    /// reach cannot name the enum.
    pub visibility: crate::gid::Visibility,
    pub place: DeclPlace,
    pub doc_comment: Option<String>,
}

#[derive(Debug, PartialEq, Clone)]
pub struct ExternDecl {
    pub name: Symbol,
    /// `pub fn` or `pkg fn` in the `extern` block, as for [`Function::visibility`].
    pub visibility: crate::gid::Visibility,
    pub is_safe: bool,
    /// The memory parameters, the `M` of `fn f<M : Memory>(p : *mut f32 in Memory::M)`. Each
    /// call binds them to the memories of its pointer arguments.
    pub memories: Vec<Symbol>,
    pub params: Vec<(Symbol, Type)>,
    pub return_type: Type,
    /// The `ensures` clauses. The compiler trusts them, because it cannot read the body. Each one
    /// is a `frees` clause, a pointer clause or a clause about numbers.
    pub ensures: Vec<crate::syntax::Expr>,
    /// Where the declaration was written, so a diagnostic about the signature can point at it.
    pub span: Span,
    /// The file of the declaration, set as for the other items.
    pub file: Option<Symbol>,
    /// The package of `file`, as [`Program::package`] says.
    pub package: Option<Symbol>,
    /// The `///` lines above the declaration. Six library modules are nothing but an extern
    /// block, so without this they had no way to say what their functions do.
    pub doc_comment: Option<String>,
}

#[derive(Debug, PartialEq, Clone)]
pub struct MethodSignature {
    pub name: Symbol,
    /// The method's own type parameters, as in `fn fold<B>(..)`. Separate from the trait's.
    pub generics: Vec<GenericParam>,
    pub params: Vec<(Symbol, Type)>,
    /// The parameters written `mut`, as for a [`Function`].
    pub mut_params: Vec<Symbol>,
    pub return_type: Type,
    /// The `ensures` clauses. Each impl of the method gets them too, so each impl must keep them.
    pub ensures: Vec<crate::syntax::Expr>,
    /// The default body, when the trait writes one instead of a `;`. An impl that does not
    /// provide the method gets a copy of this, with `Self` replaced by the type it is
    /// implemented for. `None` means the method is required.
    pub default_body: Option<Vec<crate::syntax::Statement>>,
    /// The `///` lines above the signature. A trait's methods are the public surface of the
    /// types that implement it, so this is where most of the library's documentation belongs.
    pub doc_comment: Option<String>,
}

#[derive(Debug, PartialEq, Clone)]
pub struct TraitDecl {
    pub name: Symbol,
    pub generics: Vec<GenericParam>,
    pub methods: Vec<MethodSignature>,
    /// `type Item;`. A name the trait's signatures may write as `Self::Item`, which every
    /// impl binds to a type of its own.
    pub assoc_types: Vec<Symbol>,
    /// `pub`, `pkg` or neither, as for [`Function::visibility`]. A file that the level does not
    /// reach cannot name the trait.
    pub visibility: crate::gid::Visibility,
    /// `pub sealed trait`: each file can use the trait, and only its own package can implement it.
    pub sealed: bool,
    pub place: DeclPlace,
}

#[derive(Debug, PartialEq, Clone)]
pub struct ImplBlock {
    pub generics: Vec<GenericParam>,
    pub trait_name: Option<Symbol>,
    /// The trait's own type arguments: `[i64]` for `impl Iterator<i64> for Range`. Needed
    /// to substitute the trait's parameters into a default body's signature.
    pub trait_args: Vec<Type>,
    pub target_type: Type,
    pub methods: Vec<Function>,
    /// `type Item = i64;`. What this impl binds each of the trait's associated types to.
    pub assoc_bindings: Vec<(Symbol, Type)>,
    /// The methods in `methods` that were copied from the trait's default bodies rather than
    /// written in this impl. They are checked only when something calls them, as Rust checks a
    /// default's bounds only at the call: `Iterator::sum` needs `Sum` on the item type, and an
    /// iterator over structs must still compile when it never calls `sum`.
    pub copied_defaults: Vec<Symbol>,
    /// `unsafe impl`: the programmer states a fact that the compiler cannot check. Only
    /// `Send` and `Sync` take it.
    pub is_unsafe: bool,
    /// `extern impl`: an impl in a file that does not declare its type.
    pub is_extern: bool,
    /// `Package` for `pkg impl`, which only its own package can use. `Public` for an impl with
    /// no level: it then has the level of its trait.
    pub visibility: crate::gid::Visibility,
    /// At the `impl` keyword.
    pub place: DeclPlace,
}

impl ImplBlock {
    pub fn clone_signature(&self) -> Self {
        Self {
            generics: self.generics.clone(),
            trait_name: self.trait_name.clone(),
            trait_args: self.trait_args.clone(),
            target_type: self.target_type.clone(),
            assoc_bindings: self.assoc_bindings.clone(),
            copied_defaults: self.copied_defaults.clone(),
            is_unsafe: self.is_unsafe,
            is_extern: self.is_extern,
            visibility: self.visibility,
            place: self.place.clone(),
            // Always preserve method bodies: methods only exist in impl blocks, so
            // method-call monomorphization clones the body from the type-check env
            // (env.impls). Dropping it (as the signature clone does for free
            // functions, whose bodies come from `program.functions`) yields an
            // empty method body and invalid IR. See GitHub #146.
            methods: self
                .methods
                .iter()
                .map(|m| m.clone_signature(true))
                .collect(),
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct ImportDecl {
    pub path: Vec<Symbol>,
}

#[derive(Debug, PartialEq, Clone)]
pub struct MacroDefDecl {
    pub name: Symbol,
    pub rules: Vec<MacroRule>,
    pub span: Span,
}

#[derive(Debug, PartialEq, Clone)]
pub struct MacroRule {
    pub matcher: Vec<TokenTree>,
    pub transcriber: Vec<TokenTree>,
}

/// A byte quantity, e.g. `256 KB`, normalized to bytes (binary multipliers: `KB` = 1024).
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct ByteSize(pub u64);

/// The denominator of a bandwidth rate.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum RatePer {
    /// `/s`
    Second,
    /// `/cyc`
    Cycle,
}

/// A bandwidth, e.g. `8 TB/s` or `128 B/cyc`; the numerator is normalized to bytes.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Bandwidth {
    pub bytes: u64,
    pub per: RatePer,
}

/// How a memory space is managed (the transfer checker uses this to decide the obligation).
#[derive(Debug, PartialEq, Eq, Clone, Copy, Default)]
pub enum Management {
    /// Programmer-managed: movement in/out requires an explicit `transfer`.
    Explicit,
    /// Hardware-cached: movement may be implicit. The default.
    #[default]
    Cached,
}

/// How data physically crosses into a space from its parent, which decides how a multi-hop walk
/// composes.
///
/// Measured on two architectures, and the law tracks this property rather than the machine:
///
///   H100  HBM->L2->SMEM   streamed (cp.async)     bottleneck fits  -13.9%
///   H100  L1->REG->SMEM   sequenced               sum fits          -9.3%
///   M4    L2->REG->SMEM   sequenced               sum fits         +13.2%
///   M4    HBM->REG->SMEM  sequenced               sum fits          +2.7%
///
/// `within:` says one space contains another; it does not say whether crossing that boundary is a
/// hardware path or a pair of instructions. Without this distinction any single global law is
/// wrong on half the routes -- summing overstates a streamed route by ~67%, and taking the
/// bottleneck understates a sequenced one by ~49%. Same mistake, opposite directions.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Default)]
pub enum Crossing {
    /// A load into a register followed by a store back out. The instructions genuinely happen one
    /// after the other, so the legs genuinely add.
    ///
    /// The default, deliberately: it is what the algebra has always done, so introducing this
    /// property changes no prediction anywhere and the frozen cells stay byte-identical. Declaring
    /// `streamed` is then an explicit, dated machine-file edit with a localized effect, rather than
    /// a silent model change that moves 240 cells at once.
    #[default]
    Sequenced,
    /// A hardware engine fills the destination without passing through registers (Hopper's
    /// `cp.async`, a DMA). Nothing stages, so the narrowest leg alone sets the rate.
    Streamed,
}

/// The execution level at which a memory space is private / replicated. Ordered broadest to
/// narrowest — locality *narrows* going down a `within:` hierarchy (a per-SM space sits inside
/// a per-device space, never the reverse). Lets `capacity` be read as a per-scope budget:
/// a `Sm`-scoped 256 KB is one SM's TMEM, not a global pool.
#[derive(Debug, PartialEq, Eq, Clone, Copy, PartialOrd, Ord)]
pub enum Scope {
    /// The whole device (HBM, L2).
    Device,
    /// One streaming multiprocessor (SMEM, TMEM).
    Sm,
    /// One cooperative thread array / thread block.
    Cta,
    /// One thread (registers).
    Thread,
}

/// A first-class memory-space declaration:
/// `Memory <Name> { within:, capacity:, bandwidth:, managed:, granule: }`.
///
/// Carried on the AST (`Program.memories`) and indexed by `GlobalAstEnv` for semantic
/// analysis; codegen reads it from the `Program`. Deliberately *not* registered in a
/// process-global registry (unlike topologies), so declarations cannot leak between
/// compilations.
#[derive(Debug, PartialEq, Clone)]
pub struct MemoryDecl {
    pub name: Symbol,
    /// `within: Memory::X` — the parent space in the hierarchy tree; `None` for a root.
    pub parent: Option<MemorySpace>,
    pub capacity: Option<ByteSize>,
    pub bandwidth: Option<Bandwidth>,
    /// `clock: 1.98 GHz` — the clock a `B/cyc` bandwidth on this space is denominated in, in Hz.
    ///
    /// Required to convert this space's rate against a `B/s` one. Without it a path that mixes
    /// `B/cyc` and `B/s` is not derivable, because inventing a clock is exactly the silent
    /// conversion PREDICTIONS.md decision 5 forbids.
    pub clock_hz: Option<u64>,
    pub managed: Management,
    pub granule: Option<ByteSize>,
    /// `alignment: 128 B` -- the least alignment of a tensor in this space. A tensor can ask
    /// for more with `.aligned(N)`.
    pub alignment: Option<ByteSize>,
    /// The execution level this space is private to (`scope: sm` etc.); `None` = unscoped.
    pub scope: Option<Scope>,
    /// `replicas: 132` — how many instances of this space the device contains.
    ///
    /// A scoped space's `bandwidth:` is the rate of ONE instance, while an enclosing device-scoped
    /// space quotes an aggregate. Composing the two without this count silently adds a per-SM rate
    /// to a device-wide one, which is how `L2->SMEM` stayed at -87% even after the containment fix:
    /// L2's 12 TB/s is 6060 B/cyc device-wide against SMEM's 128 per SM, so the larger term simply
    /// vanished.
    pub replicas: Option<u64>,
    /// `overcommit`: opt out of the *cumulative* budget error — the working set placed here may
    /// exceed `capacity` (downgraded to a warning). The programmer asserts the tiles do not all
    /// coexist, so the conservative sum should not block them.
    pub overcommit: bool,
    /// `crossing: streamed` -- how data enters this space from its parent, which decides whether a
    /// walk through it sums its legs or takes the slowest. Defaults to `sequenced`,
    /// which is the pre-existing behaviour.
    pub crossing: Crossing,
    /// `node: 1` -- the NUMA node this space's memory physically lives on.
    ///
    /// The one field here a backend has to ACT on rather than check against. Every other
    /// property describes the space so the compiler can admit or refuse a placement; this one
    /// says where to put the bytes, and a runtime that ignores it hands back memory on
    /// whichever node happened to fault first. The space name cannot carry it: a name reaches
    /// the backend as a hash, and two nodes of one machine are otherwise indistinguishable.
    ///
    /// `None` means the space is not a NUMA domain, which is every space on every accelerator
    /// in fleet/ -- a GPU has one memory and nothing to choose between.
    pub numa_node: Option<u64>,
    pub place: DeclPlace,
    pub doc_comment: Option<String>,
}

/// `impl Transfer<Memory::A, Memory::B> for Topology::X { fn ... }` — a transfer lowering: the
/// code a movement across this edge emits, written in Vx and compiled by our own front end
/// (docs/custom_transfer_contract.md).
///
/// Distinct from the two existing `transfer` forms on purpose. The topology clause
/// (`transfer Memory::A -> Memory::B : cost`) declares that an edge EXISTS and what it costs; the
/// expression (`transfer(x, Memory::B)`) asks for a movement. This declares HOW the movement is
/// performed — and its `relaxed|sync` grade, its aliasing and its overhead are eventually read off
/// the body rather than declared, which is what supersedes the edge clause's declared marker.
///
/// The `for Topology::X` clause is required. Without it a lowering was keyed on the edge pair
/// alone, across the whole compilation — so an A100 and an H100 could not both implement
/// `Memory::L2 -> Memory::SMEM` even though `cp.async` and TMA are different instructions and
/// each machine file declares that edge for itself. The edge clause always lived inside a
/// `Topology { ... }` block; only the `impl` had escaped its machine.
#[derive(Debug, PartialEq, Clone)]
pub struct TransferImplDecl {
    /// The edge this lowering implements, `from -> to`. Checked against the declared edges of
    /// `topology`: a lowering for an edge that topology does not declare is meaningless.
    pub from: MemorySpace,
    pub to: MemorySpace,
    /// The machine this lowering is for. A lowering is code for one part's edge, so it names
    /// that part; two topologies may implement the same edge differently.
    pub topology: crate::syntax::Topology,
    /// The lowering's functions, `fn move(...)` by convention. Parsed as ordinary Vx functions,
    /// and treated as such downstream: macro-expanded, structurally checked (E6015), and
    /// type-checked like impl methods (#353). Not yet emitted as code, and the `raw::`
    /// primitive obligations are not yet enforced. Which shapes are legal (copy fills a `dst`;
    /// an alias returns a view) is sema's question, not the parser's, so the parser accepts any
    /// `fn` items here.
    pub methods: Vec<Function>,
    /// At the `impl` keyword.
    pub place: DeclPlace,
    pub doc_comment: Option<String>,
}

/// A top-level `const NAME : T = value;`. Its value is known while compiling, and each use
/// of `NAME` is replaced by it, as a literal of type `T`.
#[derive(Debug, PartialEq, Clone)]
pub struct ConstDecl {
    pub name: Symbol,
    pub ty: Type,
    pub expr: Expr,
    pub span: Span,
    /// `pub`, `pkg` or neither, as for [`Function::visibility`]. A file that the level does not
    /// reach cannot name the constant.
    pub visibility: crate::gid::Visibility,
    /// The file of the constant, set as for the other items.
    pub file: Option<Symbol>,
    pub doc_comment: Option<String>,
}

#[derive(Debug, PartialEq, Clone)]
pub struct Program {
    /// Macro calls written where an item goes, rather than inside a function body. They are
    /// held here between parsing and macro expansion, which replaces each one with the items
    /// it produced and empties this list.
    pub item_macros: Vec<crate::syntax::stmt::MacroCallStmt>,
    pub module_path: Symbol,
    /// The path this module was read from, as the compiler was given it or as the import
    /// search found it. Diagnostics name it. `None` for a program built in memory.
    pub file: Option<Symbol>,
    /// The package the module belongs to: `core`, `std`, a package given with `--package`, or
    /// the empty name for the files of the program itself. A `pkg fn` is visible to each
    /// file of its package. `None` for a program built in memory.
    pub package: Option<Symbol>,
    /// The module is a file of the standard library. Of its functions with a type error, only
    /// those that the program uses report the error. Every other module reports all its errors.
    pub standard_library: bool,
    pub imports: Vec<ImportDecl>,
    pub macros: Vec<MacroDefDecl>,
    pub externs: Vec<ExternDecl>,
    pub structs: Vec<StructDecl>,
    pub enums: Vec<EnumDecl>,
    pub traits: Vec<TraitDecl>,
    pub impls: Vec<ImplBlock>,
    pub functions: Vec<Function>,
    /// Top-level `const` items.
    pub consts: Vec<ConstDecl>,
    /// User-defined topologies declared in this program (`Topology <Name> { ... }`). Like
    /// `memories`, the full descriptors live here on the AST — *not* a process-global registry —
    /// so declarations never leak between compilations and the parallel pipeline needs no lock.
    /// Sema indexes them via `GlobalAstEnv` and seeds the per-compilation transfer cost graph.
    pub topologies: Vec<crate::arch::TopologyDecl>,
    /// User-defined memory spaces declared in this program (`Memory <Name> { ... }`). Unlike
    /// topologies, the full descriptors live here on the AST (not a global registry); sema
    /// indexes them via `GlobalAstEnv` and codegen reads them from the `Program`.
    pub memories: Vec<MemoryDecl>,
    /// Transfer lowerings declared in this program (`impl transfer A -> B { ... }`). Parsed and
    /// carried; nothing consumes them yet — the checks in docs/custom_transfer_contract.md land
    /// against this field.
    pub transfer_impls: Vec<TransferImplDecl>,
    /// For each macro expansion in this module, by its id less 1: where to report the code that
    /// it wrote. It is the macro call when another module declares the macro, because the
    /// places in that code are in the other file. `None` keeps the places in the code.
    pub macro_call_sites: Vec<Option<crate::syntax::Span>>,
    /// For each macro expansion in this module, by its id less 1: the module that defines the
    /// macro whose body wrote the tokens, or `None` for this module. A name has the privileges
    /// of that module (docs/lang/visibility.md, section 4, rule 3).
    pub macro_homes: Vec<Option<Symbol>>,
    /// For each macro expansion in this module, by its id less 1: a place in the file of the
    /// module in `macro_homes` that holds the tokens. A macro moves the tokens of an argument to
    /// where its body uses them, so their place is the macro call that holds them. `None` keeps
    /// the places in the tokens.
    pub macro_written_at: Vec<Option<crate::syntax::Span>>,
    /// The package of this module, when `vxc --no-trusted-code` names it. Trusted code in the
    /// module is then an error.
    pub no_trusted_code: Option<Symbol>,
}

pub type VxModule = Program;
pub type VxFunction = Function;

impl Program {
    pub fn add(&mut self, func: VxFunction) {
        self.functions.push(func);
    }

    /// Give every function and declaration in the program the program's file. Run after macro
    /// expansion, which can add items the parser never saw.
    pub fn name_file_on_items(&mut self) {
        let file = self.file.clone();
        let functions = self.functions.iter_mut();
        let methods = self.impls.iter_mut().flat_map(|i| i.methods.iter_mut());
        let lowerings = self
            .transfer_impls
            .iter_mut()
            .flat_map(|t| t.methods.iter_mut());
        for f in functions.chain(methods).chain(lowerings) {
            f.file = file.clone();
            f.package = self.package.clone();
        }
        let places = self.structs.iter_mut().map(|s| &mut s.place);
        let places = places.chain(self.enums.iter_mut().map(|e| &mut e.place));
        let places = places.chain(self.traits.iter_mut().map(|t| &mut t.place));
        let places = places.chain(self.impls.iter_mut().map(|i| &mut i.place));
        let places = places.chain(self.memories.iter_mut().map(|m| &mut m.place));
        let places = places.chain(self.topologies.iter_mut().map(|t| &mut t.place));
        let places = places.chain(self.transfer_impls.iter_mut().map(|t| &mut t.place));
        for place in places {
            place.file = file.clone();
        }
        for ext in &mut self.externs {
            ext.file = file.clone();
            ext.package = self.package.clone();
        }
        for c in &mut self.consts {
            c.file = file.clone();
        }
    }

    pub fn clone_signature(&self) -> Self {
        Self {
            module_path: self.module_path.clone(),
            file: self.file.clone(),
            package: self.package.clone(),
            standard_library: self.standard_library,
            // Not carried: a signature-only copy is taken after expansion, when the list is
            // already empty, and carrying it would expand the same call a second time.
            item_macros: Vec::new(),
            imports: self.imports.clone(),
            macros: self.macros.clone(),
            externs: self.externs.clone(),
            structs: self.structs.clone(),
            enums: self.enums.clone(),
            traits: self.traits.clone(),
            impls: self.impls.iter().map(|i| i.clone_signature()).collect(),
            functions: self
                .functions
                .iter()
                .map(|f| f.clone_signature(false))
                .collect(),
            consts: self.consts.clone(),
            topologies: self.topologies.clone(),
            memories: self.memories.clone(),
            // Lowering bodies are KEPT, unlike `functions`/`impls`. They used to be stripped
            // for the same reason as everything else -- the signature clone exists so the
            // parallel pipeline can share a light Program -- but a lowering's body is now a
            // fact the checker reads at every transfer site: it is what the traffic count is
            // derived FROM (#353). Stripped, the count came back as zero bytes with no
            // indication anything was missing, which is the failure a derived figure must
            // never have. They are copy loops, a few statements each; the weight argument
            // does not survive contact with needing them.
            transfer_impls: self
                .transfer_impls
                .iter()
                .map(|t| TransferImplDecl {
                    from: t.from.clone(),
                    to: t.to.clone(),
                    topology: t.topology.clone(),
                    methods: t.methods.iter().map(|f| f.clone_signature(true)).collect(),
                    place: t.place.clone(),
                    doc_comment: t.doc_comment.clone(),
                })
                .collect(),
            macro_call_sites: self.macro_call_sites.clone(),
            macro_homes: self.macro_homes.clone(),
            macro_written_at: self.macro_written_at.clone(),
            no_trusted_code: self.no_trusted_code.clone(),
        }
    }
}
