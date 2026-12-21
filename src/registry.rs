//===- registry.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file manages the central Module Registry for the Vx compiler.
// It handles the storage and retrieval of loaded modules, tracks dependencies to
// prevent circular imports, and maintains a unified namespace for functions and
// types across the entire project.
//
//===----------------------------------------------------------------------===//
use petgraph::algo::toposort;
use petgraph::graph::DiGraph;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::gid::TypeId;

/// Structural layout definition of a nominal type.
#[derive(Debug, Clone)]
pub struct TypeDefinition {
    pub id: TypeId,
    pub name: String,
    pub size_bytes: usize,
    pub align_bytes: usize,
    /// Per-field byte offsets/sizes in declaration order (structs only; empty for
    /// enums or when the layout is not yet computable). See `crate::layout` (#199).
    pub fields: Vec<crate::layout::FieldLayout>,
    /// Dependencies represent the types embedded directly (by-value) within this type.
    /// Used to detect infinite-sized recursive structs.
    pub by_value_dependencies: Vec<TypeId>,
}

/// The signature a call site needs: the callee's GID (its stable identity), its parameter types, its
/// return type, and its return-provenance code. Lets the flat-HIR lowerer resolve a call `f(..)` --
/// identify the callee and type the result -- from the frozen registry it already holds, without a
/// name->AST walk (#198); and lets the borrow checker reborrow-track and provenance-refine an
/// *imported* call whose AST is absent (#265 step 7).
#[derive(Debug, Clone, PartialEq)]
pub struct FnSig {
    pub gid: TypeId,
    /// Parameter types in declaration order. The borrow checker needs each parameter's reference-ness
    /// to decide reborrow conflicts for a call resolved from the registry (no AST). Enriched for the
    /// cross-module borrow check; also the enrichment #219's imported-call type-check flip needs.
    pub params: Vec<crate::syntax::Type>,
    pub ret_ty: crate::syntax::Type,
    /// The return-provenance code (`hir::provenance::encode_return_provenance`): which parameter an
    /// imported reference return derives from — `0` none, `1..=4` parameter slot 0..3, `7` conservative
    /// top. Read at a cross-module call site in place of the AST-only `return_provenances` side table
    /// (empty for imports). A conservative refinement by construction, so it is never unsound (#265).
    pub ret_prov: u8,
    /// `unsafe fn`: a call needs an unsafe context. Carried here, not in the GID, because marking a
    /// function unsafe states a contract rather than changing what the function is -- the same
    /// reason `ret_prov` lives here.
    pub is_unsafe: bool,
    /// The length of an `ensures valid(return, n)`, when it is a parameter or a number. The code
    /// generator tells LLVM after each call that the result points at `n` elements.
    pub ret_valid: Option<crate::hir::check::pointer_clauses::Length>,
    /// Which files can call the function. A program that links the function through a `.vxlib`
    /// interface is another compile, so it can call only a `pub` function.
    pub visibility: crate::gid::Visibility,
    /// The name of the file that declares the function, with no folder, for the error that
    /// refuses a call of a function that is not `pub`.
    pub file: Option<crate::symbol::Symbol>,
}

/// The GID of the `extern` function `name`. An `extern` names a global symbol that links by name,
/// so its GID is the name alone, in module 0.
pub fn extern_gid(name: &str) -> TypeId {
    TypeId::new(
        0,
        crate::hash::DefPath::Named(name).compute_symbol_hash(),
        0,
        0,
    )
}

impl FnSig {
    /// A function of an `extern` block, which follows the C ABI.
    pub fn is_extern(&self, name: &str) -> bool {
        self.gid == extern_gid(name)
    }
}

/// The name of the file `path`, with no folder. An interface keeps only this name, so that it
/// does not depend on the folder of the build.
pub fn file_name_only(path: &crate::symbol::Symbol) -> crate::symbol::Symbol {
    std::path::Path::new(path.as_ref())
        .file_name()
        .map(|name| crate::symbol::Symbol::from(name.to_string_lossy().as_ref()))
        .unwrap_or_else(|| path.clone())
}

/// The generic field-type information the flat path needs to resolve a member access *through a
/// (monomorphized) generic aggregate* — e.g. `self.data` on a `Vec<i32>` yields `*mut i32` by
/// substituting the instance's type arguments into the base struct's declared field types. The
/// frozen `layouts` deliberately erase a pointer field's pointee (every pointer is `FieldTy::Opaque`,
/// pointer-sized), so this carries the AST field `Type`s the substitution needs — the flat-path
/// analogue of the AST codegen's `gen.structs`. Keyed by the *base* struct's GID (`Vec<i32>`'s entry
/// sits under `Vec`'s TypeId), so two modules' same-named structs never collide (#291). (#242)
#[derive(Debug, Clone, PartialEq)]
pub struct StructFields {
    /// Generic parameter names in declaration order (`[T]` for `Vec<T>`) — the substitution keys.
    pub generics: Vec<crate::symbol::Symbol>,
    /// Which files can name the struct.
    pub level: TypeLevel,
    /// Each field's name and *declared* (possibly generic) AST type, in declaration order.
    pub fields: Vec<(crate::symbol::Symbol, crate::syntax::Type)>,
    /// The level of each field, in the order of `fields`.
    pub field_levels: Vec<crate::syntax::FieldLevel>,
}

impl StructFields {
    /// The level of the field `name`, when the struct has that field.
    pub fn field_level(&self, name: &str) -> Option<crate::syntax::FieldLevel> {
        assert_eq!(
            self.fields.len(),
            self.field_levels.len(),
            "a struct has a level for each field"
        );
        let i = self.fields.iter().position(|(f, _)| f.as_ref() == name)?;
        Some(self.field_levels[i])
    }
}

/// The level of a struct or an enum, and the name of its file with no folder. A program that
/// links the type through a `.vxlib` is another compile, so it can name only a `pub` type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeLevel {
    pub visibility: crate::gid::Visibility,
    pub file: Option<crate::symbol::Symbol>,
}

/// A trait, for the interface file: its level and what each impl of it must give.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitSig {
    pub level: TypeLevel,
    /// `pub sealed trait`: only the package of the trait can implement it.
    pub sealed: bool,
    pub generics: Vec<crate::symbol::Symbol>,
    /// `type Item;`: a type that each impl binds.
    pub assoc_types: Vec<crate::symbol::Symbol>,
    pub methods: Vec<TraitMethodSig>,
}

/// A method of a trait, for the interface file.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitMethodSig {
    pub name: crate::symbol::Symbol,
    pub params: Vec<crate::syntax::Type>,
    pub ret_ty: crate::syntax::Type,
    /// Whether the trait gives a default body, so that an impl can leave the method out.
    pub has_default: bool,
}

/// A `const` with a number or `bool` type, for the interface file. A program that links the
/// library uses the value in place of the name.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstSig {
    pub level: TypeLevel,
    pub ty: crate::syntax::ElementType,
    /// The value as a literal of `ty`, such as `4`, `-1`, `0.5` or `true`. `Err` says why the
    /// interface cannot hold the value, for the report of `--emit-interface`.
    pub value: Result<crate::symbol::Symbol, String>,
}

/// A data-carrying enum's declaration for the flat path: its generic parameter names and each
/// variant's name + declared payload types (empty for a payload-free variant). The flat path
/// substitutes a monomorphized instance's type arguments into the payload types to compute the
/// concrete `{ i32 tag, payload… }` layout (`Option<i32>` -> `{ i32, i32 }`). Variant order is the
/// declaration order, so a variant's index is its discriminant ordinal. (#242)
#[derive(Debug, Clone)]
pub struct EnumData {
    pub generics: Vec<crate::symbol::Symbol>,
    pub variants: Vec<(crate::symbol::Symbol, Vec<crate::syntax::Type>)>,
}

/// A function's precompiled flat-HIR body, keyed in the registry by the function's GID. Self-contained
/// so the flat codegen needs one lookup, not a join: it carries the signature (`emit_function_mlir`
/// reads `params` + `ret_ty` to emit the MLIR header) alongside the instruction + type streams. Only
/// non-generic bodies -- whose `types` are already global content-hash GIDs -- are portable across a
/// compile boundary.
#[derive(Debug, Clone)]
pub struct FnBody {
    /// The MLIR symbol / mangled emit name of the function.
    pub name: crate::symbol::Symbol,
    pub params: Vec<crate::syntax::Type>,
    pub ret_ty: crate::syntax::Type,
    /// An `extern fn`: C calls it by its name, so a copy in another compile follows the C ABI too.
    pub exported: bool,
    pub hir: Vec<crate::bytecode::HirInstruction>,
    /// The body's type stream (global GIDs), indexed by each instruction's `type_idx`.
    pub types: Vec<TypeId>,
}

/// The globally frozen type registry for parallel compilation phases.
#[derive(Debug, Clone)]
pub struct ImmutableGlobalRegistry {
    pub(crate) aggregate_identities: std::sync::Arc<crate::layout::identity::AggregateIdentities>,
    pub layouts: FxHashMap<TypeId, TypeDefinition>,
    pub module_indices: FxHashMap<u64, FxHashMap<crate::symbol::Symbol, TypeId>>,
    /// Function signatures by name, for call resolution in the flat HIR. A name defined in more than
    /// one module (distinct GIDs) is omitted -- the name-keyed map can't disambiguate, so such a
    /// call declines rather than resolving to the wrong callee (mirrors the struct-GID policy).
    pub fn_sigs: FxHashMap<crate::symbol::Symbol, FnSig>,
    /// Method signatures keyed by `(receiver type GID, method name)`, minted from `impl` blocks. This
    /// is the GID-keyed replacement for walking borrowed AST `ImplBlock`s in `GlobalAstEnv`: method
    /// resolution (`x.exp()`) becomes a table lookup `(type-of-x GID, "exp") -> FnSig`.
    pub methods: FxHashMap<(TypeId, crate::symbol::Symbol), FnSig>,
    /// Precompiled flat-HIR bodies keyed by function GID -- the `body_of` backing. **Empty in a
    /// from-scratch compile** (the live pipeline keeps bodies in the per-worker streams); populated
    /// only when a registry is *deserialized from a `.vxlib` artifact*, so a downstream compile can
    /// link an imported module's bodies without its AST.
    pub bodies: FxHashMap<TypeId, FnBody>,
    /// Payload-free (C-like) enums, keyed by name, mapping to their variant names *in declaration
    /// order* — so the flat lowerer resolves a variant to its discriminant ordinal (`Color::Green` ->
    /// `1`) without walking the AST. Only enums whose every variant is payload-free are listed; a
    /// data-carrying (tagged-union) enum is omitted, so constructing/matching one declines to the AST
    /// path (#227). Populated by `build_frozen_registry` and when deserialized from a `.vxlib`.
    pub enum_variants: FxHashMap<crate::symbol::Symbol, Vec<crate::symbol::Symbol>>,
    /// The level of each enum of `enum_variants`, by name.
    pub enum_levels: FxHashMap<crate::symbol::Symbol, TypeLevel>,
    /// Base struct declarations keyed by name, carrying each field's *declared* (possibly generic)
    /// AST type — the field `Type`s the frozen `layouts` erase (a pointer field becomes `Opaque`).
    /// The flat path substitutes a monomorphized instance's type arguments into these to recover a
    /// pointer field's pointee (`self.data : *mut T` → `*mut i32`), mirroring the AST codegen's
    /// `gen.structs`. Keyed by the base struct's GID — not its name — so two artifacts' same-named
    /// structs occupy distinct entries and the merge stays order-independent (#291). Resolve a bare
    /// name through `struct_fields_of` / `resolve_unique_nominal`. Populated by
    /// `build_frozen_registry` and when deserialized from a `.vxlib` (#219/#242).
    pub structs: FxHashMap<TypeId, StructFields>,
    /// The structs of `structs` that have an invariant. An interface cannot carry the invariant
    /// yet, so it leaves these structs out.
    pub structs_with_invariants: FxHashSet<TypeId>,
    /// Data-carrying (tagged-union) enum declarations keyed by name, carrying each variant's *declared*
    /// (possibly generic) payload types + the enum's generic parameters. A monomorphized instance
    /// (`Option<i32>`) has an instance-dependent layout (`{ i32 tag, i32 payload }`) that the frozen
    /// `layouts` can't hold (the base is generic), so the flat path substitutes the instance's type
    /// arguments into these to synthesize the concrete `{ tag, payload }` aggregate — the tagged-union
    /// analogue of `structs`. Populated by `build_frozen_registry`; empty when deserialized. (#242)
    pub enum_data: FxHashMap<crate::symbol::Symbol, EnumData>,
    /// Book-keeping for `merge_from`'s name-keyed tables: which keys came from an imported
    /// interface (own entries always win over imports) and which are poisoned by an
    /// import-vs-import conflict (the name then resolves in *neither* artifact, whatever order
    /// they merged in). Merge-session state only — never serialized (#291).
    pub merge_state: MergeState,
    /// Each trait by name, with its level and the signatures of its methods. A program that
    /// links a library through its `.vxlib` cannot use the traits yet. The API diff compares them.
    pub traits: FxHashMap<crate::symbol::Symbol, TraitSig>,
    /// Each `const` with a number or `bool` type, by name, with its level and value.
    pub consts: FxHashMap<crate::symbol::Symbol, ConstSig>,
    /// The program's `const` tables, sorted by name, so that an instruction reading one can name
    /// it by its position. Filled by `build_frozen_registry`; empty when deserialized from a
    /// `.vxlib`.
    pub const_tables: Vec<ConstTable>,
    /// Base name -> layout GID, for [`Self::layout_gid_by_base_name`]. Built wherever `layouts`
    /// is: at the freeze, after a merge, and when an interface is deserialized. Eager rather than
    /// on first use, because the registry is shared read-only across every worker and a compiler
    /// with no shared mutable state has nowhere to build one lazily.
    pub(crate) layout_by_base_name: LayoutNameIndex,
}

/// The base-name index over declarations: `Some(gid)` for a unique, complete layout.
/// Incomplete declarations also count when deciding whether a name is ambiguous.
/// The table length detects an index that needs rebuilding.
#[derive(Debug, Clone, Default)]
pub struct LayoutNameIndex {
    built_from: usize,
    by_base_name: FxHashMap<String, Option<TypeId>>,
}

impl LayoutNameIndex {
    pub fn build(layouts: &FxHashMap<TypeId, TypeDefinition>) -> Self {
        let identities = crate::layout::identity::AggregateIdentities::from_layouts(layouts);
        let by_base_name = layouts
            .values()
            .map(|def| {
                let id = identities
                    .resolve_base(def.name.as_str().into())
                    .map(|(_, id)| id)
                    .filter(|id| layouts[id].align_bytes != 0);
                (def.name.clone(), id)
            })
            .collect();
        Self {
            built_from: layouts.len(),
            by_base_name,
        }
    }
}

/// A top-level `const` tensor: a table of numbers known while compiling, such as
/// `const POWERS : Tensor<i64, [4]> = [1, 10, 100, 1000];`. It becomes one read-only global in
/// the module, which every use reads from.
///
/// A top-level `static` is held here too. `static LIMIT : i32 = 40;` becomes one read-only
/// global that holds one value, and `len` is `None` for it.
#[derive(Debug, Clone)]
pub struct ConstTable {
    pub name: crate::symbol::Symbol,
    pub elem: crate::syntax::ElementType,
    /// The number of elements of a table. `None` for a `static` that holds one value.
    pub len: Option<usize>,
    /// Each element as MLIR writes it inside `dense<[..]>`: a float as its bits in hex, so no
    /// digit is rounded twice, an integer as a signed decimal of its width, and a `bool` as
    /// `true` or `false`.
    pub values: Vec<String>,
    /// The item was written with `static`, not `const`.
    pub is_static: bool,
}

impl ConstTable {
    /// The global `decl` declares: a table, or the one value of a `static`. `Ok(None)` when
    /// `decl` is a `const` number or `bool`, which has no global. `Err` with the reason when
    /// this compiler cannot build the global yet.
    pub fn from_decl(decl: &crate::syntax::ConstDecl) -> Result<Option<ConstTable>, String> {
        use crate::syntax::{Dim, ElementType::*, Expr, Type, UnaryOp};
        let (elem, len, elements): (_, _, Vec<&Expr>) = match &decl.ty {
            Type::Tensor(elem, dims, placement) => {
                if placement.is_some() {
                    return Err("cannot be placed: a table lives with the program".into());
                }
                let len = match dims.as_slice() {
                    [Dim::Static(Expr::Number(n))] => n
                        .value
                        .parse::<usize>()
                        .map_err(|_| "must have a whole number as its length".to_string())?,
                    _ => return Err("must have one dimension whose length is a number".into()),
                };
                if !matches!(
                    elem,
                    F32 | F64 | I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64
                ) {
                    return Err("must hold whole numbers or `f32`/`f64` numbers for now".into());
                }
                let Expr::Array(array) = &decl.expr else {
                    return Err("must be written as a list of numbers, `[1, 2, 3]`".into());
                };
                if array.elements.len() != len {
                    return Err(format!(
                        "has {} numbers, but its type says {}",
                        array.elements.len(),
                        len
                    ));
                }
                (elem, Some(len), array.elements.iter().collect())
            }
            Type::Scalar(elem) if decl.is_static => {
                if !matches!(
                    elem,
                    Bool | F32 | F64 | I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64
                ) {
                    return Err(
                        "must have the type `bool`, `f32`, `f64`, or a whole number type from \
                         `i8` to `i64` or from `u8` to `u64` for now"
                            .into(),
                    );
                }
                (elem, None, vec![&decl.expr])
            }
            _ if decl.is_static => {
                return Err("must be a number, a `bool` or a table of numbers for now".into());
            }
            _ => return Ok(None),
        };
        let not_a_literal = if len.is_some() {
            "must hold only number literals"
        } else if *elem == Bool {
            "must have `true` or `false` as its value for now"
        } else {
            "must have one number literal as its value for now"
        };
        let mut values = Vec::with_capacity(elements.len());
        for element in elements {
            if *elem == Bool {
                match element {
                    Expr::Identifier(id) if matches!(id.name.as_ref(), "true" | "false") => {
                        values.push(id.name.to_string());
                        continue;
                    }
                    _ => return Err(not_a_literal.into()),
                }
            }
            let (negative, n) = match element {
                Expr::Number(n) => (false, n),
                Expr::UnaryOp(u) if u.op == UnaryOp::Neg => match &*u.expr {
                    Expr::Number(n) => (true, n),
                    _ => return Err(not_a_literal.into()),
                },
                _ => return Err(not_a_literal.into()),
            };
            if n.ty.as_ref().is_some_and(|t| t != elem) {
                return Err(if len.is_some() {
                    "has a number whose type differs from the table's".into()
                } else {
                    "has a number whose type differs from the declared one".into()
                });
            }
            let text = n.value.replace('_', "");
            let value = match elem {
                F32 | F64 => {
                    let f: f64 = text
                        .parse()
                        .map_err(|_| format!("has `{}`, which is not a number", n.value))?;
                    let f = if negative { -f } else { f };
                    if *elem == F32 {
                        // Parsed straight to f32: rounding through f64 first could land one
                        // step away from the nearest f32.
                        let f: f32 = text.parse().map_err(|_| "is not a number".to_string())?;
                        let f = if negative { -f } else { f };
                        format!("0x{:08X}", f.to_bits())
                    } else {
                        format!("0x{:016X}", f.to_bits())
                    }
                }
                I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64 => {
                    if text.contains('.') {
                        return Err(format!("has `{}`, which is not a whole number", n.value));
                    }
                    let parsed = match text.strip_prefix("0x") {
                        Some(hex) => i128::from_str_radix(hex, 16),
                        None => text.parse::<i128>(),
                    };
                    let v =
                        parsed.map_err(|_| format!("has `{}`, which is not a number", n.value))?;
                    let v = if negative { -v } else { v };
                    let (bits, signed) = match elem {
                        I8 => (8, true),
                        I16 => (16, true),
                        I32 => (32, true),
                        I64 => (64, true),
                        U8 => (8, false),
                        U16 => (16, false),
                        U32 => (32, false),
                        _ => (64, false),
                    };
                    let (lo, hi) = if signed {
                        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
                    } else {
                        (0, (1i128 << bits) - 1)
                    };
                    if v < lo || v > hi {
                        return Err(format!("has `{}`, which does not fit in its type", n.value));
                    }
                    // MLIR's integers have no sign of their own: an unsigned value past the
                    // signed range is written as the negative number with the same bits.
                    let wrapped = if v > (1i128 << (bits - 1)) - 1 {
                        v - (1i128 << bits)
                    } else {
                        v
                    };
                    wrapped.to_string()
                }
                _ => unreachable!("the element type was checked above"),
            };
            values.push(value);
        }
        Ok(Some(ConstTable {
            name: decl.name.clone(),
            elem: elem.clone(),
            len,
            values,
            is_static: decl.is_static,
        }))
    }

    /// The global's name in the module. The prefix keeps it apart from functions.
    pub fn symbol(&self) -> String {
        let kind = if self.is_static { "static" } else { "const" };
        format!("__vx_{}_{}", kind, self.name)
    }

    /// The shape and element type of the global as MLIR writes them: `64xf64` for a table,
    /// and `i32` for a `static` that holds one value.
    fn shape_and_element(&self) -> String {
        let elem =
            crate::mlir_ty::mlir_scalar(&self.elem).expect("a table's element has an MLIR type");
        match self.len {
            Some(len) => format!("{len}x{elem}"),
            None => elem.to_string(),
        }
    }

    /// The MLIR type of the global: `memref<64xf64>` for a table, and `memref<i32>` for a
    /// `static` that holds one value.
    pub fn memref_type(&self) -> crate::mlir_ty::MemrefTy {
        let elem =
            crate::mlir_ty::ScalarTy::of(&self.elem).expect("a table's element has an MLIR type");
        let dims = match self.len {
            Some(len) => vec![Some(
                i64::try_from(len).expect("a table's length fits in an i64"),
            )],
            None => vec![],
        };
        crate::mlir_ty::MemrefTy::new(dims, elem)
    }

    /// The type of the value that `initial_value` writes, `tensor<64xf64>` or `tensor<i32>`.
    pub fn tensor_type(&self) -> String {
        format!("tensor<{}>", self.shape_and_element())
    }

    /// The values of the global as MLIR writes them: `dense<[1, 2]>` for a table, and
    /// `dense<40>` for a `static` that holds one value.
    pub fn initial_value(&self) -> String {
        match self.len {
            Some(_) => format!("dense<[{}]>", self.values.join(", ")),
            None => format!("dense<{}>", self.values[0]),
        }
    }

    /// The read-only global, one line of MLIR.
    pub fn global_op(&self) -> String {
        format!(
            "memref.global \"private\" constant @{} : {} = {}\n",
            self.symbol(),
            self.memref_type(),
            self.initial_value()
        )
    }
}

/// See [`ImmutableGlobalRegistry::merge_state`]. The `poisoned_*` tombstones are read back through
/// [`ImmutableGlobalRegistry::poisoned_reason`], so a diagnostic can distinguish "never defined"
/// from "defined twice and deliberately tombstoned" (#294).
#[derive(Debug, Default, Clone)]
pub struct MergeState {
    pub imported_fns: FxHashSet<crate::symbol::Symbol>,
    pub poisoned_fns: FxHashSet<crate::symbol::Symbol>,
    pub imported_methods: FxHashSet<(TypeId, crate::symbol::Symbol)>,
    pub poisoned_methods: FxHashSet<(TypeId, crate::symbol::Symbol)>,
    pub imported_enums: FxHashSet<crate::symbol::Symbol>,
    pub poisoned_enums: FxHashSet<crate::symbol::Symbol>,
    pub imported_traits: FxHashSet<crate::symbol::Symbol>,
    pub poisoned_traits: FxHashSet<crate::symbol::Symbol>,
    pub imported_consts: FxHashSet<crate::symbol::Symbol>,
    pub poisoned_consts: FxHashSet<crate::symbol::Symbol>,
}

/// Which table a poisoned name was tombstoned in — see [`ImmutableGlobalRegistry::poisoned_reason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoisonKind {
    Function,
    Method,
    EnumVariant,
}

/// The one wording for "this bare name is defined in more than one imported artifact", shared by
/// the nominal (struct) decline path and the poisoned-tombstone paths so the two messages cannot
/// drift (#294). `kind` is the declaration kind as it should appear in the message ("Struct",
/// "Function", ...).
pub fn ambiguous_import_message(kind: &str, name: &dyn std::fmt::Display) -> String {
    format!(
        "{kind} '{name}' is defined in more than one imported module; the bare name cannot \
         resolve to a unique definition"
    )
}

/// Merge one *imported* name-keyed table into `dst`. An entry this compile built itself (present
/// in `dst` but not in `imported`) always wins. Among imports, a key bound to two *different*
/// values is ambiguous: the entry is removed and tombstoned in `poisoned`, so the merged result
/// is the same whatever order the artifacts arrive in — never silent first-wins (#291).
fn merge_imported_table<K, V>(
    dst: &mut FxHashMap<K, V>,
    imported: &mut FxHashSet<K>,
    poisoned: &mut FxHashSet<K>,
    src: FxHashMap<K, V>,
) where
    K: std::hash::Hash + Eq + Clone,
    V: PartialEq,
{
    for (k, v) in src {
        if poisoned.contains(&k) {
            continue;
        }
        match dst.get(&k) {
            Some(_) if !imported.contains(&k) => {} // this compile's own entry wins
            Some(existing) if *existing != v => {
                dst.remove(&k);
                imported.remove(&k);
                poisoned.insert(k);
            }
            Some(_) => {} // identical re-listing is a no-op
            None => {
                imported.insert(k.clone());
                dst.insert(k, v);
            }
        }
    }
}

impl ImmutableGlobalRegistry {
    /// Cross-module symbol lookup: resolve `symbol` *defined in* the module whose hash is
    /// `module_hash` (GID word 0) to its `TypeId`. This is the `module_indices` read path the
    /// design describes (doc §7, Step 3) — the frozen-registry counterpart of the `symbol_map`
    /// lookup `resolve_names` uses on the AST (#194). Returns `None` if the module or symbol is
    /// absent.
    pub fn resolve_in_module(
        &self,
        module_hash: u64,
        symbol: &crate::symbol::Symbol,
    ) -> Option<TypeId> {
        self.module_indices.get(&module_hash)?.get(symbol).copied()
    }

    /// Builds and validates the registry from a collection of local module thread maps.
    /// Runs a fast cycle-detection pass to ensure no infinite-sized recursive layouts exist.
    pub fn build_and_validate(definitions: Vec<TypeDefinition>) -> Result<Self, String> {
        let mut layouts: FxHashMap<TypeId, TypeDefinition> = FxHashMap::default();
        let mut module_indices: FxHashMap<u64, FxHashMap<crate::symbol::Symbol, TypeId>> =
            FxHashMap::default();

        let mut graph = DiGraph::<TypeId, ()>::new();
        let mut node_map = FxHashMap::default();

        // 1. Register all layouts and build the node map
        for def in definitions {
            let mod_id = def.id.module_id();
            // Deterministic collision guard (#195): the content hash (FNV-1a) is stable but not
            // cryptographic, so two *distinct* symbols could in principle land on the same GID.
            // Catch it here rather than silently conflate two types — an improbable but real
            // correctness bug. (Re-listing the same type is harmless: same id *and* same name.)
            if let Some(existing) = layouts.get(&def.id) {
                if existing.name != def.name {
                    return Err(format!(
                        "GID collision: distinct types '{}' and '{}' share the same 256-bit identity {:?}",
                        existing.name, def.name, def.id
                    ));
                }
            }
            module_indices
                .entry(mod_id)
                .or_default()
                .insert(def.name.clone().into(), def.id);

            let node_idx = graph.add_node(def.id);
            node_map.insert(def.id, node_idx);
            layouts.insert(def.id, def);
        }

        // A field or an enum payload of a closure type holds the closure pair, which no
        // declaration gives.
        let pair = crate::hir::flatten::closure_pair_gid();
        if !layouts.contains_key(&pair)
            && layouts
                .values()
                .any(|def| def.by_value_dependencies.contains(&pair))
        {
            let def = crate::layout::closure_pair_layout().type_definition();
            node_map.insert(def.id, graph.add_node(def.id));
            layouts.insert(def.id, def);
        }

        // 2. Add dependency edges
        for def in layouts.values() {
            let source_idx = *node_map.get(&def.id).unwrap();
            for dep in &def.by_value_dependencies {
                if let Some(target_idx) = node_map.get(dep) {
                    graph.add_edge(source_idx, *target_idx, ());
                } else {
                    return Err(format!("Unresolved by-value dependency: {:?}", dep));
                }
            }
        }

        // 3. Cycle Detection
        // `toposort` returns an error if a cycle exists in a directed graph.
        if let Err(cycle_err) = toposort(&graph, None) {
            let cyclic_type_id = graph[cycle_err.node_id()];
            if let Some(cyclic_def) = layouts.get(&cyclic_type_id) {
                return Err(format!(
                    "Infinite-sized recursive layout detected in struct '{}'. Recursive fields must be wrapped in a Box or Pointer.",
                    cyclic_def.name
                ));
            }
            return Err("Infinite-sized recursive layout detected.".to_string());
        }

        let layout_by_base_name = LayoutNameIndex::build(&layouts);
        let aggregate_identities = std::sync::Arc::new(
            crate::layout::identity::AggregateIdentities::from_layouts(&layouts),
        );
        Ok(Self {
            aggregate_identities,
            layouts,
            module_indices,
            fn_sigs: FxHashMap::default(),
            methods: FxHashMap::default(),
            bodies: FxHashMap::default(),
            enum_variants: FxHashMap::default(),
            enum_levels: FxHashMap::default(),
            structs: FxHashMap::default(),
            structs_with_invariants: Default::default(),
            enum_data: FxHashMap::default(),
            merge_state: MergeState::default(),
            traits: FxHashMap::default(),
            consts: FxHashMap::default(),
            const_tables: Vec::new(),
            layout_by_base_name,
        })
    }

    pub fn aggregate_identities(
        &self,
    ) -> &std::sync::Arc<crate::layout::identity::AggregateIdentities> {
        assert_eq!(
            self.aggregate_identities.len(),
            self.layouts.len(),
            "layouts changed after the aggregate identity index was built"
        );
        &self.aggregate_identities
    }

    /// An enum whose variants carry no data: its layout has no fields, and its value is an
    /// `i32` tag.
    pub fn is_payload_free_enum(&self, gid: TypeId) -> bool {
        self.layouts.get(&gid).is_some_and(|d| {
            d.align_bytes != 0 && d.fields.is_empty() && !self.structs.contains_key(&gid)
        })
    }

    /// The `const` table named `name`, with its position in `const_tables`.
    pub fn const_table(&self, name: &str) -> Option<(usize, &ConstTable)> {
        let at = self
            .const_tables
            .binary_search_by(|t| t.name.as_ref().cmp(name))
            .ok()?;
        Some((at, &self.const_tables[at]))
    }

    /// The unique modelled layout of a struct or enum, by the name of its declaration (`Vec` for a
    /// `Vec<i32>`): the fallback for a monomorphized cross-module instance whose base GID name
    /// resolution left unattached. Resolve the unique declaration first, then require a complete
    /// layout.
    /// Incomplete declarations also count when checking name ambiguity.
    ///
    /// One hash probe. This used to walk every layout comparing names, once per nominal-typed
    /// parameter the lowerer met, and on a 1,000-module corpus that scan was 80% of the compile.
    /// The index is checked on every call, because `layouts` is a public field: a table grown
    /// behind the index would otherwise answer from a table that no longer exists.
    pub fn layout_gid_by_base_name(&self, name: &str) -> Option<TypeId> {
        crate::syntax::types::assert_no_type_args_in_name(name);
        assert_eq!(
            self.layout_by_base_name.built_from,
            self.layouts.len(),
            "layouts changed after the name index was built; a lookup would answer from a stale table"
        );
        self.layout_by_base_name
            .by_base_name
            .get(name)
            .copied()
            .flatten()
    }

    /// Resolve a declaration before checking storage. An attached ID never falls back to a name.
    pub fn nominal_layout_id(&self, ty: &crate::syntax::Type) -> Option<TypeId> {
        let (_, id) = self.aggregate_identities().resolve_base(ty.into())?;
        self.layouts
            .get(&id)
            .filter(|def| def.align_bytes != 0)
            .map(|_| id)
    }

    /// Resolve a method `recv.method(..)` to its signature by `(receiver GID, method name)` -- the
    /// registry-backed method lookup that replaces the `GlobalAstEnv` `impl`-block walk (#218).
    pub fn resolve_method(&self, recv: TypeId, method: &crate::symbol::Symbol) -> Option<&FnSig> {
        self.methods.get(&(recv, method.clone()))
    }

    /// Resolve a *bare* nominal type name (no module qualifier) to its GID, iff it is unambiguous --
    /// defined in exactly one module, or in several that agree on the GID. A name two modules define
    /// with *distinct* GIDs returns `None`: the caller can't tell which is meant, so it is safer to
    /// decline than to attach the wrong identity. This is the registry-backed replacement for
    /// `GlobalAstEnv::struct_gids` (the same bare-name -> GID index the borrowed-AST env kept for
    /// `StructInit` annotation, with the same ambiguity policy) -- #219.
    pub fn resolve_unique_nominal(&self, name: &crate::symbol::Symbol) -> Option<TypeId> {
        let mut found: Option<TypeId> = None;
        for by_name in self.module_indices.values() {
            if let Some(&gid) = by_name.get(name) {
                match found {
                    Some(existing) if existing != gid => return None,
                    _ => found = Some(gid),
                }
            }
        }
        found
    }

    /// The precompiled flat-HIR body of the function identified by `gid`, if the registry carries one
    /// (i.e. it was deserialized from an artifact and the body was portable). `None` in a from-scratch
    /// compile, where bodies live in the per-worker streams instead (#220).
    pub fn body_of(&self, gid: TypeId) -> Option<&FnBody> {
        self.bodies.get(&gid)
    }

    /// Fold a precompiled module interface (deserialized from a `.vxlib`) into this registry, so a
    /// downstream compile resolves the imported module's types / functions / bodies without its AST
    /// (#220). `self`'s own entries win on any key collision -- the imported interface *fills in* the
    /// symbols the current compilation didn't build.
    ///
    /// The GID-keyed tables (`layouts`, `bodies`, `structs`, `module_indices`' inner maps) are
    /// content-addressed: an identical entry re-listed is a harmless no-op, and a genuine GID
    /// conflict would already have been caught by the freeze's collision guard. That argument does
    /// NOT extend to the *name*-keyed tables (`fn_sigs`, `methods`, `enum_variants`): two artifacts
    /// can bind the same name to different definitions, and no key discipline prevents it. Such an
    /// import-vs-import conflict is *poisoned* -- the name then resolves in neither artifact,
    /// mirroring `build_frozen_registry`'s intra-build ambiguity policy -- so the merged registry
    /// is identical whatever order the artifacts arrive in, never silent first-wins (#291).
    pub fn merge_from(&mut self, other: ImmutableGlobalRegistry) {
        for (id, def) in other.layouts {
            self.layouts.entry(id).or_insert(def);
        }
        // The merge is the one path that grows `layouts` after the freeze, so the index follows it.
        self.layout_by_base_name = LayoutNameIndex::build(&self.layouts);
        self.aggregate_identities = std::sync::Arc::new(
            crate::layout::identity::AggregateIdentities::from_layouts(&self.layouts),
        );
        for (module_hash, by_name) in other.module_indices {
            let dst = self.module_indices.entry(module_hash).or_default();
            for (name, gid) in by_name {
                dst.entry(name).or_insert(gid);
            }
        }
        merge_imported_table(
            &mut self.fn_sigs,
            &mut self.merge_state.imported_fns,
            &mut self.merge_state.poisoned_fns,
            other.fn_sigs,
        );
        merge_imported_table(
            &mut self.methods,
            &mut self.merge_state.imported_methods,
            &mut self.merge_state.poisoned_methods,
            other.methods,
        );
        for (gid, body) in other.bodies {
            self.bodies.entry(gid).or_insert(body);
        }
        merge_imported_table(
            &mut self.enum_variants,
            &mut self.merge_state.imported_enums,
            &mut self.merge_state.poisoned_enums,
            other.enum_variants,
        );
        // An enum that two interfaces declare with the same variants keeps the lower level.
        for (name, level) in other.enum_levels {
            if !self.merge_state.imported_enums.contains(&name) {
                continue;
            }
            match self.enum_levels.get(&name) {
                Some(kept) if kept.visibility <= level.visibility => {}
                _ => {
                    self.enum_levels.insert(name, level);
                }
            }
        }
        let poisoned = &self.merge_state.poisoned_enums;
        self.enum_levels.retain(|name, _| !poisoned.contains(name));
        // Imported structs' declared field types, GID-keyed (#291), so member access on an
        // imported struct resolves from the registry with no AST (#219).
        for (gid, fields) in other.structs {
            self.structs.entry(gid).or_insert(fields);
        }
        merge_imported_table(
            &mut self.traits,
            &mut self.merge_state.imported_traits,
            &mut self.merge_state.poisoned_traits,
            other.traits,
        );
        merge_imported_table(
            &mut self.consts,
            &mut self.merge_state.imported_consts,
            &mut self.merge_state.poisoned_consts,
            other.consts,
        );
    }

    /// Whether `name` was tombstoned by `merge_from`'s conflict policy — defined in more than one
    /// imported artifact and deliberately removed — and from which table. Diagnostic paths consult
    /// this *before* reporting "undefined", so a poisoned name reports the ambiguity instead of
    /// sending the reader hunting for a missing import when the cause is a duplicate one (#294).
    pub fn poisoned_reason(&self, name: &crate::symbol::Symbol) -> Option<PoisonKind> {
        if self.merge_state.poisoned_fns.contains(name) {
            return Some(PoisonKind::Function);
        }
        if self
            .merge_state
            .poisoned_methods
            .iter()
            .any(|(_, m)| m == name)
        {
            return Some(PoisonKind::Method);
        }
        if self.merge_state.poisoned_enums.contains(name) {
            return Some(PoisonKind::EnumVariant);
        }
        None
    }

    /// Whether `name` is defined in more than one module with *distinct* GIDs — exactly the case
    /// `resolve_unique_nominal` declines. Lets a diagnostic report "ambiguous across imported
    /// modules" instead of a misleading "unknown struct" when two artifacts both define the name
    /// (#291).
    pub fn is_ambiguous_nominal(&self, name: &crate::symbol::Symbol) -> bool {
        let mut found: Option<TypeId> = None;
        for by_name in self.module_indices.values() {
            if let Some(&gid) = by_name.get(name) {
                match found {
                    Some(existing) if existing != gid => return true,
                    _ => found = Some(gid),
                }
            }
        }
        false
    }

    /// The declared field types of the (base) struct a `Type` names: through the GID the type
    /// carries when resolution attached one (`Struct(_, Some(gid))`, possibly under a
    /// `GenericInstance`), else through the *unambiguous* bare name (`resolve_unique_nominal`).
    /// `None` when the type is not a nominal struct form, the bare name is defined in several
    /// modules with distinct GIDs, or the registry has no entry -- the caller declines rather than
    /// guessing between same-named structs (#291).
    pub fn struct_fields_of(&self, ty: &crate::syntax::Type) -> Option<&StructFields> {
        use crate::syntax::Type;
        let (name, attached) = match ty {
            Type::Struct(n, id) => (n, *id),
            Type::GenericInstance(base, _) => match &**base {
                Type::Struct(n, id) => (n, *id),
                _ => return None,
            },
            _ => return None,
        };
        let gid = attached.or_else(|| self.resolve_unique_nominal(name))?;
        self.structs.get(&gid)
    }

    /// Whether a value of type `ty` holds a `SharedCell`, in a field or enum payload at any
    /// depth. A shared reference to such a value can write through the cell, so it is not
    /// read-only. A pointer or reference field points to another value, so it does not count.
    /// When the registry does not know a type's fields, the answer is `true`.
    pub fn holds_shared_cell(&self, ty: &crate::syntax::Type) -> bool {
        self.holds_shared_cell_at(ty, 0)
    }

    fn holds_shared_cell_at(&self, ty: &crate::syntax::Type, depth: usize) -> bool {
        use crate::syntax::Type;
        // A value cannot hold itself, so only a bug in the layout check could get this deep.
        assert!(depth < 64, "holds_shared_cell: {ty:?} nests too deep");
        let (base, args): (&Type, &[Type]) = match ty {
            Type::GenericInstance(base, args) => (base, args),
            Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => return self.holds_shared_cell_at(inner, depth + 1),
            _ => (ty, &[]),
        };
        let subst = |fty: &Type, generics: &[crate::symbol::Symbol]| {
            let mapping: std::collections::HashMap<_, _> =
                generics.iter().cloned().zip(args.iter().cloned()).collect();
            fty.substitute(&mapping)
        };
        match base {
            Type::Struct(name, _) if name.as_ref() == "SharedCell" => true,
            // A struct or enum whose fields the registry does not have may hold a cell. Losing
            // `llvm.readonly` costs speed, and a wrong one would make the optimizer drop a write.
            Type::Struct(..) => self.struct_fields_of(base).is_none_or(|s| {
                s.fields
                    .iter()
                    .any(|(_, f)| self.holds_shared_cell_at(&subst(f, &s.generics), depth + 1))
            }),
            Type::Enum(name, _) if self.enum_variants.contains_key(name) => false,
            Type::Enum(name, _) => self.enum_data.get(name).is_none_or(|e| {
                e.variants
                    .iter()
                    .flat_map(|(_, p)| p)
                    .any(|f| self.holds_shared_cell_at(&subst(f, &e.generics), depth + 1))
            }),
            _ => false,
        }
    }
}

/// The query surface the frontend consults for anything defined *outside the current module* --
/// backed entirely by the frozen registry, never the AST. This is the "protocol" of the
/// stdlib<->compiler decoupling: resolution is identical whether the target module was just compiled (in-memory registry) or
/// loaded from a cached artifact (a deserialized registry). Pointing the type checker's
/// imported-symbol resolution at this interface -- instead of `GlobalAstEnv`'s borrowed AST -- is what
/// lets the stdlib grow without expanding the AST / type-checker surface (#219).
///
/// The full protocol also has `resolve_trait_impl` (trait selection); that needs a `trait_impls` table
/// a later step adds (#221), so it is intentionally omitted here until its backing exists rather than
/// stubbed to always-`None`. `body_of` (a function's flat HIR body, for cross-module linking /
/// monomorphization) is backed by the `bodies` table populated on artifact deserialization (#220).
pub trait ModuleInterface {
    /// Resolve `name` *defined in* the module whose hash is `module_hash` to its GID (`module_indices`).
    fn resolve_type(&self, module_hash: u64, name: &crate::symbol::Symbol) -> Option<TypeId>;
    /// The structural layout of a nominal type by GID (`layouts`).
    fn layout_of(&self, ty: TypeId) -> Option<&TypeDefinition>;
    /// Resolve a free function by name to its signature (`fn_sigs`).
    fn resolve_fn(&self, name: &crate::symbol::Symbol) -> Option<&FnSig>;
    /// Resolve a method `recv.method(..)` by `(receiver GID, method name)` (`methods`, #218).
    fn resolve_method(&self, recv: TypeId, method: &crate::symbol::Symbol) -> Option<&FnSig>;
    /// Resolve a *bare* nominal name to its unique GID (`module_indices`), `None` if ambiguous (#219).
    fn resolve_unique_nominal(&self, name: &crate::symbol::Symbol) -> Option<TypeId>;
    /// The precompiled flat-HIR body of the function identified by `gid` (`bodies`), `None` when this
    /// registry carries no body for it (a from-scratch compile, or a non-portable body) -- #220.
    fn body_of(&self, gid: TypeId) -> Option<&FnBody>;
}

impl ModuleInterface for ImmutableGlobalRegistry {
    fn resolve_type(&self, module_hash: u64, name: &crate::symbol::Symbol) -> Option<TypeId> {
        self.resolve_in_module(module_hash, name)
    }
    fn layout_of(&self, ty: TypeId) -> Option<&TypeDefinition> {
        self.layouts.get(&ty)
    }
    fn resolve_fn(&self, name: &crate::symbol::Symbol) -> Option<&FnSig> {
        self.fn_sigs.get(name)
    }
    fn resolve_method(&self, recv: TypeId, method: &crate::symbol::Symbol) -> Option<&FnSig> {
        self.methods.get(&(recv, method.clone()))
    }
    fn resolve_unique_nominal(&self, name: &crate::symbol::Symbol) -> Option<TypeId> {
        ImmutableGlobalRegistry::resolve_unique_nominal(self, name)
    }
    fn body_of(&self, gid: TypeId) -> Option<&FnBody> {
        self.bodies.get(&gid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gid::TypeId;

    fn make_def(name: &str, w0: u64, w1: u64, deps: Vec<TypeId>) -> TypeDefinition {
        TypeDefinition {
            id: TypeId::new(w0, w1, 0, 0),
            name: name.to_string(),
            size_bytes: 8,
            align_bytes: 8,
            fields: Vec::new(),
            by_value_dependencies: deps,
        }
    }

    #[test]
    #[should_panic(expected = "aggregate identity index")]
    fn aggregate_identity_index_refuses_a_table_that_grew_under_it() {
        let mut registry =
            ImmutableGlobalRegistry::build_and_validate(vec![make_def("First", 1, 1, vec![])])
                .unwrap();
        let second = make_def("Second", 1, 2, vec![]);
        registry.layouts.insert(second.id, second);
        registry.aggregate_identities();
    }

    /// An incomplete declaration still makes a shared name ambiguous.
    /// A name answers only when one declaration has it.
    #[test]
    fn layout_gid_by_base_name_requires_a_unique_declaration() {
        let mut stub = make_def("Vec", 1, 100, vec![]);
        stub.align_bytes = 0; // a generic base whose layout could not be computed
        let vec_b = make_def("Vec", 2, 100, vec![]);
        let point_a = make_def("Point", 1, 300, vec![]);
        let point_b = make_def("Point", 2, 300, vec![]);
        let reg = ImmutableGlobalRegistry::build_and_validate(vec![stub, vec_b, point_a, point_b])
            .unwrap();

        // An incomplete declaration counts too: a stub and a layout share the name.
        assert_eq!(reg.layout_gid_by_base_name("Vec"), None);
        // Two distinct non-stub layouts share the name: ambiguous, so no answer.
        assert_eq!(reg.layout_gid_by_base_name("Point"), None);
        // No such layout at all.
        assert_eq!(reg.layout_gid_by_base_name("Nope"), None);
    }

    /// A merge grows `layouts`, and the index has to follow it: a name that was unique before
    /// the merge and is shared after it answers ambiguous, and a name the merge brought in
    /// resolves.
    #[test]
    fn layout_name_index_follows_a_merge() {
        let mut a = ImmutableGlobalRegistry::build_and_validate(vec![
            make_def("Point", 1, 100, vec![]),
            make_def("Only", 1, 200, vec![]),
        ])
        .unwrap();
        let b = ImmutableGlobalRegistry::build_and_validate(vec![
            make_def("Point", 2, 100, vec![]),
            make_def("Other", 2, 300, vec![]),
        ])
        .unwrap();
        assert_eq!(
            a.layout_gid_by_base_name("Point"),
            Some(TypeId::new(1, 100, 0, 0))
        );
        a.merge_from(b);
        assert_eq!(
            a.layout_gid_by_base_name("Point"),
            None,
            "shared after the merge"
        );
        assert_eq!(
            a.layout_gid_by_base_name("Other"),
            Some(TypeId::new(2, 300, 0, 0)),
            "brought in by the merge"
        );
        assert_eq!(
            a.layout_gid_by_base_name("Only"),
            Some(TypeId::new(1, 200, 0, 0)),
            "untouched by the merge"
        );
    }

    /// `layouts` is a public field, so a table grown behind the index describes a table that no
    /// longer exists. The lookup refuses rather than answering from it.
    #[test]
    #[should_panic(expected = "layouts changed after the name index was built")]
    fn layout_name_index_refuses_a_table_that_grew_under_it() {
        let mut reg =
            ImmutableGlobalRegistry::build_and_validate(vec![make_def("A", 1, 1, vec![])]).unwrap();
        assert!(reg.layout_gid_by_base_name("A").is_some());
        let late = make_def("B", 1, 2, vec![]);
        reg.layouts.insert(late.id, late);
        let _ = reg.layout_gid_by_base_name("B");
    }

    #[test]
    fn test_registry_build_empty() {
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![]);
        assert!(registry.is_ok());
        let reg = registry.unwrap();
        assert!(reg.layouts.is_empty());
    }

    #[test]
    fn test_registry_build_single_def() {
        let def = make_def("MyStruct", 1, 100, vec![]);
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![def]);
        assert!(registry.is_ok());
        let reg = registry.unwrap();
        assert_eq!(reg.layouts.len(), 1);
        assert!(reg.layouts.contains_key(&TypeId::new(1, 100, 0, 0)));
    }

    #[test]
    fn test_registry_build_valid_chain() {
        // A depends on B (by value), no cycle
        let b = make_def("Inner", 1, 200, vec![]);
        let a = make_def("Outer", 1, 100, vec![TypeId::new(1, 200, 0, 0)]);
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![a, b]);
        assert!(registry.is_ok());
        let reg = registry.unwrap();
        assert_eq!(reg.layouts.len(), 2);
    }

    #[test]
    fn test_registry_detect_cycle() {
        // A depends on B, B depends on A → cycle!
        let a = make_def("TypeA", 1, 100, vec![TypeId::new(1, 200, 0, 0)]);
        let b = make_def("TypeB", 1, 200, vec![TypeId::new(1, 100, 0, 0)]);
        let result = ImmutableGlobalRegistry::build_and_validate(vec![a, b]);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.contains("Infinite-sized recursive layout"),
            "Got: {}",
            err
        );
    }

    #[test]
    fn test_registry_self_referential_cycle() {
        // A depends on itself
        let a = make_def("SelfRef", 1, 100, vec![TypeId::new(1, 100, 0, 0)]);
        let result = ImmutableGlobalRegistry::build_and_validate(vec![a]);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.contains("Infinite-sized recursive layout detected in struct 'SelfRef'"),
            "Got: {}",
            err
        );
    }

    #[test]
    fn test_registry_unresolved_dependency() {
        // A depends on a TypeId that doesn't exist in the registry
        let a = make_def("Dangling", 1, 100, vec![TypeId::new(99, 999, 0, 0)]);
        let result = ImmutableGlobalRegistry::build_and_validate(vec![a]);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.contains("Unresolved by-value dependency"),
            "Got: {}",
            err
        );
    }

    #[test]
    fn test_registry_module_indices() {
        let def1 = make_def("Foo", 1, 100, vec![]);
        let def2 = make_def("Bar", 1, 200, vec![]);
        let def3 = make_def("Baz", 2, 300, vec![]);
        let reg = ImmutableGlobalRegistry::build_and_validate(vec![def1, def2, def3]).unwrap();

        // Module 1 should have Foo and Bar
        let mod1 = reg.module_indices.get(&1).unwrap();
        assert_eq!(mod1.len(), 2);
        assert!(mod1.contains_key("Foo"));
        assert!(mod1.contains_key("Bar"));

        // Module 2 should have Baz
        let mod2 = reg.module_indices.get(&2).unwrap();
        assert_eq!(mod2.len(), 1);
        assert!(mod2.contains_key("Baz"));
    }

    #[test]
    fn build_rejects_gid_collision_between_distinct_types() {
        // Two *distinct* symbols that (hypothetically) hash to the same GID must be rejected, not
        // silently conflated (#195). We simulate a content-hash collision by handing two different
        // names the same (w0, w1).
        let a = make_def("Alpha", 7, 42, vec![]);
        let b = make_def("Beta", 7, 42, vec![]); // same module + symbol hash => same GID
        let err = ImmutableGlobalRegistry::build_and_validate(vec![a, b]).unwrap_err();
        assert!(err.contains("GID collision"), "{err}");
        assert!(err.contains("Alpha") && err.contains("Beta"), "{err}");
    }

    #[test]
    fn build_allows_same_type_listed_twice() {
        // Same id *and* same name is a harmless re-listing, not a collision.
        let a = make_def("Same", 7, 42, vec![]);
        let a2 = make_def("Same", 7, 42, vec![]);
        assert!(ImmutableGlobalRegistry::build_and_validate(vec![a, a2]).is_ok());
    }

    #[test]
    fn resolve_in_module_reads_module_indices_across_modules() {
        // The cross-module lookup path (#194): a symbol defined in module 1 is found by that
        // module's hash + name, and is *not* visible under a different module's hash even when the
        // name collides.
        let m1_foo = make_def("Foo", 1, 100, vec![]);
        let m2_foo = make_def("Foo", 2, 999, vec![]); // same name, different module
        let reg = ImmutableGlobalRegistry::build_and_validate(vec![m1_foo, m2_foo]).unwrap();

        assert_eq!(
            reg.resolve_in_module(1, &crate::symbol::Symbol::from("Foo")),
            Some(TypeId::new(1, 100, 0, 0)),
            "resolves the module-1 Foo by its defining module hash"
        );
        assert_eq!(
            reg.resolve_in_module(2, &crate::symbol::Symbol::from("Foo")),
            Some(TypeId::new(2, 999, 0, 0)),
            "module isolation: module 2's Foo is a distinct GID"
        );
        assert_eq!(
            reg.resolve_in_module(3, &crate::symbol::Symbol::from("Foo")),
            None,
            "absent module -> None"
        );
        assert_eq!(
            reg.resolve_in_module(1, &crate::symbol::Symbol::from("Missing")),
            None,
            "absent symbol -> None"
        );
    }

    fn sig(w0: u64, w1: u64) -> FnSig {
        FnSig {
            gid: TypeId::new(w0, w1, 0, 0),
            params: Vec::new(),
            ret_ty: crate::syntax::Type::Scalar(crate::syntax::types::ElementType::I32),
            ret_prov: 0,
            is_unsafe: false,
            ret_valid: None,
            visibility: crate::gid::Visibility::Public,
            file: None,
        }
    }

    fn point_fields(field_names: &[&str]) -> StructFields {
        StructFields {
            generics: Vec::new(),
            level: crate::registry::TypeLevel {
                visibility: crate::gid::Visibility::Public,
                file: None,
            },
            fields: field_names
                .iter()
                .map(|f| {
                    (
                        crate::symbol::Symbol::from(*f),
                        crate::syntax::Type::Scalar(crate::syntax::types::ElementType::I32),
                    )
                })
                .collect(),
            field_levels: vec![crate::syntax::FieldLevel::PUBLIC; field_names.len()],
        }
    }

    /// One artifact's registry for the merge tests: module `module` defines a struct `Point`
    /// (module-distinct GID + field list) and the free functions in `fns`.
    fn interface(
        module: u64,
        point_fields_list: &[&str],
        fns: &[(&str, u64)],
    ) -> ImmutableGlobalRegistry {
        let def = make_def("Point", module, 100, vec![]);
        let gid = def.id;
        let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![def]).unwrap();
        reg.structs.insert(gid, point_fields(point_fields_list));
        for (name, w1) in fns {
            reg.fn_sigs
                .insert(crate::symbol::Symbol::from(*name), sig(module, *w1));
        }
        reg
    }

    #[test]
    fn a_shared_cell_is_found_in_a_field_at_any_depth() {
        use crate::symbol::Symbol;
        use crate::syntax::types::ElementType;
        use crate::syntax::Type;
        let i32_ty = Type::Scalar(ElementType::I32);
        let named =
            |name: &str, w1: u64| Type::Struct(Symbol::from(name), Some(TypeId::new(1, w1, 0, 0)));
        let cell = named("SharedCell", 1);
        let holder = named("Holder", 2);
        let counter = named("Counter", 3);
        let plain = named("Plain", 4);
        let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        let mut add = |w1: u64, generics: &[&str], fields: Vec<Type>| {
            let field_levels = vec![crate::syntax::FieldLevel::PUBLIC; fields.len()];
            reg.structs.insert(
                TypeId::new(1, w1, 0, 0),
                StructFields {
                    generics: generics.iter().map(|g| Symbol::from(*g)).collect(),
                    level: crate::registry::TypeLevel {
                        visibility: crate::gid::Visibility::Public,
                        file: None,
                    },
                    fields: fields.into_iter().map(|f| (Symbol::from("f"), f)).collect(),
                    field_levels,
                },
            );
        };
        let t = Type::Generic(Symbol::from("T"), None);
        add(1, &["T"], vec![t.clone()]);
        add(2, &["T"], vec![t]);
        add(
            3,
            &[],
            vec![Type::GenericInstance(
                Box::new(cell.clone()),
                vec![i32_ty.clone()],
            )],
        );
        add(4, &[], vec![i32_ty.clone()]);
        let instance =
            |base: &Type, arg: Type| Type::GenericInstance(Box::new(base.clone()), vec![arg]);
        let cell_of_i32 = instance(&cell, i32_ty.clone());

        assert!(reg.holds_shared_cell(&cell_of_i32));
        assert!(reg.holds_shared_cell(&counter), "a field holds the cell");
        assert!(
            reg.holds_shared_cell(&instance(&holder, cell_of_i32.clone())),
            "a generic field holds the cell after substitution"
        );
        assert!(!reg.holds_shared_cell(&plain));
        assert!(!reg.holds_shared_cell(&instance(&holder, i32_ty.clone())));
        // A pointer to a cell points to another value, so the reference itself stays read-only.
        assert!(!reg.holds_shared_cell(&Type::Pointer(Box::new(cell_of_i32), None, true)));
        // The registry does not know the fields of `Missing`, so it may hold a cell.
        assert!(reg.holds_shared_cell(&named("Missing", 9)));
    }

    /// The #291 acceptance property: merging the same set of artifacts must produce the same
    /// registry whatever order they arrive in, and an import-vs-import name conflict must be
    /// poisoned (resolves in neither artifact), never silent first-wins.
    #[test]
    fn merge_is_order_independent_and_poisons_name_conflicts() {
        let build = |order_ab: bool| {
            let a = interface(1, &["x"], &[("helper", 10), ("only_a", 11)]);
            let b = interface(2, &["x", "y"], &[("helper", 10), ("only_b", 12)]);
            let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
            if order_ab {
                reg.merge_from(a);
                reg.merge_from(b);
            } else {
                reg.merge_from(b);
                reg.merge_from(a);
            }
            reg
        };
        for order_ab in [true, false] {
            let reg = build(order_ab);
            // Both same-named structs coexist under their own GIDs.
            assert_eq!(reg.structs.len(), 2, "order_ab={order_ab}");
            let gid_a = TypeId::new(1, 100, 0, 0);
            let gid_b = TypeId::new(2, 100, 0, 0);
            assert_eq!(reg.structs.get(&gid_a).unwrap().fields.len(), 1);
            assert_eq!(reg.structs.get(&gid_b).unwrap().fields.len(), 2);
            // A GID-annotated type resolves to *its* module's fields; the ambiguous bare name
            // declines rather than picking one.
            let ty_b =
                crate::syntax::Type::Struct(crate::symbol::Symbol::from("Point"), Some(gid_b));
            assert_eq!(reg.struct_fields_of(&ty_b).unwrap().fields.len(), 2);
            let ty_bare = crate::syntax::Type::Struct(crate::symbol::Symbol::from("Point"), None);
            assert!(
                reg.struct_fields_of(&ty_bare).is_none(),
                "ambiguous bare name declines"
            );
            // `helper` is bound to different GIDs by the two artifacts: poisoned in both orders.
            assert!(
                !reg.fn_sigs
                    .contains_key(&crate::symbol::Symbol::from("helper")),
                "conflicting fn name is poisoned, order_ab={order_ab}"
            );
            assert!(reg
                .fn_sigs
                .contains_key(&crate::symbol::Symbol::from("only_a")));
            assert!(reg
                .fn_sigs
                .contains_key(&crate::symbol::Symbol::from("only_b")));
            // The tombstone is queryable, so a diagnostic can say "defined twice" rather than
            // "undefined" (#294); a cleanly-resolved name is not poisoned.
            assert_eq!(
                reg.poisoned_reason(&crate::symbol::Symbol::from("helper")),
                Some(PoisonKind::Function)
            );
            assert_eq!(
                reg.poisoned_reason(&crate::symbol::Symbol::from("only_a")),
                None
            );
        }
    }

    /// This compile's own `fn_sigs` entries always win over an imported same-name signature —
    /// locals shadow imports — and are never poisoned by one (#291).
    #[test]
    fn merge_keeps_own_entries_over_imported_conflicts() {
        let mut own = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        own.fn_sigs
            .insert(crate::symbol::Symbol::from("helper"), sig(9, 10));
        own.merge_from(interface(1, &["x"], &[("helper", 10)]));
        own.merge_from(interface(2, &["x", "y"], &[("helper", 10)]));
        let kept = own
            .fn_sigs
            .get(&crate::symbol::Symbol::from("helper"))
            .expect("own entry survives both imports");
        assert_eq!(kept.gid, TypeId::new(9, 10, 0, 0));
    }

    /// Re-merging the same artifact (identical entries) is a no-op, not a conflict.
    #[test]
    fn merge_tolerates_identical_relisting() {
        let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        reg.merge_from(interface(1, &["x"], &[("helper", 10)]));
        reg.merge_from(interface(1, &["x"], &[("helper", 10)]));
        assert!(reg
            .fn_sigs
            .contains_key(&crate::symbol::Symbol::from("helper")));
        assert_eq!(reg.structs.len(), 1);
    }

    /// An enum that two interfaces declare with the same variants keeps the lower of its two
    /// levels. An enum that they declare with different variants keeps no level.
    #[test]
    fn merge_keeps_the_lower_level_of_an_enum() {
        use crate::gid::Visibility::{Private, Public};
        use crate::symbol::Symbol;
        let color = Symbol::from("Color");
        let with_enum = |variant: &str, visibility| {
            let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
            reg.enum_variants
                .insert(color.clone(), vec![Symbol::from(variant)]);
            let file = None;
            reg.enum_levels
                .insert(color.clone(), TypeLevel { visibility, file });
            reg
        };
        for (first, second) in [(Public, Private), (Private, Public)] {
            let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
            reg.merge_from(with_enum("Red", first));
            reg.merge_from(with_enum("Red", second));
            assert_eq!(reg.enum_levels[&color].visibility, Private);
        }
        let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        reg.merge_from(with_enum("Red", Public));
        reg.merge_from(with_enum("Green", Public));
        assert!(!reg.enum_variants.contains_key(&color));
        assert!(!reg.enum_levels.contains_key(&color));
    }
}
