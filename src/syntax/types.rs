use super::*;

//===- ast.rs - Vx Compiler ------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the Abstract Syntax Tree (AST) structures for the Vx language.
// It contains the enums and structs representing expressions, statements, types,
// and declarations, serving as the foundational data model for the entire frontend
// of the compiler.
//
//===----------------------------------------------------------------------===//
use crate::symbol::Symbol;
use crate::syntax;

/// The region field of a lifetime signature: how a `&T`'s scope depth is encoded.
///
/// Here rather than in the borrow checker because `region_id` is a field on
/// [`Type::Borrow`], and the parser has to write the "unset" sentinel into it long before
/// any checking happens. The rules that *interpret* these values stay in `crate::borrow`.
pub const REGION_MASK: u64 = 0x0FFF;

/// The reserved "region not yet assigned" sentinel: the maximum value the 12-bit region field can
/// hold. A parsed reference type carries it until a scope depth is assigned (see
/// `src/parser/types.rs`), and it surfaces in generic-deduction diagnostics as `region_id: 4095`.
///
/// It is **not** a scope depth — `verify_subtyping_bounds` treats it as a wildcard, never comparing
/// it numerically, so an unset region neither satisfies nor fails subtyping by accident (#267). It
/// is reserved: real depths are clamped to [`REGION_MAX`] so none ever equals the sentinel. Anyone
/// narrowing this field (e.g. #265 shrinking slot 0 to 9 bits) must keep a reserved sentinel at the
/// new field's maximum and clamp real depths below it — the numeric value must never be trusted as a
/// region.
pub const REGION_UNSET: u64 = REGION_MASK;

/// The largest assignable real region (scope depth): one below the [`REGION_UNSET`] sentinel, so a
/// genuine depth can never be mistaken for "unset". Deeper nesting is clamped to this (shortest-lived
/// valid region) rather than overflowing into the sentinel.
pub const REGION_MAX: u64 = REGION_MASK - 1;

/// Slot 0 (the return slot) reserves its top 3 region bits for the return-provenance code (#265), so
/// its region field is only **9 bits** — slots 1-3 keep the full 12. Any rule that reads slot 0's
/// region must mask with this, not [`REGION_MASK`]: reading the wide field would fold the provenance
/// bits into the lifetime and corrupt the comparison (exactly the truncation #267 warned of).
pub const REGION_MASK_0: u64 = 0x01FF;

/// The slot-0 counterpart of [`REGION_UNSET`]: the maximum of the narrowed 9-bit return-slot region
/// is its reserved "unset" sentinel (#265/#267). Recognised as a wildcard exactly like [`REGION_UNSET`].
pub const REGION_UNSET_0: u64 = REGION_MASK_0;

/// The largest assignable real region in slot 0 — one below [`REGION_UNSET_0`]. A return lifetime is
/// by construction a parameter's or `'static`, so it never needs deep nesting; anything deeper clamps
/// here rather than colliding with the sentinel or the provenance bits.
pub const REGION_MAX_0: u64 = REGION_MASK_0 - 1;

/// The element type of a scalar, or `None` for a generic or a non-scalar.
///
/// Here rather than in either backend because it asks a question about the AST, and both the
/// flattener and the flat emitter carried an identical copy of it.
pub fn scalar_of(ty: &Type) -> Option<ElementType> {
    match ty {
        Type::Scalar(ElementType::Generic(_)) => None,
        Type::Scalar(e) => Some(e.clone()),
        _ => None,
    }
}

/// Whether a return type is `void` — spelled `Type::Struct("void", _)`. A void-returning call
/// produces no result value; the flat emitter prints `-> ()`. `!` counts too: a function that
/// never returns has no result value either.
pub fn is_void_ty(ty: &Type) -> bool {
    matches!(ty, Type::Struct(n, _) if n.as_ref() == "void" || n.as_ref() == "none")
        || is_never_ty(ty)
}

/// The return type `!`: the function never returns. Spelled `Type::Struct("!", _)`, like `void`.
pub fn never_ty() -> Type {
    Type::Struct("!".into(), None)
}

/// Whether a return type is `!`.
pub fn is_never_ty(ty: &Type) -> bool {
    matches!(ty, Type::Struct(n, _) if n.as_ref() == "!")
}

/// A module's top-level names mapped to their GIDs, and every module's table by module path.
///
/// Here rather than in `crate::resolver` because the AST's own `resolve_names` walk threads them,
/// and the AST cannot depend on the resolver that consumes it.
pub type SymbolTable = std::collections::HashMap<Symbol, crate::gid::TypeId>;
pub type SymbolMap = std::collections::HashMap<Symbol, SymbolTable>;

#[derive(Debug, PartialEq, Eq, Clone, Copy, Default, Hash)]
pub struct Span {
    pub line: usize,
    pub column: usize,
    pub length: usize,
    /// Which macro expansion made this node, or 0 for source code. Two expansions of one
    /// macro share positions, so this is what tells their nodes apart.
    pub expansion: u32,
}

/// Do two topology indices denote the same device?
///
/// By VALUE, not by AST node. `PartialEq` on `Topology` used to be derived, so two spellings of
/// device 0 were unequal whenever their index literals differed in any field -- and they do,
/// routinely: `Topology::gpu()` below and `arch.rs` build the literal with `ty: None`, while
/// `check_transfer_expr` writes `ty: Some(I32)` inline, and a written-down `Topology::GPU[0]`
/// picks up `Some(I32)` when the checker infers its literal's type.
///
/// The visible cost was that a declared `Pinned<_, Topology::GPU[0]>` never matched what
/// `transfer` produces, so a placed tensor could not be passed to a function or stored in a
/// struct field at all (Vx#355). Annotating the one constructor would have fixed that program
/// and left the class open, since the two conventions are still spread across the tree.
///
/// This is also what the topology design asks for:
/// "topology identity = (registered-kind, index-term), with index equality decided by the
/// const-evaluator". Literals are decided here; anything else falls back to structural
/// equality, which is what the derive did for every case.
fn topology_index_eq(a: &Expr, b: &Expr) -> bool {
    if let (Expr::Number(x), Expr::Number(y)) = (a, b) {
        return match (
            x.value.as_ref().parse::<i128>(),
            y.value.as_ref().parse::<i128>(),
        ) {
            (Ok(xi), Ok(yi)) => xi == yi,
            // Not integers after all: compare how they were spelled rather than guessing.
            _ => x.value == y.value,
        };
    }
    a == b
}

/// The index of a declared topology. A bare name is device 0, so `X` and `X[0]` are one device.
/// Constant indices compare by value, also with a bare name, so the relation stays transitive.
fn declared_index_eq(a: &Option<Box<Expr>>, b: &Option<Box<Expr>>) -> bool {
    let value = |e: &Option<Box<Expr>>| match e {
        None => Some(0),
        Some(e) => crate::arch::const_topology_index(e),
    };
    match (value(a), value(b), a, b) {
        (Some(x), Some(y), _, _) => x == y,
        (_, _, Some(x), Some(y)) => topology_index_eq(x, y),
        _ => false,
    }
}

/// Two topologies are equal when they name the SAME DEVICE.
///
/// Hand-written rather than derived, and that is a semantic choice, not a style one. The
/// derive compared the index EXPRESSION as an AST node, so device 0 was not device 0 whenever
/// the two literals had been built differently — which happens constantly, because the tree
/// contains both conventions (`ty: None` from `Topology::gpu()` and `arch.rs`, `ty: Some(I32)`
/// from `check_transfer_expr` and from any annotation the checker has inferred). Spans counted
/// too, so the same device written in two places was two devices (Vx#355).
///
/// GUARANTEES
///
/// - It is a full equivalence relation: reflexive, symmetric, transitive. Reflexivity is the
///   one that needs a test rather than an argument — see below.
/// - Same kind, same index value ⇒ equal, however each side's literal was spelled or
///   annotated. `gpu(0)` from a constructor equals `Topology::GPU[0]` read from source.
/// - Different kind ⇒ not equal, even at the same index. `GPU[0] != NPU[0]`.
/// - Different index value ⇒ not equal. The index is what makes two devices nameable at all
///   ("prefill here, decode there"), so collapsing it would be worse than the bug this fixes.
///
/// REQUIRES
///
/// - **Any `Hash` on `Topology` must agree with this.** Hashing the index AST would put two
///   equal topologies in different buckets, which is a broken `HashMap`, not a slow one.
///   `Topology` deliberately has no `Hash`; the hashable identity is [`TopologyKind`], and
///   note that kind DROPS the index, so a kind-keyed map conflates every device of a kind.
/// - **A new variant needs an arm here.** The match is on a PAIR, which Rust cannot
///   exhaustiveness-check, so a forgotten variant silently compares unequal to itself. The
///   `_` arm asserts against exactly that and `every_topology_variant_is_equal_to_itself`
///   fires it.
/// - **`Eq` is not implemented.** The relation would justify it, but the non-literal fallback
///   defers to `Expr`'s derived `PartialEq`, so the claim would only be as good as that.
///
/// DOES NOT GUARANTEE
///
/// - A non-literal index is still compared structurally, so `GPU[i]` and `GPU[j]` are unequal
///   even when `i == j` at runtime. Deciding those needs the const-evaluator, which is what
///   the topology design means by "index equality
///   decided by the const-evaluator / prover". Literals are the part that is decided today.
/// - Two literals that are not both parseable integers fall back to comparing how they were
///   spelled, rather than guessing what they denote.
impl PartialEq for Topology {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Topology::CPU, Topology::CPU)
            | (Topology::AMX, Topology::AMX)
            | (Topology::ANE, Topology::ANE)
            | (Topology::CpuAvx512, Topology::CpuAvx512)
            | (Topology::CpuNeon, Topology::CpuNeon)
            | (Topology::Current, Topology::Current) => true,
            (Topology::NPU(a), Topology::NPU(b))
            | (Topology::AccCore(a), Topology::AccCore(b))
            | (Topology::GPU(a), Topology::GPU(b)) => topology_index_eq(a, b),
            (Topology::Custom(a, ia), Topology::Custom(b, ib)) => {
                a == b && declared_index_eq(ia, ib)
            }
            (Topology::Slice(ba, sa, ea), Topology::Slice(bb, sb, eb)) => {
                ba == bb && topology_index_eq(sa, sb) && topology_index_eq(ea, eb)
            }
            // Different variants are different topologies. The assert is what a hand-written
            // `PartialEq` costs: the derive covered every variant automatically, and a match on
            // a PAIR cannot be exhaustiveness-checked without writing all N^2 cross arms. So a
            // variant added above and forgotten here would land in this arm against ITSELF and
            // report not-equal -- a topology that is not itself, silently, which would take a
            // very confusing bug report to find. Same discriminant reaching here is always a
            // missing arm, never a real answer.
            _ => {
                debug_assert!(
                    std::mem::discriminant(self) != std::mem::discriminant(other),
                    "Topology::eq has no arm for this variant, so it compares unequal to itself; \
                     add it above"
                );
                false
            }
        }
    }
}

/// Where a value lives: the device that holds it, and the space on that device.
///
/// Both, always. A topology has a default space and a space is not anywhere in particular
/// without a device holding it, so these are two projections of one fact rather than
/// alternatives. The surface lets either be written; the other is derived.
///
/// Equality is over both, which is why the derivation cannot be deferred: a placement written as
/// a device and one written as its space name the same location and have to compare equal.
#[derive(Debug, Clone)]
pub struct Placement {
    pub topology: Topology,
    pub space: MemorySpace,
    /// Which projection the source stated. The other is derived, and is provisional until
    /// [`Placement::complete`] has this compilation's topology declarations: the parser can
    /// consult only the built-in table, and `Topology SmemDev { memory: Memory::SMEM }` is
    /// program-wide information that arrives in name resolution.
    ///
    /// Recorded rather than inferred because neither projection is injective in the direction
    /// that would let completion guess: a device holding a non-default space and a declared
    /// topology whose memory is not its like-named space are indistinguishable from the pair
    /// alone.
    stated: Stated,
    /// `aligned(N)` in the tensor type: the tensor starts at a multiple of N bytes. `None` is the
    /// least alignment of the space.
    pub alignment: Option<u64>,
}

/// Which half of a [`Placement`] the source wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stated {
    Device,
    Space,
}

/// The public reading of [`Stated`], for callers that must derive the other half themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Written {
    Device,
    Space,
}

/// Two spellings of one location are one type, so which projection the source happened to write
/// is not part of equality -- that is the whole point of carrying both. The alignment is.
impl PartialEq for Placement {
    fn eq(&self, other: &Self) -> bool {
        self.topology == other.topology
            && self.space == other.space
            && self.alignment == other.alignment
    }
}

impl Placement {
    /// A placement written as a device. The space is the one that device holds.
    pub fn on(topology: Topology) -> Self {
        let space = crate::arch::builtin_default_space(&topology.kind());
        Self {
            topology,
            space,
            stated: Stated::Device,
            alignment: None,
        }
    }

    /// A placement written as a space. The device is the one that holds it.
    ///
    /// A built-in space names its device outright. A declared one is held by whichever topology's
    /// `memory:` names it, which only the program's declarations can say, so the device starts as
    /// the like-named topology -- the convention `default_memory_for` already applies in the
    /// other direction -- and `complete` replaces it.
    pub fn at(space: MemorySpace) -> Self {
        let topology = crate::arch::owning_topology_in(&space, &Default::default())
            .unwrap_or_else(|_| Topology::Custom(Symbol::from(space.name().as_str()), None));
        Self {
            topology,
            space,
            stated: Stated::Space,
            alignment: None,
        }
    }

    /// A placement written as a space, with the device it names.
    ///
    /// The caller supplies a provisional device where it cannot yet know the real one; `complete`
    /// replaces it.
    pub fn in_space(space: MemorySpace, topology: Topology) -> Self {
        Self::from_parts(topology, space, Written::Space)
    }

    /// A placement with both halves known, such as one read back from a `.vxlib`. `written` says
    /// which half the source wrote: a memory names only device 0, so `GPU[1]` must stay a device.
    pub fn from_parts(topology: Topology, space: MemorySpace, written: Written) -> Self {
        Self {
            topology,
            space,
            stated: match written {
                Written::Device => Stated::Device,
                Written::Space => Stated::Space,
            },
            alignment: None,
        }
    }

    /// Fill the derived projection from this compilation's topology declarations.
    ///
    /// Idempotent, and a no-op for a placement whose stated side already determines the other
    /// under the built-in table. A space with no owning topology keeps its provisional device:
    /// resolution has no diagnostic channel, so the checker reports that.
    pub fn complete(
        &mut self,
        descriptors: &std::collections::HashMap<TopologyKind, crate::arch::TopologyDescriptor>,
    ) {
        match self.stated {
            Stated::Device => {
                self.space = crate::arch::default_space_in(&self.topology, descriptors)
            }
            Stated::Space => {
                if let Ok(t) = crate::arch::owning_topology_in(&self.space, descriptors) {
                    self.topology = t;
                }
            }
        }
    }

    /// Which projection the source wrote.
    ///
    /// A caller that has to check a placement cannot read the derived half and trust it: the
    /// derivation runs in name resolution, and a program that fails the type checker never gets
    /// there, so the checker sees the provisional value the parser left. Knowing which half was
    /// written lets such a caller derive the other from its own tables.
    pub fn written(&self) -> Written {
        match self.stated {
            Stated::Device => Written::Device,
            Stated::Space => Written::Space,
        }
    }

    /// The placement as the source wrote it, for a diagnostic that quotes the program rather than
    /// the projection derived from it. A reader who wrote `Topology::X` is not helped by being
    /// told about `Memory::X`.
    pub fn as_written(&self) -> String {
        match self.stated {
            Stated::Device => match self.topology.kind() {
                TopologyKind::Custom(_) => self.topology.to_string(),
                builtin => format!("Topology::{builtin:?}"),
            },
            Stated::Space => format!("Memory::{}", self.space.name()),
        }
    }
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone)]
pub enum Topology {
    CPU,
    NPU(Box<Expr>),
    AccCore(Box<Expr>),
    AMX,
    ANE,
    /// A discrete GPU, by device index. Bare `Topology::gpu(0)` in source means
    /// device 0; `Topology::gpu(0)[1]` names the second.
    ///
    /// The index is what makes more than one of them nameable. Until it existed
    /// a program could not say "prefill here, decode there" at all -- every
    /// `spawn on(Topology::gpu(0))` denoted the same anonymous device, and
    /// `Topology::gpu(0)[1]` was a parse error.
    GPU(Box<Expr>),
    CpuAvx512,
    CpuNeon,
    Slice(Box<Topology>, Box<Expr>, Box<Expr>), // For NPU[0..4] etc.
    /// A user-defined topology, identified by name and described in the topology
    /// registry (`crate::arch::topology_descriptor`). This is the open identity that
    /// lets users add their own topologies without editing the language.
    ///
    /// The index picks one device of a topology that declares `count:`. A bare name has
    /// `None`, and it means device 0.
    Custom(Symbol, Option<Box<Expr>>),
    Current,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub enum MemorySpace {
    CPUDRAM,
    NPUHBM,
    GpuHbm,
    LocalSRAM,
    NicRam,
    RemoteHbm,
    /// A user-defined memory space, identified by name. Lets a custom topology declare a
    /// novel memory (not one of the built-ins). See `Topology::Custom`.
    Custom(Symbol),
}

impl MemorySpace {
    /// Map a surface name (as written after `Memory::`) to a space: the built-in names map to
    /// their variants; any other identifier is a user-defined `Custom` space. Single source of
    /// truth shared by the parser and the memory hierarchy.
    pub fn from_name(name: &str) -> MemorySpace {
        match name {
            "CPU_DRAM" => MemorySpace::CPUDRAM,
            "NPU_HBM" => MemorySpace::NPUHBM,
            "GPU_HBM" => MemorySpace::GpuHbm,
            "Local_SRAM" => MemorySpace::LocalSRAM,
            "NIC_RAM" => MemorySpace::NicRam,
            "Remote_HBM" => MemorySpace::RemoteHbm,
            other => MemorySpace::Custom(Symbol::from(other)),
        }
    }

    /// The surface name of a space (the inverse of `from_name`), for diagnostics.
    pub fn name(&self) -> String {
        match self {
            MemorySpace::CPUDRAM => "CPU_DRAM".to_string(),
            MemorySpace::NPUHBM => "NPU_HBM".to_string(),
            MemorySpace::GpuHbm => "GPU_HBM".to_string(),
            MemorySpace::LocalSRAM => "Local_SRAM".to_string(),
            MemorySpace::NicRam => "NIC_RAM".to_string(),
            MemorySpace::RemoteHbm => "Remote_HBM".to_string(),
            MemorySpace::Custom(s) => s.as_ref().to_string(),
        }
    }
}

/// `on Topology::Any` says that a function runs where it is called. The parser writes it as a
/// generic topology parameter named `ANY_TOPOLOGY_PARAM`. No program can write that name, so no
/// parameter type can bind it.
pub const ANY_TOPOLOGY: &str = "Any";
pub const ANY_TOPOLOGY_PARAM: &str = "$Any";

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub enum TopologyKind {
    CPU,
    NPU,
    AccCore,
    AMX,
    ANE,
    GPU,
    CpuAvx512,
    CpuNeon,
    Slice,
    Custom(Symbol),
    Current,
}

/// The surface name of a topology kind, for diagnostics. `Debug` spells the variant
/// (`GpuHbm`, `Custom("SMEM")`), which is the compiler's name for it rather than the user's.
impl std::fmt::Display for TopologyKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            TopologyKind::CPU => "CPU",
            TopologyKind::NPU => "NPU",
            TopologyKind::AccCore => "AccCore",
            TopologyKind::AMX => "AMX",
            TopologyKind::ANE => "ANE",
            TopologyKind::GPU => "GPU",
            TopologyKind::CpuAvx512 => "CpuAvx512",
            TopologyKind::CpuNeon => "CpuNeon",
            TopologyKind::Slice => "Slice",
            TopologyKind::Current => "Current",
            TopologyKind::Custom(name) => name.as_ref(),
        };
        f.write_str(s)
    }
}

/// A device index as the program wrote it: a number or a name. Anything longer prints as `..`.
fn write_index(f: &mut std::fmt::Formatter<'_>, e: &Expr) -> std::fmt::Result {
    match e {
        Expr::Number(n) => f.write_str(&n.value),
        Expr::Identifier(id) => write!(f, "{}", id.name),
        _ => f.write_str(".."),
    }
}

/// The topology as the program writes it, `Topology::NPU[0]`, for diagnostics.
impl std::fmt::Display for Topology {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Topology::")?;
        match self {
            Topology::NPU(e)
            | Topology::AccCore(e)
            | Topology::GPU(e)
            | Topology::Custom(_, Some(e)) => {
                write!(f, "{}[", self.kind())?;
                write_index(f, e)?;
                write!(f, "]")
            }
            Topology::Slice(base, start, end) => {
                write!(f, "{}[", base.kind())?;
                write_index(f, start)?;
                write!(f, "..")?;
                write_index(f, end)?;
                write!(f, "]")
            }
            _ => write!(f, "{}", self.kind()),
        }
    }
}

impl TopologyKind {
    /// The built-in topology a name means, or `Custom` for any other name.
    pub fn from_name(name: &str) -> TopologyKind {
        match name {
            "CPU" => TopologyKind::CPU,
            "NPU" => TopologyKind::NPU,
            "AccCore" => TopologyKind::AccCore,
            "AMX" => TopologyKind::AMX,
            "ANE" => TopologyKind::ANE,
            "GPU" => TopologyKind::GPU,
            "CpuAvx512" | "CPU_AVX512" => TopologyKind::CpuAvx512,
            "CpuNeon" | "CPU_Neon" => TopologyKind::CpuNeon,
            "Current" => TopologyKind::Current,
            other => TopologyKind::Custom(crate::symbol::Symbol::from(other)),
        }
    }
}

impl Topology {
    /// `Topology::gpu(0)[index]`.
    ///
    /// Most callers want device 0 -- a site that has no device to name, or a
    /// test that does not care which one. Spelling it out keeps those honest:
    /// picking 0 is a choice, and one that is wrong on a machine where the
    /// program meant a particular device.
    pub fn gpu(index: i64) -> Topology {
        Topology::GPU(Box::new(Expr::Number(crate::syntax::NumberExpr::new(
            index.to_string(),
            None,
            crate::syntax::Span::default(),
        ))))
    }

    /// `Topology::<name>[index]`, device `index` of a declared topology.
    pub fn declared_device(name: Symbol, index: i64) -> Topology {
        Topology::Custom(
            name,
            Some(Box::new(Expr::Number(crate::syntax::NumberExpr::new(
                index.to_string(),
                None,
                crate::syntax::Span::default(),
            )))),
        )
    }

    pub fn kind(&self) -> TopologyKind {
        match self {
            Topology::CPU => TopologyKind::CPU,
            Topology::NPU(_) => TopologyKind::NPU,
            Topology::AccCore(_) => TopologyKind::AccCore,
            Topology::AMX => TopologyKind::AMX,
            Topology::ANE => TopologyKind::ANE,
            Topology::GPU(_) => TopologyKind::GPU,
            Topology::CpuAvx512 => TopologyKind::CpuAvx512,
            Topology::CpuNeon => TopologyKind::CpuNeon,
            // A slice of a declared topology is devices of that topology, with its memory and its
            // element types. The built-in `Slice` kind is a range of NPUs.
            Topology::Slice(base, ..) => match base.kind() {
                declared @ TopologyKind::Custom(_) => declared,
                _ => TopologyKind::Slice,
            },
            Topology::Custom(name, _) => TopologyKind::Custom(name.clone()),
            Topology::Current => TopologyKind::Current,
        }
    }

    pub fn is_same_kind(&self, other: &Self) -> bool {
        self.kind() == other.kind()
    }

    /// The literal device index, when the topology has one and it is a literal.
    pub fn device_index(&self) -> Option<i64> {
        let literal = |e: &Expr| match e {
            Expr::Number(n) => n.value.parse::<i64>().ok(),
            _ => None,
        };
        match self {
            Topology::NPU(e)
            | Topology::AccCore(e)
            | Topology::GPU(e)
            | Topology::Custom(_, Some(e)) => literal(e),
            _ => None,
        }
    }

    /// Whether two topologies denote the same device.
    ///
    /// Not the derived `PartialEq`, which compares the index *expression* --
    /// span and inferred type included -- so the same topology written in two
    /// places can compare unequal while naming one device. `Topology::GPU` in a
    /// function signature and at its call site produced exactly that: identical
    /// text, one index stamped `i32` and one not.
    ///
    /// Kind first, then index by value when both are literals. A non-literal
    /// index is not resolvable here, so those fall back to structural equality
    /// rather than being assumed equal.
    pub fn same_device(&self, other: &Self) -> bool {
        if self.kind() != other.kind() {
            return false;
        }
        match (self.device_index(), other.device_index()) {
            (Some(a), Some(b)) => a == b,
            _ => self == other,
        }
    }

    /// Substitute const generics into this topology's *index* expressions, so `NPU[R]` in a
    /// `shard<const R : i32>` body becomes `NPU[5]` at the `shard<5>` instantiation. Without this
    /// a monomorphized index stayed a bare identifier, `topology_dispatch_id` fell back to device
    /// 0, and every shard of a parallel program silently targeted the same device (#284).
    ///
    /// Substitutes only the indices; a topology *variable* (`<D: Topology>`) is bound separately
    /// during monomorphization, since it maps to a `Topology` rather than a `Type`.
    pub fn substitute(&self, mapping: &std::collections::HashMap<Symbol, Type>) -> Topology {
        match self {
            Topology::NPU(e) => Topology::NPU(Box::new(e.substitute(mapping))),
            Topology::GPU(e) => Topology::GPU(Box::new(e.substitute(mapping))),
            Topology::AccCore(e) => Topology::AccCore(Box::new(e.substitute(mapping))),
            Topology::Custom(name, Some(e)) => {
                Topology::Custom(name.clone(), Some(Box::new(e.substitute(mapping))))
            }
            Topology::Slice(base, start, end) => Topology::Slice(
                Box::new(base.substitute(mapping)),
                Box::new(start.substitute(mapping)),
                Box::new(end.substitute(mapping)),
            ),
            other => other.clone(),
        }
    }

    /// The surface spelling of a topology, for diagnostics — `NPU[0]`, `NPU[0..144]`, `RubinCPX`.
    /// Diagnostics previously interpolated the `Debug` form, which rendered an indexed topology as
    /// `NPU(Number(NumberExpr { value: "0", ty: Some(I32), span: .. }))` — unreadable in a headline
    /// error. An index that is not a literal falls back to its own display (`NPU[i]`). (#253)
    pub fn display_name(&self) -> String {
        let idx = |e: &Expr| -> String {
            match e {
                Expr::Number(n) => n.value.to_string(),
                Expr::Identifier(id) => id.name.to_string(),
                _ => "?".to_string(),
            }
        };
        match self {
            Topology::CPU => "CPU".to_string(),
            Topology::NPU(e) => format!("NPU[{}]", idx(e)),
            Topology::AccCore(e) => format!("AccCore[{}]", idx(e)),
            Topology::AMX => "AMX".to_string(),
            Topology::ANE => "ANE".to_string(),
            Topology::GPU(e) => format!("GPU[{}]", idx(e)),
            Topology::CpuAvx512 => "CpuAvx512".to_string(),
            Topology::CpuNeon => "CpuNeon".to_string(),
            Topology::Slice(base, start, end) => {
                format!("{}[{}..{}]", base.display_name(), idx(start), idx(end))
            }
            Topology::Custom(name, None) => name.to_string(),
            Topology::Custom(name, Some(e)) => format!("{name}[{}]", idx(e)),
            Topology::Current => "Current".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ElementType {
    F16,
    F32,
    F64,
    BF16,
    F8E4M3,
    F8E5M2,
    /// OCP fp4 (E2M1). Blackwell-class tensor cores have it; Hopper does not,
    /// which is the boundary a machine file needs to be able to state.
    F4E2M1,
    /// OCP E8M0: a power of two from 2^-127 to 2^127, or NaN. It holds the block scales of MXFP4.
    F8E8M0,
    I4,
    U4,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    I128,
    U128,
    /// The 256-bit integers. Every word of the EVM is 256 bits.
    I256,
    U256,
    /// The size type: 64 bits, from 0 to `i64::MAX`, so its top bit is always clear. See
    /// `docs/discussions/size_type.md`.
    USize,
    Bool,
    Generic(Symbol),
}

/// One dimension of a tensor type. The extent state is the tag, so the type stays open to
/// a further state (a run-time extent with a declared bound) without every site that reads
/// a dimension changing again.
///
/// `Static` is the common case and `Dyn` the exception, so boxing the expression would cost
/// an allocation per dimension of every tensor type to shrink the rare `?`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum Dim {
    /// `[2, 3]`, `[N, M]`, `[BATCH * CTX]`: a literal, a const-generic name, or an expression
    /// the checker folds. Everything a dimension could be before `?` existed.
    Static(Expr),
    /// `?`: the extent is a run-time value; the rank is the list's length. `?n` also gives the
    /// extent a name that the function's body and contracts read (`docs/lang/types.md`).
    Dyn(Option<Symbol>),
}

/// The name of a run-time extent is not part of its type: `Tensor<f32, [?n]>` is the type
/// `Tensor<f32, [?]>`, so a tensor of either type fits where the other is asked.
impl PartialEq for Dim {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Dim::Static(a), Dim::Static(b)) => same_extent(a, b),
            (Dim::Dyn(_), Dim::Dyn(_)) => true,
            _ => false,
        }
    }
}

/// Whether two static dimensions are the same extent. A variable compares by its name and ID, not
/// by where the program wrote it, as a number does. So `[rows]` written twice is one type, and
/// the `rows` of a later `let` is another extent.
fn same_extent(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Identifier(x), Expr::Identifier(y)) => x.name == y.name && x.local == y.local,
        (Expr::BinaryOp(x), Expr::BinaryOp(y)) => {
            x.op == y.op && same_extent(&x.lhs, &y.lhs) && same_extent(&x.rhs, &y.rhs)
        }
        (Expr::UnaryOp(x), Expr::UnaryOp(y)) => x.op == y.op && same_extent(&x.expr, &y.expr),
        _ => a == b,
    }
}

impl Dim {
    /// The expression of a static dimension; `None` for `?`.
    pub fn as_static(&self) -> Option<&Expr> {
        match self {
            Dim::Static(e) => Some(e),
            Dim::Dyn(_) => None,
        }
    }

    /// The name that `?n` gives a run-time extent.
    pub fn extent_name(&self) -> Option<&Symbol> {
        match self {
            Dim::Dyn(name) => name.as_ref(),
            Dim::Static(_) => None,
        }
    }

    /// The value of a dimension spelled as a number literal.
    pub fn literal(&self) -> Option<&str> {
        match self {
            Dim::Static(Expr::Number(n)) => Some(n.value.as_ref()),
            _ => None,
        }
    }

    pub fn substitute(&self, mapping: &std::collections::HashMap<Symbol, Type>) -> Dim {
        match self {
            Dim::Static(e) => Dim::Static(e.substitute(mapping)),
            Dim::Dyn(name) => Dim::Dyn(name.clone()),
        }
    }
}

/// Each `?n` in the tensor types of `params`, in order: the name, the index of the parameter,
/// and the axis. A parameter's tensor can be behind `&` or `&mut`; the parser refuses a name
/// anywhere else.
pub fn extent_names(params: &[(Symbol, Type)]) -> Vec<(Symbol, usize, usize)> {
    let mut out = Vec::new();
    for (p, (_, ty)) in params.iter().enumerate() {
        if let Type::Tensor(_, dims, _) = ty.behind_refs() {
            for (axis, d) in dims.iter().enumerate() {
                if let Some(name) = d.extent_name() {
                    out.push((name.clone(), p, axis));
                }
            }
        }
    }
    out
}

/// Split a type-argument list on the commas that separate ARGUMENTS, ignoring those inside a
/// nested instance. A plain `split(',')` cuts `Pair<i32, f32>` in half when it is one argument
/// of `Holder<Pair<i32, f32>>`, and both halves then parse as nonsense struct names.
pub fn split_type_args(inner: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, c) in inner.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(inner[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(inner[start..].trim());
    out.retain(|s| !s.is_empty());
    out
}

/// Substitute type parameters throughout a generic name such as `Map<Filter<I, T>, T, U>`,
/// descending into nested arguments, and keep whatever follows the argument list
/// (`Vec<T>::new`) as it is.
///
/// Substituting argument by argument after a flat split both cut a nested argument at its comma
/// and left the parameters inside it untouched.
pub fn substitute_type_name(
    name: &str,
    mapping: &std::collections::HashMap<Symbol, Type>,
) -> String {
    // `&T`, `&mut T`, `*mut T` and `*const T`: the reference or pointer stays, what it refers
    // to is substituted.
    let trimmed = name.trim();
    for prefix in ["&mut ", "&", "*mut ", "*const "] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return format!("{prefix}{}", substitute_type_name(rest, mapping));
        }
    }
    let Some(open) = name.find('<') else {
        return match mapping.get(name.trim()) {
            Some(concrete) => concrete.to_string(),
            None => name.to_string(),
        };
    };
    // The `>` that closes the first `<`, not merely the first `>`.
    let mut depth = 0usize;
    let mut close = None;
    for (i, c) in name.char_indices().skip(open) {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return name.to_string();
    };
    let args: Vec<String> = split_type_args(&name[open + 1..close])
        .into_iter()
        .map(|arg| substitute_type_name(arg, mapping))
        .collect();
    format!(
        "{}<{}>{}",
        &name[..open],
        args.join(", "),
        &name[close + 1..]
    )
}

/// The memory variable that a tensor's placement names: `M` in `Tensor<f32, [4], Memory::M>`, where
/// `M` may be a `<M : Memory>` parameter. Only a written memory can be one.
pub fn memory_variable(p: &Placement) -> Option<&Symbol> {
    match (&p.space, p.written()) {
        (MemorySpace::Custom(name), Written::Space) => Some(name),
        _ => None,
    }
}

/// `place`, with a memory variable replaced by the memory that `mapping` binds it to.
pub(crate) fn substitute_memory(
    place: &Option<Placement>,
    mapping: &std::collections::HashMap<Symbol, Type>,
) -> Option<Placement> {
    let bound = place
        .as_ref()
        .and_then(memory_variable)
        .and_then(|name| mapping.get(name))
        .and_then(Type::as_memory_argument);
    match bound {
        Some(memory) => memory.clone(),
        None => place.clone(),
    }
}

#[derive(Debug, PartialEq, Clone)]
pub enum Type {
    /// A shaped tensor. Its extents are part of the type, so `[2, 3]` and `[4, 5]` are
    /// different types and get different monomorphs (Vx#401); each is a [`Dim`], so a
    /// run-time extent is spelled per position rather than by a different type.
    Tensor(ElementType, Vec<Dim>, Option<Placement>),
    Ref(Box<Type>, MemorySpace),
    Borrow {
        inner: Box<Type>,
        mem_space: Option<MemorySpace>,
        is_mut: bool,
        region_id: usize,
    }, // (type, mem_space, is_mut, region_id)
    /// A raw pointer, and where the memory it points into lives. `None` is host memory, which is
    /// what a bare `*mut T` means; `*mut T in Memory::GPU_HBM` fills the slot. The placement
    /// belongs to the pointee: it says where a load through the pointer would read.
    Pointer(Box<Type>, Option<Placement>, bool), // (type, placement, is_mut)
    Scalar(ElementType),
    Struct(Symbol, Option<crate::gid::TypeId>),
    Enum(Symbol, Option<crate::gid::TypeId>),
    Verified(Box<Type>),
    /// A tensor whose elements are all different. It is read only, so the claim holds while it
    /// lives.
    Distinct(Box<Type>),
    /// A table of `[start, end)` ranges, one in each row, that do not overlap. It is read only, so
    /// the claim holds while it lives.
    DisjointRanges(Box<Type>),
    Pinned(Box<Type>, Topology),
    Generic(Symbol, Option<crate::gid::TypeId>), // e.g. T
    GenericInstance(Box<Type>, Vec<Type>),       // e.g. Config<f32>
    Module(Symbol, std::collections::HashMap<Symbol, Type>), // (path, exported_symbols)
    Simd(ElementType, usize),                    // e.g. <4 x f32>
    /// `fn(i32, f32) -> f32`. The `bool` is unsafe-ness: a function's contract travels with its
    /// type, so binding it to a name does not discard it. A safe function is usable where an
    /// unsafe one is expected; the reverse is refused.
    Function(Vec<Type>, Box<Type>, bool),
    Closure(Vec<Type>, Box<Type>), // Fat pointer closure type
    Const(ConstArg),               // E.g., generic const argument like `10`
    Unknown,
}

/// A constant argument of a generic type, such as the `8 / 2` in `Grid<8 / 2>`. Two arguments
/// are equal when they have the same value, so `Grid<8 / 2>` and `Grid<4>` are one type. An
/// argument with no value, such as `N + 1`, equals the same expression in any other place.
#[derive(Clone)]
pub struct ConstArg(Box<syntax::expr::Expr>);

impl ConstArg {
    pub fn new(expr: syntax::expr::Expr) -> Self {
        ConstArg(Box::new(expr))
    }
}

impl std::ops::Deref for ConstArg {
    type Target = syntax::expr::Expr;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ConstArg {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl std::fmt::Debug for ConstArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl PartialEq for ConstArg {
    fn eq(&self, other: &Self) -> bool {
        use crate::syntax::identity::const_key;
        match (const_key(&self.0), const_key(&other.0)) {
            (Some(a), Some(b)) => a == b,
            _ => self.0 == other.0,
        }
    }
}

pub trait Mangle {
    fn mangle_to(&self, w: &mut dyn std::fmt::Write) -> std::fmt::Result;
    fn mangle(&self) -> String {
        let mut s = String::new();
        let _ = self.mangle_to(&mut s);
        s
    }
}

/// The part of a method's name that says which trait impl it came from: `""` for an inherent
/// impl, `From$i32$` for `impl From<i32> for ...`.
///
/// Without it, two impls of one trait for one type land on one name: `impl From<i32> for i64`
/// and `impl From<u8> for i64` are both `i64$from`, and the second is dropped by the by-name
/// dedup before its body is ever emitted. Rust puts the same three things in its v0 symbols --
/// self type, trait, trait arguments -- which is what makes `<i64 as From<i32>>::from` and
/// `<i64 as From<u8>>::from` different functions there.
///
/// Only a trait that HAS arguments contributes one, and that is the whole rule rather than a
/// shortcut: two impls of one trait for one type can differ in nothing but those arguments, so a
/// trait without them can be implemented for a type at most once and cannot collide with itself.
/// `impl Math for f32` therefore keeps `f32$abs`, which is what the stdlib's scalar intrinsics
/// and every fixture naming one already say.
///
/// Two DIFFERENT traits supplying one method name for one type still collide, exactly as they did
/// before; that pair is refused at the call site (E3035) rather than resolved here.
///
/// Trailing separator rather than leading, so a caller joins it to the method name and gets the
/// inherent spelling back for free when there is no trait.
pub fn trait_segment(trait_name: Option<&crate::symbol::Symbol>, trait_args: &[Type]) -> String {
    let Some(t) = trait_name else {
        return String::new();
    };
    if trait_args.is_empty() {
        return String::new();
    }
    let mut s = t.as_ref().to_string();
    for a in trait_args {
        s.push('$');
        s.push_str(&a.mangle());
    }
    s.push('$');
    s
}

/// The mangled name of a method written in an `impl` block, as instance dispatch spells it:
/// `i64$from` for an inherent impl, `i64$From$i32$from` for a trait's.
///
/// Every site that builds one calls this, because a call has to arrive at the same string the
/// definition did or it resolves to nothing.
pub fn mangle_method(
    target: &Type,
    trait_name: Option<&crate::symbol::Symbol>,
    trait_args: &[Type],
    method: &str,
) -> String {
    format!(
        "{}${}{}",
        target.mangle(),
        trait_segment(trait_name, trait_args),
        method
    )
}

/// The largest tuple defined by `core::tuple`.
pub(crate) const MAX_TUPLE: usize = 6;

/// The number of elements in a tuple type named `Tuple2` through `Tuple6`.
pub(crate) fn tuple_arity(name: &str) -> Option<usize> {
    let suffix = name.strip_prefix("Tuple")?;
    let arity = suffix.parse().ok()?;
    (!suffix.starts_with(['0', '+']) && (2..=MAX_TUPLE).contains(&arity)).then_some(arity)
}

impl Type {
    /// The element types of a tuple, also when matched through a reference.
    pub fn tuple_elements(&self) -> Option<&[Type]> {
        let mut tuple = self;
        while let Type::Borrow { inner, .. } = tuple {
            tuple = inner;
        }
        let Type::GenericInstance(base, args) = tuple else {
            return None;
        };
        let Type::Struct(name, _) = base.as_ref() else {
            return None;
        };
        (tuple_arity(name)? == args.len()).then_some(args)
    }

    /// A tuple pattern projects through every borrow of the tuple. An element is mutable
    /// only if each of those borrows is mutable.
    pub(crate) fn tuple_element_binding_type(
        &self,
        index: usize,
        mut region: usize,
    ) -> Option<Type> {
        let field = self.tuple_elements()?.get(index)?.clone();
        let mut ty = self;
        let mut mutable = true;
        let mut mem = None;
        while let Type::Borrow {
            inner,
            mem_space,
            is_mut,
            region_id,
        } = ty
        {
            mutable &= *is_mut;
            region = region.max(*region_id);
            mem = Some(mem_space);
            ty = inner;
        }
        Some(match mem {
            Some(space) => Type::Borrow {
                inner: Box::new(field),
                mem_space: space.clone(),
                is_mut: mutable,
                region_id: region,
            },
            None => field,
        })
    }

    /// The name of the struct or enum that this type names, and its type arguments: `Vec` and
    /// `[i32]` for `Vec<i32>`. `None` for any other type.
    pub fn nominal_with_args(&self) -> Option<(&Symbol, &[Type])> {
        match self {
            Type::Struct(name, _) | Type::Enum(name, _) => Some((name, &[])),
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) | Type::Enum(name, _) => Some((name, args)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Each name that `?n` gives an extent anywhere in this type, also in a type inside it.
    pub fn all_extent_names(&self, out: &mut Vec<Symbol>) {
        match self {
            Type::Tensor(_, dims, _) => {
                out.extend(dims.iter().filter_map(Dim::extent_name).cloned())
            }
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Pointer(inner, ..)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => inner.all_extent_names(out),
            Type::GenericInstance(base, args) => {
                base.all_extent_names(out);
                args.iter().for_each(|a| a.all_extent_names(out));
            }
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                params.iter().for_each(|p| p.all_extent_names(out));
                ret.all_extent_names(out);
            }
            Type::Module(_, symbols) => symbols.values().for_each(|t| t.all_extent_names(out)),
            Type::Scalar(_)
            | Type::Struct(..)
            | Type::Enum(..)
            | Type::Generic(..)
            | Type::Simd(..)
            | Type::Const(_)
            | Type::Unknown => {}
        }
    }

    /// The type that `&` and `&mut` layers refer to.
    pub fn behind_refs(&self) -> &Type {
        match self {
            Type::Ref(inner, _) | Type::Borrow { inner, .. } => inner.behind_refs(),
            other => other,
        }
    }

    pub fn is_linear(&self) -> bool {
        match self {
            Type::Ref(_, _)
            | Type::Tensor(_, _, _)
            | Type::Verified(_)
            | Type::Distinct(_)
            | Type::DisjointRanges(_)
            | Type::Pinned(_, _)
            | Type::Enum(_, _) => true,
            // `void` is spelled as a struct, but there is nothing in it to move.
            Type::Struct(..) => !is_void_ty(self),
            // `Option<Noisy>` or `W<i32>` moves as `Noisy` and `W` do.
            Type::GenericInstance(base, _) => base.is_linear(),
            _ => false,
        }
    }

    pub fn substitute(&self, mapping: &std::collections::HashMap<Symbol, Type>) -> Type {
        match self {
            // A trait's `Self` has no concrete target while the parser reads its body.
            Type::Struct(name, None) if name.as_ref() == "Self" => {
                mapping.get(name).cloned().unwrap_or_else(|| self.clone())
            }
            Type::Generic(name, _) => {
                if let Some(concrete) = mapping.get(name) {
                    concrete.clone()
                } else {
                    self.clone()
                }
            }
            Type::Const(expr) => Type::Const(ConstArg::new(expr.substitute(mapping))),
            Type::GenericInstance(base, args) => {
                let new_base = base.substitute(mapping);
                let new_args = args.iter().map(|a| a.substitute(mapping)).collect();
                Type::GenericInstance(Box::new(new_base), new_args)
            }
            Type::Borrow {
                inner,
                mem_space,
                is_mut,
                region_id,
            } => Type::Borrow {
                inner: Box::new(inner.substitute(mapping)),
                mem_space: mem_space.clone(),
                is_mut: *is_mut,
                region_id: *region_id,
            },
            Type::Pointer(inner, mem, is_mut) => Type::Pointer(
                Box::new(inner.substitute(mapping)),
                substitute_memory(mem, mapping),
                *is_mut,
            ),
            Type::Tensor(el_ty, dims, top) => {
                let new_el_ty = if let ElementType::Generic(ref name) = el_ty {
                    if let Some(Type::Scalar(concrete_el)) = mapping.get(name) {
                        concrete_el.clone()
                    } else {
                        el_ty.clone()
                    }
                } else {
                    el_ty.clone()
                };
                let new_dims = dims.iter().map(|d| d.substitute(mapping)).collect();
                Type::Tensor(new_el_ty, new_dims, substitute_memory(top, mapping))
            }
            Type::Ref(inner, mem) => Type::Ref(Box::new(inner.substitute(mapping)), mem.clone()),
            Type::Verified(inner) => Type::Verified(Box::new(inner.substitute(mapping))),
            Type::Distinct(inner) => Type::Distinct(Box::new(inner.substitute(mapping))),
            Type::DisjointRanges(inner) => {
                Type::DisjointRanges(Box::new(inner.substitute(mapping)))
            }
            Type::Pinned(inner, top) => {
                Type::Pinned(Box::new(inner.substitute(mapping)), top.clone())
            }
            Type::Simd(el_ty, n) => {
                let new_el_ty = if let ElementType::Generic(ref name) = el_ty {
                    if let Some(Type::Scalar(concrete_el)) = mapping.get(name) {
                        concrete_el.clone()
                    } else {
                        el_ty.clone()
                    }
                } else {
                    el_ty.clone()
                };
                Type::Simd(new_el_ty, *n)
            }
            Type::Function(params, ret, unsafe_fn) => {
                let new_params = params.iter().map(|p| p.substitute(mapping)).collect();
                let new_ret = Box::new(ret.substitute(mapping));
                Type::Function(new_params, new_ret, *unsafe_fn)
            }
            Type::Closure(params, ret) => {
                let new_params = params.iter().map(|p| p.substitute(mapping)).collect();
                let new_ret = Box::new(ret.substitute(mapping));
                Type::Closure(new_params, new_ret)
            }
            Type::Unknown => Type::Unknown,
            _ => self.clone(),
        }
    }

    // Mangle trait is implemented below

    pub fn topology(&self) -> Option<Topology> {
        self.placement().map(|p| p.topology.clone())
    }

    /// Where this value lives, when its type says.
    pub fn placement(&self) -> Option<&Placement> {
        match self {
            Type::Tensor(_, _, p) => p.as_ref(),
            // A `Distinct` tensor is the tensor, with a claim about its values.
            Type::Distinct(inner) | Type::DisjointRanges(inner) => inner.placement(),
            _ => None,
        }
    }

    /// Whether a tensor occurs anywhere inside this type. Only a tensor can carry a placement,
    /// and only a tensor can be given a location by a wrapper (`Ref<Tensor<..>, Memory::X>`,
    /// `Pinned<Tensor<..>, Topology::X>`), so a type with no tensor in it has nothing for a
    /// placement check to look at. Exhaustive over the variants, so a new one that holds a
    /// type is walked rather than skipped.
    /// Whether a type parameter, `T`, is still in the type: `Vec<T>` or `&T`.
    pub fn has_generic_params(&self) -> bool {
        match self {
            Type::Generic(..) | Type::Scalar(ElementType::Generic(_)) => true,
            Type::Tensor(el, ..) | Type::Simd(el, _) => matches!(el, ElementType::Generic(_)),
            Type::GenericInstance(base, args) => {
                base.has_generic_params() || args.iter().any(Type::has_generic_params)
            }
            Type::Borrow { inner, .. }
            | Type::Ref(inner, _)
            | Type::Pointer(inner, ..)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => inner.has_generic_params(),
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                params.iter().any(Type::has_generic_params) || ret.has_generic_params()
            }
            _ => false,
        }
    }

    /// The type parameters still in the type: `T` for `Vec<T>` or `&T`.
    pub fn generic_params(&self) -> Vec<Symbol> {
        let mut names = Vec::new();
        self.add_generic_params(&mut names);
        names
    }

    fn add_generic_params(&self, names: &mut Vec<Symbol>) {
        match self {
            Type::Generic(name, _)
            | Type::Scalar(ElementType::Generic(name))
            | Type::Tensor(ElementType::Generic(name), ..)
            | Type::Simd(ElementType::Generic(name), _) => names.push(name.clone()),
            Type::GenericInstance(base, args) => {
                base.add_generic_params(names);
                args.iter().for_each(|a| a.add_generic_params(names));
            }
            Type::Borrow { inner, .. }
            | Type::Ref(inner, _)
            | Type::Pointer(inner, ..)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => inner.add_generic_params(names),
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                params.iter().for_each(|p| p.add_generic_params(names));
                ret.add_generic_params(names);
            }
            _ => {}
        }
    }

    /// The element type of a tensor, peeling any borrow, reference, or qualifier wrappers.
    pub fn peel_tensor_element(&self) -> Option<&ElementType> {
        let mut ty = self;
        loop {
            match ty {
                Type::Tensor(e, ..) => return Some(e),
                Type::Borrow { inner, .. }
                | Type::Ref(inner, _)
                | Type::Pinned(inner, _)
                | Type::Verified(inner)
                | Type::Distinct(inner)
                | Type::DisjointRanges(inner) => ty = inner,
                _ => return None,
            }
        }
    }

    pub fn mentions_tensor(&self) -> bool {
        match self {
            Type::Tensor(..) => true,
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Pointer(inner, _, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => inner.mentions_tensor(),
            Type::GenericInstance(base, args) => {
                base.mentions_tensor() || args.iter().any(Type::mentions_tensor)
            }
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                params.iter().any(Type::mentions_tensor) || ret.mentions_tensor()
            }
            Type::Module(_, exports) => exports.values().any(Type::mentions_tensor),
            Type::Scalar(_)
            | Type::Struct(..)
            | Type::Enum(..)
            | Type::Generic(..)
            | Type::Simd(..)
            | Type::Const(_)
            | Type::Unknown => false,
        }
    }

    /// Whether anything inside this type can state a location: a tensor, which carries a
    /// placement or is given one by a wrapper, or a pointer whose placement is written. This is
    /// the gate in front of the placement checks, which walk only the types that pass it.
    pub fn states_a_location(&self) -> bool {
        match self {
            Type::Tensor(..) => true,
            Type::Pointer(inner, place, _) => place.is_some() || inner.states_a_location(),
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => inner.states_a_location(),
            Type::GenericInstance(base, args) => {
                base.states_a_location() || args.iter().any(Type::states_a_location)
            }
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                params.iter().any(Type::states_a_location) || ret.states_a_location()
            }
            Type::Module(_, exports) => exports.values().any(Type::states_a_location),
            Type::Scalar(_)
            | Type::Struct(..)
            | Type::Enum(..)
            | Type::Generic(..)
            | Type::Simd(..)
            | Type::Const(_)
            | Type::Unknown => false,
        }
    }

    /// The memory that a `<M : Memory>` parameter is bound to, as the mapping of an instance holds
    /// it: a pointer of unknown type into that memory. `None` inside is host memory.
    pub fn memory_argument(memory: Option<Placement>) -> Type {
        Type::Pointer(Box::new(Type::Unknown), memory, false)
    }

    /// The memory of a [`Type::memory_argument`].
    pub fn as_memory_argument(&self) -> Option<&Option<Placement>> {
        match self {
            Type::Pointer(inner, memory, false) if **inner == Type::Unknown => Some(memory),
            _ => None,
        }
    }

    /// Fills in the derived half of every placement inside this type (see
    /// [`Placement::complete`]).
    pub fn complete_placements(
        &mut self,
        descriptors: &std::collections::HashMap<TopologyKind, crate::arch::TopologyDescriptor>,
    ) {
        match self {
            Type::Tensor(_, _, Some(p)) => p.complete(descriptors),
            Type::Pointer(inner, place, _) => {
                if let Some(p) = place {
                    p.complete(descriptors);
                }
                inner.complete_placements(descriptors);
            }
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => inner.complete_placements(descriptors),
            Type::GenericInstance(base, args) => {
                base.complete_placements(descriptors);
                for a in args {
                    a.complete_placements(descriptors);
                }
            }
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                for p in params {
                    p.complete_placements(descriptors);
                }
                ret.complete_placements(descriptors);
            }
            _ => {}
        }
    }

    /// Every placement written anywhere inside this type, outermost first.
    ///
    /// A placed tensor is reachable through the wrapper types as well as at the top -- a
    /// `Verified<Tensor<f32, [4], Memory::X>>` states the same location -- so a check that reads
    /// only the outer type misses the ones that are nested.
    pub fn for_each_placement(&self, f: &mut impl FnMut(&Placement)) {
        if let Some(p) = self.placement() {
            f(p);
        }
        match self {
            Type::Pointer(inner, place, _) => {
                if let Some(p) = place {
                    f(p);
                }
                inner.for_each_placement(f);
            }
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => inner.for_each_placement(f),
            Type::GenericInstance(base, args) => {
                base.for_each_placement(f);
                for a in args {
                    a.for_each_placement(f);
                }
            }
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                for p in params {
                    p.for_each_placement(f);
                }
                ret.for_each_placement(f);
            }
            _ => {}
        }
    }
}

/// The value of a const generic argument written with numbers and `+ - * /`, as text: `3.14`,
/// `-2`, or `3` for `1 + 2`. `None` for anything else.
/// A constant argument as the program writes it: `8 / 2`, `N + 1`, `twice(2)`. An operand that
/// is itself an operation gets parentheses, so `(1 + 2) * 3` keeps its order.
fn const_arg_text(e: &crate::syntax::Expr) -> String {
    use crate::syntax::expr::UnaryOp;
    use crate::syntax::Expr;
    let operand = |e: &Expr| match e {
        Expr::BinaryOp(_) | Expr::RelationalOp(_) | Expr::LogicalOp(_) => {
            format!("({})", const_arg_text(e))
        }
        _ => const_arg_text(e),
    };
    match e {
        Expr::Number(n) => n.value.to_string(),
        Expr::StringLiteral(s) => format!("\"{}\"", s.value),
        Expr::Identifier(i) => i.name.to_string(),
        Expr::BinaryOp(b) => format!("{} {} {}", operand(&b.lhs), b.op.symbol(), operand(&b.rhs)),
        Expr::RelationalOp(b) => {
            format!("{} {} {}", operand(&b.lhs), b.op.symbol(), operand(&b.rhs))
        }
        Expr::LogicalOp(b) => format!("{} {} {}", operand(&b.lhs), b.op.symbol(), operand(&b.rhs)),
        Expr::UnaryOp(u) if u.op == UnaryOp::Try => format!("{}?", operand(&u.expr)),
        Expr::UnaryOp(u) => format!("{}{}", u.op.symbol(), operand(&u.expr)),
        Expr::MemberAccess(m) => format!("{}.{}", operand(&m.base), m.member),
        Expr::FunctionCall(c) => {
            let args: Vec<String> = c.args.iter().map(const_arg_text).collect();
            format!("{}({})", c.name, args.join(", "))
        }
        other => format!("{{{other:?}}}"),
    }
}

pub(crate) fn const_value_text(e: &crate::syntax::Expr) -> Option<String> {
    use crate::syntax::expr::{BinaryOp, UnaryOp};
    use crate::syntax::Expr;
    #[derive(Clone, Copy)]
    enum Num {
        Int(i128),
        Float(f64),
    }
    fn eval(e: &Expr) -> Option<Num> {
        match e {
            Expr::Number(n) => {
                let t = n.value.as_ref();
                if t.contains(['.', 'e', 'E']) {
                    t.parse::<f64>().ok().map(Num::Float)
                } else {
                    t.parse::<i128>().ok().map(Num::Int)
                }
            }
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => match eval(&u.expr)? {
                Num::Int(i) => i.checked_neg().map(Num::Int),
                Num::Float(f) => Some(Num::Float(-f)),
            },
            Expr::BinaryOp(b) => match (eval(&b.lhs)?, eval(&b.rhs)?) {
                (Num::Int(l), Num::Int(r)) => match b.op {
                    BinaryOp::Add => l.checked_add(r),
                    BinaryOp::Sub => l.checked_sub(r),
                    BinaryOp::Mul => l.checked_mul(r),
                    BinaryOp::Div if r != 0 => l.checked_div(r),
                    BinaryOp::Rem if r != 0 => l.checked_rem(r),
                    BinaryOp::BitAnd => Some(l & r),
                    BinaryOp::BitOr => Some(l | r),
                    BinaryOp::BitXor => Some(l ^ r),
                    // The program takes the amount modulo the operand's width. This fold does
                    // not know that width, so it leaves a negative or large amount unknown. It
                    // also leaves a left shift that pushes out a bit unknown.
                    BinaryOp::Shl => u32::try_from(r)
                        .ok()
                        .and_then(|r| l.checked_shl(r))
                        .filter(|v| v >> (r as u32) == l),
                    BinaryOp::Shr => u32::try_from(r).ok().and_then(|r| l.checked_shr(r)),
                    _ => None,
                }
                .map(Num::Int),
                (l, r) => {
                    let float = |n| match n {
                        Num::Int(i) => i as f64,
                        Num::Float(f) => f,
                    };
                    let (l, r) = (float(l), float(r));
                    match b.op {
                        BinaryOp::Add => Some(l + r),
                        BinaryOp::Sub => Some(l - r),
                        BinaryOp::Mul => Some(l * r),
                        BinaryOp::Div if r != 0.0 => Some(l / r),
                        _ => None,
                    }
                    .map(Num::Float)
                }
            },
            _ => None,
        }
    }
    Some(match eval(e)? {
        Num::Int(i) => i.to_string(),
        Num::Float(f) => format!("{f:?}"),
    })
}

/// Panics when the name of a struct or an enum holds type arguments, such as `Vec<i32>`. A
/// generic instance keeps its arguments as types, in a `GenericInstance`.
pub fn assert_no_type_args_in_name(name: &str) {
    assert!(
        !name.contains('<'),
        "the type name `{name}` holds its type arguments as text"
    );
}

impl ElementType {
    /// The width in bits of an integer element type. `None` for a float or anything that
    /// is not an integer.
    pub fn int_bits(&self) -> Option<u32> {
        use ElementType::*;
        Some(match self {
            Bool => 1,
            I4 | U4 => 4,
            I8 | U8 => 8,
            I16 | U16 => 16,
            I32 | U32 => 32,
            I64 | U64 | USize => 64,
            I128 | U128 => 128,
            I256 | U256 => 256,
            _ => return None,
        })
    }

    /// Whether this is a signed integer. `bool` and the unsigned widths are not; ask
    /// `is_float` about the floating-point ones.
    pub fn is_signed_int(&self) -> bool {
        use ElementType::*;
        matches!(self, I4 | I8 | I16 | I32 | I64 | I128 | I256)
    }

    /// Whether this is an unsigned integer, `usize` included. `bool` is not.
    pub fn is_unsigned_int(&self) -> bool {
        use ElementType::*;
        matches!(self, U4 | U8 | U16 | U32 | U64 | U128 | U256 | USize)
    }

    /// Whether this and `other` are integers with the same number of bits, as `i8` and `u8`.
    pub fn is_int_of_the_same_width(&self, other: &ElementType) -> bool {
        let int = |e: &ElementType| e.is_signed_int() || e.is_unsigned_int();
        int(self) && int(other) && self.bits() == other.bits()
    }

    /// Whether this is a floating-point element type (`f16`/`f32`/`f64`/`bf16`/`f8e4m3`/`f8e5m2`).
    pub fn is_float(&self) -> bool {
        matches!(
            self,
            ElementType::F16
                | ElementType::F32
                | ElementType::F64
                | ElementType::BF16
                | ElementType::F8E4M3
                | ElementType::F8E5M2
                | ElementType::F4E2M1
                | ElementType::F8E8M0
        )
    }

    /// Whether this is a 16-bit float type (`f16` or `bf16`).
    pub fn is_half(&self) -> bool {
        matches!(self, ElementType::F16 | ElementType::BF16)
    }

    /// Storage width in bits — the single source of truth for element widths, from which
    /// `hir::memory::element_bits` (dense bits) and `layout::scalar_size_align` (padded bytes =
    /// `ceil(bits/8)`) both derive, so the two can no longer drift (they disagreed on `I4` before:
    /// 4 dense bits vs 1 padded byte, both from independent tables). `None` for an un-instantiated
    /// generic. Adding a numeric format sets its width here, in one place. (See the
    /// heterogeneous gap analysis §9.8.1.)
    /// Whether this is one of the fp8 or fp4 types, which have conversions but no arithmetic yet.
    pub fn is_narrow_float(&self) -> bool {
        matches!(
            self,
            ElementType::F8E4M3 | ElementType::F8E5M2 | ElementType::F4E2M1 | ElementType::F8E8M0
        )
    }

    /// The value of this fp8 or fp4 type nearest to `x`. A tie goes to the value whose encoding
    /// ends in 0, and a value too large for the type gives its largest one. These are the rules
    /// of the `vx-expand-narrow-floats` pass, for a constant that never reaches it: MLIR would
    /// fold a literal too large for `f8e4m3` to NaN. `None` for any other type.
    pub fn nearest_narrow_value(&self, x: f64) -> Option<f64> {
        if *self == ElementType::F8E8M0 {
            return Some(power_of_two_below(x));
        }
        let (mant_bits, bias, max_finite): (i32, i32, u32) = match self {
            ElementType::F8E4M3 => (3, 7, 0x7E),
            ElementType::F8E5M2 => (2, 15, 0x7B),
            ElementType::F4E2M1 => (1, 1, 0x7),
            _ => return None,
        };
        assert!(!x.is_nan(), "a narrow float literal is never NaN");
        let value = |enc: u32| {
            let exp = (enc >> mant_bits) as i32;
            let mant = f64::from(enc & ((1 << mant_bits) - 1));
            if exp == 0 {
                mant * 2f64.powi(1 - bias - mant_bits)
            } else {
                (1.0 + mant / f64::from(1u32 << mant_bits)) * 2f64.powi(exp - bias)
            }
        };
        let a = x.abs();
        let enc = (0..max_finite)
            .find(|&k| a < value(k + 1))
            .map(|k| {
                let mid = (value(k) + value(k + 1)) / 2.0;
                if a < mid || (a == mid && k % 2 == 0) {
                    k
                } else {
                    k + 1
                }
            })
            .unwrap_or(max_finite);
        Some(value(enc).copysign(x))
    }

    pub fn bits(&self) -> Option<u32> {
        Some(match self {
            ElementType::Bool => 1,
            ElementType::I4 | ElementType::U4 | ElementType::F4E2M1 => 4,
            ElementType::I8
            | ElementType::U8
            | ElementType::F8E4M3
            | ElementType::F8E5M2
            | ElementType::F8E8M0 => 8,
            ElementType::F16 | ElementType::BF16 | ElementType::I16 | ElementType::U16 => 16,
            ElementType::F32 | ElementType::I32 | ElementType::U32 => 32,
            ElementType::F64 | ElementType::I64 | ElementType::U64 | ElementType::USize => 64,
            ElementType::I128 | ElementType::U128 => 128,
            ElementType::I256 | ElementType::U256 => 256,
            ElementType::Generic(_) => return None,
        })
    }

    /// Whether an integer literal, as written, is representable in this type.
    ///
    /// `None` when the question does not apply (a float or generic element type, or a literal
    /// with a fractional part -- those are type errors reported elsewhere, and answering
    /// "out of range" for them would name the wrong defect).
    pub fn accepts_integer_literal(&self, text: &str) -> Option<bool> {
        if is_float_literal_spelling(text) {
            return None;
        }
        if *self == ElementType::USize {
            return Some(text.parse::<u64>().is_ok_and(|v| v <= i64::MAX as u64));
        }
        let bits = self.bits()?;
        if !self.is_signed_int() && !self.is_unsigned_int() {
            return None;
        }
        // The text is plain decimal, with a `-` for a negative number: the parser has
        // already turned hex, octal and binary into decimal and taken out each `_`.
        let digits = text.strip_prefix('-').unwrap_or(text);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Some(false);
        }
        let value: num_bigint::BigInt = text.parse().expect("decimal digits");
        let one = num_bigint::BigInt::from(1);
        Some(if self.is_signed_int() {
            let half = &one << (bits - 1);
            -&half <= value && value < half
        } else {
            num_bigint::BigInt::from(0) <= value && value < (one << bits)
        })
    }
}

/// `x as f8e8m0`: the largest power of two that is at most `x`. A value below 2^-127, 0 included,
/// gives 2^-127, and a value above 2^127 gives 2^127. A value below 0 gives NaN. These are the
/// rules of the `vx-expand-narrow-floats` pass.
fn power_of_two_below(x: f64) -> f64 {
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x >= 2f64.powi(127) {
        return 2f64.powi(127);
    }
    if x <= 2f64.powi(-127) {
        return 2f64.powi(-127);
    }
    let mut p = 2f64.powi(x.log2().floor() as i32);
    // `log2` can round up to the next whole number for a value just below a power of two.
    if p > x {
        p /= 2.0;
    }
    p
}

impl std::fmt::Display for ElementType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ElementType::F16 => write!(f, "f16"),
            ElementType::F32 => write!(f, "f32"),
            ElementType::F64 => write!(f, "f64"),
            ElementType::BF16 => write!(f, "bf16"),
            ElementType::F8E4M3 => write!(f, "f8e4m3"),
            ElementType::F8E5M2 => write!(f, "f8e5m2"),
            ElementType::F4E2M1 => write!(f, "f4e2m1"),
            ElementType::F8E8M0 => write!(f, "f8e8m0"),
            ElementType::I4 => write!(f, "i4"),
            ElementType::U4 => write!(f, "u4"),
            ElementType::I8 => write!(f, "i8"),
            ElementType::U8 => write!(f, "u8"),
            ElementType::I16 => write!(f, "i16"),
            ElementType::U16 => write!(f, "u16"),
            ElementType::I32 => write!(f, "i32"),
            ElementType::U32 => write!(f, "u32"),
            ElementType::I64 => write!(f, "i64"),
            ElementType::U64 => write!(f, "u64"),
            ElementType::I128 => write!(f, "i128"),
            ElementType::U128 => write!(f, "u128"),
            ElementType::I256 => write!(f, "i256"),
            ElementType::U256 => write!(f, "u256"),
            ElementType::USize => write!(f, "usize"),
            // The surface spelling, which is what `from_str` reads and what a machine
            // file or a type annotation writes. Debug still renders the variant.
            ElementType::Bool => write!(f, "bool"),
            ElementType::Generic(g) => write!(f, "{}", g),
        }
    }
}

/// Whether a numeric spelling denotes a float: a decimal point, or a scientific exponent
/// (`1e-15` has no `.` but is still a float).
pub fn is_float_literal_spelling(s: &str) -> bool {
    s.contains('.') || s.contains('e') || s.contains('E')
}

impl std::str::FromStr for ElementType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "f16" => Ok(ElementType::F16),
            "f32" => Ok(ElementType::F32),
            "f64" => Ok(ElementType::F64),
            "bf16" => Ok(ElementType::BF16),
            "f8e4m3" => Ok(ElementType::F8E4M3),
            "f8e5m2" => Ok(ElementType::F8E5M2),
            "f4e2m1" => Ok(ElementType::F4E2M1),
            "f8e8m0" => Ok(ElementType::F8E8M0),
            "i4" => Ok(ElementType::I4),
            "u4" => Ok(ElementType::U4),
            "i8" => Ok(ElementType::I8),
            "u8" => Ok(ElementType::U8),
            "i16" => Ok(ElementType::I16),
            "u16" => Ok(ElementType::U16),
            "i32" => Ok(ElementType::I32),
            "u32" => Ok(ElementType::U32),
            "i64" => Ok(ElementType::I64),
            "u64" => Ok(ElementType::U64),
            "i128" => Ok(ElementType::I128),
            "u128" => Ok(ElementType::U128),
            "i256" => Ok(ElementType::I256),
            "u256" => Ok(ElementType::U256),
            "usize" => Ok(ElementType::USize),
            "bool" | "Bool" => Ok(ElementType::Bool),
            _ => Err(format!("Unknown element type '{}'", s)),
        }
    }
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Type::Scalar(el) => write!(f, "{}", el),
            Type::Struct(name, _) => write!(f, "{}", name),
            Type::Enum(name, _) => write!(f, "{}", name),
            Type::Pointer(inner, place, is_mut) => {
                write!(f, "{} {}", if *is_mut { "*mut" } else { "*const" }, inner)?;
                match place {
                    Some(p) => write!(f, " in {}", p.as_written()),
                    None => Ok(()),
                }
            }
            Type::Borrow { inner, is_mut, .. } => {
                if *is_mut {
                    write!(f, "&mut {}", inner)
                } else {
                    write!(f, "&{}", inner)
                }
            }
            Type::GenericInstance(base, args) => {
                write!(f, "{}<", base)?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", arg)?;
                }
                write!(f, ">")
            }
            Type::Generic(name, _) => write!(f, "{}", name),
            Type::Const(expr) => write!(f, "{}", const_arg_text(expr)),
            // Without this a tensor reached the `{:?}` fallback, so a type error naming one
            // printed the whole dims AST -- `NumberExpr { value: "4", span: .. }` per extent.
            // An empty shape is rank 0 and prints as `[]`: `Tensor<f32>` does not parse.
            Type::Tensor(el, dims, top) => {
                write!(f, "Tensor<{}, [", el)?;
                for (i, d) in dims.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    match d {
                        Dim::Static(syntax::expr::Expr::Number(n)) => write!(f, "{}", n.value)?,
                        // A named extent prints its name, so a message about a `const N`
                        // parameter says `N` instead of an anonymous placeholder.
                        Dim::Static(syntax::expr::Expr::Identifier(id)) => {
                            write!(f, "{}", id.name)?
                        }
                        Dim::Static(_) => write!(f, "{{..}}")?,
                        Dim::Dyn(None) => write!(f, "?")?,
                        Dim::Dyn(Some(name)) => write!(f, "?{name}")?,
                    }
                }
                write!(f, "]")?;
                // The placement as the program writes it in a tensor type, `Memory::GPU_HBM`.
                if let Some(p) = top {
                    write!(f, ", {}", p.as_written())?;
                    if let Some(n) = p.alignment {
                        write!(f, ", aligned({n})")?;
                    }
                }
                write!(f, ">")
            }
            Type::Unknown => write!(f, "?"),
            Type::Simd(el, n) => write!(f, "<{n} x {el}>"),
            Type::Function(params, ret, unsafe_fn) => {
                if *unsafe_fn {
                    write!(f, "unsafe ")?;
                }
                write!(f, "fn(")?;
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", p)?;
                }
                write!(f, ") -> {}", ret)
            }
            Type::Closure(params, ret) => {
                write!(f, "|")?;
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", p)?;
                }
                write!(f, "| -> {}", ret)
            }
            Type::Verified(inner) => write!(f, "Verified<{inner}>"),
            Type::Distinct(inner) => write!(f, "Distinct<{inner}>"),
            Type::DisjointRanges(inner) => write!(f, "DisjointRanges<{inner}>"),
            Type::Ref(inner, space) => write!(f, "Ref<{inner}, Memory::{}>", space.name()),
            Type::Pinned(inner, topo) => write!(f, "Pinned<{inner}, {topo}>"),
            Type::Module(path, _) => write!(f, "module {path}"),
        }
    }
}

impl Mangle for Type {
    fn mangle_to(&self, w: &mut dyn std::fmt::Write) -> std::fmt::Result {
        match self {
            Type::Scalar(el) => el.mangle_to(w),
            Type::Simd(el, n) => {
                write!(w, "Simd$")?;
                el.mangle_to(w)?;
                write!(w, "${}", n)
            }
            // A pointer into device memory is a different type from a host pointer, so a
            // generic instantiated at each gets its own symbol. A host pointer mangles as it
            // always did.
            Type::Pointer(inner, place, is_mut) => {
                write!(w, "ptr${}$", if *is_mut { "mut" } else { "const" })?;
                if let Some(p) = place {
                    write!(w, "in${}$", p.space.name())?;
                }
                inner.mangle_to(w)
            }
            Type::Borrow { inner, is_mut, .. } => {
                write!(w, "ref${}$", if *is_mut { "mut" } else { "const" })?;
                inner.mangle_to(w)
            }
            Type::Ref(inner, _) => {
                write!(w, "ref$")?;
                inner.mangle_to(w)
            }
            // Extents are part of the identity: `[2, 3]` and `[4, 5]` are different types that
            // lower to different memrefs, so a generic instantiated at both needs two symbols
            // rather than one body serving both (Vx#401). Rank alone was too coarse to separate
            // them. Function specializations add placement separately. A dimension these forms cannot spell
            // contributes `d`, which is why two such dimensions can still share a name. `?` is
            // `_`, a character a symbol may carry.
            Type::Tensor(el, dims, _) => {
                write!(w, "Tensor$")?;
                el.mangle_to(w)?;
                for (i, d) in dims.iter().enumerate() {
                    write!(w, "{}", if i == 0 { "$" } else { "x" })?;
                    match d {
                        Dim::Static(Expr::Number(n)) => write!(w, "{}", n.value)?,
                        Dim::Static(Expr::Identifier(id)) => write!(w, "{}", id.name)?,
                        Dim::Static(_) => write!(w, "d")?,
                        Dim::Dyn(_) => write!(w, "_")?,
                    }
                }
                Ok(())
            }
            Type::Struct(name, _) => write!(w, "{}", name),
            Type::Enum(name, _) => write!(w, "{}", name),
            Type::Generic(name, _) => write!(w, "{}", name),
            Type::GenericInstance(base, args) => {
                base.mangle_to(w)?;
                for arg in args {
                    write!(w, "$")?;
                    arg.mangle_to(w)?;
                }
                Ok(())
            }
            // The signature is part of the identity: a generic called with `fn(i64) -> i64` and
            // with `fn(i64) -> f64` needs two symbols. The count keeps the parameters apart from
            // the return type.
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                let kind = if matches!(self, Type::Function(..)) {
                    "fn"
                } else {
                    "closure"
                };
                write!(w, "{kind}{}", params.len())?;
                for p in params.iter().chain(std::iter::once(&**ret)) {
                    write!(w, "$")?;
                    p.mangle_to(w)?;
                }
                Ok(())
            }
            Type::Verified(inner) => {
                write!(w, "Verified$")?;
                inner.mangle_to(w)
            }
            Type::Distinct(inner) => {
                write!(w, "Distinct$")?;
                inner.mangle_to(w)
            }
            Type::DisjointRanges(inner) => {
                write!(w, "DisjointRanges$")?;
                inner.mangle_to(w)
            }
            Type::Pinned(inner, _) => {
                write!(w, "Pinned$")?;
                inner.mangle_to(w)
            }
            Type::Const(expr) => {
                // Named by its value, so `3.14` and `3.140`, or `3` and `1 + 2`, are one
                // function. An argument that does not fold is named by its syntax, without the
                // places in the source, so `N + 1` written twice is one name.
                let text = const_value_text(expr)
                    .or_else(|| crate::syntax::identity::const_key(expr))
                    .unwrap_or_else(|| format!("{:?}", expr));
                let sanitized: String = text
                    .chars()
                    .map(|c| if c.is_alphanumeric() { c } else { '_' })
                    .collect();
                write!(w, "const${}", sanitized)
            }
            Type::Module(name, _) => write!(w, "Module${}", name),
            Type::Unknown => write!(w, "Unknown"),
        }
    }
}

impl Mangle for ElementType {
    fn mangle_to(&self, w: &mut dyn std::fmt::Write) -> std::fmt::Result {
        match self {
            ElementType::Generic(g) => write!(w, "{}", g),
            _ => write!(w, "{}", self),
        }
    }
}

/// The placed tensor of the type of `transfer_async(x, M)`, `T` in `Token<T>`. A type that the
/// program declares has a declaration, so a `struct Token` of the program is not a token. The
/// code generators lower a token as its tensor.
pub fn transfer_token_inner(ty: &Type) -> Option<&Type> {
    match ty {
        Type::GenericInstance(base, args) if args.len() == 1 => match base.as_ref() {
            Type::Struct(name, None) if name.as_ref() == "Token" => args.first(),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `ty` is the token of a `lanes::copy_async`, `Token<void>`.
pub fn is_copy_token(ty: &Type) -> bool {
    matches!(transfer_token_inner(ty), Some(Type::Struct(name, None)) if name.as_ref() == "void")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn parse(text: &str) -> Type {
        crate::parser::types::parse_type_text(text).unwrap_or_else(|| panic!("{text} parses"))
    }

    /// Two constant arguments with one value are one type, wherever the program writes them.
    /// Two with different values are two types.
    #[test]
    fn constant_arguments_with_one_value_are_one_type() {
        assert_eq!(parse("Grid<8 / 2>"), parse("Grid<4>"));
        assert_eq!(parse("Grid<(8 >> 1)>"), parse("Grid<4>"));
        assert_eq!(parse("Grid<2 * 2>"), parse("Grid<   8 / 2>"));
        // `N + 1` has no value yet. The same expression in another column is the same type.
        assert_eq!(parse("Grid<N + 1>"), parse("Grid<   N  +  1>"));
        assert_ne!(parse("Grid<N + 1>"), parse("Grid<N + 2>"));
        assert_ne!(parse("Grid<8 / 2>"), parse("Grid<5>"));
    }

    /// Two dimensions that name one variable are one extent, wherever the program writes them. A
    /// variable of the same name with another ID is another extent.
    #[test]
    fn dimensions_that_name_one_variable_are_one_extent() {
        use crate::syntax::{Expr, LocalId};
        fn give_id(e: &mut Expr, local: LocalId) {
            match e {
                Expr::Identifier(id) => id.local = Some(local),
                Expr::BinaryOp(b) => {
                    give_id(&mut b.lhs, local);
                    give_id(&mut b.rhs, local);
                }
                _ => {}
            }
        }
        // The dimension of `Tensor<i32, [text]>`, with the ID `local` for each variable.
        let dim = |text: &str, local: u32| {
            let Type::Tensor(_, mut dims, _) = parse(&format!("Tensor<i32, [{text}]>")) else {
                panic!("[{text}] is not a tensor shape");
            };
            let Some(Dim::Static(mut e)) = dims.pop() else {
                panic!("[{text}] has no static dimension");
            };
            give_id(&mut e, LocalId(local));
            Dim::Static(e)
        };
        // The two spellings put `rows` in other columns, so their expressions differ.
        assert_ne!(dim("rows", 0).as_static(), dim("  rows", 0).as_static());
        assert_ne!(
            dim("rows * 4", 0).as_static(),
            dim("  rows * 4", 0).as_static()
        );

        assert_eq!(dim("rows", 0), dim("  rows", 0));
        assert_eq!(dim("rows * 4", 0), dim("  rows * 4", 0));
        assert_ne!(dim("rows", 0), dim("rows", 1));
        assert_ne!(dim("rows * 4", 0), dim("rows * 4", 1));
        assert_ne!(dim("rows", 0), dim("cols", 0));
    }

    /// An error names a constant argument as the program writes it.
    #[test]
    fn a_constant_argument_prints_as_the_program_writes_it() {
        assert_eq!(parse("Grid<8 / 2>").to_string(), "Grid<8 / 2>");
        assert_eq!(parse("Grid<(1 + 2) * N>").to_string(), "Grid<(1 + 2) * N>");
        assert_eq!(parse("Grid<-N>").to_string(), "Grid<-N>");
    }

    /// `%`, the shifts and the bit operators fold. An operation with no value in `i128` does
    /// not.
    #[test]
    fn integer_operators_fold_in_a_constant_argument() {
        let value = |arg: &str| match parse(&format!("Grid<{arg}>")) {
            Type::GenericInstance(_, args) => match &args[0] {
                Type::Const(expr) => const_value_text(expr),
                other => panic!("{arg} is not a constant argument: {other:?}"),
            },
            other => panic!("Grid<{arg}> is not a generic instance: {other:?}"),
        };
        assert_eq!(value("(7 % 3)").as_deref(), Some("1"));
        assert_eq!(value("(1 << 3)").as_deref(), Some("8"));
        assert_eq!(value("(-8 >> 1)").as_deref(), Some("-4"));
        assert_eq!(value("(6 & 3)").as_deref(), Some("2"));
        assert_eq!(value("(6 | 1)").as_deref(), Some("7"));
        assert_eq!(value("(6 ^ 3)").as_deref(), Some("5"));
        assert_eq!(value("(7 % 0)"), None);
        assert_eq!(value("(1 << 128)"), None);
        assert_eq!(value("(1 >> -1)"), None);
        // The 1 moves into the sign bit, so the value is lost.
        assert_eq!(value("(1 << 127)"), None);
    }

    /// A struct or an enum gives its name and no type arguments. An instance of a generic one
    /// gives the name of the generic and its type arguments. Any other type gives nothing.
    #[test]
    fn a_struct_type_gives_its_name_and_its_type_arguments() {
        let i32_ty = Type::Scalar(ElementType::I32);
        let point = Type::Struct("Point".into(), None);
        let vec_i32 = Type::GenericInstance(
            Box::new(Type::Struct("Vec".into(), None)),
            vec![i32_ty.clone()],
        );
        let option_i32 = Type::GenericInstance(
            Box::new(Type::Enum("Option".into(), None)),
            vec![i32_ty.clone()],
        );
        let name_and_args = |ty: &Type| {
            ty.nominal_with_args()
                .map(|(name, args)| (name.to_string(), args.to_vec()))
        };
        assert_eq!(name_and_args(&point), Some(("Point".into(), vec![])));
        assert_eq!(
            name_and_args(&Type::Enum("Color".into(), None)),
            Some(("Color".into(), vec![]))
        );
        assert_eq!(
            name_and_args(&vec_i32),
            Some(("Vec".into(), vec![i32_ty.clone()]))
        );
        assert_eq!(
            name_and_args(&option_i32),
            Some(("Option".into(), vec![i32_ty.clone()]))
        );
        assert_eq!(name_and_args(&i32_ty), None);
        assert_eq!(
            name_and_args(&Type::Pointer(Box::new(point), None, false)),
            None
        );
    }

    /// `usize` is 64 bits and unsigned, reads and prints as `usize`, and holds a literal up to
    /// the largest `i64` and no further.
    #[test]
    fn usize_holds_literals_up_to_the_largest_i64() {
        let u: ElementType = "usize".parse().unwrap();
        assert_eq!(u, ElementType::USize);
        assert_eq!(u.to_string(), "usize");
        assert_eq!(u.bits(), Some(64));
        assert!(!u.is_signed_int());
        assert_eq!(u.accepts_integer_literal("0"), Some(true));
        assert_eq!(u.accepts_integer_literal("9223372036854775807"), Some(true));
        assert_eq!(
            u.accepts_integer_literal("9223372036854775808"),
            Some(false)
        );
        assert_eq!(u.accepts_integer_literal("-1"), Some(false));
    }

    /// `u256` holds 0 up to 2^256 - 1 and `i256` holds -2^255 up to 2^255 - 1, past what a
    /// `u128` holds.
    #[test]
    fn the_256_bit_integers_hold_literals_up_to_their_largest_value() {
        let (u, i): (ElementType, ElementType) = ("u256".parse().unwrap(), "i256".parse().unwrap());
        assert_eq!(
            (u.to_string(), i.to_string()),
            ("u256".into(), "i256".into())
        );
        assert_eq!((u.int_bits(), i.int_bits()), (Some(256), Some(256)));
        assert!(u.is_unsigned_int() && i.is_signed_int());
        let two_to_256 =
            "115792089237316195423570985008687907853269984665640564039457584007913129639936";
        let largest_u256 =
            "115792089237316195423570985008687907853269984665640564039457584007913129639935";
        let two_to_255 =
            "57896044618658097711785492504343953926634992332820282019728792003956564819968";
        let largest_i256 =
            "57896044618658097711785492504343953926634992332820282019728792003956564819967";
        assert_eq!(u.accepts_integer_literal(largest_u256), Some(true));
        assert_eq!(u.accepts_integer_literal(two_to_256), Some(false));
        assert_eq!(u.accepts_integer_literal("-1"), Some(false));
        assert_eq!(i.accepts_integer_literal(largest_i256), Some(true));
        assert_eq!(i.accepts_integer_literal(two_to_255), Some(false));
        assert_eq!(
            i.accepts_integer_literal(&format!("-{two_to_255}")),
            Some(true)
        );
        assert_eq!(
            i.accepts_integer_literal(&format!("-{largest_u256}")),
            Some(false)
        );
        // The narrower types keep their ranges.
        let i8: ElementType = "i8".parse().unwrap();
        assert_eq!(i8.accepts_integer_literal("-128"), Some(true));
        assert_eq!(i8.accepts_integer_literal("128"), Some(false));
        assert_eq!(
            ElementType::U128.accepts_integer_literal(largest_u256),
            Some(false)
        );
    }

    /// `mentions_tensor` is the gate in front of the placement checks, so it has to be true
    /// wherever a placement or a location-stating wrapper could sit: a tensor at the top, under
    /// a wrapper, as a generic argument, in a function type's parameters or return. Each
    /// position is its own assertion, because a missing arm fails only the position it drops.
    #[test]
    fn mentions_tensor_finds_a_tensor_in_every_position() {
        let tensor = || {
            Type::Tensor(
                ElementType::F32,
                vec![Dim::Static(Expr::Number(NumberExpr {
                    written: None,
                    value: "4".into(),
                    ty: None,
                    span: Span::default(),
                }))],
                None,
            )
        };
        let i32_ty = || Type::Scalar(ElementType::I32);
        let holder = || Type::Struct("Holder".into(), None);

        assert!(tensor().mentions_tensor(), "a bare tensor");
        assert!(!i32_ty().mentions_tensor(), "a scalar");
        assert!(!holder().mentions_tensor(), "a nominal with no arguments");
        assert!(
            Type::Pinned(Box::new(tensor()), Topology::Current).mentions_tensor(),
            "under a wrapper"
        );
        assert!(
            !Type::Ref(Box::new(holder()), MemorySpace::CPUDRAM).mentions_tensor(),
            "a wrapper around a nominal"
        );
        assert!(
            Type::GenericInstance(Box::new(holder()), vec![i32_ty(), tensor()]).mentions_tensor(),
            "as a generic argument"
        );
        assert!(
            !Type::GenericInstance(Box::new(holder()), vec![i32_ty()]).mentions_tensor(),
            "a generic instance with no tensor argument"
        );
        assert!(
            Type::Function(vec![i32_ty(), tensor()], Box::new(i32_ty()), false).mentions_tensor(),
            "as a function parameter"
        );
        assert!(
            Type::Closure(vec![i32_ty()], Box::new(tensor())).mentions_tensor(),
            "as a closure return"
        );
    }

    #[test]
    fn test_type_substitute_generic_simple() {
        let ty = Type::Generic("T".into(), None);
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::I32));
        let result = ty.substitute(&mapping);
        assert_eq!(result, Type::Scalar(ElementType::I32));
    }

    #[test]
    fn test_type_substitute_no_match_passthrough() {
        let ty = Type::Generic("U".into(), None);
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::I32));
        let result = ty.substitute(&mapping);
        // U is not in the mapping, so it stays Generic("U")
        assert_eq!(result, Type::Generic("U".into(), None));
    }

    #[test]
    fn test_type_substitute_borrow_nested() {
        let ty = Type::Borrow {
            inner: Box::new(Type::Generic("T".into(), None)),
            mem_space: None,
            is_mut: true,
            region_id: 0,
        };
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::F32));
        let result = ty.substitute(&mapping);
        assert_eq!(
            result,
            Type::Borrow {
                inner: Box::new(Type::Scalar(ElementType::F32)),
                mem_space: None,
                is_mut: true,
                region_id: 0,
            }
        );
    }

    #[test]
    fn test_type_substitute_tensor_element() {
        let ty = Type::Tensor(ElementType::Generic("T".into()), vec![], None);
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::F32));
        let result = ty.substitute(&mapping);
        assert_eq!(result, Type::Tensor(ElementType::F32, vec![], None));
    }

    #[test]
    fn test_type_substitute_generic_instance() {
        let ty = Type::GenericInstance(
            Box::new(Type::Struct("Vec".into(), None)),
            vec![Type::Generic("T".into(), None)],
        );
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::I32));
        let result = ty.substitute(&mapping);
        assert_eq!(
            result,
            Type::GenericInstance(
                Box::new(Type::Struct("Vec".into(), None)),
                vec![Type::Scalar(ElementType::I32)],
            )
        );
    }

    #[test]
    fn test_type_substitute_function() {
        let ty = Type::Function(
            vec![Type::Generic("T".into(), None)],
            Box::new(Type::Generic("T".into(), None)),
            false,
        );
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::F64));
        let result = ty.substitute(&mapping);
        assert_eq!(
            result,
            Type::Function(
                vec![Type::Scalar(ElementType::F64)],
                Box::new(Type::Scalar(ElementType::F64)),
                false,
            )
        );
    }

    #[test]
    fn test_type_substitute_unknown_passthrough() {
        let ty = Type::Unknown;
        let mapping = HashMap::new();
        assert_eq!(ty.substitute(&mapping), Type::Unknown);
    }

    #[test]
    fn test_type_is_linear_true_cases() {
        assert!(Type::Tensor(ElementType::F32, vec![], None).is_linear());
        assert!(Type::Ref(
            Box::new(Type::Scalar(ElementType::I32)),
            MemorySpace::CPUDRAM
        )
        .is_linear());
        assert!(Type::Verified(Box::new(Type::Scalar(ElementType::I32))).is_linear());
        assert!(Type::Pinned(Box::new(Type::Scalar(ElementType::I32)), Topology::CPU).is_linear());
        assert!(Type::Struct("Foo".into(), None).is_linear());
        assert!(Type::Enum("Bar".into(), None).is_linear());
    }

    #[test]
    fn test_type_is_linear_false_cases() {
        assert!(!Type::Scalar(ElementType::I32).is_linear());
        assert!(!Type::Unknown.is_linear());
        assert!(!Type::Function(vec![], Box::new(Type::Unknown), false).is_linear());
        assert!(!Type::Generic("T".into(), None).is_linear());
    }

    #[test]
    fn test_type_topology_tensor_with_topology() {
        let ty = Type::Tensor(
            ElementType::F32,
            vec![],
            Some(Placement::on(Topology::gpu(0))),
        );
        assert_eq!(ty.topology(), Some(Topology::gpu(0)));
    }

    #[test]
    fn test_type_topology_tensor_without_topology() {
        let ty = Type::Tensor(ElementType::F32, vec![], None);
        assert_eq!(ty.topology(), None);
    }

    #[test]
    fn test_type_topology_non_tensor_returns_none() {
        assert_eq!(Type::Scalar(ElementType::I32).topology(), None);
        assert_eq!(Type::Struct("X".into(), None).topology(), None);
    }

    #[test]
    fn test_topology_is_same_kind() {
        // CPU, CpuAvx512, CpuNeon are all distinct TopologyKinds
        assert!(Topology::CPU.is_same_kind(&Topology::CPU));
        assert!(!Topology::CPU.is_same_kind(&Topology::CpuAvx512));
        assert!(!Topology::CPU.is_same_kind(&Topology::gpu(0)));
        assert!(Topology::gpu(0).is_same_kind(&Topology::gpu(0)));
    }

    fn make_npu_expr(idx: &str) -> Box<Expr> {
        Box::new(Expr::Number(super::super::expr::NumberExpr::new(
            idx.to_string(),
            None,
            Span::default(),
        )))
    }

    #[test]
    fn test_topology_kind_all_variants() {
        assert_eq!(Topology::CPU.kind(), TopologyKind::CPU);
        assert_eq!(Topology::NPU(make_npu_expr("0")).kind(), TopologyKind::NPU);
        assert_eq!(
            Topology::AccCore(make_npu_expr("0")).kind(),
            TopologyKind::AccCore
        );
        assert_eq!(Topology::AMX.kind(), TopologyKind::AMX);
        assert_eq!(Topology::ANE.kind(), TopologyKind::ANE);
        assert_eq!(Topology::gpu(0).kind(), TopologyKind::GPU);
        assert_eq!(Topology::CpuAvx512.kind(), TopologyKind::CpuAvx512);
        assert_eq!(Topology::CpuNeon.kind(), TopologyKind::CpuNeon);
        assert_eq!(Topology::Current.kind(), TopologyKind::Current);
        let slice = Topology::Slice(
            Box::new(Topology::NPU(make_npu_expr("0"))),
            make_npu_expr("0"),
            make_npu_expr("4"),
        );
        assert_eq!(slice.kind(), TopologyKind::Slice);
        let declared = Topology::Slice(
            Box::new(Topology::Custom("Dev".into(), Some(make_npu_expr("0")))),
            make_npu_expr("0"),
            make_npu_expr("2"),
        );
        assert_eq!(declared.kind(), TopologyKind::Custom("Dev".into()));
    }

    #[test]
    fn test_topology_is_same_kind_npu_different_indices() {
        let npu0 = Topology::NPU(make_npu_expr("0"));
        let npu1 = Topology::NPU(make_npu_expr("1"));
        // Same kind (both NPU) even though different indices
        assert!(npu0.is_same_kind(&npu1));
        // But they are not PartialEq-equal
        assert_ne!(npu0, npu1);
    }

    #[test]
    fn test_topology_is_same_kind_acccore_different_indices() {
        let ac0 = Topology::AccCore(make_npu_expr("0"));
        let ac3 = Topology::AccCore(make_npu_expr("3"));
        assert!(ac0.is_same_kind(&ac3));
        assert_ne!(ac0, ac3);
    }

    #[test]
    fn test_type_substitute_preserves_topology() {
        let ty = Type::Tensor(
            ElementType::Generic("T".into()),
            vec![],
            Some(Placement::on(Topology::gpu(0))),
        );
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::F32));
        let result = ty.substitute(&mapping);
        assert_eq!(
            result,
            Type::Tensor(
                ElementType::F32,
                vec![],
                Some(Placement::on(Topology::gpu(0)))
            )
        );
    }

    #[test]
    fn test_type_substitute_pinned_preserves_topology() {
        let ty = Type::Pinned(Box::new(Type::Generic("T".into(), None)), Topology::ANE);
        let mut mapping = HashMap::new();
        mapping.insert("T".into(), Type::Scalar(ElementType::I32));
        let result = ty.substitute(&mapping);
        assert_eq!(
            result,
            Type::Pinned(Box::new(Type::Scalar(ElementType::I32)), Topology::ANE)
        );
    }

    /// A const parameter in the device index of a topology value becomes its number.
    /// The expression keeps its place in the source.
    #[test]
    fn a_topology_value_takes_the_value_of_a_const_parameter() {
        use super::super::expr::{BinaryOp, BinaryOpExpr, IdentifierExpr, TopologyExpr};
        let span = Span {
            line: 3,
            column: 7,
            length: 16,
            expansion: 0,
        };
        let mapping = HashMap::from([("R".into(), Type::Const(ConstArg(make_npu_expr("5"))))]);
        let substituted = |index: Expr| {
            let value = Expr::Topology(TopologyExpr::new(Topology::NPU(Box::new(index)), span));
            match value.substitute(&mapping) {
                Expr::Topology(e) => e,
                other => panic!("not a topology: {other:?}"),
            }
        };
        let r = || Expr::Identifier(IdentifierExpr::new("R".into(), Span::default()));

        let simple = substituted(r());
        assert_eq!(simple.top, Topology::NPU(make_npu_expr("5")));
        assert_eq!(simple.span, span);

        // `R + 1` becomes `5 + 1`.
        let plus_one = |lhs: Expr| {
            Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(lhs),
                op: BinaryOp::Add,
                rhs: make_npu_expr("1"),
                span: Span::default(),
                operand_ty: None,
            })
        };
        let arithmetic = substituted(plus_one(r()));
        assert_eq!(
            arithmetic.top,
            Topology::NPU(Box::new(plus_one(*make_npu_expr("5"))))
        );
    }

    #[test]
    fn legacy_type_mangle_omits_tensor_placement() {
        let ty_with = Type::Tensor(
            ElementType::F32,
            vec![],
            Some(Placement::on(Topology::gpu(0))),
        );
        let ty_without = Type::Tensor(ElementType::F32, vec![], None);
        // Function specializations add placement to this legacy name separately.
        assert_eq!(ty_with.mangle(), ty_without.mangle());
        assert_eq!(ty_with.mangle(), "Tensor$f32");
    }

    /// A pointer into device memory prints its placement, and a host pointer prints none.
    #[test]
    fn pointer_display_shows_the_placement() {
        let f32_ty = || Box::new(Type::Scalar(ElementType::F32));
        let host = Type::Pointer(f32_ty(), None, true);
        let device = Type::Pointer(f32_ty(), Some(Placement::at(MemorySpace::GpuHbm)), true);
        let by_device = Type::Pointer(f32_ty(), Some(Placement::on(Topology::gpu(0))), false);
        assert_eq!(host.to_string(), "*mut f32");
        assert_eq!(device.to_string(), "*mut f32 in Memory::GPU_HBM");
        assert_eq!(by_device.to_string(), "*const f32 in Topology::GPU");
    }

    /// A host pointer and a device pointer lower differently on the legacy path, so a generic
    /// instantiated at both needs two symbols. The host pointer keeps its old mangled name.
    #[test]
    fn pointer_mangle_separates_host_from_device() {
        let f32_ty = || Box::new(Type::Scalar(ElementType::F32));
        let host = Type::Pointer(f32_ty(), None, true);
        let device = Type::Pointer(f32_ty(), Some(Placement::at(MemorySpace::GpuHbm)), true);
        assert_eq!(host.mangle(), "ptr$mut$f32");
        assert_eq!(device.mangle(), "ptr$mut$in$GPU_HBM$f32");
    }

    /// The placement check only walks types that can state a location. A placed pointer can,
    /// on its own and under a wrapper, and a bare pointer to a scalar cannot.
    #[test]
    fn a_placed_pointer_states_a_location() {
        let f32_ty = || Box::new(Type::Scalar(ElementType::F32));
        let placed = Type::Pointer(f32_ty(), Some(Placement::at(MemorySpace::GpuHbm)), true);
        let bare = Type::Pointer(f32_ty(), None, true);
        assert!(placed.states_a_location());
        assert!(!bare.states_a_location());
        assert!(Type::Verified(Box::new(placed.clone())).states_a_location());
        assert!(
            Type::Function(vec![placed.clone()], Box::new(bare.clone()), false).states_a_location()
        );

        let mut seen = Vec::new();
        Type::Pointer(Box::new(placed), None, false)
            .for_each_placement(&mut |p| seen.push(p.as_written()));
        assert_eq!(seen, vec!["Memory::GPU_HBM".to_string()]);
    }

    #[test]
    fn test_mangle_tensor_separates_extents() {
        // Two shapes are two types and lower to two memrefs, so they must not share a
        // monomorph's symbol (Vx#401). Rank alone merged them.
        let num = |v: &str| {
            Dim::Static(crate::syntax::Expr::Number(crate::syntax::NumberExpr::new(
                v.to_string(),
                None,
                Span::default(),
            )))
        };
        let a = Type::Tensor(ElementType::F32, vec![num("2"), num("3")], None);
        let b = Type::Tensor(ElementType::F32, vec![num("4"), num("5")], None);
        assert_eq!(a.mangle(), "Tensor$f32$2x3");
        assert_ne!(a.mangle(), b.mangle());
        // A rank-1 [23] must not collide with a rank-2 [2, 3].
        let c = Type::Tensor(ElementType::F32, vec![num("23")], None);
        assert_ne!(a.mangle(), c.mangle());
    }

    #[test]
    fn test_mangle_pinned_type() {
        let ty = Type::Pinned(Box::new(Type::Scalar(ElementType::I32)), Topology::ANE);
        assert_eq!(ty.mangle(), "Pinned$i32");
    }

    /// Two spellings of device 0 are the same device, however their index literal was built
    /// (Vx#355). This is the unit-level lock on the defect: `Topology::gpu()` builds the index
    /// with `ty: None`, while `check_transfer_expr` and a checked source annotation produce
    /// `ty: Some(I32)`, and the derived `PartialEq` called those two different devices.
    ///
    /// The visible consequence was that a written `Pinned<_, Topology::GPU[0]>` never matched
    /// what `transfer` produces, so a placed tensor could not be passed to a function or held
    /// in a struct field at all.
    fn indexed(annotated: bool, value: &str) -> Topology {
        Topology::GPU(Box::new(Expr::Number(NumberExpr::new(
            value.to_string(),
            if annotated {
                Some(ElementType::I32)
            } else {
                None
            },
            Span::default(),
        ))))
    }

    #[test]
    fn topology_index_identity_ignores_how_the_literal_was_built() {
        // The exact pair the bug turned on: same device, different literal annotation.
        assert_eq!(indexed(true, "0"), indexed(false, "0"));
        assert_eq!(indexed(false, "0"), Topology::gpu(0));
        // A span difference must not split a device either -- same reasoning, and the derive
        // compared spans too.
        let mut spanned = NumberExpr::new("0".to_string(), Some(ElementType::I32), Span::default());
        spanned.span = Span {
            line: 7,
            column: 3,
            length: 1,
            expansion: 0,
        };
        assert_eq!(
            Topology::GPU(Box::new(Expr::Number(spanned))),
            Topology::gpu(0)
        );

        // Different devices stay different: the fix must not collapse the index, which is the
        // whole reason the index exists ("prefill here, decode there").
        assert_ne!(indexed(true, "0"), indexed(true, "1"));
        assert_ne!(Topology::gpu(0), Topology::gpu(1));
        // And a different KIND with the same index is still a different topology.
        assert_ne!(
            Topology::gpu(0),
            Topology::NPU(Box::new(Expr::Number(NumberExpr::new(
                "0".to_string(),
                None,
                Span::default(),
            ))))
        );
    }

    /// Every variant is equal to itself. Trivially true of a derived `PartialEq`, and NOT
    /// trivially true of a hand-written one: the impl matches on a PAIR of topologies, which
    /// Rust cannot exhaustiveness-check, so a variant added to the enum and forgotten in the
    /// impl falls into the `_` arm against itself and reports not-equal.
    ///
    /// The impl carries a `debug_assert!` for exactly that, and this test is what fires it.
    /// Listing the variants by hand is the point -- add one to `Topology` and this fails until
    /// it is listed here too, which is the reminder to go and add its arm.
    #[test]
    fn every_topology_variant_is_equal_to_itself() {
        let idx = || {
            Box::new(Expr::Number(NumberExpr::new(
                "3".to_string(),
                None,
                Span::default(),
            )))
        };
        let all = [
            Topology::CPU,
            Topology::NPU(idx()),
            Topology::AccCore(idx()),
            Topology::AMX,
            Topology::ANE,
            Topology::GPU(idx()),
            Topology::CpuAvx512,
            Topology::CpuNeon,
            Topology::Slice(Box::new(Topology::CPU), idx(), idx()),
            Topology::Custom("Dev".into(), None),
            Topology::Custom("Dev".into(), Some(idx())),
            Topology::Current,
        ];
        for t in &all {
            assert_eq!(t, t, "a topology must be equal to itself: {t:?}");
        }
        // And distinct variants stay distinct, so the reflexivity above is not coming from an
        // arm that says yes to everything.
        for (i, a) in all.iter().enumerate() {
            for (j, b) in all.iter().enumerate() {
                if i != j {
                    assert_ne!(a, b, "distinct topologies compared equal: {a:?} vs {b:?}");
                }
            }
        }
    }

    /// A declared topology with no index is its device 0, and no other device.
    #[test]
    fn a_bare_declared_topology_is_its_device_0() {
        let at = |i: &str| {
            Topology::Custom(
                "Dev".into(),
                Some(Box::new(Expr::Number(NumberExpr::new(
                    i.to_string(),
                    None,
                    Span::default(),
                )))),
            )
        };
        let bare = Topology::Custom("Dev".into(), None);
        assert_eq!(bare, at("0"));
        assert_eq!(at("0"), bare);
        assert_ne!(bare, at("1"));
        assert_ne!(at("1"), bare);
        assert_ne!(bare, Topology::Custom("Other".into(), None));
    }

    /// `Display` and `from_name` each list the built-in names, so the two lists must agree:
    /// the printed name of a built-in reads back as the same kind. `Slice` is left out because
    /// no program writes it, so `from_name("Slice")` is `Custom`.
    #[test]
    fn builtin_topology_names_read_back_as_the_same_kind() {
        let builtins = [
            TopologyKind::CPU,
            TopologyKind::NPU,
            TopologyKind::AccCore,
            TopologyKind::AMX,
            TopologyKind::ANE,
            TopologyKind::GPU,
            TopologyKind::CpuAvx512,
            TopologyKind::CpuNeon,
            TopologyKind::Current,
        ];
        for kind in builtins {
            let name = kind.to_string();
            assert_eq!(TopologyKind::from_name(&name), kind, "name {name:?}");
        }
    }
}
