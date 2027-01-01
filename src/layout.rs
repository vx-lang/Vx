//===- layout.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Structural layout computation for nominal types (#199).
//
// Computes the byte size, alignment, and per-field offsets of structs (and the
// size/align of C-like enums) so the frozen registry carries real layouts
// instead of the earlier `size = 0 / align = 0` stub. The flat HIR uses
// these to size `Alloca` and resolve field offsets identically to the tree-AST
// codegen path.
//
// Layout matches the AST codegen's LLVM struct lowering: fields are laid out in
// declaration order with natural alignment, each at the next offset that is a
// multiple of its alignment; the struct's alignment is the max field alignment
// and its size is rounded up to that alignment (C-like, non-packed). Scalar
// sizes mirror `SizeOfExpr` lowering in `codegen/lower/expr.rs`.
//
//===----------------------------------------------------------------------===//
pub mod identity;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::gid::TypeId;
use crate::mlir_ty::{MlirTy, ScalarTy};
use crate::symbol::Symbol;
use crate::syntax::{ElementType, EnumDecl, StructDecl, Type};

/// A generated aggregate layout passed from a function's lowerer to code generation.
/// Storage fields can differ from the values each enum variant puts in them.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedAggregateLayout {
    pub type_id: TypeId,
    pub name: String,
    pub size_bytes: u64,
    pub align_bytes: u64,
    pub fields: Vec<GeneratedFieldLayout>,
    /// Actual payload types and metadata in declaration order for each enum variant.
    /// Struct layouts have no variants.
    pub variant_payloads: Vec<Vec<GeneratedPayloadLayout>>,
    /// How an enum stores its tag. Struct layouts have no enum tag layout.
    pub enum_tag_layout: Option<EnumTagLayout>,
}

/// One generated field, in LLVM struct field order.
/// Enum fields describe shared storage slots. Actual values belong to `variant_payloads`.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedFieldLayout {
    pub layout: FieldLayout,
    pub mlir_type: crate::mlir_ty::MlirTy,
    pub aggregate_id: Option<TypeId>,
    pub pointer_target_id: Option<TypeId>,
}

impl GeneratedAggregateLayout {
    /// Compare storage and payload meaning. The aggregate ID supersedes its display name.
    /// Unsupported or unresolved payload types do not establish agreement.
    pub fn semantically_eq(
        &self,
        other: &Self,
        identities: &identity::AggregateIdentities,
    ) -> bool {
        self.type_id == other.type_id
            && self.size_bytes == other.size_bytes
            && self.align_bytes == other.align_bytes
            && self.fields == other.fields
            && self.enum_tag_layout == other.enum_tag_layout
            && self.variant_payloads.len() == other.variant_payloads.len()
            && self
                .variant_payloads
                .iter()
                .zip(&other.variant_payloads)
                .all(|(left, right)| {
                    left.len() == right.len()
                        && left.iter().zip(right).all(|(left, right)| {
                            left.aggregate_id == right.aggregate_id
                                && left.pointer_target_id == right.pointer_target_id
                                && matches!(
                                    (identities.type_key(&left.ty), identities.type_key(&right.ty)),
                                    (Some(left), Some(right)) if left == right
                                )
                        })
                })
    }

    /// The storage field of an enum payload, which comes after the tag when there is one.
    pub fn payload_field(&self, payload: usize) -> usize {
        payload
            + usize::from(matches!(
                self.enum_tag_layout,
                Some(EnumTagLayout::Explicit { .. })
            ))
    }

    pub fn field_offsets(&self) -> Vec<u64> {
        self.fields.iter().map(|f| f.layout.offset as u64).collect()
    }

    pub fn type_layout(&self) -> TypeLayout {
        TypeLayout {
            size: self.size_bytes as usize,
            align: self.align_bytes as usize,
            fields: self.fields.iter().map(|f| f.layout.clone()).collect(),
        }
    }

    /// Derive the lowerer's nominal layout view from the shared record.
    pub fn type_definition(&self) -> crate::registry::TypeDefinition {
        let layout = self.type_layout();
        crate::registry::TypeDefinition {
            id: self.type_id,
            name: self.name.clone(),
            size_bytes: layout.size,
            align_bytes: layout.align,
            fields: layout.fields,
            by_value_dependencies: self
                .fields
                .iter()
                .filter_map(|f| match f.layout.ty {
                    FieldTy::Nominal(id) => Some(id),
                    _ => None,
                })
                .collect(),
        }
    }
}

/// The layout of a closure value (`|i32| -> i32`): the pair `{ env, func }` of two pointers.
pub fn closure_pair_layout() -> GeneratedAggregateLayout {
    let field = |name: &str, offset| GeneratedFieldLayout {
        layout: FieldLayout {
            name: name.into(),
            offset,
            size: 8,
            ty: FieldTy::Opaque,
        },
        mlir_type: crate::mlir_ty::MlirTy::Ptr,
        aggregate_id: None,
        pointer_target_id: None,
    };
    GeneratedAggregateLayout {
        type_id: crate::hir::flatten::closure_pair_gid(),
        name: "closure".to_string(),
        size_bytes: 16,
        align_bytes: 8,
        fields: vec![field("env", 0), field("func", 8)],
        variant_payloads: Vec::new(),
        enum_tag_layout: None,
    }
}

/// An enum payload's actual type, independent of its shared storage field.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedPayloadLayout {
    pub ty: Type,
    pub aggregate_id: Option<TypeId>,
    pub pointer_target_id: Option<TypeId>,
}

/// The type of a struct field, enough to recover its value type at a field access. A pointer/ref
/// field is `Opaque`: modelled for size/offset but not decomposed into a loadable scalar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldTy {
    Scalar(ElementType),
    Nominal(TypeId),
    Opaque,
    /// A tensor held by value: its memref descriptor (two pointers, an offset, and a size and a
    /// stride per rank). The element and rank fix the descriptor's shape; the extents are in the
    /// declared field type.
    Tensor(ElementType, usize),
    /// `<N x T>` held by value: N lanes of T in one register, no descriptor and no drop.
    Vector(ElementType, usize),
}

/// The byte offset, size, and type of a single struct field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldLayout {
    pub name: Symbol,
    pub offset: usize,
    pub size: usize,
    pub ty: FieldTy,
}

/// Field storage shared by the registry and generated struct layouts.
/// Nominal types require a declaration resolver and return no structural storage here.
pub(crate) fn structural_field_info(ty: &Type) -> Option<(usize, usize, FieldTy)> {
    match ty {
        Type::Scalar(et) => {
            let (size, align) = scalar_size_align(et)?;
            Some((size, align, FieldTy::Scalar(et.clone())))
        }
        // A borrowed tensor is passed as the tensor's own descriptor, which shares its memory,
        // so a `&Tensor` field holds the descriptor too. A closure that uses a tensor
        // reference keeps it in such a field.
        Type::Borrow { inner, .. } if matches!(**inner, Type::Tensor(..)) => {
            structural_field_info(inner)
        }
        // Pointer-like fields, all a pointer-sized opaque word: raw pointers, borrows, and a
        // function type (a function pointer, e.g. `Closure1`'s `func` field).
        Type::Pointer(..) | Type::Ref(..) | Type::Borrow { .. } | Type::Function(..) => {
            Some((8, 8, FieldTy::Opaque))
        }
        // A closure value is the pair `{ env, func }` of two pointers.
        Type::Closure(..) => Some((
            16,
            8,
            FieldTy::Nominal(crate::hir::flatten::closure_pair_gid()),
        )),
        // A tensor field is its memref descriptor by value, 8-aligned: two pointers, an
        // offset, and a size and a stride per rank. A generic element has no descriptor yet.
        Type::Tensor(elem, dims, _) => {
            if matches!(elem, ElementType::Generic(_)) {
                return None;
            }
            Some((
                tensor_descriptor_bytes(dims.len()),
                8,
                FieldTy::Tensor(elem.clone(), dims.len()),
            ))
        }
        // `<N x T>`: N lanes packed densely, then rounded to a whole byte, with the alignment
        // the datalayout gives `vector<NxT>` -- the size rounded up to a power of two. The unit
        // test below pins this against what LLVM reports, so the two cannot drift.
        Type::Simd(el, n) => {
            let (size, align) = vector_size_align(el, *n)?;
            Some((size, align, FieldTy::Vector(el.clone(), *n)))
        }
        Type::Pinned(inner, _)
        | Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner) => structural_field_info(inner),
        _ => None,
    }
}

/// The computed layout of a nominal type: total size, alignment, and (for
/// structs) the offset/size of each field in declaration order. `fields` is
/// empty for enums.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeLayout {
    pub size: usize,
    pub align: usize,
    pub fields: Vec<FieldLayout>,
}

/// Storage requirements for one shared enum payload position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumPayloadSlot {
    pub offset: u64,
    pub size: u64,
    pub align: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumStorageLayout {
    pub size: u64,
    pub align: u64,
    pub slots: Vec<EnumPayloadSlot>,
}

/// Values a payload can hold, in a form that can carry a tag when some values are unused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueDomain {
    OccupiedRange { lo: u64, hi: u64, width: u32 },
    NonZero { width: u32 },
    Full { width: u32 },
}

impl ValueDomain {
    pub fn boolean() -> Self {
        Self::OccupiedRange {
            lo: 0,
            hi: 1,
            width: 8,
        }
    }

    pub fn tag_only_enum(variants: u64) -> Self {
        Self::OccupiedRange {
            lo: 0,
            hi: variants.saturating_sub(1),
            width: 32,
        }
    }

    pub fn nonzero_pointer() -> Self {
        Self::NonZero { width: 64 }
    }

    pub fn full(width: u32) -> Self {
        Self::Full { width }
    }

    pub fn width(&self) -> u32 {
        match self {
            Self::OccupiedRange { width, .. } | Self::NonZero { width } | Self::Full { width } => {
                *width
            }
        }
    }

    fn free_tag_value(&self) -> Option<u64> {
        match self {
            Self::Full { .. } => None,
            Self::NonZero { .. } => Some(0),
            Self::OccupiedRange { lo, hi, width } => {
                let max = if *width >= 64 {
                    u64::MAX
                } else {
                    (1u64 << *width) - 1
                };
                if *lo > *hi || *hi > max {
                    return None;
                }
                if *hi < max {
                    Some(*hi + 1)
                } else if *lo > 0 {
                    Some(*lo - 1)
                } else {
                    None
                }
            }
        }
    }

    fn occupy_tag_value(&self, value: u64) -> Self {
        match self {
            Self::Full { width } => Self::Full { width: *width },
            Self::NonZero { width } => Self::Full { width: *width },
            Self::OccupiedRange { lo, hi, width } => Self::OccupiedRange {
                lo: (*lo).min(value),
                hi: (*hi).max(value),
                width: *width,
            },
        }
    }
}

/// Layout facts about one enum payload value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayloadInfo {
    pub size: u64,
    pub align: u64,
    pub domain: ValueDomain,
}

/// How one enum variant stores its value in the slot that carries a niche tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnumVariantTag {
    Payload,
    Sentinel(u64),
}

/// A tag stored in unused values of one payload slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NicheTag {
    pub slot: usize,
    pub width: u32,
    pub tag_offset: u64,
    pub variants: Vec<EnumVariantTag>,
    pub occupied: ValueDomain,
}

/// An enum's tag either has its own field or shares a payload slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnumTagLayout {
    Explicit {
        storage: EnumStorageLayout,
    },
    Niche {
        storage: EnumStorageLayout,
        tag: NicheTag,
    },
}

impl EnumTagLayout {
    pub fn storage(&self) -> &EnumStorageLayout {
        match self {
            Self::Explicit { storage } | Self::Niche { storage, .. } => storage,
        }
    }

    /// Values a nested enum can take, when its tag sits at the start of its storage.
    pub fn payload_domain(&self) -> Option<ValueDomain> {
        match self {
            Self::Niche { tag, .. } if tag.tag_offset == 0 => Some(tag.occupied.clone()),
            _ => None,
        }
    }
}

/// Round a byte offset up without accepting invalid alignment or overflowing.
pub fn checked_align_up(size: u64, align: u64) -> Option<u64> {
    if !align.is_power_of_two() {
        return None;
    }
    Some(size.checked_add(align - 1)? & !(align - 1))
}

fn enum_storage_layout_from_sizes(
    variants: &[Vec<(u64, u64)>],
    start_size: u64,
    start_align: u64,
) -> Option<EnumStorageLayout> {
    fn round(size: u64, align: u64) -> Option<u64> {
        checked_align_up(size, align)
    }
    if !start_align.is_power_of_two() {
        return None;
    }
    let mut result = EnumStorageLayout {
        size: round(start_size, start_align)?,
        align: start_align,
        slots: Vec::new(),
    };
    for field in 0..variants.iter().map(Vec::len).max().unwrap_or(0) {
        let (mut size, mut align) = (0, 1);
        for variant in variants {
            if let Some(&(s, a)) = variant.get(field) {
                if !a.is_power_of_two() {
                    return None;
                }
                size = size.max(s);
                align = align.max(a);
            }
        }
        let size = round(size, align)?;
        let offset = round(result.size, align)?;
        result.size = offset.checked_add(size)?;
        result.align = result.align.max(align);
        result.slots.push(EnumPayloadSlot {
            offset,
            size,
            align,
        });
    }
    result.size = round(result.size, result.align)?;
    usize::try_from(result.size).ok()?;
    Some(result)
}

/// Each position must fit every variant's value and satisfy every variant's alignment.
pub fn enum_storage_layout(variants: &[Vec<(u64, u64)>]) -> Option<EnumStorageLayout> {
    enum_storage_layout_from_sizes(variants, 4, 4)
}

/// Storage layout with the enum's explicit tag space taken from `start_size` and `start_align`.
pub fn enum_storage_layout_from(
    variants: &[Vec<PayloadInfo>],
    start_size: u64,
    start_align: u64,
) -> Option<EnumStorageLayout> {
    let sizes: Vec<Vec<(u64, u64)>> = variants
        .iter()
        .map(|variant| variant.iter().map(|p| (p.size, p.align)).collect())
        .collect();
    enum_storage_layout_from_sizes(&sizes, start_size, start_align)
}

/// Place a two-variant enum's tag in an unused value of one payload when possible.
/// Otherwise keep a separate tag. Other variants still use an explicit tag.
pub fn enum_tag_layout(variants: &[Vec<PayloadInfo>]) -> Option<EnumTagLayout> {
    let explicit = EnumTagLayout::Explicit {
        storage: enum_storage_layout_from(variants, 4, 4)?,
    };
    if variants.len() != 2 {
        return Some(explicit);
    }
    let arity = variants.iter().map(Vec::len).max().unwrap_or(0);
    for slot in 0..arity {
        let present: Vec<_> = variants
            .iter()
            .enumerate()
            .filter_map(|(variant, payloads)| payloads.get(slot).map(|p| (variant, p)))
            .collect();
        let [(payload_variant, payload)] = present.as_slice() else {
            continue;
        };
        if u64::from(payload.domain.width()) != payload.size.saturating_mul(8) {
            continue;
        }
        let Some(sentinel) = payload.domain.free_tag_value() else {
            continue;
        };
        let absent_variant = 1 - *payload_variant;
        let storage = enum_storage_layout_from(variants, 0, 1)?;
        let tag_offset = storage.slots.get(slot)?.offset;
        let mut tags = vec![EnumVariantTag::Payload; 2];
        tags[absent_variant] = EnumVariantTag::Sentinel(sentinel);
        return Some(EnumTagLayout::Niche {
            storage,
            tag: NicheTag {
                slot,
                width: payload.domain.width(),
                tag_offset,
                variants: tags,
                occupied: payload.domain.occupy_tag_value(sentinel),
            },
        });
    }
    Some(explicit)
}

/// One physical field supplies both the slot's alignment and its padded capacity.
/// Integer storage preserves bits during whole-enum copies.
/// The rest of the slot is words of the slot's alignment, not bytes. LLVM splits a byte array
/// into one value per byte, and a function that returns the enum then stores each byte.
pub fn enum_slot_storage(slot: &EnumPayloadSlot) -> Option<MlirTy> {
    let anchor = match slot.align {
        1 | 2 | 4 | 8 => MlirTy::Scalar(ScalarTy::Int(u32::try_from(slot.align * 8).ok()?)),
        16 => MlirTy::Vector {
            lanes: 2,
            elem: ScalarTy::Int(64),
        },
        _ => return None,
    };
    if slot.size == 0 {
        return Some(MlirTy::Array(0, Box::new(anchor)));
    }
    if !slot.size.is_multiple_of(slot.align) {
        return None;
    }
    if slot.size == slot.align {
        return Some(anchor);
    }
    let tail = slot.size.checked_sub(slot.align)?;
    let rest = MlirTy::Array(tail / slot.align, Box::new(anchor.clone()));
    Some(MlirTy::Struct(vec![anchor, rest]))
}

/// Round `n` up to the next multiple of `align` (a power of two, `>= 1`).
/// The bytes of the memref descriptor of a tensor of rank `rank`: two pointers, an offset, and a
/// size and a stride per dimension.
pub fn tensor_descriptor_bytes(rank: usize) -> usize {
    24 + 16 * rank
}

pub fn align_up(n: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two(), "alignment must be a power of two");
    (n + align - 1) & !(align - 1)
}

/// Size and alignment (bytes) of a scalar element type, with natural alignment
/// (`align == size`) up to 16 bytes. Returns `None` for a `Generic` type variable — it has no
/// concrete layout until the enclosing type is monomorphized.
pub fn scalar_size_align(et: &ElementType) -> Option<(usize, usize)> {
    // Byte size = the dense bit width rounded up to a whole byte (padded storage: a sub-byte `I4`
    // field occupies 1 byte). Derived from the single width source `ElementType::bits`, so this can no
    // longer drift from `hir::memory::element_bits` (they disagreed on `I4` before — see `bits`).
    // The x86-64 and AArch64 data layouts align no integer to more than 16 bytes (`i128:128`), so
    // LLVM puts an `i256` field at a multiple of 16.
    let bytes = (et.bits()? as usize).div_ceil(8);
    Some((bytes, bytes.min(16)))
}

/// Size and alignment of `<N x T>`, in bytes.
///
/// Lanes pack densely and the total rounds up to a whole byte, so `<8 x i4>` is 4 bytes, not 8.
/// Alignment is the size rounded up to a power of two, which is what the LLVM datalayout assigns
/// `vector<NxT>`: `<4 x f32>` is 16/16. A generic element has no width and declines.
pub fn vector_size_align(el: &ElementType, lanes: usize) -> Option<(usize, usize)> {
    if lanes == 0 {
        return None;
    }
    let bits = el.bits()? as usize;
    let size = (bits * lanes).div_ceil(8);
    Some((size, size.next_power_of_two()))
}

/// Computes nominal-type layouts over a fixed set of struct/enum declarations,
/// resolving nested by-value nominals by their GID. Memoized; a by-value cycle
/// (an infinite-sized type) resolves to `None` here and is reported separately
/// by the registry's cycle detection.
pub struct LayoutComputer<'a> {
    identities: identity::AggregateIdentities,
    structs: FxHashMap<TypeId, &'a StructDecl>,
    enums: FxHashMap<TypeId, &'a EnumDecl>,
    memo: FxHashMap<TypeId, Option<TypeLayout>>,
    visiting: FxHashSet<TypeId>,
    /// The generic struct instances that a by-value field names with concrete arguments, such
    /// as `SharedCell<i32>` in `Counter { v : SharedCell<i32> }`. Keyed by
    /// `struct_instance_gid`, the ID the flat lowering gives the same instance. The value is
    /// the instance's name and its layout, `None` when it cannot be computed.
    instances: FxHashMap<TypeId, (String, Option<TypeLayout>)>,
}

impl<'a> LayoutComputer<'a> {
    pub fn new(
        structs: FxHashMap<TypeId, &'a StructDecl>,
        enums: FxHashMap<TypeId, &'a EnumDecl>,
    ) -> Self {
        let identities = identity::AggregateIdentities::new(
            structs
                .iter()
                .map(|(id, decl)| (*id, decl.name.clone()))
                .chain(enums.iter().map(|(id, decl)| (*id, decl.name.clone()))),
        );
        Self {
            identities,
            structs,
            enums,
            memo: FxHashMap::default(),
            visiting: FxHashSet::default(),
            instances: FxHashMap::default(),
        }
    }

    /// Each generic struct instance that a computed layout holds by value: its ID, a name for
    /// it (`SharedCell<i32>`), and its layout. A layout that holds one names it by this ID.
    pub fn instance_layouts(&self) -> impl Iterator<Item = (TypeId, &str, &TypeLayout)> {
        self.instances
            .iter()
            .filter_map(|(id, (name, l))| Some((*id, name.as_str(), l.as_ref()?)))
    }

    /// The layout of the nominal type identified by `id`, or `None` if it is not
    /// a known nominal, is generic, contains a not-yet-modelled field type
    /// (tensor, closure, …), or sits on a by-value cycle.
    pub fn layout_of(&mut self, id: TypeId) -> Option<TypeLayout> {
        if let Some(cached) = self.memo.get(&id) {
            return cached.clone();
        }
        // A back-edge means an infinite-sized by-value cycle; leave it to the
        // registry's cycle detection to report and treat as incomputable here.
        if self.visiting.contains(&id) {
            return None;
        }
        self.visiting.insert(id);
        let result = self.compute(id);
        self.visiting.remove(&id);
        self.memo.insert(id, result.clone());
        result
    }

    fn compute(&mut self, id: TypeId) -> Option<TypeLayout> {
        if let Some(&s) = self.structs.get(&id) {
            return self.struct_layout(s);
        }
        if let Some(&e) = self.enums.get(&id) {
            return self.enum_layout(e);
        }
        None
    }

    fn struct_layout(&mut self, decl: &'a StructDecl) -> Option<TypeLayout> {
        self.fields_layout(&decl.fields)
    }

    /// The layout of a struct with these fields, in order, each at its natural alignment.
    fn fields_layout(&mut self, decl_fields: &[(Symbol, Type)]) -> Option<TypeLayout> {
        let mut offset = 0usize;
        let mut align = 1usize;
        let mut fields = Vec::with_capacity(decl_fields.len());
        for (name, ty) in decl_fields {
            let (fsize, falign, fty) = self.field_info(ty)?;
            let foffset = align_up(offset, falign);
            fields.push(FieldLayout {
                name: name.clone(),
                offset: foffset,
                size: fsize,
                ty: fty,
            });
            offset = foffset + fsize;
            align = align.max(falign);
        }
        Some(TypeLayout {
            size: align_up(offset, align),
            align,
            fields,
        })
    }

    fn enum_layout(&mut self, decl: &'a EnumDecl) -> Option<TypeLayout> {
        // Payload-carrying (tagged-union) enums need a layout that matches the
        // codegen representation exactly; deferred. A C-like enum (no payloads)
        // is a bare `i32` discriminant, matching the enum tag in codegen.
        let has_payload = decl
            .variants
            .iter()
            .any(|(_, payload)| payload.as_ref().is_some_and(|tys| !tys.is_empty()));
        if has_payload {
            return None;
        }
        Some(TypeLayout {
            size: 4,
            align: 4,
            fields: Vec::new(),
        })
    }

    /// Size/align/type of a field. Nominals recurse (by GID); pointer-like wrappers
    /// are pointer-sized and `Opaque`; location/proof wrappers pass through to the
    /// inner type. Anything not yet modelled (a generic instance with a type parameter
    /// in its arguments, an unresolved nominal, …) returns `None`, making the enclosing
    /// layout incomputable for now.
    fn field_info(&mut self, ty: &Type) -> Option<(usize, usize, FieldTy)> {
        if let Some(info) = structural_field_info(ty) {
            return Some(info);
        }

        match ty {
            Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => self.field_info(inner),
            Type::Struct(_, Some(id)) | Type::Enum(_, Some(id)) => {
                let layout = self.layout_of(*id)?;
                Some((layout.size, layout.align, FieldTy::Nominal(*id)))
            }
            // A field whose type is in another module (`made : Duration`) can reach here with no
            // GID attached. Its declaration is known by name.
            Type::Struct(_, None) | Type::Enum(_, None) => {
                let (_, id) = self.identities.resolve_base(ty.into())?;
                let layout = self.layout_of(id)?;
                Some((layout.size, layout.align, FieldTy::Nominal(id)))
            }
            // A by-value generic-instance aggregate field (`VecMap { iter: VecIter<T>, f: Closure1<..> }`):
            // its layout is the base nominal's when that layout is instance-independent — every generic
            // parameter appears only behind a pointer, so the size is the same for any instantiation
            // (`VecIter<T>` = `{ *const Vec<T>, i32 }`). Resolve the base GID (the attached one, else by
            // name — a cross-module generic instance may leave the base's GID unattached, `Struct(
            // "Closure1", None)`). An instance-dependent base (`Box<T> { value: T }`) has no layout
            // of its own, so the instance with these arguments gets one (`instance_of`). (#242)
            Type::GenericInstance(base, args) => {
                let (_, id) = self.identities.resolve_base(base.as_ref().into())?;
                if let Some(layout) = self.layout_of(id) {
                    return Some((layout.size, layout.align, FieldTy::Nominal(id)));
                }
                // The base's size depends on its arguments (`SharedCell<T> { v : T }`). With
                // concrete arguments, the instance has a layout of its own.
                let id = self.instance_of(id, args)?;
                let layout = self.instances.get(&id)?.1.as_ref()?;
                Some((layout.size, layout.align, FieldTy::Nominal(id)))
            }
            _ => None,
        }
    }

    /// The ID of the instance of the generic struct `base` with these arguments, after its
    /// layout is computed. `None` for a base that is not a generic struct, or for an argument
    /// that is still a type parameter.
    fn instance_of(&mut self, base: TypeId, args: &[Type]) -> Option<TypeId> {
        let decl = *self.structs.get(&base)?;
        if decl.generics.is_empty() || args.iter().any(Type::has_generic_params) {
            return None;
        }
        let id = crate::hir::flatten::struct_instance_gid(base, args, &self.identities)?;
        if self.instances.contains_key(&id) {
            return Some(id);
        }
        // A by-value cycle through an instance has no finite size, as for `layout_of`.
        if !self.visiting.insert(id) {
            return None;
        }
        let mapping: std::collections::HashMap<Symbol, Type> = decl
            .generics
            .iter()
            .map(|g| Symbol::from(g.name()))
            .zip(args.iter().cloned())
            .collect();
        let fields: Vec<(Symbol, Type)> = decl
            .fields
            .iter()
            .map(|(n, t)| (n.clone(), t.substitute(&mapping)))
            .collect();
        let layout = self.fields_layout(&fields);
        self.visiting.remove(&id);
        let name = {
            use crate::syntax::types::Mangle;
            let args: Vec<String> = args.iter().map(|a| a.mangle()).collect();
            format!("{}<{}>", decl.name, args.join(","))
        };
        self.instances.insert(id, (name, layout));
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    #[case::size_and_alignment(vec![vec![(12, 4)], vec![(8, 8)]], (24, 8, vec![(8, 16, 8)]))]
    #[case::reversed(vec![vec![(8, 8)], vec![(12, 4)]], (24, 8, vec![(8, 16, 8)]))]
    #[case::later_position(vec![vec![(1, 1), (12, 4)], vec![(2, 2), (8, 8)]], (24, 8, vec![(4, 2, 2), (8, 16, 8)]))]
    #[case::missing_position(vec![vec![(1, 1), (4, 4)], vec![]], (12, 4, vec![(4, 1, 1), (8, 4, 4)]))]
    #[case::empty(vec![vec![], vec![]], (4, 4, vec![]))]
    #[case::zero_sized(vec![vec![(0, 1), (1, 1)]], (8, 4, vec![(4, 0, 1), (4, 1, 1)]))]
    #[case::sixteen_byte_alignment(vec![vec![(17, 1)], vec![(16, 16)]], (48, 16, vec![(16, 32, 16)]))]
    fn enum_layout_slot_requirements(
        #[case] variants: Vec<Vec<(u64, u64)>>,
        #[case] expected: (u64, u64, Vec<(u64, u64, u64)>),
    ) {
        let layout = enum_storage_layout(&variants).expect("valid enum requirements");
        assert_eq!(
            (
                layout.size,
                layout.align,
                layout
                    .slots
                    .iter()
                    .map(|s| (s.offset, s.size, s.align))
                    .collect::<Vec<_>>()
            ),
            expected,
            "enum storage must satisfy every payload's size and alignment"
        );
    }

    #[rstest::rstest]
    #[case::zero_alignment(vec![vec![(1, 0)]])]
    #[case::invalid_alignment(vec![vec![(1, 3)]])]
    #[case::slot_rounding_overflow(vec![vec![(u64::MAX, 8)]])]
    #[case::end_overflow(vec![vec![(u64::MAX - 3, 4)]])]
    #[case::tail_rounding_overflow(vec![vec![(u64::MAX - 4, 1)]])]
    fn enum_layout_invalid_requirements_decline(#[case] variants: Vec<Vec<(u64, u64)>>) {
        assert!(
            enum_storage_layout(&variants).is_none(),
            "invalid or overflowing enum requirements must decline"
        );
    }

    #[test]
    fn enum_niche_layout_uses_unused_payload_values() {
        let boolean = PayloadInfo {
            size: 1,
            align: 1,
            domain: ValueDomain::boolean(),
        };
        let option_bool = enum_tag_layout(&[vec![boolean.clone()], vec![]]).unwrap();
        assert_eq!(
            option_bool,
            EnumTagLayout::Niche {
                storage: EnumStorageLayout {
                    size: 1,
                    align: 1,
                    slots: vec![EnumPayloadSlot {
                        offset: 0,
                        size: 1,
                        align: 1,
                    }],
                },
                tag: NicheTag {
                    slot: 0,
                    width: 8,
                    tag_offset: 0,
                    variants: vec![EnumVariantTag::Payload, EnumVariantTag::Sentinel(2)],
                    occupied: ValueDomain::OccupiedRange {
                        lo: 0,
                        hi: 2,
                        width: 8,
                    },
                },
            }
        );

        let full_byte = PayloadInfo {
            size: 1,
            align: 1,
            domain: ValueDomain::full(8),
        };
        let shared_slot =
            enum_tag_layout(&[vec![full_byte.clone(), boolean], vec![full_byte]]).unwrap();
        let EnumTagLayout::Niche { tag, storage } = shared_slot else {
            panic!("the bool in slot 1 has unused values for the tag");
        };
        assert_eq!((tag.slot, tag.width, tag.tag_offset), (1, 8, 1));
        assert_eq!(
            tag.variants,
            vec![EnumVariantTag::Payload, EnumVariantTag::Sentinel(2)]
        );
        assert_eq!((storage.size, storage.align), (2, 1));

        let pointer = enum_tag_layout(&[
            vec![PayloadInfo {
                size: 8,
                align: 8,
                domain: ValueDomain::nonzero_pointer(),
            }],
            vec![],
        ])
        .unwrap();
        let EnumTagLayout::Niche { tag, .. } = pointer else {
            panic!("a non-null pointer has a free null value");
        };
        assert_eq!(tag.width, 64);
        assert_eq!(tag.variants[1], EnumVariantTag::Sentinel(0));
        assert_eq!(tag.occupied, ValueDomain::full(64));
    }

    #[test]
    fn nested_niche_domains_include_the_sentinel_values() {
        let color = enum_tag_layout(&[
            vec![PayloadInfo {
                size: 4,
                align: 4,
                domain: ValueDomain::tag_only_enum(3),
            }],
            vec![],
        ])
        .unwrap();
        let EnumTagLayout::Niche { tag, .. } = &color else {
            panic!("a three-value enum has an unused value for the tag");
        };
        assert_eq!(tag.variants[1], EnumVariantTag::Sentinel(3));
        let inner = color.payload_domain().unwrap();
        let outer = enum_tag_layout(&[
            vec![PayloadInfo {
                size: 4,
                align: 4,
                domain: inner,
            }],
            vec![],
        ])
        .unwrap();
        let EnumTagLayout::Niche { tag, .. } = outer else {
            panic!("the nested enum leaves a value for the outer tag");
        };
        assert_eq!(tag.variants[1], EnumVariantTag::Sentinel(4));
    }

    #[rstest::rstest]
    #[case::zero_alignment(8, 0)]
    #[case::invalid_alignment(9, 3)]
    #[case::unverified_alignment(64, 32)]
    #[case::partial_alignment(12, 8)]
    #[case::too_small(4, 8)]
    fn enum_layout_invalid_storage_declines(#[case] size: u64, #[case] align: u64) {
        assert!(
            enum_slot_storage(&EnumPayloadSlot {
                offset: 0,
                size,
                align
            })
            .is_none(),
            "an invalid or unverified physical slot must decline"
        );
    }

    proptest::proptest! {
        #[test]
        fn enum_layout_matches_an_independent_byte_oracle(variants in proptest::collection::vec(proptest::collection::vec((0u64..64, 0u32..5), 0..5), 0..5)) {
            let variants: Vec<Vec<_>> = variants.into_iter().map(|v| v.into_iter().map(|(s, power)| (s, 1u64 << power)).collect()).collect();
            let mut end = 4;
            let mut alignment = 4;
            let mut slots = Vec::new();
            for i in 0..variants.iter().map(Vec::len).max().unwrap_or(0) {
                let present: Vec<_> = variants.iter().filter_map(|v| v.get(i)).collect();
                let align = present.iter().map(|p| p.1).max().unwrap();
                let mut size = present.iter().map(|p| p.0).max().unwrap();
                while size % align != 0 { size += 1; }
                while end % align != 0 { end += 1; }
                slots.push(EnumPayloadSlot { offset: end, size, align });
                end += size;
                alignment = alignment.max(align);
            }
            while end % alignment != 0 { end += 1; }
            proptest::prop_assert_eq!(enum_storage_layout(&variants), Some(EnumStorageLayout { size: end, align: alignment, slots }));
        }
    }

    fn comparison_record() -> (GeneratedAggregateLayout, identity::AggregateIdentities) {
        let node = TypeId::new(10, 1, 0, 0);
        let other = TypeId::new(20, 1, 0, 0);
        let identities = identity::AggregateIdentities::new([
            (node, "Node".into()),
            (other, "Other".into()),
            (TypeId::new(30, 1, 0, 0), "Ambiguous".into()),
            (TypeId::new(40, 1, 0, 0), "Ambiguous".into()),
        ]);
        let record = GeneratedAggregateLayout {
            type_id: TypeId::new(0, 100, 0, 0),
            name: "Choice".into(),
            size_bytes: 8,
            align_bytes: 8,
            fields: vec![GeneratedFieldLayout {
                layout: FieldLayout {
                    name: "value".into(),
                    offset: 0,
                    size: 8,
                    ty: FieldTy::Opaque,
                },
                mlir_type: MlirTy::Ptr,
                aggregate_id: None,
                pointer_target_id: Some(node),
            }],
            variant_payloads: vec![vec![GeneratedPayloadLayout {
                ty: Type::Borrow {
                    inner: Box::new(Type::Struct("Node".into(), Some(node))),
                    mem_space: None,
                    is_mut: false,
                    region_id: 17,
                },
                aggregate_id: None,
                pointer_target_id: Some(node),
            }]],
            enum_tag_layout: None,
        };
        (record, identities)
    }

    fn source_number(column: usize) -> crate::syntax::Expr {
        crate::syntax::Expr::Number(crate::syntax::NumberExpr::new(
            "4".into(),
            None,
            crate::syntax::Span {
                column,
                ..Default::default()
            },
        ))
    }

    #[rstest::rstest]
    #[case("nominal_spelling")]
    #[case("missing_id")]
    #[case("nominal_kind")]
    #[case("borrow_region")]
    #[case("constant_source")]
    #[case("tensor_source")]
    #[case("device_source")]
    #[case("display_name")]
    fn layout_records_compare_types_semantically(#[case] difference: &str) {
        use crate::syntax::{Dim, Placement, Topology};
        let (mut first, identities) = comparison_record();
        let mut second = first.clone();
        match difference {
            "nominal_spelling" | "missing_id" | "nominal_kind" => {
                let Type::Borrow { inner, .. } = &mut second.variant_payloads[0][0].ty else {
                    unreachable!()
                };
                **inner = match difference {
                    "missing_id" => Type::Struct("Node".into(), None),
                    "nominal_kind" => Type::Enum("Node".into(), Some(TypeId::new(10, 1, 0, 0))),
                    _ => Type::Struct("module::Node".into(), Some(TypeId::new(10, 1, 0, 0))),
                };
            }
            "borrow_region" => {
                let Type::Borrow { region_id, .. } = &mut second.variant_payloads[0][0].ty else {
                    unreachable!()
                };
                *region_id = 41;
            }
            "constant_source" | "tensor_source" | "device_source" => {
                let ty = |column| match difference {
                    "constant_source" => {
                        Type::Const(crate::syntax::ConstArg::new(source_number(column)))
                    }
                    "tensor_source" => Type::Tensor(
                        ElementType::F32,
                        vec![Dim::Static(source_number(column))],
                        None,
                    ),
                    _ => Type::Pointer(
                        Box::new(Type::Scalar(ElementType::I32)),
                        Some(Placement::on(Topology::GPU(Box::new(source_number(
                            column,
                        ))))),
                        false,
                    ),
                };
                first.variant_payloads[0][0].ty = ty(2);
                second.variant_payloads[0][0].ty = ty(20);
            }
            "display_name" => second.name = "module::Choice".into(),
            _ => unreachable!(),
        }
        assert!(
            first.semantically_eq(&second, &identities),
            "equivalent records must agree: {difference}"
        );
    }

    #[rstest::rstest]
    #[case("type_id")]
    #[case("size")]
    #[case("alignment")]
    #[case("field_count")]
    #[case("field_name")]
    #[case("field_offset")]
    #[case("field_size")]
    #[case("field_type")]
    #[case("mlir_type")]
    #[case("field_aggregate")]
    #[case("field_pointer_target")]
    #[case("variant_count")]
    #[case("payload_count")]
    #[case("payload_aggregate")]
    #[case("payload_pointer_target")]
    #[case("nominal_declaration")]
    #[case("borrow_permission")]
    #[case("borrow_memory")]
    #[case("reference_kind")]
    #[case("pointer_permission")]
    #[case("tensor_element")]
    #[case("tensor_dimension")]
    #[case("tensor_memory")]
    #[case("tensor_device")]
    #[case("explicit_cpu")]
    #[case("unknown_id")]
    #[case("ambiguous_name")]
    #[case("unsupported_expression")]
    #[case("unknown_type")]
    fn layout_records_require_known_semantic_agreement(#[case] difference: &str) {
        use crate::syntax::{Dim, MemorySpace, Placement, Topology};
        let (mut first, identities) = comparison_record();
        let mut second = first.clone();
        let other = TypeId::new(20, 1, 0, 0);
        match difference {
            "type_id" => second.type_id = other,
            "size" => second.size_bytes += 8,
            "alignment" => second.align_bytes *= 2,
            "field_count" => second.fields.clear(),
            "field_name" => second.fields[0].layout.name = "other".into(),
            "field_offset" => second.fields[0].layout.offset += 8,
            "field_size" => second.fields[0].layout.size += 8,
            "field_type" => second.fields[0].layout.ty = FieldTy::Scalar(ElementType::I64),
            "mlir_type" => second.fields[0].mlir_type = MlirTy::Scalar(ScalarTy::Int(64)),
            "field_aggregate" => second.fields[0].aggregate_id = Some(other),
            "field_pointer_target" => second.fields[0].pointer_target_id = Some(other),
            "variant_count" => second.variant_payloads.push(vec![]),
            "payload_count" => second.variant_payloads[0].clear(),
            "payload_aggregate" => second.variant_payloads[0][0].aggregate_id = Some(other),
            "payload_pointer_target" => {
                second.variant_payloads[0][0].pointer_target_id = Some(other)
            }
            "nominal_declaration" | "unknown_id" | "ambiguous_name" => {
                let Type::Borrow { inner, .. } = &mut second.variant_payloads[0][0].ty else {
                    unreachable!()
                };
                **inner = match difference {
                    "unknown_id" => Type::Struct("Node".into(), Some(TypeId::new(99, 1, 0, 0))),
                    "ambiguous_name" => Type::Struct("Ambiguous".into(), None),
                    _ => Type::Struct("Node".into(), Some(other)),
                };
            }
            "borrow_permission" => {
                let Type::Borrow { is_mut, .. } = &mut second.variant_payloads[0][0].ty else {
                    unreachable!()
                };
                *is_mut = true;
            }
            "borrow_memory" => {
                let Type::Borrow { mem_space, .. } = &mut second.variant_payloads[0][0].ty else {
                    unreachable!()
                };
                *mem_space = Some(MemorySpace::GpuHbm);
            }
            "reference_kind" => {
                second.variant_payloads[0][0].ty = Type::Ref(
                    Box::new(Type::Struct("Node".into(), Some(TypeId::new(10, 1, 0, 0)))),
                    MemorySpace::CPUDRAM,
                )
            }
            "pointer_permission" => {
                first.variant_payloads[0][0].ty =
                    Type::Pointer(Box::new(Type::Scalar(ElementType::I32)), None, false);
                second.variant_payloads[0][0].ty =
                    Type::Pointer(Box::new(Type::Scalar(ElementType::I32)), None, true);
            }
            "tensor_element" | "tensor_dimension" | "tensor_memory" | "tensor_device"
            | "explicit_cpu" => {
                let tensor = |elem, dim, placement| {
                    Type::Tensor(
                        elem,
                        vec![Dim::Static(crate::syntax::Expr::Number(
                            crate::syntax::NumberExpr::new(dim, None, Default::default()),
                        ))],
                        placement,
                    )
                };
                first.variant_payloads[0][0].ty = tensor(ElementType::F32, "4".into(), None);
                second.variant_payloads[0][0].ty = match difference {
                    "tensor_element" => tensor(ElementType::I32, "4".into(), None),
                    "tensor_dimension" => tensor(ElementType::F32, "8".into(), None),
                    "tensor_memory" => tensor(
                        ElementType::F32,
                        "4".into(),
                        Some(Placement::at(MemorySpace::GpuHbm)),
                    ),
                    "explicit_cpu" => tensor(
                        ElementType::F32,
                        "4".into(),
                        Some(Placement::at(MemorySpace::CPUDRAM)),
                    ),
                    _ => {
                        first.variant_payloads[0][0].ty = tensor(
                            ElementType::F32,
                            "4".into(),
                            Some(Placement::on(Topology::gpu(0))),
                        );
                        tensor(
                            ElementType::F32,
                            "4".into(),
                            Some(Placement::on(Topology::gpu(1))),
                        )
                    }
                };
            }
            "unknown_type" | "unsupported_expression" => {
                let ty = if difference == "unknown_type" {
                    Type::Unknown
                } else {
                    Type::Const(crate::syntax::ConstArg::new(
                        crate::syntax::Expr::FunctionCall(crate::syntax::FunctionCallExpr::new(
                            "calculate".into(),
                            None,
                            vec![],
                            Default::default(),
                        )),
                    ))
                };
                first.variant_payloads[0][0].ty = ty.clone();
                second.variant_payloads[0][0].ty = ty;
            }
            _ => unreachable!(),
        }
        if matches!(difference, "unknown_id" | "ambiguous_name") {
            first.variant_payloads[0][0].ty = second.variant_payloads[0][0].ty.clone();
        }
        assert!(
            !first.semantically_eq(&second, &identities),
            "records must not agree: {difference}"
        );
    }

    fn sym(s: &str) -> Symbol {
        s.into()
    }

    fn gid(w1: u64) -> TypeId {
        TypeId::new(1, w1, 0, 0)
    }

    fn strukt(name: &str, fields: Vec<(&str, Type)>) -> StructDecl {
        StructDecl {
            name: sym(name),
            generics: Vec::new(),
            field_levels: vec![crate::syntax::decl::FieldLevel::PUBLIC; fields.len()],
            fields: fields.into_iter().map(|(n, t)| (sym(n), t)).collect(),
            invariants: Vec::new(),
            visibility: crate::gid::Visibility::Public,
            place: Default::default(),
            doc_comment: None,
        }
    }

    fn scalar(et: ElementType) -> Type {
        Type::Scalar(et)
    }

    #[test]
    fn vector_layout_matches_the_llvm_datalayout() {
        // Read off LLVM itself, not derived from the rule under test: each of these is what
        // `opt -S` prints for `alloca <N x T>` on the host target. If the rule and the
        // datalayout ever diverge, a struct field the frontend places at one offset and LLVM
        // places at another is the layout-versus-datalayout split reopening.
        assert_eq!(vector_size_align(&ElementType::F32, 4), Some((16, 16)));
        assert_eq!(vector_size_align(&ElementType::F64, 2), Some((16, 16)));
        assert_eq!(vector_size_align(&ElementType::I8, 16), Some((16, 16)));
        assert_eq!(vector_size_align(&ElementType::F16, 4), Some((8, 8)));
        // Sub-byte lanes pack densely: 8 * 4 bits is 4 bytes, not 8 padded ones. This is the
        // one place a vector disagrees with `scalar_size_align`, which pads `I4` to a byte.
        assert_eq!(vector_size_align(&ElementType::I4, 8), Some((4, 4)));
        // A generic element has no width, and a zero-lane vector is not a type.
        assert_eq!(vector_size_align(&ElementType::Generic(sym("T")), 4), None);
        assert_eq!(vector_size_align(&ElementType::F32, 0), None);
    }

    #[test]
    fn align_up_rounds_to_power_of_two() {
        assert_eq!(align_up(0, 4), 0);
        assert_eq!(align_up(1, 4), 4);
        assert_eq!(align_up(4, 4), 4);
        assert_eq!(align_up(5, 8), 8);
        assert_eq!(align_up(9, 1), 9);
    }

    #[test]
    fn scalar_sizes_match_codegen() {
        assert_eq!(scalar_size_align(&ElementType::Bool), Some((1, 1)));
        assert_eq!(scalar_size_align(&ElementType::I8), Some((1, 1)));
        assert_eq!(scalar_size_align(&ElementType::F16), Some((2, 2)));
        assert_eq!(scalar_size_align(&ElementType::I32), Some((4, 4)));
        assert_eq!(scalar_size_align(&ElementType::F32), Some((4, 4)));
        assert_eq!(scalar_size_align(&ElementType::I64), Some((8, 8)));
        assert_eq!(scalar_size_align(&ElementType::F64), Some((8, 8)));
        assert_eq!(scalar_size_align(&ElementType::I128), Some((16, 16)));
        assert_eq!(scalar_size_align(&ElementType::U256), Some((32, 16)));
        // A generic type variable has no concrete layout.
        assert_eq!(scalar_size_align(&ElementType::Generic(sym("T"))), None);
    }

    #[test]
    fn width_tables_derive_from_one_source() {
        // Invariant: `element_bits` (dense) and `scalar_size_align` (padded bytes) both derive
        // from `ElementType::bits`, so they can never drift again. In particular the sub-byte case that
        // used to be maintained independently: I4 is 4 dense bits but occupies a padded byte.
        for et in [
            ElementType::Bool,
            ElementType::I4,
            ElementType::U4,
            ElementType::I8,
            ElementType::F8E4M3,
            ElementType::F8E5M2,
            ElementType::F4E2M1,
            ElementType::F8E8M0,
            ElementType::F16,
            ElementType::BF16,
            ElementType::F32,
            ElementType::I64,
            ElementType::I128,
        ] {
            let bits = et.bits().unwrap() as usize;
            assert_eq!(
                crate::hir::memory::element_bits(&et),
                Some(bits as u64),
                "element_bits must equal bits() for {et:?}"
            );
            assert_eq!(
                scalar_size_align(&et),
                Some((bits.div_ceil(8), bits.div_ceil(8))),
                "scalar_size_align must be ceil(bits/8) for {et:?}"
            );
        }
        assert_eq!(ElementType::I4.bits(), Some(4));
        assert_eq!(scalar_size_align(&ElementType::I4), Some((1, 1)));
        assert_eq!(crate::hir::memory::element_bits(&ElementType::I4), Some(4));
    }

    #[test]
    fn struct_layout_pads_and_aligns() {
        // struct S { a: i8, b: i32, c: i8 }
        //   a @ 0 (1B), 3B pad, b @ 4 (4B), c @ 8 (1B) -> size rounded to align 4 = 12.
        let s = strukt(
            "S",
            vec![
                ("a", scalar(ElementType::I8)),
                ("b", scalar(ElementType::I32)),
                ("c", scalar(ElementType::I8)),
            ],
        );
        let mut structs = FxHashMap::default();
        structs.insert(gid(1), &s);
        let mut lc = LayoutComputer::new(structs, FxHashMap::default());
        let l = lc.layout_of(gid(1)).unwrap();
        assert_eq!(l.align, 4);
        assert_eq!(l.size, 12);
        assert_eq!(l.fields[0].offset, 0);
        assert_eq!(l.fields[1].offset, 4);
        assert_eq!(l.fields[2].offset, 8);
        assert_eq!(l.fields[2].size, 1);
    }

    #[rstest::rstest]
    fn generic_fields_resolve_attached_ids_before_names(#[values(false, true)] reverse: bool) {
        let mut first = strukt("Shared", vec![("value", Type::Generic("T".into(), None))]);
        first.generics.push(crate::syntax::GenericParam::Type {
            name: "T".into(),
            bounds: vec![],
        });
        let mut second = first.clone();
        second
            .fields
            .push(("tail".into(), scalar(ElementType::I64)));
        let entries = if reverse {
            vec![(gid(2), &second), (gid(1), &first)]
        } else {
            vec![(gid(1), &first), (gid(2), &second)]
        };
        let mut computer = LayoutComputer::new(entries.into_iter().collect(), FxHashMap::default());
        let instance = |name: &str, id| {
            Type::GenericInstance(
                Box::new(Type::Struct(name.into(), id)),
                vec![scalar(ElementType::I32)],
            )
        };
        assert!(
            computer.field_info(&instance("Shared", None)).is_none(),
            "ambiguous generic bases must decline"
        );
        assert!(
            computer
                .field_info(&instance("Shared", Some(gid(99))))
                .is_none(),
            "unknown attached generic bases must decline"
        );
        let first = computer
            .field_info(&instance("Alias", Some(gid(1))))
            .unwrap();
        let second = computer
            .field_info(&instance("Shared", Some(gid(2))))
            .unwrap();
        assert_eq!(
            (first.0, first.1, second.0, second.1),
            (4, 4, 16, 8),
            "attached generic declarations must supply their own fields"
        );
    }

    #[test]
    fn nested_struct_layout() {
        // Inner { x: i32, y: i32 } -> size 8, align 4.
        // Outer { flag: i8, inner: Inner } -> flag @ 0, inner @ 4 (aligned) -> size 12.
        let inner = strukt(
            "Inner",
            vec![
                ("x", scalar(ElementType::I32)),
                ("y", scalar(ElementType::I32)),
            ],
        );
        let outer = strukt(
            "Outer",
            vec![
                ("flag", scalar(ElementType::I8)),
                ("inner", Type::Struct(sym("Inner"), Some(gid(1)))),
            ],
        );
        let mut structs = FxHashMap::default();
        structs.insert(gid(1), &inner);
        structs.insert(gid(2), &outer);
        let mut lc = LayoutComputer::new(structs, FxHashMap::default());
        let li = lc.layout_of(gid(1)).unwrap();
        assert_eq!((li.size, li.align), (8, 4));
        let lo = lc.layout_of(gid(2)).unwrap();
        assert_eq!((lo.size, lo.align), (12, 4));
        assert_eq!(lo.fields[1].offset, 4);
        assert_eq!(lo.fields[1].size, 8);
    }

    #[test]
    fn pointer_field_is_word_sized() {
        let s = strukt(
            "P",
            vec![(
                "p",
                Type::Pointer(Box::new(scalar(ElementType::I32)), None, false),
            )],
        );
        let mut structs = FxHashMap::default();
        structs.insert(gid(1), &s);
        let mut lc = LayoutComputer::new(structs, FxHashMap::default());
        let l = lc.layout_of(gid(1)).unwrap();
        assert_eq!((l.size, l.align), (8, 8));
    }

    #[test]
    fn c_like_enum_is_i32() {
        let e = EnumDecl {
            name: sym("Color"),
            generics: Vec::new(),
            variants: vec![
                (sym("Red"), None),
                (sym("Green"), None),
                (sym("Blue"), None),
            ],
            visibility: crate::gid::Visibility::Public,
            place: Default::default(),
            doc_comment: None,
        };
        let mut enums = FxHashMap::default();
        enums.insert(gid(1), &e);
        let mut lc = LayoutComputer::new(FxHashMap::default(), enums);
        let l = lc.layout_of(gid(1)).unwrap();
        assert_eq!((l.size, l.align), (4, 4));
        assert!(l.fields.is_empty());
    }

    #[test]
    fn payload_enum_is_incomputable_for_now() {
        // Tagged-union layout is deferred (must match codegen exactly).
        let e = EnumDecl {
            name: sym("Opt"),
            generics: Vec::new(),
            variants: vec![
                (sym("None"), None),
                (sym("Some"), Some(vec![scalar(ElementType::I32)])),
            ],
            visibility: crate::gid::Visibility::Public,
            place: Default::default(),
            doc_comment: None,
        };
        let mut enums = FxHashMap::default();
        enums.insert(gid(1), &e);
        let mut lc = LayoutComputer::new(FxHashMap::default(), enums);
        assert_eq!(lc.layout_of(gid(1)), None);
    }

    #[test]
    fn generic_field_makes_struct_incomputable() {
        let s = strukt("G", vec![("v", scalar(ElementType::Generic(sym("T"))))]);
        let mut structs = FxHashMap::default();
        structs.insert(gid(1), &s);
        let mut lc = LayoutComputer::new(structs, FxHashMap::default());
        assert_eq!(lc.layout_of(gid(1)), None);
    }

    #[test]
    fn by_value_cycle_is_incomputable() {
        // struct L { next: L } is infinite-sized: no layout (the registry reports the cycle).
        let l = strukt("L", vec![("next", Type::Struct(sym("L"), Some(gid(1))))]);
        let mut structs = FxHashMap::default();
        structs.insert(gid(1), &l);
        let mut lc = LayoutComputer::new(structs, FxHashMap::default());
        assert_eq!(lc.layout_of(gid(1)), None);
    }

    #[test]
    fn pointer_breaks_the_cycle() {
        // struct L { next: *L } is finite: the pointer is word-sized, no recursion into L.
        let l = strukt(
            "L",
            vec![(
                "next",
                Type::Pointer(Box::new(Type::Struct(sym("L"), Some(gid(1)))), None, false),
            )],
        );
        let mut structs = FxHashMap::default();
        structs.insert(gid(1), &l);
        let mut lc = LayoutComputer::new(structs, FxHashMap::default());
        let computed = lc.layout_of(gid(1)).unwrap();
        assert_eq!((computed.size, computed.align), (8, 8));
    }
}
