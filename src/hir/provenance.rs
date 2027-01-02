//===- provenance.rs - Vx Compiler -----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Return-provenance summary: for each function whose result can hold a reference, where the
// result may point, by parameter. It is computed from the syntax of each body before the checker
// checks any body, so the parallel checker only reads it. A call uses it to decide which argument
// borrows the result keeps, and whose held borrows the result holds too. A case the walk cannot
// follow gives `AnyParam`, which keeps every argument.
//
// The path of a returned reference decides the answer:
// - through a shared reference field, the result points where the field points: what the
//   argument holds. `VecIter::next` returns `&(*self.vec).data[i]`, so an item holds the borrow
//   of the vector that the iterator holds, and not the iterator.
// - through a `&mut` field, the result keeps the argument itself.
// - through a raw pointer field, the result points into the struct that holds the field.
//
//===----------------------------------------------------------------------===//
use crate::hir::places::{SummaryEnd, SummaryStep};
use crate::symbol::Symbol;
use crate::syntax::{
    ElementType, EnumDecl, Expr, Function, FunctionCallExpr, GenericParam, ImplBlock, Pattern,
    Statement, StructDecl, Type,
};
use std::collections::{HashMap, HashSet};

/// Where a function's result may point, by parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnProvenance {
    /// The result holds no reference.
    NotAReference,
    /// The result points into what the parameters in `into` point at, or where a reference that
    /// the parameters in `held` hold points. Bit `i` is parameter `i`, for up to 32 parameters.
    FromParams { into: u32, held: u32 },
    /// The result may point anywhere any parameter reaches. The answer for each case the walk
    /// cannot follow: a method call, recursion, more than 32 parameters, or a missing summary.
    AnyParam,
    /// The result points into the function's own variables, which is an `E4005` in the
    /// function. A caller treats it as `AnyParam`.
    Local,
}

fn has(bits: u32, slot: usize) -> bool {
    slot < 32 && bits & (1u32 << slot) != 0
}

/// What a call's result keeps of one argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArgFlow {
    /// The result may point where the argument points.
    Into,
    /// The result may point only where a reference that the argument holds points.
    HeldOnly,
    /// The result keeps nothing of the argument.
    NotInResult,
}

impl ReturnProvenance {
    /// What the result keeps of the argument at `slot`. Only a `FromParams` summary can say
    /// less than `Into`.
    pub(crate) fn flow_of(&self, slot: usize) -> ArgFlow {
        match self {
            ReturnProvenance::FromParams { .. } if self.includes(slot) => ArgFlow::Into,
            ReturnProvenance::FromParams { .. } if self.holds(slot) => ArgFlow::HeldOnly,
            ReturnProvenance::FromParams { .. } => ArgFlow::NotInResult,
            _ => ArgFlow::Into,
        }
    }

    /// The summary that the inline code of [`encode_return_provenance`] stands for. A code has
    /// no `held` set, so a named parameter is in `into`.
    pub(crate) fn from_inline_code(code: u8) -> ReturnProvenance {
        match code {
            0 => ReturnProvenance::NotAReference,
            1..=4 => ReturnProvenance::FromParams {
                into: 1 << (code - 1),
                held: 0,
            },
            _ => ReturnProvenance::AnyParam,
        }
    }

    /// Does a call whose result is kept keep the borrow that the argument at `slot` makes?
    pub fn includes(&self, slot: usize) -> bool {
        match self {
            ReturnProvenance::NotAReference => false,
            ReturnProvenance::FromParams { into, .. } => has(*into, slot),
            ReturnProvenance::AnyParam | ReturnProvenance::Local => true,
        }
    }

    /// Can the result point where a reference that the argument at `slot` holds points? Then the
    /// result holds each borrow that the argument holds.
    pub fn holds(&self, slot: usize) -> bool {
        match self {
            ReturnProvenance::NotAReference => false,
            ReturnProvenance::FromParams { into, held } => has(*into | *held, slot),
            ReturnProvenance::AnyParam | ReturnProvenance::Local => true,
        }
    }
}

/// Pack a return-provenance summary into the 3-bit slot-0 code used by the inline `TypeId` encoding
/// (#265; see [`crate::gid::TypeId::set_return_provenance`]). The inline field can name a single
/// parameter (`1..=4`) or fall back to the conservative top (`7`); a *multi-parameter* union, a
/// slot `>= 4` or a `held` set does not fit the fixed width and encodes as top. It therefore always
/// yields a **conservative refinement** of the summary — for every parameter the summary flags as
/// an alias source, the packed code flags it too — so an over-budget signature degrades gracefully
/// to today's all-arguments behaviour rather than becoming unsound. `NotAReference` (no reference
/// returned) encodes as `0`; `Local` matches the summary's conservative-top reading (it is an
/// `E4005` in the callee, so a caller never actually sees the reference, but the encoding must not
/// read narrower than [`ReturnProvenance::includes`]). A code has no `held` set, so a call reads
/// [`inline_prov_includes`] for both questions.
pub fn encode_return_provenance(prov: &ReturnProvenance) -> u8 {
    match prov {
        ReturnProvenance::NotAReference | ReturnProvenance::FromParams { into: 0, held: 0 } => 0,
        ReturnProvenance::FromParams { into, held: 0 }
            if into.count_ones() == 1 && into.trailing_zeros() < 4 =>
        {
            (into.trailing_zeros() + 1) as u8
        }
        _ => 7,
    }
}

/// Does the packed slot-0 code `prov` (see [`encode_return_provenance`]) treat parameter `slot` as a
/// possible alias source? The packed-form mirror of [`ReturnProvenance::includes`]: `0` excludes all,
/// `7` (and the reserved `5`/`6`) includes all, `1..=4` includes exactly parameter slot `0..=3`.
pub fn inline_prov_includes(prov: u8, slot: usize) -> bool {
    match prov {
        0 => false,
        1..=4 => slot == (prov as usize - 1),
        _ => true, // 7 = conservative top; 5/6 are reserved and treated conservatively.
    }
}

/// A place that a borrow clause names, such as `self.elements[from..to]`: a reference parameter,
/// then fields and ranges. An end of a range is a number, or an integer parameter plus a number.
/// Each call puts its arguments in place of those parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaceSummary {
    /// The position of the reference parameter among the parameters.
    pub param: usize,
    pub steps: Vec<SummaryStep>,
}

impl PlaceSummary {
    /// Read `e`, a place in a clause of `f`. The message says why `e` is not such a place. The
    /// reader of the clause must check the fields: a field that holds a reference leads out of
    /// the memory of the parameter.
    pub fn of_clause(f: &Function, e: &Expr) -> Result<Self, String> {
        let mut steps = Vec::new();
        let param = Self::read(f, e, &mut steps)?;
        Ok(Self { param, steps })
    }

    fn read(f: &Function, e: &Expr, steps: &mut Vec<SummaryStep>) -> Result<usize, String> {
        let param = |name: &Symbol| f.params.iter().position(|(n, _)| n == name);
        match e {
            Expr::Identifier(id) => match param(&id.name) {
                Some(slot) if matches!(f.params[slot].1, Type::Borrow { .. }) => Ok(slot),
                Some(slot) => Err(format!(
                    "a place in a clause starts at a reference parameter, but `{}` is `{}`",
                    id.name, f.params[slot].1
                )),
                None => Err(format!("`{}` is not a parameter of `{}`", id.name, f.name)),
            },
            Expr::Dereference(d) if matches!(&*d.expr, Expr::Identifier(_)) => {
                Self::read(f, &d.expr, steps)
            }
            Expr::MemberAccess(m) => {
                let slot = Self::read(f, &m.base, steps)?;
                steps.push(SummaryStep::Field(m.member.clone()));
                Ok(slot)
            }
            Expr::IndexAccess(ix) => {
                let slot = Self::read(f, &ix.base, steps)?;
                let Expr::Range(r) = &*ix.index else {
                    return Err("an index in a place of a clause must be a range, such as \
                         `self.elements[from..to]`"
                        .into());
                };
                steps.push(SummaryStep::Rows {
                    start: Self::end(f, &r.start)?,
                    end: Self::end(f, &r.end)?,
                });
                Ok(slot)
            }
            _ => Err(
                "a place in a clause is a parameter, then fields and ranges, such as \
                      `self.elements[from..to]`"
                    .into(),
            ),
        }
    }

    /// An end of a range: a number, or an integer parameter plus or minus a number.
    fn end(f: &Function, e: &Expr) -> Result<SummaryEnd, String> {
        let number = |e: &Expr| match e {
            Expr::Number(n) => n.value.parse::<i128>().ok(),
            _ => None,
        };
        let param = |e: &Expr| {
            match e {
            Expr::Identifier(id) => f.params.iter().position(|(n, ty)| {
                *n == id.name
                    && matches!(ty, Type::Scalar(s) if s.int_bits().is_some() && *s != ElementType::Bool)
            }),
            _ => None,
        }
        };
        let read = || match e {
            Expr::BinaryOp(b) if b.op == crate::syntax::BinaryOp::Add => {
                match (param(&b.lhs), number(&b.rhs)) {
                    (Some(slot), Some(offset)) => Some((slot, offset)),
                    _ => Some((param(&b.rhs)?, number(&b.lhs)?)),
                }
            }
            Expr::BinaryOp(b) if b.op == crate::syntax::BinaryOp::Sub => {
                Some((param(&b.lhs)?, number(&b.rhs)?.checked_neg()?))
            }
            e => Some((param(e)?, 0)),
        };
        if let Some(n) = number(e) {
            return Ok(SummaryEnd::Number(n));
        }
        match read() {
            Some((slot, offset)) => Ok(SummaryEnd::Param { slot, offset }),
            None => Err(format!(
                "an end of a range in a clause must be a number, or an integer parameter plus \
                 or minus a number, but it is `{}`",
                crate::hir::prover::to_source(e).unwrap_or_default()
            )),
        }
    }

    /// The path that a call with the arguments `args` borrows: `arg_path`, the path of the
    /// argument for [`Self::param`], then the steps with the arguments in place of the
    /// parameters.
    pub fn path_at_call<T: AsRef<str> + From<String> + Clone>(
        &self,
        arg_path: &[T],
        args: &[Expr],
    ) -> Vec<T> {
        let mut path = arg_path.to_vec();
        for step in &self.steps {
            crate::hir::places::push_summary_step(&mut path, step, args);
        }
        path
    }
}

fn type_is_ref(ty: &Type) -> bool {
    matches!(ty, Type::Borrow { .. } | Type::Pointer(..) | Type::Ref(..))
}

/// Whether a value of `ty` holds no reference: a number, a tensor or a function pointer.
fn holds_nothing(ty: &Type) -> bool {
    match ty {
        Type::Scalar(e) => !matches!(e, ElementType::Generic(_)),
        Type::Tensor(..) | Type::Simd(..) | Type::Function(..) => true,
        _ => false,
    }
}

/// Whether the walk looks at a function that returns `ty`.
pub(crate) fn can_hold_reference(ty: &Type) -> bool {
    match ty {
        Type::Scalar(e) => matches!(e, ElementType::Generic(_)),
        Type::Borrow { .. }
        | Type::Pointer(..)
        | Type::Ref(..)
        | Type::Struct(..)
        | Type::Enum(..)
        | Type::GenericInstance(..)
        | Type::Generic(..) => true,
        _ => false,
    }
}

/// What a reference or raw pointer of type `ty` points at.
fn pointee(ty: &Type) -> Option<&Type> {
    match ty {
        Type::Borrow { inner, .. } | Type::Pointer(inner, _, _) | Type::Ref(inner, _) => {
            Some(inner)
        }
        _ => None,
    }
}

/// The struct and enum declarations that the walk reads.
#[derive(Default)]
pub struct Decls<'d> {
    structs: HashMap<&'d str, &'d StructDecl>,
    enums: HashMap<&'d str, &'d EnumDecl>,
    /// The types that have a `Drop` impl, by name.
    with_drop: HashSet<&'d str>,
}

impl<'d> Decls<'d> {
    pub fn new(
        structs: impl IntoIterator<Item = &'d StructDecl>,
        enums: impl IntoIterator<Item = &'d EnumDecl>,
    ) -> Self {
        Decls {
            structs: structs.into_iter().map(|s| (s.name.as_ref(), s)).collect(),
            enums: enums.into_iter().map(|e| (e.name.as_ref(), e)).collect(),
            with_drop: HashSet::new(),
        }
    }

    /// The same declarations, with the `Drop` impls `drops`.
    pub fn with_drop_impls(mut self, drops: impl IntoIterator<Item = &'d ImplBlock>) -> Self {
        self.with_drop = drops
            .into_iter()
            .filter_map(|ib| Self::type_name(&ib.target_type))
            .map(|name| name.rsplit("::").next().unwrap_or(name))
            .collect();
        self
    }

    /// The declaration named `name`, also when it is written `Vec<T>` or `std::vec::Vec`.
    fn lookup<V: Copy>(map: &HashMap<&'d str, V>, name: &str) -> Option<V> {
        let name = name.split('<').next().unwrap_or(name);
        map.get(name)
            .or_else(|| map.get(name.rsplit("::").next()?))
            .copied()
    }

    fn type_name(ty: &Type) -> Option<&str> {
        match ty {
            Type::Struct(name, _) | Type::Enum(name, _) => Some(name.as_ref()),
            Type::GenericInstance(base, _) => Self::type_name(base),
            _ => None,
        }
    }

    /// The type of field `field` of the struct type `ty`, with the type arguments of `ty` in
    /// place.
    pub(crate) fn field_type(&self, ty: &Type, field: &str) -> Option<Type> {
        let decl = Self::lookup(&self.structs, Self::type_name(ty)?)?;
        let (_, declared) = decl
            .fields
            .iter()
            .find(|(name, _)| name.as_ref() == field)?;
        Some(declared.substitute(&Self::type_arguments(ty, &decl.generics)))
    }

    /// The type argument that `ty` gives to each type parameter in `generics`.
    fn type_arguments(ty: &Type, generics: &[GenericParam]) -> HashMap<Symbol, Type> {
        let args: &[Type] = match ty {
            Type::GenericInstance(_, args) => args,
            _ => &[],
        };
        generics
            .iter()
            .zip(args)
            .filter_map(|(g, a)| match g {
                GenericParam::Type { name, .. } => Some((name.clone(), a.clone())),
                _ => None,
            })
            .collect()
    }

    /// Whether the drop of a value of type `ty` can free memory: the type or a part of it has a
    /// `Drop` impl or is a tensor. A type that the walk cannot look into, such as a type
    /// parameter, counts as one with a drop.
    pub(crate) fn has_drop(&self, ty: &Type, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        match ty {
            Type::Scalar(e) => matches!(e, ElementType::Generic(_)),
            Type::Pointer(..)
            | Type::Borrow { .. }
            | Type::Ref(..)
            | Type::Function(..)
            | Type::Simd(..)
            | Type::Const(_) => false,
            Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => self.has_drop(inner, depth + 1),
            Type::Struct(name, _) if name.as_ref() == "void" => false,
            Type::Struct(..) | Type::Enum(..) | Type::GenericInstance(..) => {
                let name = Self::type_name(ty).map(|n| n.split('<').next().unwrap_or(n));
                name.is_none_or(|n| self.with_drop.contains(n.rsplit("::").next().unwrap_or(n)))
                    || self
                        .parts(ty)
                        .is_none_or(|parts| parts.iter().any(|t| self.has_drop(t, depth + 1)))
            }
            _ => true,
        }
    }

    /// Whether a value of type `ty` reaches memory. A tensor, a reference or a pointer always
    /// does; a struct does when a field of it does. A type the walk cannot look into, such as a
    /// type parameter or an unknown name, counts as one that reaches memory.
    pub(crate) fn reaches_memory(&self, ty: &Type, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        match ty {
            Type::Tensor(..)
            | Type::Borrow { .. }
            | Type::Pointer(..)
            | Type::Ref(..)
            | Type::Pinned(..)
            | Type::Function(..)
            | Type::Closure(..) => true,
            Type::Scalar(e) => matches!(e, ElementType::Generic(_)),
            Type::Verified(inner) => self.reaches_memory(inner, depth + 1),
            Type::Struct(name, _) if name.as_ref() == "void" => false,
            Type::Struct(..) | Type::Enum(..) | Type::GenericInstance(..) => self
                .parts(ty)
                .is_none_or(|parts| parts.iter().any(|t| self.reaches_memory(t, depth + 1))),
            _ => true,
        }
    }

    /// Whether a value of type `ty` can free memory when the program gives it to a call: it
    /// holds a raw pointer or a type with a drop, at any depth, through fields, references and
    /// pointers.
    pub(crate) fn can_free_through(&self, ty: &Type, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        match ty {
            Type::Pointer(..) => true,
            Type::Borrow { inner, .. } | Type::Ref(inner, _) => {
                self.can_free_through(inner, depth + 1)
            }
            Type::Struct(name, _) if name.as_ref() == "void" => false,
            Type::Struct(..) | Type::Enum(..) | Type::GenericInstance(..) => {
                self.has_drop(ty, depth)
                    || self.parts(ty).is_none_or(|parts| {
                        parts.iter().any(|t| self.can_free_through(t, depth + 1))
                    })
            }
            _ => self.has_drop(ty, depth),
        }
    }

    /// Whether a value of type `ty` can hold a reference, at any depth of its fields, enum
    /// payloads and raw pointers. A type that the walk cannot look into, such as a type
    /// parameter, counts as one that can. An unknown type comes from an earlier error, and
    /// counts as one that cannot. `seen` holds the types that the walk is in, so a recursive
    /// type ends.
    pub(crate) fn can_hold_a_borrow(&self, ty: &Type, seen: &mut Vec<Type>) -> bool {
        self.can_hold_a_borrow_in(ty, seen, Self::parts)
    }

    /// `can_hold_a_borrow`, where `parts` gives the types of the parts of a type.
    fn can_hold_a_borrow_in(
        &self,
        ty: &Type,
        seen: &mut Vec<Type>,
        parts: fn(&Self, &Type) -> Option<Vec<Type>>,
    ) -> bool {
        if holds_nothing(ty) || seen.contains(ty) {
            return false;
        }
        if seen.len() > 8 {
            return true;
        }
        match ty {
            Type::Pointer(inner, ..)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => self.can_hold_a_borrow_in(inner, seen, parts),
            Type::Struct(name, _) if name.as_ref() == "void" => false,
            Type::Struct(..) | Type::Enum(..) | Type::GenericInstance(..) => {
                seen.push(ty.clone());
                let can = parts(self, ty).is_none_or(|types| {
                    (types.iter()).any(|t| self.can_hold_a_borrow_in(t, seen, parts))
                });
                seen.pop();
                can
            }
            Type::Module(..) | Type::Const(_) | Type::Unknown => false,
            _ => true,
        }
    }

    /// Whether `ty` names a declared struct or enum. Any other name may be a type parameter.
    fn is_declared(&self, ty: &Type) -> bool {
        Self::type_name(ty).is_some_and(|name| {
            Self::lookup(&self.structs, name).is_some() || Self::lookup(&self.enums, name).is_some()
        })
    }

    /// Whether the call `name(..)` makes an enum value, as `Option::Some(r)` does.
    fn is_variant(&self, name: &str) -> bool {
        let Some((head, variant)) = name.rsplit_once("::") else {
            return false;
        };
        Self::lookup(&self.enums, head)
            .is_some_and(|e| e.variants.iter().any(|(v, _)| v.as_ref() == variant))
    }

    /// The types of the parts of a value of type `ty`: the fields of a declared struct, or the
    /// payloads of a declared enum, with the type arguments of `ty` in place. `None` for a type
    /// that the walk cannot look into, such as a type parameter.
    fn parts(&self, ty: &Type) -> Option<Vec<Type>> {
        let name = Self::type_name(ty)?;
        let (generics, types): (&[GenericParam], Vec<&Type>) =
            if let Some(s) = Self::lookup(&self.structs, name) {
                (&s.generics, s.fields.iter().map(|(_, t)| t).collect())
            } else {
                let e = Self::lookup(&self.enums, name)?;
                let payloads = e.variants.iter().flat_map(|(_, p)| p.iter().flatten());
                (&e.generics, payloads.collect())
            };
        let mapping = Self::type_arguments(ty, generics);
        Some(types.into_iter().map(|t| t.substitute(&mapping)).collect())
    }

    /// The parts of `ty`, where a `PhantomData<T>` has a `T`. A handle such as `Arc<T>` reaches its
    /// value through a raw pointer, and only its `PhantomData` field tells which type that is.
    fn parts_with_phantom(&self, ty: &Type) -> Option<Vec<Type>> {
        match ty {
            Type::GenericInstance(_, args)
                if Self::type_name(ty).and_then(|n| n.rsplit("::").next())
                    == Some("PhantomData") =>
            {
                Some(args.clone())
            }
            _ => self.parts(ty),
        }
    }

    /// Whether a call given a value of type `ty` can store a reference where the value points:
    /// through a `&mut` or a raw pointer to memory that can hold one, at any depth of the value.
    /// A `&` gives no write, unless what it points at holds a `SharedCell`.
    pub(crate) fn can_store_through(&self, ty: &Type, depth: usize) -> bool {
        if holds_nothing(ty) {
            return false;
        }
        if depth > 8 {
            return true;
        }
        match ty {
            Type::Borrow {
                is_mut: false,
                inner,
                ..
            } => self.holds_shared_cell(inner, depth + 1),
            Type::Borrow { inner, .. } | Type::Pointer(inner, ..) | Type::Ref(inner, _) => {
                !holds_nothing(inner)
            }
            _ => self
                .parts_with_phantom(ty)
                .is_none_or(|parts| parts.iter().any(|t| self.can_store_through(t, depth + 1))),
        }
    }

    /// Whether a value of type `ty` holds a `SharedCell<U>` where a `U` can hold a reference, so
    /// that code can store one behind a `&`. A `SharedCell` is Rust's `UnsafeCell`.
    fn holds_shared_cell(&self, ty: &Type, depth: usize) -> bool {
        if holds_nothing(ty) {
            return false;
        }
        if depth > 8 {
            return true;
        }
        match ty {
            Type::Borrow { inner, .. } | Type::Pointer(inner, ..) | Type::Ref(inner, _) => {
                self.holds_shared_cell(inner, depth + 1)
            }
            _ if Self::type_name(ty).and_then(|n| n.rsplit("::").next()) == Some("SharedCell") => {
                let Type::GenericInstance(_, args) = ty else {
                    return true;
                };
                (args.iter()).any(|t| {
                    self.can_hold_a_borrow_in(t, &mut Vec::new(), Self::parts_with_phantom)
                })
            }
            _ => self
                .parts_with_phantom(ty)
                .is_none_or(|parts| parts.iter().any(|t| self.holds_shared_cell(t, depth + 1))),
        }
    }
}

/// Where a value may point, by parameter. For a value that holds references, where they may
/// point.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Prov {
    /// Into what these reference parameters point at.
    into: u32,
    /// Where a reference that these parameters hold points.
    held: u32,
    /// Into this function's own variables.
    local: bool,
    /// Anywhere: the walk cannot follow it.
    any: bool,
}

impl Prov {
    const NONE: Prov = Prov {
        into: 0,
        held: 0,
        local: false,
        any: false,
    };
    const ANY: Prov = Prov {
        any: true,
        ..Prov::NONE
    };
    const LOCAL: Prov = Prov {
        local: true,
        ..Prov::NONE
    };

    fn into(slot: usize) -> Prov {
        Prov {
            into: 1 << slot,
            ..Prov::NONE
        }
    }

    fn held(slot: usize) -> Prov {
        Prov {
            held: 1 << slot,
            ..Prov::NONE
        }
    }

    fn join(self, other: Prov) -> Prov {
        Prov {
            into: self.into | other.into,
            held: self.held | other.held,
            local: self.local || other.local,
            any: self.any || other.any,
        }
    }

    /// Where a reference stored in the memory that `self` points at points.
    fn deeper(self) -> Prov {
        Prov {
            into: 0,
            held: self.into | self.held,
            local: false,
            any: self.any || self.local,
        }
    }
}

/// A place: where its memory is, and where a reference stored in it points.
#[derive(Clone)]
struct Place {
    at: Prov,
    holds: Prov,
    /// The variable whose own memory holds the place, if no pointer is on the way to it.
    owner: Option<VarKey>,
    /// The place is the whole variable `owner`.
    whole: bool,
}

impl Place {
    /// The place that a pointer to `v` points at.
    fn pointed_at(v: Prov) -> Place {
        Place {
            at: v,
            holds: v.deeper(),
            owner: None,
            whole: false,
        }
    }
}

struct ProvWalk<'a> {
    /// Each variable, parameters too: where its value may point, joined over every value it is
    /// given, and its type when the walk knows it.
    vars: HashMap<VarKey, (Prov, Option<Type>)>,
    /// The variables whose address the body takes. A call may change them through it.
    borrowed: HashSet<VarKey>,
    /// Where each returned value may point, joined.
    returned: Prov,
    saw_return: bool,
    /// The body stores a value that may hold a reference through a pointer, or gives one to a
    /// call. Memory that a parameter reaches may then hold anything.
    stores: bool,
    /// Where each value that the body stores where the walk does not follow it may point, joined.
    stored: Prov,
    /// The body has something the walk does not read, such as a macro that was not expanded.
    unknown: bool,
    /// What the walk knows grew in this pass, so it walks again.
    changed: bool,
    decls: &'a Decls<'a>,
    /// The summaries known so far for the functions this body calls.
    callee: &'a dyn Fn(&str) -> Option<ReturnProvenance>,
    /// The parameters of a called function that it says `!keeps` for, as bits.
    not_kept: &'a dyn Fn(&str) -> u32,
}

/// The variable at the root of `x`, `x.f` and `x[i]`.
/// A variable of the walk: its name, and its local when the body is numbered. A use with no
/// local stands for each variable of its name.
type VarKey = (Symbol, Option<crate::syntax::LocalId>);

fn key_of(id: &crate::syntax::IdentifierExpr) -> VarKey {
    (id.name.clone(), id.local)
}

fn root_var(e: &Expr) -> Option<VarKey> {
    match e {
        Expr::Identifier(id) => Some(key_of(id)),
        Expr::MemberAccess(m) => root_var(&m.base),
        Expr::IndexAccess(ix) => root_var(&ix.base),
        _ => None,
    }
}

impl<'a> ProvWalk<'a> {
    fn new(
        func: &Function,
        decls: &'a Decls<'a>,
        callee: &'a dyn Fn(&str) -> Option<ReturnProvenance>,
        not_kept: &'a dyn Fn(&str) -> u32,
    ) -> Self {
        let mut walk = ProvWalk {
            vars: HashMap::new(),
            borrowed: HashSet::new(),
            returned: Prov::NONE,
            saw_return: false,
            stores: false,
            stored: Prov::NONE,
            unknown: false,
            changed: false,
            decls,
            callee,
            not_kept,
        };
        for (slot, (name, ty)) in func.params.iter().enumerate() {
            let v = walk.param_value(slot, ty);
            let key = (name.clone(), func.param_local(slot));
            walk.vars.insert(key, (v, Some(ty.clone())));
        }
        walk
    }

    /// What parameter `slot` of type `ty` points at, or what the references in it point at.
    fn param_value(&self, slot: usize, ty: &Type) -> Prov {
        if type_is_ref(ty) {
            Prov::into(slot)
        } else if holds_nothing(ty) {
            Prov::NONE
        } else if self.decls.is_declared(ty) || matches!(ty, Type::Closure(..)) {
            Prov::held(slot)
        } else {
            // A type parameter may be a reference.
            Prov::into(slot).join(Prov::held(slot))
        }
    }

    /// Give the variable `key` the value `v` too. A write with no local may be to each variable
    /// of its name, so each of them gets `v`.
    fn assign(&mut self, key: VarKey, v: Prov, ty: Option<Type>) {
        if key.1.is_none() {
            let of_the_name: Vec<VarKey> = (self.vars.keys())
                .filter(|(name, local)| *name == key.0 && local.is_some())
                .cloned()
                .collect();
            for other in of_the_name {
                self.assign_one(other, v, None);
            }
        }
        self.assign_one(key, v, ty);
    }

    fn assign_one(&mut self, key: VarKey, v: Prov, ty: Option<Type>) {
        match self.vars.get_mut(&key) {
            Some(entry) => {
                if entry.0.join(v) != entry.0 {
                    entry.0 = entry.0.join(v);
                    self.changed = true;
                }
                if entry.1.is_none() && ty.is_some() {
                    entry.1 = ty;
                    self.changed = true;
                }
            }
            None => {
                self.vars.insert(key, (v, ty));
                self.changed = true;
            }
        }
    }

    /// The value of the variable `key`. A use with no local joins each variable of its name, and
    /// a variable with a local also gets what a write with no local gave its name.
    fn var(&self, key: &VarKey) -> Option<(Prov, Option<Type>)> {
        let may_be = |(name, local): &VarKey| {
            *name == key.0 && (key.1.is_none() || local.is_none() || *local == key.1)
        };
        let mut found = (self.vars.iter()).filter(|(k, _)| may_be(k));
        let (_, first) = found.next()?;
        let (v, ty) = found.fold(first.clone(), |(v, ty), (_, (w, t))| {
            (v.join(*w), ty.or(t.clone()))
        });
        // A call or a store through a pointer may have changed a variable whose address was taken.
        let borrowed = self.borrowed.iter().any(may_be);
        if self.stores && borrowed && !ty.as_ref().is_some_and(holds_nothing) {
            return Some((Prov::ANY, ty));
        }
        Some((v, ty))
    }

    /// `&mut x` takes the address of `x`. `&mut x.f` or `x.m()` takes the address of `x` too,
    /// except through a reference variable, where it takes the address of what `x` points at.
    fn note_borrowed(&mut self, e: &Expr, through_ref: bool) {
        let Some(root) = root_var(e) else {
            return;
        };
        let is_ref = through_ref
            && self
                .var(&root)
                .is_some_and(|(_, ty)| ty.as_ref().is_some_and(type_is_ref));
        if !is_ref && self.borrowed.insert(root) {
            self.changed = true;
        }
    }

    /// The body stores `v` where the walk does not follow it.
    fn store_somewhere(&mut self, v: Prov) {
        self.stored = self.stored.join(v);
        if v != Prov::NONE && !self.stores {
            self.stores = true;
            self.changed = true;
        }
    }

    fn note_return(&mut self, v: Prov) {
        self.returned = self.returned.join(v);
        self.saw_return = true;
    }

    /// The value read from `place`, which has type `ty`.
    fn read(&self, place: &Place, ty: Option<&Type>) -> Prov {
        let Some(ty) = ty else {
            return Prov::ANY;
        };
        if holds_nothing(ty) {
            return Prov::NONE;
        }
        let at = place.at;
        if at == Prov::LOCAL {
            // A variable knows where its value points. A raw pointer inside a local struct
            // points into memory that the walk does not follow.
            return match ty {
                Type::Pointer(..) | Type::Ref(..) if !place.whole => Prov::ANY,
                _ => place.holds,
            };
        }
        if at.local || at.any || self.stores {
            return Prov::ANY;
        }
        match ty {
            // A `&mut` read out of what a parameter reaches keeps that parameter, so that two
            // calls cannot give two `&mut` to one place.
            Type::Borrow { is_mut: true, .. } => Prov {
                into: at.into | at.held,
                ..Prov::NONE
            },
            // A raw pointer field points into memory that the struct holding it owns.
            Type::Pointer(..) => at,
            Type::Ref(..) => Prov::ANY,
            _ => place.holds,
        }
    }

    /// The place that the reference or raw pointer in `place` points at, for `p.f` and `p[i]`.
    /// Any other place is its own.
    fn through(&self, place: Place, ty: Type) -> (Place, Option<Type>) {
        match pointee(&ty) {
            Some(inner) => {
                let v = self.read(&place, Some(&ty));
                (Place::pointed_at(v), Some(inner.clone()))
            }
            None => (place, Some(ty)),
        }
    }

    /// The place that `e` names, with its type when the walk knows it.
    fn place(&mut self, e: &Expr) -> Option<(Place, Option<Type>)> {
        match e {
            Expr::Identifier(id) => {
                let (holds, ty) = self.var(&key_of(id))?;
                let place = Place {
                    at: Prov::LOCAL,
                    holds,
                    owner: Some(key_of(id)),
                    whole: true,
                };
                Some((place, ty))
            }
            Expr::Dereference(d) => {
                let (v, ty) = self.value(&d.expr);
                Some((Place::pointed_at(v), ty.as_ref().and_then(pointee).cloned()))
            }
            Expr::MemberAccess(m) => {
                let (base, ty) = self.place(&m.base)?;
                let (base, ty) = self.through(base, ty?);
                // A field is in the memory of its struct, whatever its type.
                let field = ty.and_then(|ty| self.decls.field_type(&ty, m.member.as_ref()));
                Some((
                    Place {
                        whole: false,
                        ..base
                    },
                    field,
                ))
            }
            Expr::IndexAccess(ix) => {
                self.value(&ix.index);
                let (base, ty) = self.place(&ix.base)?;
                match ty? {
                    // `p[i]` is the element `i` places after the one that `p` points at.
                    ptr @ Type::Pointer(..) => Some(self.through(base, ptr)),
                    ty => match self.through(base, ty) {
                        (base, Some(Type::Tensor(el, ..))) => Some((
                            Place {
                                whole: false,
                                ..base
                            },
                            Some(Type::Scalar(el)),
                        )),
                        _ => None,
                    },
                }
            }
            _ => {
                self.value(e);
                None
            }
        }
    }

    fn join_all<'e>(&mut self, es: impl IntoIterator<Item = &'e Expr>) -> Prov {
        es.into_iter()
            .fold(Prov::NONE, |acc, e| acc.join(self.value(e).0))
    }

    /// Where the value of `e` may point, with its type when the walk knows it. Each expression
    /// inside `e` is walked too, so that no `return` and no call is missed.
    fn value(&mut self, e: &Expr) -> (Prov, Option<Type>) {
        let bool_ty = Some(Type::Scalar(ElementType::Bool));
        match e {
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::SizeOf(_)
            | Expr::MemorySpace(_)
            | Expr::Topology(_)
            | Expr::TransferPredicate(_) => (Prov::NONE, None),
            Expr::Identifier(id) => match self.var(&key_of(id)) {
                Some(v) => v,
                None if matches!(id.name.as_ref(), "true" | "false") => (Prov::NONE, bool_ty),
                None => (Prov::ANY, None),
            },
            Expr::Borrow(b) => {
                // A `&x` cannot change `x`.
                if b.is_mut {
                    self.note_borrowed(&b.expr, !matches!(&*b.expr, Expr::Identifier(_)));
                }
                match self.place(&b.expr) {
                    Some((place, ty)) => (
                        place.at,
                        ty.map(|t| Type::Borrow {
                            inner: Box::new(t),
                            mem_space: None,
                            is_mut: b.is_mut,
                            region_id: 0,
                        }),
                    ),
                    None => (Prov::ANY, None),
                }
            }
            Expr::Dereference(_) | Expr::MemberAccess(_) | Expr::IndexAccess(_) => {
                match self.place(e) {
                    Some((place, ty)) => (self.read(&place, ty.as_ref()), ty),
                    None => (Prov::ANY, None),
                }
            }
            Expr::AsCast(c) => {
                let (v, _) = self.value(&c.expr);
                // An address made from a number may point anywhere.
                let made_from_number = type_is_ref(&c.target_ty) && v == Prov::NONE;
                let v = if made_from_number { Prov::ANY } else { v };
                (v, Some(c.target_ty.clone()))
            }
            Expr::StructInit(s) => {
                let v = self.join_all(s.fields.iter().map(|(_, f)| f));
                (v, Some(s.ty()))
            }
            Expr::EnumVariant(v) => (self.join_all(v.payload.iter().flatten()), None),
            Expr::Array(a) => (self.join_all(&a.elements), None),
            Expr::VecMacro(v) => (self.join_all(&v.elements), None),
            Expr::FunctionCall(fc) => (self.call(fc), None),
            Expr::MethodCall(m) => {
                self.note_borrowed(&m.base, true);
                let v = self.value(&m.base).0.join(self.join_all(&m.args));
                self.store_somewhere(v);
                (Prov::ANY, None)
            }
            Expr::IndirectCall(c) => {
                let v = self.value(&c.callee).0.join(self.join_all(&c.args));
                self.store_somewhere(v);
                (Prov::ANY, None)
            }
            Expr::Grad(g) => {
                let v = self.join_all(&g.args);
                self.store_somewhere(v);
                (Prov::ANY, None)
            }
            Expr::Vjp(v) => {
                let given = self.join_all(&v.args).join(self.value(&v.cotangent).0);
                self.store_somewhere(given);
                (Prov::ANY, None)
            }
            Expr::Jvp(j) => {
                let given = self.join_all(&j.args).join(self.value(&j.tangent).0);
                self.store_somewhere(given);
                (Prov::ANY, None)
            }
            Expr::BinaryOp(b) => (self.value(&b.lhs).0.join(self.value(&b.rhs).0), None),
            Expr::RelationalOp(r) => {
                self.value(&r.lhs);
                self.value(&r.rhs);
                (Prov::NONE, bool_ty)
            }
            Expr::LogicalOp(l) => {
                self.value(&l.lhs);
                self.value(&l.rhs);
                (Prov::NONE, bool_ty)
            }
            Expr::UnaryOp(u) => (self.value(&u.expr).0, None),
            Expr::Range(r) => {
                self.value(&r.start);
                self.value(&r.end);
                (Prov::NONE, None)
            }
            Expr::Transfer(t) => {
                self.value(&t.expr);
                (Prov::ANY, None)
            }
            Expr::Print(p) => {
                self.join_all(&p.args);
                (Prov::NONE, None)
            }
            Expr::Println(p) => {
                self.join_all(&p.args);
                (Prov::NONE, None)
            }
            Expr::UnsafeBlock(b) => (self.block_value(&b.stmts, b.ret.as_deref()), None),
            Expr::ComptimeBlock(b) => (self.block_value(&b.stmts, b.ret.as_deref()), None),
            Expr::TaskBlock(b) => {
                self.block_value(&b.stmts, b.ret.as_deref());
                (Prov::ANY, None)
            }
            Expr::SpawnOn(b) => {
                self.block_value(&b.stmts, b.ret.as_deref());
                (Prov::ANY, None)
            }
            Expr::If(i) => {
                self.value(&i.cond);
                let then = self.walk_block(&i.then_block);
                let other = match &i.else_block {
                    Some(b) => self.walk_block(b),
                    None => Prov::ANY,
                };
                (then.join(other), None)
            }
            Expr::Match(m) => {
                let (v, _) = self.value(&m.expr);
                // A name an arm binds is a part of the value, or a reference into it.
                let part = v.join(v.deeper());
                let mut value = Prov::NONE;
                for arm in &m.arms {
                    self.bind(&arm.pattern, part);
                    value = value.join(self.walk_block(&arm.body));
                }
                (value, None)
            }
            // A `return` in a closure leaves the closure, so its body is not walked here.
            Expr::Closure(_) => (Prov::ANY, None),
            Expr::MacroCall(_) => {
                self.unknown = true;
                (Prov::ANY, None)
            }
            Expr::InlineMlir(m) => {
                for (_, input, _) in &m.inputs {
                    self.value(input);
                }
                self.join_all(&m.clobbers);
                self.unknown = true;
                (Prov::ANY, None)
            }
        }
    }

    fn bind(&mut self, pattern: &Pattern, v: Prov) {
        match pattern {
            Pattern::Identifier(name, local) => self.assign((name.clone(), *local), v, None),
            Pattern::EnumVariant {
                payload: Some(parts),
                ..
            } => {
                for p in parts {
                    self.bind(p, v);
                }
            }
            Pattern::EnumVariant { payload: None, .. }
            | Pattern::Wildcard
            | Pattern::Literal(_) => {}
        }
    }

    fn call(&mut self, fc: &FunctionCallExpr) -> Prov {
        let typed: Vec<(Prov, Option<Type>)> = fc.args.iter().map(|a| self.value(a)).collect();
        let args: Vec<Prov> = typed.iter().map(|(v, _)| *v).collect();
        let given = args.iter().fold(Prov::NONE, |acc, a| acc.join(*a));
        // `Option::Some(r)` makes a value that holds `r`.
        if self.decls.is_variant(fc.name.as_ref()) {
            return given;
        }
        let name = fc.name.as_ref();
        let name = match name.find('<') {
            Some(i) if name.ends_with('>') => &name[..i],
            _ => name,
        };
        // A variable of the same name, a closure, hides the function. A call holds no local.
        let hidden = self.vars.keys().any(|(n, _)| n.as_ref() == name);
        let not_kept = if hidden { 0 } else { (self.not_kept)(name) };
        // The function may store what it is given where a parameter reaches, through an argument
        // that lets it write there. It stores no argument that it says `!keeps` for.
        if typed.iter().any(|(v, ty)| {
            *v != Prov::NONE
                && ty
                    .as_ref()
                    .is_none_or(|t| self.decls.can_store_through(t, 0))
        }) {
            let kept = (0..args.len())
                .filter(|&i| !has(not_kept, i))
                .fold(Prov::NONE, |acc, i| acc.join(args[i]));
            self.store_somewhere(kept);
        }
        if hidden {
            return Prov::ANY;
        }
        let (into, held) = match (self.callee)(name) {
            Some(ReturnProvenance::NotAReference) => return Prov::NONE,
            Some(ReturnProvenance::FromParams { into, held }) => (into, held),
            _ => return Prov::ANY,
        };
        let mut v = Prov::NONE;
        for i in (0..32).filter(|&i| has(into | held, i)) {
            let a = args.get(i).copied().unwrap_or(Prov::ANY);
            if has(into, i) {
                v = v.join(a);
            }
            if has(held, i) {
                // What `&x` holds is what `x` holds, and a reference holds what it points at
                // holds. Any other argument may be a reference or the value that holds one.
                v = v.join(match (fc.args.get(i), &typed[i].1) {
                    (Some(Expr::Borrow(b)), _) => {
                        self.place(&b.expr).map_or(Prov::ANY, |(p, _)| p.holds)
                    }
                    (_, Some(ty)) if type_is_ref(ty) => a.deeper(),
                    _ => a.join(a.deeper()),
                });
            }
        }
        v
    }

    /// Walk the statements of a block and its last expression.
    fn block_value(&mut self, stmts: &[Statement], ret: Option<&Expr>) -> Prov {
        let tail = self.walk_block(stmts);
        match ret {
            Some(e) => self.value(e).0,
            None => tail,
        }
    }

    /// Walk a block. Its value is the value of its last statement, when that is an expression
    /// with no `;`. A block with no such statement gives no value: a branch used as a value
    /// either ends the function, as `return` or `panic` does, or does not type-check.
    fn walk_block(&mut self, stmts: &[Statement]) -> Prov {
        let mut tail = Prov::NONE;
        for (i, s) in stmts.iter().enumerate() {
            match s {
                Statement::ExprStmt(e) if i + 1 == stmts.len() && !e.has_semi => {
                    tail = self.value(&e.expr).0;
                }
                _ => self.walk_stmt(s),
            }
        }
        tail
    }

    fn walk_stmt(&mut self, stmt: &Statement) {
        match stmt {
            Statement::LetDecl(l) => {
                let (v, ty) = self.value(&l.expr);
                self.assign((l.name.clone(), l.local), v, l.ty_ann.clone().or(ty));
            }
            Statement::Return(r) => {
                if let Some(e) = &r.expr {
                    let (v, _) = self.value(e);
                    self.note_return(v);
                }
            }
            Statement::ExprStmt(e) => {
                self.value(&e.expr);
            }
            Statement::ForLoop(f) => {
                let (v, _) = self.value(&f.iterable);
                // The loop calls `next` on the iterator, which may store what it holds.
                self.store_somewhere(v);
                self.assign((f.iter.as_str().into(), f.local), Prov::ANY, None);
                self.join_all(&f.invariants);
                self.walk_block(&f.body);
            }
            Statement::Assign(a) => self.walk_store(&a.lhs, &a.rhs),
            Statement::CompoundAssign(a) => self.walk_store(&a.lhs, &a.rhs),
            Statement::Assert(a) => {
                self.value(&a.expr);
            }
            Statement::Loop(l) => {
                self.join_all(&l.invariants);
                self.walk_block(&l.body);
            }
            Statement::Break(b) => {
                if let Some(v) = &b.tasks_value {
                    self.value(v);
                }
            }
            Statement::Continue(_) | Statement::Drop(_) => {}
            Statement::MacroCall(_) | Statement::Error(_) => self.unknown = true,
        }
    }

    /// `lhs = rhs`. A variable, or a part of one, holds the value too. A store anywhere else
    /// is not followed.
    fn walk_store(&mut self, lhs: &Expr, rhs: &Expr) {
        let (v, _) = self.value(rhs);
        match self.place(lhs) {
            Some((
                Place {
                    owner: Some(key), ..
                },
                _,
            )) => self.assign(key, v, None),
            _ => self.store_somewhere(v),
        }
    }
}

/// Compute the return-provenance summary for `func` (#243). Pure and body-only — safe to call from
/// any worker on any function, in any order. It reads no struct field and no call; see
/// [`compute_return_provenance_with`] for that.
pub fn compute_return_provenance(func: &Function) -> ReturnProvenance {
    compute_return_provenance_with(func, &Decls::default(), &|_| None, &|_| 0)
}

/// As [`compute_return_provenance`], reading the fields of structs from `decls`, what a called
/// function returns from `callee`, and the parameters it stores nowhere from `not_kept`. The
/// borrow clauses that `func` writes replace what the walk infers for the parameters they name.
pub fn compute_return_provenance_with(
    func: &Function,
    decls: &Decls,
    callee: &dyn Fn(&str) -> Option<ReturnProvenance>,
    not_kept: &dyn Fn(&str) -> u32,
) -> ReturnProvenance {
    let inferred = infer_return_provenance(func, decls, callee, not_kept);
    crate::hir::check::borrow_clauses::apply_written_clauses(func, inferred)
}

/// What the walk finds in the body of `func`, without its written borrow clauses.
pub fn infer_return_provenance(
    func: &Function,
    decls: &Decls,
    callee: &dyn Fn(&str) -> Option<ReturnProvenance>,
    not_kept: &dyn Fn(&str) -> u32,
) -> ReturnProvenance {
    if !can_hold_reference(&func.return_type) {
        return ReturnProvenance::NotAReference;
    }
    walk_body(func, decls, callee, not_kept).result
}

/// What the walk finds in a body: the checker proves the borrow clauses of the function against
/// it.
pub struct BodyFacts {
    pub result: ReturnProvenance,
    /// The parameters that a value the body stores may point into, or where a reference in them
    /// points, as bits. A value stored in the result does not count.
    pub stored: u32,
    /// The body may store a value that the walk cannot follow.
    pub stored_anywhere: bool,
}

/// Walk the body of `func`. A call reads the summary of its callee from `callee`, and the
/// parameters that the callee says `!keeps` for from `not_kept`.
pub fn walk_body(
    func: &Function,
    decls: &Decls,
    callee: &dyn Fn(&str) -> Option<ReturnProvenance>,
    not_kept: &dyn Fn(&str) -> u32,
) -> BodyFacts {
    // The exact bitsets hold 32 parameters. A function with no body, an `extern`, cannot be read.
    if func.params.len() > 32 || func.body.is_empty() {
        return BodyFacts {
            result: ReturnProvenance::AnyParam,
            stored: 0,
            stored_anywhere: true,
        };
    }
    let mut walk = ProvWalk::new(func, decls, callee, not_kept);
    // Each pass can only add to what the walk knows, so the walk settles. The returned values
    // of the last pass are read with everything it knows.
    for _ in 0..16 {
        walk.changed = false;
        walk.returned = Prov::NONE;
        walk.saw_return = false;
        let tail = walk.walk_block(&func.body);
        if matches!(func.body.last(), Some(Statement::ExprStmt(e)) if !e.has_semi) {
            walk.note_return(tail);
        }
        if !walk.changed {
            break;
        }
    }
    let r = walk.returned;
    let unsettled = walk.changed || walk.unknown;
    let result = if !can_hold_reference(&func.return_type) {
        ReturnProvenance::NotAReference
    } else if unsettled || r.any || !walk.saw_return {
        ReturnProvenance::AnyParam
    } else if r.into | r.held != 0 {
        // A return of a local is an `E4005` in the function, and adds nothing here.
        ReturnProvenance::FromParams {
            into: r.into,
            held: r.held,
        }
    } else if r.local {
        ReturnProvenance::Local
    } else {
        ReturnProvenance::NotAReference
    };
    BodyFacts {
        result,
        stored: walk.stored.into | walk.stored.held,
        stored_anywhere: unsettled || walk.stored.any,
    }
}

/// Summarize each function in `funcs` that has a body. Functions with an empty body
/// (signature-stripped, or genuinely bodiless like `extern`) are skipped, so the map carries an
/// entry only where the summary is meaningful; a missing lookup means `AnyParam`.
pub fn provenance_map<'a>(
    funcs: impl Iterator<Item = &'a Function>,
    decls: &Decls,
) -> HashMap<Symbol, ReturnProvenance> {
    let mut map = HashMap::new();
    for f in funcs {
        if f.body.is_empty() {
            continue;
        }
        map.insert(
            f.name.clone(),
            compute_return_provenance_with(f, decls, &|_| None, &|_| 0),
        );
    }
    map
}

/// Recompute the summaries in `map` with each call read through its callee's summary, until none
/// changes. Every summary starts sound and each round only narrows it, so the result is sound
/// after any number of rounds; recursion keeps `AnyParam`.
pub fn refine_through_calls(
    funcs: &[&Function],
    decls: &Decls,
    map: &mut HashMap<Symbol, ReturnProvenance>,
) {
    let funcs: Vec<&Function> = funcs
        .iter()
        .copied()
        .filter(|f| map.contains_key(&f.name) && can_hold_reference(&f.return_type))
        .collect();
    // Each round settles at least one more level of the call graph; deeper chains stay
    // conservative.
    for _ in 0..16 {
        let mut changed = false;
        for f in &funcs {
            let prov =
                compute_return_provenance_with(f, decls, &|name| map.get(name).copied(), &|_| 0);
            if map.get(&f.name) != Some(&prov) {
                map.insert(f.name.clone(), prov);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// The name a method's summary is kept under: the impl's target and trait, and the method.
pub fn method_key(ib: &ImplBlock, method: &str) -> String {
    crate::syntax::types::mangle_method(
        &ib.target_type,
        ib.trait_name.as_ref(),
        &ib.trait_args,
        method,
    )
}

/// Summarize each method of `impls`, reading a call to a free function through `functions`. A
/// method calls another method through a receiver, which the walk does not follow, so one pass is
/// enough.
pub fn method_provenance_map<'i>(
    impls: impl Iterator<Item = &'i ImplBlock>,
    decls: &Decls,
    functions: &HashMap<Symbol, ReturnProvenance>,
) -> HashMap<String, ReturnProvenance> {
    let callee = |name: &str| functions.get(name).copied();
    let mut map = HashMap::new();
    for ib in impls {
        for m in ib.methods.iter().filter(|m| !m.body.is_empty()) {
            let prov = compute_return_provenance_with(m, decls, &callee, &|_| 0);
            // Two impls under one name are an error. Neither summary is chosen.
            map.entry(method_key(ib, m.name.as_ref()))
                .and_modify(|p| {
                    if *p != prov {
                        *p = ReturnProvenance::AnyParam;
                    }
                })
                .or_insert(prov);
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> crate::syntax::Program {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        parser.parse().expect("parses")
    }

    fn summarize(src: &str, fname: &str) -> ReturnProvenance {
        let program = parse(src);
        let f = program
            .functions
            .iter()
            .find(|f| f.name.as_ref() == fname)
            .expect("function present");
        let decls = Decls::new(&program.structs, &program.enums);
        compute_return_provenance_with(f, &decls, &|_| None, &|_| 0)
    }

    fn from(into: u32, held: u32) -> ReturnProvenance {
        ReturnProvenance::FromParams { into, held }
    }

    #[test]
    fn a_store_behind_a_shared_reference_needs_a_cell_that_can_hold_a_reference() {
        let decls = "struct SharedCell<T> { v : T } struct PhantomData<T> {}
            struct Cell<T> { v : SharedCell<T> } struct Lock<T> { n : SharedCell<i64>, v : Cell<T> }
            struct Slice<T> { ptr : *const T, borrows : PhantomData<&T> }
            struct Handle<T> { p : *const i64, shares : PhantomData<T> }
            struct Counted { n : SharedCell<i64>, r : &i64 } struct Vec<T> { data : *mut T }";
        for (ty, stores) in [
            ("&SharedCell<i64>", false),
            ("&SharedCell<&i64>", true),
            ("&Handle<Cell<&i64>>", true),
            ("&Handle<Cell<i64>>", false),
            ("Handle<&Cell<&i64>>", true),
            ("&Lock<Slice<i64>>", true),
            ("&Lock<Vec<i64>>", false),
            ("&Handle<&Vec<i64>>", false),
            ("&Counted", false),
        ] {
            let program = parse(&format!("{decls} fn f(x : {ty}) -> void {{}}"));
            let walk = Decls::new(&program.structs, &program.enums);
            let x = &program.functions[0].params[0].1;
            assert_eq!(walk.can_store_through(x, 0), stores, "{ty}");
        }
        // The borrow check of a call asks another question: does a `Slice` hold a borrow?
        let program = parse(&format!("{decls} fn f(x : Slice<i64>) -> void {{}}"));
        let walk = Decls::new(&program.structs, &program.enums);
        let x = &program.functions[0].params[0].1;
        assert!(!walk.can_hold_a_borrow(x, &mut Vec::new()));
    }

    #[test]
    fn single_source_names_only_its_param() {
        // `pick` returns from `b` (slot 1) — the signature Rust cannot elide.
        let src = "fn pick(a : &i32, b : &i32) -> &i32 { return b; }";
        assert_eq!(summarize(src, "pick"), from(0b10, 0));
    }

    #[test]
    fn reborrow_through_param_field_names_that_param() {
        let src = "struct M { slot : i32 } fn f(a : &M, b : &M) -> &i32 { return &b.slot; }";
        assert_eq!(summarize(src, "f"), from(0b10, 0));
    }

    #[test]
    fn value_return_is_not_a_reference() {
        let src = "fn f(a : &i32) -> i32 { return 3; }";
        assert_eq!(summarize(src, "f"), ReturnProvenance::NotAReference);
    }

    #[test]
    fn multi_source_unions_the_params() {
        // params c=0, a=1, b=2 -> {1, 2}
        let src =
            "fn choose(c : i32, a : &i32, b : &i32) -> &i32 { if c == 0 { return a; } return b; }";
        assert_eq!(summarize(src, "choose"), from(0b110, 0));
    }

    #[test]
    fn transitive_local_binding_is_threaded() {
        let src =
            "struct M { slot : i32 } fn via(a : &M, b : &M) -> &i32 { let t = &b.slot; return t; }";
        assert_eq!(summarize(src, "via"), from(0b10, 0));
    }

    #[test]
    fn returning_a_local_reference_is_local() {
        let src = "fn dangle() -> &i32 { let x = 5; return &x; }";
        assert_eq!(summarize(src, "dangle"), ReturnProvenance::Local);
    }

    #[test]
    fn the_last_expression_of_the_body_is_a_return() {
        let src = "fn second(a : &i32, b : &i32) -> &i32 { b }";
        assert_eq!(summarize(src, "second"), from(0b10, 0));
    }

    #[test]
    fn a_variable_given_a_second_value_points_at_both() {
        let src = "fn either(a : &i32, b : &i32) -> &i32 { let mut r = a; r = b; return r; }";
        assert_eq!(summarize(src, "either"), from(0b11, 0));
    }

    #[test]
    fn a_reference_made_from_a_number_points_anywhere() {
        let src = "fn at(a : &i32) -> &i32 { return unsafe { &*(64 as *mut i32) }; }";
        assert_eq!(summarize(src, "at"), ReturnProvenance::AnyParam);
    }

    #[test]
    fn call_in_return_position_is_unknown_without_the_callee() {
        let src = "fn probe(m : &i32) -> &i32 { return m; } fn wrap(a : &i32, b : &i32) -> &i32 { return probe(b); }";
        assert_eq!(summarize(src, "wrap"), ReturnProvenance::AnyParam);
    }

    /// `Vec` and its iterators, as `stdlib/std/vec.vx` writes them.
    const VEC: &str = "
        enum Option<T> { Some(T), None }
        struct Vec<T> { data : *mut T, len : i32, capacity : i32 }
        struct VecIter<T> { vec : &Vec<T>, current : i32, back : i32 }
        struct VecIterMut<T> { vec : &mut Vec<T>, current : i32, back : i32 }
        fn next(self : &mut VecIter<T>) -> Option<&T> {
          let mut ret = Option<&T>::None();
          if self.current < self.back {
            let r : &T = unsafe { &(*self.vec).data[self.current] };
            self.current = self.current + 1;
            ret = Option<&T>::Some(r);
          }
          return ret;
        }
        fn next_mut(self : &mut VecIterMut<T>) -> Option<&mut T> {
          if self.current >= self.back {
            return Option<&mut T>::None();
          }
          let r : &mut T = unsafe { &mut (*self.vec).data[self.current] };
          self.current = self.current + 1;
          return Option<&mut T>::Some(r);
        }
        fn get_ref(self : &Vec<T>, index : i32) -> &T {
          check(index as i64, self.len as i64);
          return unsafe { &self.data[index] };
        }
        fn as_slice(self : &Vec<T>) -> &T {
          let ptr : *mut T = self.data;
          return unsafe { &*ptr };
        }
        fn leak(self : Vec<T>) -> &mut T {
          let ptr : *mut T = self.data;
          return unsafe { &mut *ptr };
        }
        fn iter(self : &Vec<T>) -> VecIter<T> {
          return VecIter<T> { vec : self, current : 0, back : self.len };
        }
    ";

    #[test]
    fn an_item_through_a_shared_reference_field_points_where_the_field_points() {
        assert_eq!(summarize(VEC, "next"), from(0, 0b1));
    }

    #[test]
    fn an_item_through_a_mut_reference_field_keeps_the_receiver() {
        assert_eq!(summarize(VEC, "next_mut"), from(0b1, 0));
    }

    #[test]
    fn an_element_through_a_raw_pointer_field_keeps_the_struct_that_holds_it() {
        assert_eq!(summarize(VEC, "get_ref"), from(0b1, 0));
        assert_eq!(summarize(VEC, "as_slice"), from(0b1, 0));
    }

    #[test]
    fn a_raw_pointer_in_a_struct_given_by_value_points_anywhere() {
        assert_eq!(summarize(VEC, "leak"), ReturnProvenance::AnyParam);
    }

    #[test]
    fn a_struct_that_holds_the_receiver_keeps_it() {
        assert_eq!(summarize(VEC, "iter"), from(0b1, 0));
    }

    /// `take` reads an element through a raw pointer, as `vec_take` in `stdlib/std/vec.vx` does.
    /// `remember` stores its raw pointer in `k`.
    const TAKE: &str = "
        enum Option<T> { Some(T), None }
        struct Vec<T> { data : *mut T, len : i32, capacity : i32 }
        struct Keeper<T> { p : *mut T }
        fn take<T>(data : *mut T, index : i32) -> T {
          return unsafe { data[index] };
        }
        fn remember<T>(k : &mut Keeper<T>, data : *mut T) -> i32 {
          k.p = data;
          return 0;
        }
        fn pop<T>(self : &mut Vec<T>) -> Option<T> {
          self.len = self.len - 1;
          return Option<T>::Some(unsafe { take(self.data, self.len) });
        }
    ";

    /// What the walk proves about which parameters of `fname` its body stores nowhere.
    fn not_kept_of(src: &str, fname: &str) -> u32 {
        let program = parse(src);
        let f = program
            .functions
            .iter()
            .find(|f| f.name.as_ref() == fname)
            .expect("function present");
        let decls = Decls::new(&program.structs, &program.enums);
        crate::hir::check::borrow_clauses::inferred_not_kept(f, &decls, &|_| None, &|_| 0)
    }

    #[test]
    fn a_raw_pointer_that_the_body_only_reads_through_is_not_kept() {
        assert_eq!(not_kept_of(TAKE, "take"), 0b1);
    }

    #[test]
    fn a_raw_pointer_that_the_body_stores_is_kept() {
        // `k` is not stored, and `data` is.
        assert_eq!(not_kept_of(TAKE, "remember"), 0b01);
    }

    #[test]
    fn an_element_taken_through_a_call_that_keeps_no_pointer_holds_what_the_receiver_holds() {
        let program = parse(TAKE);
        let pop = program
            .functions
            .iter()
            .find(|f| f.name.as_ref() == "pop")
            .expect("function present");
        let decls = Decls::new(&program.structs, &program.enums);
        let take_summary = summarize(TAKE, "take");
        assert_eq!(take_summary, from(0, 0b1));
        let callee = |name: &str| (name == "take").then_some(take_summary);
        let take_keeps_nothing = |name: &str| if name == "take" { 0b1 } else { 0 };
        // Without the fact about `take`, the call may store `self.data`, and the walk cannot
        // follow what the body reads after it.
        assert_eq!(
            compute_return_provenance_with(pop, &decls, &callee, &|_| 0),
            ReturnProvenance::AnyParam
        );
        assert_eq!(
            compute_return_provenance_with(pop, &decls, &callee, &take_keeps_nothing),
            from(0, 0b1)
        );
    }

    #[test]
    fn a_reference_read_back_after_a_store_points_anywhere() {
        // `h.r = b` puts `b` into what `h` holds. Reading it back must not answer "what `h` held".
        let src = "struct H { r : &i32 } \
                   fn stash(h : &mut H, b : &i32) -> &i32 { h.r = b; return h.r; }";
        assert_eq!(summarize(src, "stash"), ReturnProvenance::AnyParam);
    }

    #[test]
    fn a_reference_read_back_after_a_call_points_anywhere() {
        let src = "struct H { r : &i32 } \
                   fn stash(h : &mut H, b : &i32) -> &i32 { put(h, b); return h.r; }";
        assert_eq!(summarize(src, "stash"), ReturnProvenance::AnyParam);
    }

    #[test]
    fn a_reference_field_read_through_a_parameter_points_where_the_field_points() {
        let src = "struct H { r : &i32 } fn get(h : &H) -> &i32 { return h.r; }";
        assert_eq!(summarize(src, "get"), from(0, 0b1));
    }

    #[test]
    fn a_mut_reference_in_a_generic_field_keeps_the_struct_borrowed() {
        let body = "{ return &mut *b.v; }";
        let concrete =
            format!("struct Slot {{ v : &mut i32 }} fn get(b : &mut Slot) -> &mut i32 {body}");
        let generic = format!(
            "struct Slot<T> {{ v : T }} fn get(b : &mut Slot<&mut i32>) -> &mut i32 {body}"
        );
        assert_eq!(summarize(&concrete, "get"), from(0b1, 0));
        assert_eq!(summarize(&generic, "get"), from(0b1, 0));
    }

    #[test]
    fn a_shared_reference_in_a_generic_field_points_where_the_field_points() {
        let src = "struct Slot<T> { v : T } \
                   fn get(b : &mut Slot<&i32>) -> &i32 { return &*b.v; }";
        assert_eq!(summarize(src, "get"), from(0, 0b1));
    }

    #[test]
    fn a_number_in_a_generic_field_adds_nothing_to_the_result() {
        // `n` is a copy of a number, so the result points only where `r` points.
        let src = "struct Slot<T> { v : T } struct Pair { n : i32, r : &i32 } \
                   fn pair(b : &Slot<i32>, r : &i32) -> Pair { return Pair { n : b.v, r : r }; }";
        assert_eq!(summarize(src, "pair"), from(0b10, 0));
    }

    #[test]
    fn a_generic_field_inside_a_generic_struct_gets_the_outer_type_argument() {
        let src = "struct Slot<T> { v : T } struct Outer<T> { s : Slot<T> } \
                   fn get(b : &mut Outer<&mut i32>) -> &mut i32 { return &mut *b.s.v; }";
        assert_eq!(summarize(src, "get"), from(0b1, 0));
        // Here the type argument is itself a generic struct.
        let src = "struct Slot<T> { v : T } \
                   fn get(b : &mut Slot<Slot<&i32>>) -> &i32 { return &*b.v.v; }";
        assert_eq!(summarize(src, "get"), from(0, 0b1));
    }

    #[test]
    fn a_generic_function_keeps_a_mut_field_and_a_type_parameter_field() {
        let src = "struct Slot<T> { v : T } \
                   fn reborrow<U>(b : &mut Slot<&mut U>) -> &mut U { return &mut *b.v; } \
                   fn read<U>(b : &Slot<U>) -> U { return b.v; }";
        assert_eq!(summarize(src, "reborrow"), from(0b1, 0));
        // A `U` may be a reference, so the result holds what the field holds.
        assert_eq!(summarize(src, "read"), from(0, 0b1));
    }

    #[test]
    fn a_generic_struct_maps_type_arguments_past_a_const_parameter() {
        let src = "struct Buf<const N : i32, A, B> { a : A, b : B } \
                   fn get_a(x : &mut Buf<4, &i32, &mut i32>) -> &i32 { return &*x.a; } \
                   fn get_b(x : &mut Buf<4, &i32, &mut i32>) -> &mut i32 { return &mut *x.b; }";
        assert_eq!(summarize(src, "get_a"), from(0, 0b1));
        assert_eq!(summarize(src, "get_b"), from(0b1, 0));
    }

    #[test]
    fn a_raw_pointer_in_a_generic_field_keeps_the_struct_borrowed() {
        let concrete =
            "struct Slot { v : *mut i32 } fn get(b : &mut Slot) -> *mut i32 { return b.v; }";
        let generic =
            "struct Slot<T> { v : T } fn get(b : &mut Slot<*mut i32>) -> *mut i32 { return b.v; }";
        assert_eq!(summarize(concrete, "get"), from(0b1, 0));
        assert_eq!(summarize(generic, "get"), from(0b1, 0));
    }

    #[test]
    fn a_mut_borrow_of_a_local_reference_variable_can_rebind_it() {
        let src = "struct Slot<T> { v : T } \
                   fn pick(b : Slot<&mut i32>, y : &mut i32) -> &mut i32 { \
                     let mut r = b.v; let out = &mut r; *out = y; return r; } \
                   fn replace(p : &mut &i32, q : &i32) -> void { *p = q; } \
                   fn tricky(b : Slot<&i32>, c : &i32) -> &i32 { \
                     let mut r = b.v; replace(&mut r, c); return r; } \
                   struct Pair { r : &i32, y : i32 } \
                   fn keep_field(a : &mut Pair, c : &i32) -> &mut i32 { \
                     let p = &mut a.r; *p = c; return &mut a.y; }";
        assert_eq!(summarize(src, "pick"), ReturnProvenance::AnyParam);
        assert_eq!(summarize(src, "tricky"), ReturnProvenance::AnyParam);
        // `&mut a.r` borrows a field of `*a`, not the reference variable `a` itself.
        assert_eq!(summarize(src, "keep_field"), from(0b01, 0));
    }

    #[test]
    fn a_name_bound_by_a_match_arm_hides_the_variable_of_that_name() {
        // The `r` the arm returns is the payload of `o`, not the `r` made from `a`.
        let src = "enum Option<T> { Some(T), None } \
                   fn f(a : &i32, o : Option<&i32>) -> &i32 { \
                     let r = a; \
                     match o { Option::Some(r) => { return r; } Option::None => { return a; } } \
                     return r; }";
        assert_eq!(summarize(src, "f"), from(0b01, 0b10));
    }

    #[test]
    fn a_type_parameter_given_by_value_may_be_a_reference() {
        let src = "fn id<T>(x : T) -> T { return x; }";
        assert_eq!(summarize(src, "id"), from(0b1, 0b1));
    }

    #[test]
    fn a_match_whose_arms_return_or_stop_adds_no_value() {
        // `Option::unwrap`: the `match` is the last statement, and no arm ends in a value.
        let src = "enum Option<T> { Some(T), None } \
                   fn unwrap(self : Option<&i32>) -> &i32 { \
                     match self { Option::Some(v) => { return v; } Option::None => { stop(); } } }";
        assert_eq!(summarize(src, "unwrap"), from(0, 0b1));
    }

    #[test]
    fn a_shared_borrow_given_to_a_call_does_not_change_the_variable() {
        let src = "enum Option<T> { Some(T), None } \
                   fn keep(o : Option<&i32>, b : &i32) -> Option<&i32> { \
                     let s = o; look(&s, b); return s; }";
        assert_eq!(summarize(src, "keep"), from(0, 0b1));
        let src = "enum Option<T> { Some(T), None } \
                   fn keep(o : Option<&i32>, b : &i32) -> Option<&i32> { \
                     let mut s = o; put(&mut s, b); return s; }";
        assert_eq!(summarize(src, "keep"), ReturnProvenance::AnyParam);
    }

    /// Every function in `src`, summarized with calls read through their callees.
    fn summarize_all(src: &str) -> HashMap<Symbol, ReturnProvenance> {
        let program = parse(src);
        let decls = Decls::new(&program.structs, &program.enums);
        let funcs: Vec<&Function> = program.functions.iter().collect();
        let mut map = provenance_map(funcs.iter().copied(), &decls);
        refine_through_calls(&funcs, &decls, &mut map);
        map
    }

    #[test]
    fn a_call_maps_the_callee_parameters_onto_its_arguments() {
        // `wrap` passes its `b` as `probe`'s only parameter, and swaps them for `second`.
        let map = summarize_all(
            "fn probe(m : &i32) -> &i32 { return m; } \
             fn second(a : &i32, b : &i32) -> &i32 { return b; } \
             fn wrap(a : &i32, b : &i32) -> &i32 { return probe(b); } \
             fn swap(a : &i32, b : &i32) -> &i32 { return second(b, a); }",
        );
        assert_eq!(map[&Symbol::from("wrap")], from(0b10, 0));
        assert_eq!(map[&Symbol::from("swap")], from(0b01, 0));
    }

    #[test]
    fn a_chain_of_calls_is_followed_to_the_end() {
        let map = summarize_all(
            "fn three(a : &i32, b : &i32) -> &i32 { return two(a, b); } \
             fn two(a : &i32, b : &i32) -> &i32 { return one(b); } \
             fn one(m : &i32) -> &i32 { return m; }",
        );
        assert_eq!(map[&Symbol::from("three")], from(0b10, 0));
    }

    #[test]
    fn what_an_argument_holds_follows_how_it_is_passed() {
        let map = summarize_all(
            "struct H { r : &i32 } \
             fn get(h : &H) -> &i32 { return h.r; } \
             fn through_a_reference(h : &H) -> &i32 { return get(h); } \
             fn through_a_borrow(h : H) -> &i32 { return get(&h); }",
        );
        // `h` is a reference, so what `*h` holds is what the caller's argument holds.
        assert_eq!(map[&Symbol::from("through_a_reference")], from(0, 0b1));
        // `&h` borrows a parameter given by value, so the result holds what that parameter holds.
        assert_eq!(map[&Symbol::from("through_a_borrow")], from(0, 0b1));
    }

    #[test]
    fn recursion_and_a_closure_named_like_a_function_stay_unknown() {
        let map = summarize_all(
            "fn probe(m : &i32) -> &i32 { return m; } \
             fn again(a : &i32, b : &i32) -> &i32 { return again(a, b); } \
             fn hidden(a : &i32, b : &i32, probe : i32) -> &i32 { return probe(b); }",
        );
        assert_eq!(map[&Symbol::from("again")], ReturnProvenance::AnyParam);
        assert_eq!(map[&Symbol::from("hidden")], ReturnProvenance::AnyParam);
    }

    #[test]
    fn a_call_given_only_shared_references_stores_nothing() {
        // `first` gets a `&Vec<i64>` and a number, so it has nowhere to store a reference. A read
        // through `c` after the call still knows where it points.
        let map = summarize_all(&format!(
            "{VEC} struct Cursor {{ data : &Vec<i64>, pos : i32 }} \
             fn first(v : &Vec<i64>, i : i32) -> &i32 {{ return &(*v).len; }} \
             fn step(c : &mut Cursor) -> &i32 {{ \
               let r = first(c.data, c.pos); c.pos = c.pos + 1; return r; }}"
        ));
        assert_eq!(map[&Symbol::from("step")], from(0, 0b1));
    }

    #[test]
    fn a_call_given_a_mut_reference_or_a_value_that_holds_one_may_store_through_it() {
        let map = summarize_all(
            "struct H { r : &i32 } \
             struct W { m : &mut H } \
             fn put(h : &mut H, b : &i32) -> void { h.r = b; } \
             fn put_in(w : W, b : &i32) -> void { w.m.r = b; } \
             fn direct(h : &mut H, b : &i32) -> &i32 { put(h, b); return h.r; } \
             fn inside(h : &mut H, b : &i32) -> &i32 { put_in(W { m : h }, b); return h.r; }",
        );
        assert_eq!(map[&Symbol::from("direct")], ReturnProvenance::AnyParam);
        assert_eq!(map[&Symbol::from("inside")], ReturnProvenance::AnyParam);
    }

    #[test]
    fn a_shared_reference_to_a_shared_cell_may_store_through_it() {
        let map = summarize_all(
            "struct SharedCell<T> { v : T } \
             struct H { r : &i32 } \
             struct S { c : SharedCell<&i32> } \
             struct Plain { n : &i32 } \
             fn set(s : &S, b : &i32) -> void { return; } \
             fn look(s : &Plain, b : &i32) -> void { return; } \
             fn through_a_cell(s : &S, h : &H, b : &i32) -> &i32 { set(s, b); return h.r; } \
             fn through_a_plain(s : &Plain, h : &H, b : &i32) -> &i32 { look(s, b); return h.r; }",
        );
        assert_eq!(
            map[&Symbol::from("through_a_cell")],
            ReturnProvenance::AnyParam
        );
        assert_eq!(map[&Symbol::from("through_a_plain")], from(0, 0b010));
    }

    #[test]
    fn a_method_is_summarized_under_its_impl() {
        let program = parse(&format!(
            "{VEC} impl<T> Iterator for VecIter<T> {{ fn next(self : &mut VecIter<T>) -> Option<&T> {{ \
               return Option<&T>::Some(unsafe {{ &(*self.vec).data[self.current] }}); }} }}"
        ));
        let decls = Decls::new(&program.structs, &program.enums);
        let map = method_provenance_map(program.impls.iter(), &decls, &HashMap::new());
        let key = method_key(&program.impls[0], "next");
        assert_eq!(map[&key], from(0, 0b1));
    }

    /// The inline slot-0 code (#265) names a single in-budget parameter as `slot + 1` and degrades
    /// every wider or unknown case to the conservative top; a non-reference return encodes as none.
    #[test]
    fn encode_maps_single_param_and_degrades_the_rest() {
        assert_eq!(encode_return_provenance(&from(0b0001, 0)), 1);
        assert_eq!(encode_return_provenance(&from(0b0010, 0)), 2);
        assert_eq!(encode_return_provenance(&from(0b0100, 0)), 3);
        assert_eq!(encode_return_provenance(&from(0b1000, 0)), 4);
        // Over budget -> conservative top.
        assert_eq!(encode_return_provenance(&from(0b0110, 0)), 7); // two sources
        assert_eq!(encode_return_provenance(&from(1 << 4, 0)), 7); // slot >= 4
        assert_eq!(encode_return_provenance(&from(0, 0b1)), 7); // a held set
        assert_eq!(encode_return_provenance(&ReturnProvenance::AnyParam), 7);
        assert_eq!(encode_return_provenance(&ReturnProvenance::Local), 7);
        // No reference returned -> no alias source.
        assert_eq!(
            encode_return_provenance(&ReturnProvenance::NotAReference),
            0
        );
    }

    /// The packed code is always a *conservative refinement* of the summary it replaces: for every
    /// parameter the summary flags as an alias source, the packed code flags it too. This is the
    /// soundness property that makes the fixed-width inline encoding safe — it may lose precision (a
    /// multi-source union widens to "any"), never soundness (#265). A call reads the code for both
    /// questions, so it must cover the held set too.
    #[test]
    fn inline_code_conservatively_refines_the_summary() {
        let cases = [
            ReturnProvenance::NotAReference,
            ReturnProvenance::Local,
            ReturnProvenance::AnyParam,
            from(0b0001, 0),
            from(0b1000, 0),
            from(0b0110, 0), // multi-source -> widens to top
            from(1 << 5, 0), // out-of-budget slot -> top
            from(0, 0b0001), // held -> top
            from(0b0001, 0b0010),
        ];
        for prov in cases {
            let code = encode_return_provenance(&prov);
            for slot in 0..32 {
                assert!(
                    !prov.holds(slot) || inline_prov_includes(code, slot),
                    "summary {prov:?} flags slot {slot} but the packed code {code} does not"
                );
                assert!(
                    !prov.includes(slot) || inline_prov_includes(code, slot),
                    "summary {prov:?} flags slot {slot} but the packed code {code} does not"
                );
            }
        }
    }

    /// A code read back gives a summary that keeps each argument the code keeps.
    #[test]
    fn a_summary_read_from_an_inline_code_keeps_what_the_code_keeps() {
        for code in [0u8, 1, 2, 3, 4, 7] {
            let prov = ReturnProvenance::from_inline_code(code);
            assert_eq!(encode_return_provenance(&prov), code);
            for slot in 0..32 {
                let kept = prov.flow_of(slot) == ArgFlow::Into;
                assert!(
                    !inline_prov_includes(code, slot) || kept,
                    "code {code} slot {slot}"
                );
            }
        }
    }

    const SLICES: &str = "
        struct Vec<T> { data : *mut T, len : i32 }
        struct Slice<T> { data : *mut T, len : i32 }
        fn slice<T>(self : &Vec<T>, from : i32, to : i32) -> Slice<T>
        ensures points_only_into(return, self.elements[from..to])
        { return Slice { data : self.data, len : to - from }; }
        fn set<T>(self : &mut Vec<T>, index : i32, val : T) -> i32
        ensures writes_only(self.elements[index..index + 1])
        { return 0; }
        fn last_two<T>(self : &mut Vec<T>, to : i32) -> i32
        ensures writes_only(self.elements[to - 2..to])
        { return 0; }
        fn caller(v : &mut Vec<i32>, k : i32, n : i32) -> i32 {
          let a = slice(v, 2, 6);
          let b = slice(v, k, n - 1);
          let c = slice(v, k * 2, 8);
          let d = slice(v, 4, 2);
          let e = set(v, k + 2, 7);
          let f = set(v, 3, 7);
          return 0;
        }
    ";

    /// The place that the last clause of `fname` names.
    fn place_of_clause(
        program: &crate::syntax::Program,
        fname: &str,
    ) -> Result<PlaceSummary, String> {
        let f = program
            .functions
            .iter()
            .find(|f| f.name.as_ref() == fname)
            .expect("function present");
        let Some(Expr::FunctionCall(clause)) = f.ensures.last() else {
            panic!("`{fname}` has no clause");
        };
        PlaceSummary::of_clause(f, clause.args.last().expect("a place"))
    }

    /// The arguments of each call in `caller`, in order.
    fn calls_in_caller(program: &crate::syntax::Program) -> Vec<Vec<Expr>> {
        let caller = program
            .functions
            .iter()
            .find(|f| f.name.as_ref() == "caller")
            .expect("caller present");
        let mut calls = Vec::new();
        crate::syntax::visit_exprs(&caller.body, &mut |e| {
            if let Expr::FunctionCall(fc) = e {
                calls.push(fc.args.clone());
            }
        });
        calls
    }

    #[test]
    fn a_clause_names_a_place_with_terms_over_parameters() {
        let program = parse(SLICES);
        let field = |f: &str| SummaryStep::Field(f.into());
        let param = |slot, offset| SummaryEnd::Param { slot, offset };
        assert_eq!(
            place_of_clause(&program, "slice"),
            Ok(PlaceSummary {
                param: 0,
                steps: vec![
                    field("elements"),
                    SummaryStep::Rows {
                        start: param(1, 0),
                        end: param(2, 0)
                    }
                ],
            })
        );
        assert_eq!(
            place_of_clause(&program, "set"),
            Ok(PlaceSummary {
                param: 0,
                steps: vec![
                    field("elements"),
                    SummaryStep::Rows {
                        start: param(1, 0),
                        end: param(1, 1)
                    }
                ],
            })
        );
        assert_eq!(
            place_of_clause(&program, "last_two"),
            Ok(PlaceSummary {
                param: 0,
                steps: vec![
                    field("elements"),
                    SummaryStep::Rows {
                        start: param(1, -2),
                        end: param(1, 0)
                    }
                ],
            })
        );
    }

    #[test]
    fn a_call_puts_its_arguments_in_place_of_the_parameters() {
        let mut program = parse(SLICES);
        crate::syntax::locals::number_locals_in(&mut program);
        let slice = place_of_clause(&program, "slice").expect("a place");
        let set = place_of_clause(&program, "set").expect("a place");
        let calls = calls_in_caller(&program);
        let local = |e: &Expr| match e {
            Expr::Identifier(id) => id.local.expect("a local").0,
            Expr::BinaryOp(b) => match &*b.lhs {
                Expr::Identifier(id) => id.local.expect("a local").0,
                _ => panic!("not a variable plus a number"),
            },
            _ => panic!("not a variable"),
        };
        let (k, n) = (local(&calls[1][1]), local(&calls[1][2]));
        let k_number = format!("[k#{k}..n#{n}-1]");
        let k_plus_two = format!("[k#{k}+2..k#{k}+3]");
        let cases: [(&PlaceSummary, usize, &str); 6] = [
            (&slice, 0, "[2..6]"),
            (&slice, 1, &k_number),
            // `k * 2` is not a variable plus a number, so the range holds any row.
            (&slice, 2, "[..]"),
            // A range that ends before it starts holds any row.
            (&slice, 3, "[..]"),
            (&set, 4, &k_plus_two),
            (&set, 5, "[3..4]"),
        ];
        for (summary, call, rows) in cases {
            let path: Vec<String> = summary.path_at_call(&[] as &[String], &calls[call]);
            assert_eq!(path, ["elements", rows], "call {call}");
        }
        // The place goes after the path of the argument, and a whole borrow stays whole.
        let path = slice.path_at_call(&["inner".to_string()], &calls[0]);
        assert_eq!(path, ["inner", "elements", "[2..6]"]);
        let path = slice.path_at_call(&["[*]".to_string()], &calls[0]);
        assert_eq!(path, ["[*]"]);
    }

    #[test]
    fn a_place_in_a_clause_starts_at_a_reference_and_has_ranges_over_integers() {
        let program = parse(
            "
            struct Vec<T> { data : *mut T, len : i32 }
            fn row<T>(self : &Vec<T>, i : i32) -> i32
            ensures writes_only(self.elements[i])
            { return 0; }
            fn twice<T>(self : &Vec<T>, i : i32) -> i32
            ensures writes_only(self.elements[i..i * 2])
            { return 0; }
            fn by_value<T>(self : Vec<T>, i : i32) -> i32
            ensures writes_only(self.elements[0..i])
            { return 0; }
            fn by_reference<T>(self : &Vec<T>, i : &i32) -> i32
            ensures writes_only(self.elements[0..i])
            { return 0; }
            fn by_float<T>(self : &Vec<T>, x : f32) -> i32
            ensures writes_only(self.elements[0..x])
            { return 0; }
        ",
        );
        for (fname, message) in [
            ("row", "must be a range"),
            ("twice", "`i * 2`"),
            ("by_value", "starts at a reference parameter"),
            ("by_reference", "but it is `i`"),
            ("by_float", "but it is `x`"),
        ] {
            let err = place_of_clause(&program, fname).expect_err(fname);
            assert!(err.contains(message), "{fname}: {err}");
        }
    }
}
