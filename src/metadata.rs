//===- metadata.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file handles the serialization and deserialization of compiler metadata.
// It defines the zero-copy structures used to encode type information, function
// signatures, and ABI details into compiled artifacts, enabling robust cross-module
// linking and FFI interoperability.
//
//===----------------------------------------------------------------------===//
use crate::bytecode::{HirInstruction, Opcode, Register, TypeIdx};
use crate::gid::{deserialize_metadata_symbols, serialize_metadata_symbols, TypeId};
use crate::layout::{FieldLayout, FieldTy};
use crate::registry::{
    FnBody, FnSig, ImmutableGlobalRegistry, LayoutNameIndex, StructFields, TypeDefinition,
    TypeLevel,
};
use crate::symbol::Symbol;
use crate::syntax::{Dim, ElementType, Expr, MemorySpace, Placement, Topology, Type, Written};
use rustc_hash::FxHashMap;
use std::fs;
use std::io;
use std::io::Write;
use std::path::Path;

/// Represents the serialized metadata dictionary for a specific module/crate.
pub struct VxMetadata<'a> {
    /// The zero-copy slice of 256-bit TypeIds directly mapped from the file buffer
    pub type_dictionary: &'a [TypeId],
    /// The serialized **module interface** that trails the type dictionary: the registry-backed
    /// import oracle (`serialize_registry_interface`), not AST. A downstream compile resolves against
    /// this instead of re-parsing the module's source (stdlib decoupling, protocol doc §5b/§6, #220).
    /// Empty when only the dictionary was saved.
    pub interface_data: &'a [u8],
}

impl<'a> VxMetadata<'a> {
    /// Save the fully deduplicated Type Dictionary to disk (no interface section).
    pub fn save_to_file(type_dictionary: &[TypeId], path: &Path) -> io::Result<()> {
        let file = fs::File::create(path)?;
        let mut writer = io::BufWriter::new(file);

        // Zero-copy serialization via bytemuck
        serialize_metadata_symbols(type_dictionary, &mut writer)?;
        Ok(())
    }

    /// Save the type dictionary followed by a serialized module interface (`interface_bytes`, from
    /// [`serialize_registry_interface`]). `load_from_buffer` returns the interface bytes as
    /// `interface_data`, which [`deserialize_registry_interface`] turns back into a queryable registry.
    pub fn save_with_interface(
        type_dictionary: &[TypeId],
        interface_bytes: &[u8],
        path: &Path,
    ) -> io::Result<()> {
        let file = fs::File::create(path)?;
        let mut writer = io::BufWriter::new(file);
        serialize_metadata_symbols(type_dictionary, &mut writer)?;
        writer.write_all(interface_bytes)?;
        Ok(())
    }

    /// Load the Type Dictionary directly from disk using a Zero-Copy memory cast.
    /// This requires the caller to own the `[u8]` backing buffer, returning
    /// a struct containing slice references mapped over that buffer.
    pub fn load_from_buffer(buffer: &'a [u8]) -> Result<Self, String> {
        let (type_dictionary, interface_data) = deserialize_metadata_symbols(buffer)?;
        Ok(Self {
            type_dictionary,
            interface_data,
        })
    }
}

/// Read the `.vxlib` file at `path` and return its module interface, after a check that the
/// interface decodes. A file that is not a valid interface is an error that names the file.
pub fn read_interface_file(path: &Path) -> Result<Vec<u8>, String> {
    let file = path.display();
    let buffer = fs::read(path).map_err(|e| format!("cannot read {file}: {e}"))?;
    let check = |buffer: &[u8]| -> Result<Vec<u8>, String> {
        let interface = VxMetadata::load_from_buffer(buffer)?.interface_data;
        deserialize_registry_interface(interface)?;
        Ok(interface.to_vec())
    };
    check(&buffer).map_err(|reason| {
        let reason = reason.strip_prefix("vxlib: ").unwrap_or(&reason);
        format!(
            "{file} is not a valid module interface: {reason}. Remove the file, or write it \
             again with `vxc --emit-interface`"
        )
    })
}

// ---- Module interface serialization (the `.vxlib` payload) ---------------------------------------
//
// A hand-rolled little-endian binary codec for the frozen registry's import-oracle surface. There is
// no serde in the tree (only `bytemuck` for the POD GID arrays), so the structured tables are encoded
// field by field. Keys are emitted in a deterministic order (sorted) so the artifact is reproducible.
//
// Covers `module_indices` (identity), `layouts` (structural layout), `fn_sigs` / `methods`
// (signatures), and `bodies` (flat-HIR function bodies) -- the `resolve_type` / `layout_of` /
// `resolve_fn` / `resolve_method` / `body_of` queries. A signature's `ret_ty` is a recursive
// `syntax::Type`; its closed variants round-trip faithfully, but the `Expr`-bearing paths (symbolic
// tensor dimensions, `Const`, a topology carrying a count) are not yet encodable -- a signature whose
// return type reaches one is *skipped* (fail closed: `resolve_*` then declines, the same policy the
// registry uses for ambiguous names), never misencoded. A body whose type stream still holds a
// per-compilation *deferred* GID (a generic instantiation) is likewise skipped -- only fully-global
// (non-generic) bodies are portable across a compile boundary.

/// Magic bytes identifying a serialized Vx module interface.
const VXLIB_MAGIC: &[u8; 4] = b"VXLB";
/// Format tag folded into an FNV-1a stamp (`src/hash.rs`) written after the magic. A codec change
/// bumps this string, so a stale artifact is *detected* (version mismatch on load) rather than misread.
const VXLIB_FORMAT_TAG: &str = "vxlib-interface-v27";

/// Append-only little-endian byte writer for the interface codec.
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    /// Length-prefixed raw bytes.
    fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.buf.extend_from_slice(b);
    }
    fn sym(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    fn typeid(&mut self, t: &TypeId) {
        for w in t.words {
            self.u64(w);
        }
    }
}

/// Cursor over a byte buffer; every read is bounds-checked and returns `Err` on a short/invalid buffer.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    /// How many types `read_type` is inside now.
    depth: usize,
}

/// The deepest type that `read_type` reads. A deeper one in a file is an error, so a file cannot
/// make the decoder recurse until the stack overflows.
const MAX_TYPE_DEPTH: usize = 256;

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            depth: 0,
        }
    }
    /// A count of the items that follow. Each item takes at least one byte, so a count larger
    /// than the bytes left is an error. Then a vector can reserve the count without risk.
    fn count(&mut self) -> Result<usize, String> {
        let n = self.u64()?;
        let left = self.buf.len() - self.pos;
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= left)
            .ok_or_else(|| format!("vxlib: a count of {n} items, with {left} bytes left"))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| format!("vxlib: unexpected end of buffer (need {n} at {})", self.pos))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.u64()? as usize;
        self.take(n)
    }
    fn sym(&mut self) -> Result<crate::symbol::Symbol, String> {
        let b = self.bytes()?;
        let s = std::str::from_utf8(b).map_err(|e| format!("vxlib: bad utf-8 symbol: {e}"))?;
        Ok(crate::symbol::Symbol::from(s))
    }
    fn typeid(&mut self) -> Result<TypeId, String> {
        let mut words = [0u64; 4];
        for w in &mut words {
            *w = self.u64()?;
        }
        Ok(TypeId { words })
    }
}

fn write_element_type(w: &mut Writer, e: &ElementType) {
    use ElementType::*;
    let tag: u8 = match e {
        F16 => 0,
        F32 => 1,
        F64 => 2,
        BF16 => 3,
        I4 => 4,
        U4 => 5,
        I8 => 6,
        U8 => 7,
        I16 => 8,
        U16 => 9,
        I32 => 10,
        U32 => 11,
        I64 => 12,
        U64 => 13,
        I128 => 14,
        U128 => 15,
        Bool => 16,
        Generic(_) => 17,
        // Appended after Generic: tags are stable on disk, never renumber.
        F8E4M3 => 18,
        F8E5M2 => 19,
        F4E2M1 => 20,
        USize => 21,
        F8E8M0 => 22,
        I256 => 23,
        U256 => 24,
    };
    w.u8(tag);
    if let Generic(s) = e {
        w.sym(s);
    }
}

fn read_element_type(r: &mut Reader) -> Result<ElementType, String> {
    use ElementType::*;
    Ok(match r.u8()? {
        0 => F16,
        1 => F32,
        2 => F64,
        3 => BF16,
        4 => I4,
        5 => U4,
        6 => I8,
        7 => U8,
        8 => I16,
        9 => U16,
        10 => I32,
        11 => U32,
        12 => I64,
        13 => U64,
        14 => I128,
        15 => U128,
        16 => Bool,
        17 => Generic(r.sym()?),
        18 => F8E4M3,
        19 => F8E5M2,
        20 => F4E2M1,
        21 => USize,
        22 => F8E8M0,
        23 => I256,
        24 => U256,
        t => return Err(format!("vxlib: bad ElementType tag {t}")),
    })
}

fn write_field_ty(w: &mut Writer, ty: &FieldTy) {
    match ty {
        FieldTy::Scalar(e) => {
            w.u8(0);
            write_element_type(w, e);
        }
        FieldTy::Nominal(id) => {
            w.u8(1);
            w.typeid(id);
        }
        FieldTy::Opaque => w.u8(2),
        FieldTy::Tensor(e, rank) => {
            w.u8(3);
            write_element_type(w, e);
            w.u64(*rank as u64);
        }
        FieldTy::Vector(e, lanes) => {
            w.u8(4);
            write_element_type(w, e);
            w.u64(*lanes as u64);
        }
    }
}

fn read_field_ty(r: &mut Reader) -> Result<FieldTy, String> {
    Ok(match r.u8()? {
        0 => FieldTy::Scalar(read_element_type(r)?),
        1 => FieldTy::Nominal(r.typeid()?),
        2 => FieldTy::Opaque,
        3 => {
            let e = read_element_type(r)?;
            FieldTy::Tensor(e, r.u64()? as usize)
        }
        4 => {
            let e = read_element_type(r)?;
            FieldTy::Vector(e, r.u64()? as usize)
        }
        t => return Err(format!("vxlib: bad FieldTy tag {t}")),
    })
}

fn write_type_definition(w: &mut Writer, def: &TypeDefinition) {
    w.typeid(&def.id);
    w.sym(&def.name);
    w.u64(def.size_bytes as u64);
    w.u64(def.align_bytes as u64);
    w.u64(def.fields.len() as u64);
    for f in &def.fields {
        w.sym(&f.name);
        w.u64(f.offset as u64);
        w.u64(f.size as u64);
        write_field_ty(w, &f.ty);
    }
    w.u64(def.by_value_dependencies.len() as u64);
    for d in &def.by_value_dependencies {
        w.typeid(d);
    }
}

fn read_type_definition(r: &mut Reader) -> Result<TypeDefinition, String> {
    let id = r.typeid()?;
    let name = r.sym()?.to_string();
    let size_bytes = r.u64()? as usize;
    let align_bytes = r.u64()? as usize;
    let n_fields = r.count()?;
    let mut fields = Vec::with_capacity(n_fields);
    for _ in 0..n_fields {
        let fname = r.sym()?;
        let offset = r.u64()? as usize;
        let size = r.u64()? as usize;
        let ty = read_field_ty(r)?;
        fields.push(FieldLayout {
            name: fname,
            offset,
            size,
            ty,
        });
    }
    let n_deps = r.count()?;
    let mut by_value_dependencies = Vec::with_capacity(n_deps);
    for _ in 0..n_deps {
        by_value_dependencies.push(r.typeid()?);
    }
    Ok(TypeDefinition {
        id,
        name,
        size_bytes,
        align_bytes,
        fields,
        by_value_dependencies,
    })
}

fn write_opt_typeid(w: &mut Writer, id: &Option<TypeId>) {
    match id {
        None => w.u8(0),
        Some(t) => {
            w.u8(1);
            w.typeid(t);
        }
    }
}

fn read_opt_typeid(r: &mut Reader) -> Result<Option<TypeId>, String> {
    Ok(match r.u8()? {
        0 => None,
        1 => Some(r.typeid()?),
        t => return Err(format!("vxlib: bad Option<TypeId> tag {t}")),
    })
}

fn write_memory_space(w: &mut Writer, m: &MemorySpace) {
    use MemorySpace::*;
    match m {
        CPUDRAM => w.u8(0),
        NPUHBM => w.u8(1),
        GpuHbm => w.u8(2),
        LocalSRAM => w.u8(3),
        NicRam => w.u8(4),
        RemoteHbm => w.u8(5),
        Custom(s) => {
            w.u8(6);
            w.sym(s);
        }
    }
}

fn read_memory_space(r: &mut Reader) -> Result<MemorySpace, String> {
    use MemorySpace::*;
    Ok(match r.u8()? {
        0 => CPUDRAM,
        1 => NPUHBM,
        2 => GpuHbm,
        3 => LocalSRAM,
        4 => NicRam,
        5 => RemoteHbm,
        6 => Custom(r.sym()?),
        t => return Err(format!("vxlib: bad MemorySpace tag {t}")),
    })
}

fn write_opt_memory_space(w: &mut Writer, o: &Option<MemorySpace>) {
    match o {
        None => w.u8(0),
        Some(m) => {
            w.u8(1);
            write_memory_space(w, m);
        }
    }
}

fn read_opt_memory_space(r: &mut Reader) -> Result<Option<MemorySpace>, String> {
    Ok(match r.u8()? {
        0 => None,
        1 => Some(read_memory_space(r)?),
        t => return Err(format!("vxlib: bad Option<MemorySpace> tag {t}")),
    })
}

/// Only the data-free topology variants (plus the named `Custom` and an indexed `GPU`) are
/// encodable so far; the ones carrying a dimension `Expr` (`NPU`/`AccCore`/`Slice`) return `Err`,
/// which fails the whole enclosing type closed rather than dropping the count.
///
/// `GPU` gained a device index, so tag 3 now carries one. A literal index is written; anything
/// else joins the `Err` group, since a device chosen at run time is not an interface fact. The
/// format tag is bumped alongside, so an artifact written before this is detected as stale rather
/// than read as `GPU[0]` followed by whatever came next.
fn write_topology(w: &mut Writer, t: &Topology) -> Result<(), String> {
    use Topology::*;
    match t {
        CPU => w.u8(0),
        AMX => w.u8(1),
        ANE => w.u8(2),
        GPU(e) => {
            let Expr::Number(n) = &**e else {
                return Err("vxlib: GPU device index is not a literal".into());
            };
            let idx: i64 = n
                .value
                .parse()
                .map_err(|_| "vxlib: GPU device index is not an integer".to_string())?;
            w.u8(3);
            w.u64(idx as u64);
        }
        CpuAvx512 => w.u8(4),
        CpuNeon => w.u8(5),
        Current => w.u8(6),
        Custom(s, None) => {
            w.u8(7);
            w.sym(s);
        }
        Custom(s, Some(e)) => {
            let idx = crate::arch::const_topology_index(e)
                .ok_or_else(|| format!("vxlib: device index of '{s}' is not a constant"))?;
            w.u8(8);
            w.sym(s);
            w.u64(idx as u64);
        }
        NPU(_) | AccCore(_) | Slice(..) => {
            return Err(
                "vxlib: topology carrying a dimension expression not yet serializable".into(),
            )
        }
    }
    Ok(())
}

fn read_topology(r: &mut Reader) -> Result<Topology, String> {
    use Topology::*;
    Ok(match r.u8()? {
        0 => CPU,
        1 => AMX,
        2 => ANE,
        3 => Topology::gpu(r.u64()? as i64),
        4 => CpuAvx512,
        5 => CpuNeon,
        6 => Current,
        7 => Custom(r.sym()?, None),
        8 => {
            let name = r.sym()?;
            Topology::declared_device(name, r.u64()? as i64)
        }
        t => return Err(format!("vxlib: bad Topology tag {t}")),
    })
}

fn write_opt_placement(w: &mut Writer, o: &Option<Placement>) -> Result<(), String> {
    match o {
        None => w.u8(0),
        Some(p) => {
            w.u8(match p.written() {
                Written::Space => 1,
                Written::Device => 2,
            });
            write_topology(w, &p.topology)?;
            write_memory_space(w, &p.space);
            w.u64(p.alignment.unwrap_or(0));
        }
    }
    Ok(())
}

fn read_opt_placement(r: &mut Reader) -> Result<Option<Placement>, String> {
    Ok(match r.u8()? {
        0 => None,
        tag @ (1 | 2) => {
            // Written topology-first; the space follows, so a declared space survives the
            // round trip rather than being re-derived from the device.
            let topology = read_topology(r)?;
            let space = read_memory_space(r)?;
            let written = if tag == 1 {
                Written::Space
            } else {
                Written::Device
            };
            let mut p = Placement::from_parts(topology, space, written);
            p.alignment = Some(r.u64()?).filter(|n| *n != 0);
            Some(p)
        }
        t => return Err(format!("vxlib: bad Option<Placement> tag {t}")),
    })
}

/// Encode a `syntax::Type`. The closed variants round-trip faithfully; the `Expr`-bearing paths
/// (a tensor with symbolic dimensions, `Const`, `Module`) return `Err` so the caller can skip the
/// enclosing signature rather than write a lossy type. See the module header.
fn write_type(w: &mut Writer, ty: &Type) -> Result<(), String> {
    use Type::*;
    match ty {
        Scalar(e) => {
            w.u8(0);
            write_element_type(w, e);
        }
        Struct(name, id) => {
            w.u8(1);
            w.sym(name);
            write_opt_typeid(w, id);
        }
        Enum(name, id) => {
            w.u8(2);
            w.sym(name);
            write_opt_typeid(w, id);
        }
        Generic(name, id) => {
            w.u8(3);
            w.sym(name);
            write_opt_typeid(w, id);
        }
        Ref(inner, mem) => {
            w.u8(4);
            write_type(w, inner)?;
            write_memory_space(w, mem);
        }
        Pointer(inner, mem, is_mut) => {
            w.u8(5);
            write_type(w, inner)?;
            write_opt_placement(w, mem)?;
            w.u8(*is_mut as u8);
        }
        Borrow {
            inner,
            mem_space,
            is_mut,
            region_id,
        } => {
            w.u8(6);
            write_type(w, inner)?;
            write_opt_memory_space(w, mem_space);
            w.u8(*is_mut as u8);
            w.u64(*region_id as u64);
        }
        Pinned(inner, top) => {
            w.u8(7);
            write_type(w, inner)?;
            write_topology(w, top)?;
        }
        Verified(inner) => {
            w.u8(8);
            write_type(w, inner)?;
        }
        Distinct(inner) => {
            w.u8(16);
            write_type(w, inner)?;
        }
        DisjointRanges(inner) => {
            w.u8(17);
            write_type(w, inner)?;
        }
        GenericInstance(base, args) => {
            w.u8(9);
            write_type(w, base)?;
            w.u64(args.len() as u64);
            for a in args {
                write_type(w, a)?;
            }
        }
        Function(params, ret, unsafe_fn) => {
            w.u8(10);
            w.u8(u8::from(*unsafe_fn));
            w.u64(params.len() as u64);
            for p in params {
                write_type(w, p)?;
            }
            write_type(w, ret)?;
        }
        Closure(params, ret) => {
            w.u8(11);
            w.u64(params.len() as u64);
            for p in params {
                write_type(w, p)?;
            }
            write_type(w, ret)?;
        }
        Simd(e, n) => {
            w.u8(12);
            write_element_type(w, e);
            w.u64(*n as u64);
        }
        Unknown => w.u8(14),
        // A dimension is `?` or a literal. A const-generic name or an arithmetic dimension
        // belongs to a template, and a template is not an interface.
        Tensor(e, dims, top) => {
            w.u8(15);
            write_element_type(w, e);
            write_opt_placement(w, top)?;
            w.u64(dims.len() as u64);
            for d in dims {
                match d {
                    Dim::Dyn(None) => w.u8(0),
                    Dim::Dyn(Some(name)) => {
                        w.u8(2);
                        w.sym(name);
                    }
                    Dim::Static(_) => {
                        let Some(v) = d.literal() else {
                            return Err("vxlib: tensor type with dimension expressions not \
                                        serializable"
                                .into());
                        };
                        w.u8(1);
                        w.sym(v);
                    }
                }
            }
        }
        Const(_) => return Err("vxlib: const-expression type not yet serializable".into()),
        Module(_, _) => return Err("vxlib: module type not serializable".into()),
    }
    Ok(())
}

fn read_type(r: &mut Reader) -> Result<Type, String> {
    if r.depth == MAX_TYPE_DEPTH {
        return Err(format!(
            "vxlib: a type nested more than {MAX_TYPE_DEPTH} deep"
        ));
    }
    r.depth += 1;
    let ty = read_type_at_this_depth(r);
    r.depth -= 1;
    ty
}

fn read_type_at_this_depth(r: &mut Reader) -> Result<Type, String> {
    use Type::*;
    Ok(match r.u8()? {
        0 => Scalar(read_element_type(r)?),
        1 => Struct(r.sym()?, read_opt_typeid(r)?),
        2 => Enum(r.sym()?, read_opt_typeid(r)?),
        3 => Generic(r.sym()?, read_opt_typeid(r)?),
        4 => {
            let inner = Box::new(read_type(r)?);
            Ref(inner, read_memory_space(r)?)
        }
        5 => {
            let inner = Box::new(read_type(r)?);
            let mem = read_opt_placement(r)?;
            let is_mut = r.u8()? != 0;
            Pointer(inner, mem, is_mut)
        }
        6 => {
            let inner = Box::new(read_type(r)?);
            let mem_space = read_opt_memory_space(r)?;
            let is_mut = r.u8()? != 0;
            let region_id = r.u64()? as usize;
            Borrow {
                inner,
                mem_space,
                is_mut,
                region_id,
            }
        }
        7 => {
            let inner = Box::new(read_type(r)?);
            Pinned(inner, read_topology(r)?)
        }
        8 => Verified(Box::new(read_type(r)?)),
        9 => {
            let base = Box::new(read_type(r)?);
            let n = r.count()?;
            let mut args = Vec::with_capacity(n);
            for _ in 0..n {
                args.push(read_type(r)?);
            }
            GenericInstance(base, args)
        }
        10 => {
            let unsafe_fn = r.u8()? != 0;
            let n = r.count()?;
            let mut params = Vec::with_capacity(n);
            for _ in 0..n {
                params.push(read_type(r)?);
            }
            let ret = Box::new(read_type(r)?);
            Function(params, ret, unsafe_fn)
        }
        11 => {
            let n = r.count()?;
            let mut params = Vec::with_capacity(n);
            for _ in 0..n {
                params.push(read_type(r)?);
            }
            let ret = Box::new(read_type(r)?);
            Closure(params, ret)
        }
        12 => Simd(read_element_type(r)?, r.u64()? as usize),
        // No type has tag 13. A `.vxlib` from an older compiler may hold it.
        14 => Unknown,
        15 => {
            let e = read_element_type(r)?;
            let top = read_opt_placement(r)?;
            let n = r.count()?;
            let mut dims = Vec::with_capacity(n);
            for _ in 0..n {
                dims.push(match r.u8()? {
                    0 => Dim::Dyn(None),
                    2 => Dim::Dyn(Some(r.sym()?)),
                    1 => Dim::Static(crate::syntax::Expr::Number(crate::syntax::NumberExpr::new(
                        r.sym()?.as_ref().to_string(),
                        Some(ElementType::I32),
                        crate::syntax::Span::default(),
                    ))),
                    t => return Err(format!("vxlib: bad Dim tag {t}")),
                });
            }
            Tensor(e, dims, top)
        }
        16 => Distinct(Box::new(read_type(r)?)),
        17 => DisjointRanges(Box::new(read_type(r)?)),
        t => return Err(format!("vxlib: bad Type tag {t}")),
    })
}

fn write_hir_instruction(w: &mut Writer, ins: &HirInstruction) {
    w.u64(ins.opcode as u32 as u64);
    w.u64(ins.operand1.0 as u64);
    w.u64(ins.operand2.0 as u64);
    w.u64(ins.type_idx.0 as u64);
    w.u64(ins.imm);
}

fn read_hir_instruction(r: &mut Reader) -> Result<HirInstruction, String> {
    let opcode_raw = r.u64()?;
    let opcode = u32::try_from(opcode_raw)
        .ok()
        .and_then(Opcode::from_u32)
        .ok_or_else(|| format!("vxlib: bad opcode discriminant {opcode_raw}"))?;
    let operand1 = Register(r.u64()? as u32);
    let operand2 = Register(r.u64()? as u32);
    let type_idx = TypeIdx(r.u64()? as u32);
    let imm = r.u64()?;
    Ok(HirInstruction {
        opcode,
        operand1,
        operand2,
        type_idx,
        imm,
    })
}

/// Encode a function body. Returns `Err` if the signature or any type-stream GID isn't portable
/// (an unencodable return/param type, or a per-compilation deferred generic GID) -- the caller then
/// skips it, so `body_of` declines rather than linking a body it can't resolve.
fn write_fn_body(w: &mut Writer, gid: &TypeId, body: &FnBody) -> Result<(), String> {
    if body.types.iter().any(|t| t.is_local_deferred()) {
        return Err("vxlib: body carries a deferred (generic-instantiation) GID".into());
    }
    let mut sig = Writer::new();
    write_type(&mut sig, &body.ret_ty)?;
    let mut params = Writer::new();
    for p in &body.params {
        write_type(&mut params, p)?;
    }
    // Signature encoded cleanly -- now commit the whole record.
    w.typeid(gid);
    w.sym(&body.name);
    w.u64(body.params.len() as u64);
    w.buf.extend_from_slice(&params.buf);
    w.buf.extend_from_slice(&sig.buf);
    w.u8(u8::from(body.exported));
    w.u64(body.hir.len() as u64);
    for ins in &body.hir {
        write_hir_instruction(w, ins);
    }
    w.u64(body.types.len() as u64);
    for t in &body.types {
        w.typeid(t);
    }
    Ok(())
}

fn read_fn_body(r: &mut Reader) -> Result<(TypeId, FnBody), String> {
    let gid = r.typeid()?;
    let name = r.sym()?;
    let n_params = r.count()?;
    let mut params = Vec::with_capacity(n_params);
    for _ in 0..n_params {
        params.push(read_type(r)?);
    }
    let ret_ty = read_type(r)?;
    let exported = r.u8()? != 0;
    let n_hir = r.count()?;
    let mut hir = Vec::with_capacity(n_hir);
    for _ in 0..n_hir {
        hir.push(read_hir_instruction(r)?);
    }
    let n_types = r.count()?;
    let mut types = Vec::with_capacity(n_types);
    for _ in 0..n_types {
        types.push(r.typeid()?);
    }
    Ok((
        gid,
        FnBody {
            name,
            params,
            ret_ty,
            exported,
            hir,
            types,
        },
    ))
}

/// Encode a `FnSig`'s payload (everything after its name/gid/receiver): the param count, each param
/// type, the return type, the 1-byte return-provenance code (#265 step 7), `unsafe`, the length of
/// a `valid` result, the level, and the name of the file. `Err` (with the codec's
/// reason) if any param or the return type is not encodable yet, so the caller skips the whole
/// signature — fail-closed, matching the body codec — and can report *why* it was dropped (#292).
fn encode_sig_record(sig: &FnSig) -> Result<Vec<u8>, String> {
    let mut rec = Writer::new();
    rec.u64(sig.params.len() as u64);
    for p in &sig.params {
        write_type(&mut rec, p)?;
    }
    write_type(&mut rec, &sig.ret_ty)?;
    rec.u8(sig.ret_prov);
    rec.u8(u8::from(sig.is_unsafe));
    // The length of an `ensures valid(return, n)`: none, a parameter or a number.
    use crate::hir::check::pointer_clauses::Length;
    match &sig.ret_valid {
        None | Some(Length::Other) => rec.u8(0),
        Some(Length::Param(i)) => {
            rec.u8(1);
            rec.u64(*i as u64);
        }
        Some(Length::Constant(c)) => {
            rec.u8(2);
            rec.u64(*c as u64);
        }
    }
    write_level(&mut rec, sig.visibility, &sig.file);
    Ok(rec.buf)
}

/// The level of an item and the name of its file.
fn write_level(w: &mut Writer, visibility: crate::gid::Visibility, file: &Option<Symbol>) {
    write_visibility(w, visibility);
    match file {
        None => w.u8(0),
        Some(file) => {
            w.u8(1);
            w.sym(file);
        }
    }
}

/// A level: of an item, or of a field to read or to change it.
fn write_visibility(w: &mut Writer, visibility: crate::gid::Visibility) {
    w.u8(match visibility {
        crate::gid::Visibility::Private => 0,
        crate::gid::Visibility::Package => 1,
        crate::gid::Visibility::Public => 2,
    });
}

/// Reads what [`write_visibility`] wrote for an item of the kind `what`.
fn read_visibility(r: &mut Reader, what: &str) -> Result<crate::gid::Visibility, String> {
    match r.u8()? {
        0 => Ok(crate::gid::Visibility::Private),
        1 => Ok(crate::gid::Visibility::Package),
        2 => Ok(crate::gid::Visibility::Public),
        tag => Err(format!("the level of a {what} has the tag {tag}")),
    }
}

/// Reads what [`write_level`] wrote for an item of the kind `what`.
fn read_level(
    r: &mut Reader,
    what: &str,
) -> Result<(crate::gid::Visibility, Option<Symbol>), String> {
    let visibility = read_visibility(r, what)?;
    let file = match r.u8()? {
        0 => None,
        1 => Some(r.sym()?),
        tag => return Err(format!("the file of a {what} has the tag {tag}")),
    };
    Ok((visibility, file))
}

/// Reads the level of a struct or an enum.
fn read_type_level(r: &mut Reader, what: &str) -> Result<TypeLevel, String> {
    let (visibility, file) = read_level(r, what)?;
    Ok(TypeLevel { visibility, file })
}

/// Decode the payload written by [`encode_sig_record`] into the signature of the function `gid`.
/// The caller reads the name/gid/receiver that precede it.
fn read_sig_record(r: &mut Reader, gid: TypeId) -> Result<FnSig, String> {
    let n_params = r.count()?;
    let mut params = Vec::new();
    for _ in 0..n_params {
        params.push(read_type(r)?);
    }
    let ret_ty = read_type(r)?;
    let ret_prov = r.u8()?;
    let is_unsafe = r.u8()? != 0;
    use crate::hir::check::pointer_clauses::Length;
    let ret_valid = match r.u8()? {
        0 => None,
        1 => Some(Length::Param(r.u64()? as usize)),
        2 => Some(Length::Constant(r.u64()? as i64)),
        tag => return Err(format!("the length of a `valid` result has the tag {tag}")),
    };
    let (visibility, file) = read_level(r, "function")?;
    Ok(FnSig {
        gid,
        params,
        ret_ty,
        ret_prov,
        is_unsafe,
        ret_valid,
        visibility,
        file,
    })
}

/// One table's encode/skip accounting for a `serialize_registry_interface` run (#292).
#[derive(Debug)]
pub struct TableReport {
    pub table: &'static str,
    pub encoded: usize,
    /// Each fail-closed skip: the entry's display name and the codec error that excluded it.
    pub skipped: Vec<(String, String)>,
}

/// What one interface emit encoded vs skipped, per skipping-capable table (#292). The skips are
/// fail-closed and correct — a half-encoded signature would be worse — but they used to be
/// *silent*: the producer printed only a byte count, and the omission surfaced later, in a
/// different compilation, as an unrelated-looking "not found". `Display` renders the summary the
/// driver prints under the "Wrote module interface" line.
#[derive(Debug)]
pub struct InterfaceEmitReport {
    pub tables: Vec<TableReport>,
}

impl InterfaceEmitReport {
    pub fn total_skipped(&self) -> usize {
        self.tables.iter().map(|t| t.skipped.len()).sum()
    }
}

impl std::fmt::Display for InterfaceEmitReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let counts = self
            .tables
            .iter()
            .map(|t| format!("{} {}/{}", t.table, t.encoded, t.encoded + t.skipped.len()))
            .collect::<Vec<_>>()
            .join("  ");
        write!(f, "  {}", counts)?;
        match self.total_skipped() {
            0 => write!(f, "  (nothing skipped)")?,
            n => write!(
                f,
                "  ({} entr{} skipped)",
                n,
                if n == 1 { "y" } else { "ies" }
            )?,
        }
        for t in &self.tables {
            for (entry, reason) in &t.skipped {
                write!(f, "\n  skipped {} '{}': {}", t.table, entry, reason)?;
            }
        }
        Ok(())
    }
}

/// Serialize the frozen registry's import-oracle interface to a versioned byte buffer. Covers the
/// identity (`module_indices`), structural-layout (`layouts`), signature (`fn_sigs` / `methods`), and
/// flat-HIR-body (`bodies`) tables. Keys are sorted so the output is byte-reproducible for the same
/// registry.
pub fn serialize_registry_interface(reg: &ImmutableGlobalRegistry) -> Vec<u8> {
    serialize_registry_interface_reporting(reg).0
}

/// [`serialize_registry_interface`] plus the per-table encoded/skipped accounting, so the emit path
/// can surface an incomplete artifact at produce time instead of letting it fail later, elsewhere,
/// as a "not found" (#292).
pub fn serialize_registry_interface_reporting(
    reg: &ImmutableGlobalRegistry,
) -> (Vec<u8>, InterfaceEmitReport) {
    let mut w = Writer::new();
    w.buf.extend_from_slice(VXLIB_MAGIC);
    w.u64(crate::hash::compute_module_hash(VXLIB_FORMAT_TAG));

    // module_indices: sorted by module hash, then by symbol name, for a deterministic artifact.
    let mut modules: Vec<(&u64, &FxHashMap<crate::symbol::Symbol, TypeId>)> =
        reg.module_indices.iter().collect();
    modules.sort_by_key(|(h, _)| **h);
    w.u64(modules.len() as u64);
    for (mod_hash, by_name) in modules {
        w.u64(*mod_hash);
        let mut entries: Vec<(&crate::symbol::Symbol, &TypeId)> = by_name.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        w.u64(entries.len() as u64);
        for (name, gid) in entries {
            w.sym(name);
            w.typeid(gid);
        }
    }

    // layouts: sorted by GID words.
    let mut defs: Vec<&TypeDefinition> = reg.layouts.values().collect();
    defs.sort_by_key(|d| d.id.words);
    w.u64(defs.len() as u64);
    for def in defs {
        write_type_definition(&mut w, def);
    }

    // fn_sigs: sorted by name. A signature whose return type isn't encodable yet is skipped, so the
    // count is written after the entries are built (see the module header).
    let mut fns: Vec<(&Symbol, &FnSig)> = reg.fn_sigs.iter().collect();
    fns.sort_by(|a, b| a.0.cmp(b.0));
    let mut sub = Writer::new();
    let mut n = 0u64;
    let mut fn_report = TableReport {
        table: "fn_sigs",
        encoded: 0,
        skipped: Vec::new(),
    };
    for (name, sig) in fns {
        // Encode params + return type + provenance code into a record; include the entry only if
        // every type is encodable (an unencodable param/return skips the whole signature).
        match encode_sig_record(sig) {
            Ok(rec) => {
                sub.sym(name);
                sub.typeid(&sig.gid);
                sub.buf.extend_from_slice(&rec);
                n += 1;
                fn_report.encoded += 1;
            }
            Err(reason) => fn_report.skipped.push((name.to_string(), reason)),
        }
    }
    w.u64(n);
    w.buf.extend_from_slice(&sub.buf);

    // methods: sorted by (receiver GID, method name). Same skip-on-unencodable-return policy.
    let mut meths: Vec<(&(TypeId, Symbol), &FnSig)> = reg.methods.iter().collect();
    meths.sort_by(|a, b| a.0 .0.words.cmp(&b.0 .0.words).then(a.0 .1.cmp(&b.0 .1)));
    let mut sub = Writer::new();
    let mut n = 0u64;
    let mut meth_report = TableReport {
        table: "methods",
        encoded: 0,
        skipped: Vec::new(),
    };
    for ((recv, name), sig) in meths {
        match encode_sig_record(sig) {
            Ok(rec) => {
                sub.typeid(recv);
                sub.sym(name);
                sub.typeid(&sig.gid);
                sub.buf.extend_from_slice(&rec);
                n += 1;
                meth_report.encoded += 1;
            }
            Err(reason) => meth_report
                .skipped
                .push((format!("{}.{}", nominal_name(reg, recv), name), reason)),
        }
    }
    w.u64(n);
    w.buf.extend_from_slice(&sub.buf);

    // bodies: sorted by GID words. A non-portable body (unencodable signature or a deferred generic
    // GID) is skipped, so the count is written after the encodable entries are built.
    let mut bodies: Vec<(&TypeId, &FnBody)> = reg.bodies.iter().collect();
    bodies.sort_by_key(|(gid, _)| gid.words);
    let mut sub = Writer::new();
    let mut n = 0u64;
    let mut body_report = TableReport {
        table: "bodies",
        encoded: 0,
        skipped: Vec::new(),
    };
    for (gid, body) in bodies {
        let mut one = Writer::new();
        match write_fn_body(&mut one, gid, body) {
            Ok(()) => {
                sub.buf.extend_from_slice(&one.buf);
                n += 1;
                body_report.encoded += 1;
            }
            Err(reason) => body_report.skipped.push((body.name.to_string(), reason)),
        }
    }
    w.u64(n);
    w.buf.extend_from_slice(&sub.buf);

    // structs: each struct's declared (un-erased) field AST `Type`s + generic parameters (#219) — the
    // `StructFields` a downstream compile needs to type member access on an imported struct without
    // its AST. Keyed by the struct's GID (#291), sorted by GID words; a struct with an un-encodable
    // field type is skipped (fail-closed).
    let mut structs: Vec<(&TypeId, &StructFields)> = reg.structs.iter().collect();
    structs.sort_by_key(|(g, _)| g.words);
    let mut sub = Writer::new();
    let mut n = 0u64;
    let mut struct_report = TableReport {
        table: "structs",
        encoded: 0,
        skipped: Vec::new(),
    };
    for (gid, sf) in structs {
        // Another program could write the fields of a struct with an invariant if the interface
        // carried the struct without its invariant.
        if reg.structs_with_invariants.contains(gid) {
            struct_report.skipped.push((
                nominal_name(reg, gid),
                "it has an invariant, and an interface cannot carry one yet".to_string(),
            ));
            continue;
        }
        let mut rec = Writer::new();
        rec.u64(sf.generics.len() as u64);
        for g in &sf.generics {
            rec.sym(g);
        }
        write_level(&mut rec, sf.level.visibility, &sf.level.file);
        rec.u64(sf.fields.len() as u64);
        let mut failed: Option<(String, String)> = None;
        for (fname, fty) in &sf.fields {
            rec.sym(fname);
            if let Err(reason) = write_type(&mut rec, fty) {
                failed = Some((
                    format!("{} (field '{}')", nominal_name(reg, gid), fname),
                    reason,
                ));
                break;
            }
            let level = sf.field_level(fname).expect("the field is in the struct");
            write_visibility(&mut rec, level.read);
            write_visibility(&mut rec, level.write);
        }
        match failed {
            None => {
                match &sf.elements {
                    Some(elements) => {
                        rec.u64(1);
                        rec.sym(&elements.data);
                        rec.sym(&elements.len);
                    }
                    None => rec.u64(0),
                }
                sub.typeid(gid);
                sub.buf.extend_from_slice(&rec.buf);
                n += 1;
                struct_report.encoded += 1;
            }
            Some(entry) => struct_report.skipped.push(entry),
        }
    }
    w.u64(n);
    w.buf.extend_from_slice(&sub.buf);

    // enums: each data-free enum's variants, sorted by enum name. Every variant is written with
    // its number, so the numbers survive even if the list is ever reordered.
    let mut enums: Vec<_> = reg.enum_variants.iter().collect();
    enums.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
    w.u64(enums.len() as u64);
    for (name, variants) in &enums {
        w.sym(name);
        let level = reg
            .enum_levels
            .get(*name)
            .unwrap_or_else(|| panic!("the enum {name} has no level"));
        write_level(&mut w, level.visibility, &level.file);
        w.u64(variants.len() as u64);
        for (i, v) in variants.iter().enumerate() {
            w.sym(v);
            w.u64(i as u64);
        }
    }
    let enum_report = TableReport {
        table: "enums",
        encoded: enums.len(),
        skipped: Vec::new(),
    };

    // traits: each trait's level, type parameters, associated types and method signatures,
    // sorted by name.
    let mut traits: Vec<_> = reg.traits.iter().collect();
    traits.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
    let mut sub = Writer::new();
    let mut n = 0u64;
    let mut trait_report = TableReport {
        table: "traits",
        encoded: 0,
        skipped: Vec::new(),
    };
    for (name, t) in traits {
        let mut rec = Writer::new();
        match write_trait(&mut rec, t) {
            Ok(()) => {
                sub.sym(name);
                sub.buf.extend_from_slice(&rec.buf);
                n += 1;
                trait_report.encoded += 1;
            }
            Err(reason) => trait_report.skipped.push((name.to_string(), reason)),
        }
    }
    w.u64(n);
    w.buf.extend_from_slice(&sub.buf);

    // consts: each `const` with a number or `bool` type, with its level and value, sorted by name.
    let mut consts: Vec<_> = reg.consts.iter().collect();
    consts.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
    let mut const_report = TableReport {
        table: "consts",
        encoded: 0,
        skipped: Vec::new(),
    };
    // A program can name only a `pub` const, so the file holds no other value.
    let kept: Vec<_> = (consts.into_iter())
        .filter_map(|(name, c)| match &c.value {
            _ if c.level.visibility != crate::gid::Visibility::Public => Some((name, c, None)),
            Ok(value) => Some((name, c, Some(value))),
            Err(reason) => {
                const_report
                    .skipped
                    .push((name.to_string(), reason.clone()));
                None
            }
        })
        .collect();
    w.u64(kept.len() as u64);
    for (name, c, value) in kept {
        w.sym(name);
        write_level(&mut w, c.level.visibility, &c.level.file);
        write_element_type(&mut w, &c.ty);
        w.u8(value.is_some() as u8);
        if let Some(value) = value {
            w.sym(value);
        }
        const_report.encoded += 1;
    }

    let report = InterfaceEmitReport {
        tables: vec![
            fn_report,
            meth_report,
            body_report,
            struct_report,
            enum_report,
            trait_report,
            const_report,
        ],
    };
    (w.buf, report)
}

/// The record of the trait `t`, after its name. `Err` names a type that the interface cannot
/// hold.
fn write_trait(w: &mut Writer, t: &crate::registry::TraitSig) -> Result<(), String> {
    write_level(w, t.level.visibility, &t.level.file);
    w.u8(t.sealed as u8);
    for names in [&t.generics, &t.assoc_types] {
        w.u64(names.len() as u64);
        for name in names {
            w.sym(name);
        }
    }
    w.u64(t.methods.len() as u64);
    for m in &t.methods {
        w.sym(&m.name);
        w.u8(m.has_default as u8);
        w.u64(m.params.len() as u64);
        for ty in m.params.iter().chain(std::iter::once(&m.ret_ty)) {
            write_type(w, ty).map_err(|reason| format!("method `{}`: {reason}", m.name))?;
        }
    }
    Ok(())
}

fn read_trait(r: &mut Reader) -> Result<crate::registry::TraitSig, String> {
    let level = read_type_level(r, "trait")?;
    let sealed = match r.u8()? {
        0 => false,
        1 => true,
        tag => return Err(format!("vxlib: a trait has the sealed tag {tag}")),
    };
    let mut names = || -> Result<Vec<crate::symbol::Symbol>, String> {
        (0..r.count()?).map(|_| r.sym()).collect()
    };
    let generics = names()?;
    let assoc_types = names()?;
    let mut methods = Vec::new();
    for _ in 0..r.count()? {
        let name = r.sym()?;
        let has_default = match r.u8()? {
            0 => false,
            1 => true,
            tag => {
                return Err(format!(
                    "vxlib: the method `{name}` has the default tag {tag}"
                ))
            }
        };
        let params = (0..r.count()?)
            .map(|_| read_type(r))
            .collect::<Result<Vec<_>, _>>()?;
        let ret_ty = read_type(r)?;
        methods.push(crate::registry::TraitMethodSig {
            name,
            params,
            ret_ty,
            has_default,
        });
    }
    Ok(crate::registry::TraitSig {
        level,
        sealed,
        generics,
        assoc_types,
        methods,
    })
}

/// The value `value` of the `const` `name` of the type `ty`: `true` or `false` for a `bool`, and a
/// number for a number type. The checker puts the value in place of the name, so other text is
/// an error.
fn read_const_value(
    name: &crate::symbol::Symbol,
    ty: &crate::syntax::ElementType,
    value: crate::symbol::Symbol,
) -> Result<crate::symbol::Symbol, String> {
    let text: &str = value.as_ref();
    let digits = text.strip_prefix('-').unwrap_or(text);
    let number = digits.starts_with(|c: char| c.is_ascii_digit())
        && (digits.chars()).all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-'))
        && digits.parse::<f64>().is_ok();
    let fits = match ty {
        crate::syntax::ElementType::Bool => matches!(text, "true" | "false"),
        t if t.is_float() => number,
        t if t.int_bits().is_some() => text.parse::<i128>().is_ok(),
        _ => false,
    };
    match fits {
        true => Ok(value),
        false => Err(format!(
            "vxlib: the `const` `{name}` has the value `{value}`, which is not a `{ty}` literal"
        )),
    }
}

/// A nominal type's display name for skip reporting: the layout's name when the registry has one,
/// else the GID's debug form (better an opaque-but-unique identity than nothing).
fn nominal_name(reg: &ImmutableGlobalRegistry, gid: &TypeId) -> String {
    reg.layouts
        .get(gid)
        .map(|d| d.name.clone())
        .unwrap_or_else(|| format!("{:?}", gid.words))
}

/// Rebuild a queryable [`ImmutableGlobalRegistry`] from bytes produced by
/// [`serialize_registry_interface`]. Each `fn_sigs` / `methods` entry carries its params, return type,
/// and return-provenance code (#265 step 7). Returns `Err` on a bad magic, a format-version mismatch
/// (stale artifact), or a truncated buffer -- never a silent misread.
pub fn deserialize_registry_interface(bytes: &[u8]) -> Result<ImmutableGlobalRegistry, String> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != VXLIB_MAGIC {
        return Err("vxlib: bad magic (not a Vx module interface)".to_string());
    }
    let stamp = r.u64()?;
    if stamp != crate::hash::compute_module_hash(VXLIB_FORMAT_TAG) {
        return Err("vxlib: format version mismatch (stale or incompatible artifact)".to_string());
    }

    let mut module_indices: FxHashMap<u64, FxHashMap<crate::symbol::Symbol, TypeId>> =
        FxHashMap::default();
    let n_modules = r.u64()?;
    for _ in 0..n_modules {
        let mod_hash = r.u64()?;
        let n_entries = r.u64()?;
        let mut by_name = FxHashMap::default();
        for _ in 0..n_entries {
            let name = r.sym()?;
            let gid = r.typeid()?;
            by_name.insert(name, gid);
        }
        module_indices.insert(mod_hash, by_name);
    }

    let mut layouts: FxHashMap<TypeId, TypeDefinition> = FxHashMap::default();
    let n_defs = r.u64()?;
    for _ in 0..n_defs {
        let def = read_type_definition(&mut r)?;
        layouts.insert(def.id, def);
    }

    let mut fn_sigs: FxHashMap<Symbol, FnSig> = FxHashMap::default();
    let n_fns = r.u64()?;
    for _ in 0..n_fns {
        let name = r.sym()?;
        let gid = r.typeid()?;
        fn_sigs.insert(name, read_sig_record(&mut r, gid)?);
    }

    let mut methods: FxHashMap<(TypeId, Symbol), FnSig> = FxHashMap::default();
    let n_meths = r.u64()?;
    for _ in 0..n_meths {
        let recv = r.typeid()?;
        let name = r.sym()?;
        let gid = r.typeid()?;
        methods.insert((recv, name), read_sig_record(&mut r, gid)?);
    }

    let mut bodies: FxHashMap<TypeId, FnBody> = FxHashMap::default();
    let n_bodies = r.u64()?;
    for _ in 0..n_bodies {
        let (gid, body) = read_fn_body(&mut r)?;
        bodies.insert(gid, body);
    }

    // structs: declared field AST types + generics, GID-keyed (#291), so imported struct member
    // access types the same as a local struct (#219). Mirrors the serializer's per-struct record.
    let mut structs: FxHashMap<TypeId, StructFields> = FxHashMap::default();
    let n_structs = r.u64()?;
    for _ in 0..n_structs {
        let gid = r.typeid()?;
        let n_generics = r.count()?;
        let mut generics = Vec::new();
        for _ in 0..n_generics {
            generics.push(r.sym()?);
        }
        let level = read_type_level(&mut r, "struct")?;
        let n_fields = r.count()?;
        let mut fields = Vec::new();
        let mut field_levels = Vec::new();
        for _ in 0..n_fields {
            let fname = r.sym()?;
            let fty = read_type(&mut r)?;
            let read = read_visibility(&mut r, "field")?;
            let write = read_visibility(&mut r, "field")?;
            if write > read {
                return Err(format!(
                    "the field `{fname}` has a level to change it above its level to read it"
                ));
            }
            fields.push((fname, fty));
            field_levels.push(crate::syntax::FieldLevel { read, write });
        }
        let has_elements = r.u64()?;
        let elements = match has_elements {
            0 => None,
            1 => {
                let data = r.sym()?;
                let len = r.sym()?;
                Some(crate::syntax::StructElements { data, len })
            }
            other => {
                return Err(format!(
                    "vxlib: struct has an invalid elements attribute flag {other}"
                ));
            }
        };
        if let Some(ref elements) = elements {
            if elements.data == elements.len {
                return Err("vxlib: the elements attribute names one field twice".to_string());
            }
            if !fields.iter().any(|(name, _)| *name == elements.data) {
                return Err(format!(
                    "vxlib: the elements attribute names a missing field `{}`",
                    elements.data
                ));
            }
            if !fields.iter().any(|(name, _)| *name == elements.len) {
                return Err(format!(
                    "vxlib: the elements attribute names a missing field `{}`",
                    elements.len
                ));
            }
            if fields
                .iter()
                .any(|(name, _)| name.as_ref() == crate::syntax::StructElements::PATH)
            {
                return Err("vxlib: an annotated struct has a field named `elements`".to_string());
            }
        }
        structs.insert(
            gid,
            StructFields {
                generics,
                level,
                fields,
                field_levels,
                elements,
            },
        );
    }

    let mut enum_variants = FxHashMap::default();
    let mut enum_levels = FxHashMap::default();
    let n_enums = r.u64()?;
    for _ in 0..n_enums {
        let name = r.sym()?;
        enum_levels.insert(name.clone(), read_type_level(&mut r, "enum")?);
        let n_variants = r.count()?;
        let mut variants = vec![None; n_variants];
        for _ in 0..n_variants {
            let v = r.sym()?;
            let i = r.u64()? as usize;
            let slot = variants
                .get_mut(i)
                .ok_or_else(|| format!("vxlib: enum {name} has a variant numbered {i}"))?;
            if slot.replace(v).is_some() {
                return Err(format!("vxlib: enum {name} numbers two variants {i}"));
            }
        }
        // n distinct numbers below n: every slot is filled.
        let variants: Vec<_> = variants.into_iter().map(|v| v.expect("filled")).collect();
        enum_variants.insert(name, variants);
    }

    let mut traits = FxHashMap::default();
    for _ in 0..r.u64()? {
        let name = r.sym()?;
        traits.insert(name, read_trait(&mut r)?);
    }

    let mut consts = FxHashMap::default();
    for _ in 0..r.u64()? {
        let name = r.sym()?;
        let level = read_type_level(&mut r, "const")?;
        let ty = read_element_type(&mut r)?;
        let value = match r.u8()? {
            0 => Err("the interface holds the value of a `pub` `const` only".to_string()),
            1 => Ok(read_const_value(&name, &ty, r.sym()?)?),
            tag => {
                return Err(format!(
                    "vxlib: the `const` `{name}` has the value tag {tag}"
                ))
            }
        };
        consts.insert(name, crate::registry::ConstSig { level, ty, value });
    }

    let layout_by_base_name = LayoutNameIndex::build(&layouts);
    let aggregate_identities = std::sync::Arc::new(
        crate::layout::identity::AggregateIdentities::from_layouts(&layouts),
    );
    Ok(ImmutableGlobalRegistry {
        aggregate_identities,
        layouts,
        module_indices,
        fn_sigs,
        methods,
        bodies,
        enum_variants,
        enum_levels,
        structs,
        // The writer leaves out each struct with an invariant.
        structs_with_invariants: Default::default(),
        // Data-carrying enum decls are not serialized into a `.vxlib` yet; constructing/matching a
        // monomorphized imported enum then falls back to the AST path (#242).
        enum_data: FxHashMap::default(),
        merge_state: Default::default(),
        traits,
        consts,
        // `const` tables are not serialized into a `.vxlib` yet.
        const_tables: Default::default(),
        layout_by_base_name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::ModuleInterface;

    #[rstest::rstest]
    #[case::write(true)]
    #[case::read(false)]
    fn enum_payload_instruction_keeps_its_wire_fields(#[case] write: bool) {
        let instruction = HirInstruction::new(
            Opcode::EnumPayloadLoad,
            Register(5),
            Register(0),
            TypeIdx(3),
            0x0000_000b_0000_0007,
        );
        let bytes: Vec<_> = [70_u64, 5, 0, 3, 0x0000_000b_0000_0007]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        if write {
            let mut writer = Writer::new();
            write_hir_instruction(&mut writer, &instruction);
            assert_eq!(
                writer.buf, bytes,
                "serialized enum payload fields must preserve the immediate"
            );
        } else {
            assert_eq!(
                read_hir_instruction(&mut Reader::new(&bytes)),
                Ok(instruction),
                "decoded enum payload fields must preserve the immediate"
            );
        }
    }

    #[rstest::rstest]
    #[case::second_gpu(Placement::on(Topology::gpu(1)))]
    #[case::gpu_memory(Placement::at(MemorySpace::GpuHbm))]
    fn a_placement_keeps_the_half_that_the_source_wrote(#[case] placement: Placement) {
        let mut writer = Writer::new();
        write_opt_placement(&mut writer, &Some(placement.clone())).unwrap();
        let restored = read_opt_placement(&mut Reader::new(&writer.buf))
            .unwrap()
            .unwrap();
        assert_eq!(restored, placement);
        assert_eq!(restored.written(), placement.written());
    }

    #[test]
    fn previous_offset_only_field_format_is_rejected() {
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        let mut bytes = serialize_registry_interface(&registry);
        bytes[4..12].copy_from_slice(
            &crate::hash::compute_module_hash("vxlib-interface-v17").to_le_bytes(),
        );
        assert_eq!(
            deserialize_registry_interface(&bytes).err(),
            Some("vxlib: format version mismatch (stale or incompatible artifact)".into())
        );
    }

    #[rstest::rstest]
    #[case::load(Opcode::FieldLoad)]
    #[case::store(Opcode::FieldStore)]
    #[case::address(Opcode::FieldAddr)]
    fn indexed_field_instructions_round_trip(#[case] opcode: Opcode) {
        let instruction = HirInstruction::new(
            opcode,
            Register(5),
            Register(0),
            TypeIdx(3),
            crate::bytecode::encode_field_index(2),
        );
        let mut writer = Writer::new();
        write_hir_instruction(&mut writer, &instruction);
        let restored = read_hir_instruction(&mut Reader::new(&writer.buf)).unwrap();
        assert_eq!(
            crate::bytecode::decode_field_index(restored.imm),
            2,
            "the restored instruction must select field 2"
        );
        assert_eq!(
            read_hir_instruction(&mut Reader::new(&writer.buf)),
            Ok(instruction),
            "artifact instructions must retain the field index flag and index"
        );
    }

    #[test]
    fn artifacts_without_aggregate_layout_checks_are_rejected() {
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        let mut bytes = serialize_registry_interface(&registry);
        bytes[4..12].copy_from_slice(
            &crate::hash::compute_module_hash("vxlib-interface-v18").to_le_bytes(),
        );
        assert_eq!(
            deserialize_registry_interface(&bytes).err(),
            Some("vxlib: format version mismatch (stale or incompatible artifact)".into()),
            "artifacts without aggregate layout checks require rebuilding"
        );
    }

    #[test]
    fn aggregate_layout_checks_survive_artifact_serialization() {
        let instruction = HirInstruction::new(
            Opcode::CheckAggregate,
            Register(5),
            Register(0),
            TypeIdx(3),
            0,
        );
        let mut writer = Writer::new();
        write_hir_instruction(&mut writer, &instruction);
        assert_eq!(
            read_hir_instruction(&mut Reader::new(&writer.buf)),
            Ok(instruction),
            "imported functions must retain their aggregate layout checks"
        );
    }

    #[test]
    fn previous_enum_field_load_format_is_rejected() {
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        let mut bytes = serialize_registry_interface(&registry);
        bytes[4..12].copy_from_slice(
            &crate::hash::compute_module_hash("vxlib-interface-v15").to_le_bytes(),
        );
        assert_eq!(
            deserialize_registry_interface(&bytes).err(),
            Some("vxlib: format version mismatch (stale or incompatible artifact)".into()),
            "old enum field-load instructions must not be interpreted as ordinary field loads"
        );
    }

    #[test]
    fn library_with_enum_typed_field_reads_is_rejected() {
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        let mut bytes = serialize_registry_interface(&registry);
        bytes[4..12].copy_from_slice(
            &crate::hash::compute_module_hash("vxlib-interface-v22").to_le_bytes(),
        );
        assert_eq!(
            deserialize_registry_interface(&bytes).err(),
            Some("vxlib: format version mismatch (stale or incompatible artifact)".into()),
            "a v22 library reads an enum field with the enum type, not i32, and must be rebuilt"
        );
    }

    #[test]
    fn previous_enum_storage_format_is_rejected() {
        let registry = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        let mut bytes = serialize_registry_interface(&registry);
        bytes[4..12].copy_from_slice(
            &crate::hash::compute_module_hash("vxlib-interface-v16").to_le_bytes(),
        );
        assert_eq!(
            deserialize_registry_interface(&bytes).err(),
            Some("vxlib: format version mismatch (stale or incompatible artifact)".into()),
            "cached enum field offsets must not survive a storage-layout change"
        );
    }

    /// `usize` has a tag of its own in a `.vxlib`, and reads back as `usize`, not `u64`.
    #[test]
    fn usize_round_trips_through_its_tag() {
        let mut w = Writer::new();
        write_element_type(&mut w, &ElementType::USize);
        assert_eq!(
            read_element_type(&mut Reader::new(&w.buf)),
            Ok(ElementType::USize)
        );
    }

    fn parse_and_resolve(path: &str, src: &str) -> crate::syntax::VxModule {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut prog = parser.parse().expect("parse failed");
        prog.module_path = path.into();
        let mut mods = vec![prog];
        let symbol_map = crate::resolver::build_symbol_map(&mods);
        mods[0].resolve_names(&symbol_map, &[]);
        mods.pop().unwrap()
    }

    #[test]
    fn aggregate_identity_survives_interface_loading_and_merging() {
        let module = parse_and_resolve(
            "crate::identity",
            "struct Node { value: i32 } struct Holder<T> { value: T }",
        );
        let original = crate::pipeline::build_frozen_registry(&[module]).unwrap();
        let bytes = serialize_registry_interface(&original);
        let loaded = deserialize_registry_interface(&bytes).unwrap();
        let argument = crate::syntax::Type::Pointer(
            Box::new(crate::syntax::Type::Struct("Node".into(), None)),
            None,
            false,
        );
        let key = |registry: &ImmutableGlobalRegistry| {
            crate::hir::flatten::struct_instance_gid(
                "Holder",
                std::slice::from_ref(&argument),
                registry.aggregate_identities(),
            )
            .expect("declarations have a generated identity")
        };
        let expected = key(&original);
        assert_eq!(
            key(&loaded),
            expected,
            "loaded declarations retain aggregate identity"
        );
        let mut merged = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        merged.merge_from(loaded);
        assert_eq!(
            key(&merged),
            expected,
            "merged declarations retain aggregate identity"
        );
    }

    /// The registry interface survives a serialize -> file -> load -> deserialize round trip: the
    /// rebuilt registry answers `resolve_type` / `layout_of` identically to the original (#220,
    /// acceptance: "serialize a registry, deserialize, assert resolve_* returns identical results").
    #[test]
    fn registry_interface_round_trips_through_a_file() {
        let m = parse_and_resolve(
            "crate::m",
            "struct Pair { a: i8, b: i32 }\n\
             struct Wrap { flag: i8, inner: Pair }\n\
             enum Color { Red, Green, Blue }",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");

        // Serialize is deterministic (sorted keys) -- the same registry yields byte-identical output.
        let bytes = serialize_registry_interface(&reg);
        assert_eq!(
            bytes,
            serialize_registry_interface(&reg),
            "serialization is stable"
        );

        // Round-trip through the VxMetadata container on disk (dictionary + interface section).
        let dict: Vec<TypeId> = reg.layouts.keys().copied().collect();
        let path = std::env::temp_dir().join(format!("vx_iface_{}.vxlib", std::process::id()));
        VxMetadata::save_with_interface(&dict, &bytes, &path).expect("save");
        let buffer = fs::read(&path).expect("read");
        let loaded = VxMetadata::load_from_buffer(&buffer).expect("load");
        assert_eq!(loaded.interface_data, bytes.as_slice());
        let round = deserialize_registry_interface(loaded.interface_data).expect("deserialize");
        let _ = fs::remove_file(&path);

        // resolve_type + layout_of parity for every nominal the module defines.
        let hash = crate::hash::compute_module_hash("crate::m");
        for name in ["Pair", "Wrap", "Color"] {
            let sym = Symbol::from(name);
            let orig_gid = reg.resolve_type(hash, &sym).expect("original resolves");
            let round_gid = round.resolve_type(hash, &sym).expect("round-trip resolves");
            assert_eq!(orig_gid, round_gid, "GID parity for {name}");

            let o = reg.layout_of(orig_gid).unwrap();
            let r = round.layout_of(round_gid).unwrap();
            assert_eq!(o.name, r.name);
            assert_eq!((o.size_bytes, o.align_bytes), (r.size_bytes, r.align_bytes));
            assert_eq!(o.fields.len(), r.fields.len(), "field count for {name}");
            for (of, rf) in o.fields.iter().zip(r.fields.iter()) {
                assert_eq!(of.name, rf.name);
                assert_eq!((of.offset, of.size), (rf.offset, rf.size));
                assert_eq!(of.ty, rf.ty, "field type for {}.{}", name, of.name);
            }
            assert_eq!(o.by_value_dependencies, r.by_value_dependencies);
        }
        // The whole table came back.
        assert_eq!(reg.layouts.len(), round.layouts.len());
    }

    /// The signature tables round-trip too: `resolve_fn` / `resolve_method` return the same GID and
    /// return type after a serialize -> deserialize cycle, across the return-type shapes the stdlib
    /// actually uses -- scalar, nominal struct, and a (dimensionless) tensor (#220 stage 2).
    /// `?n` in a parameter type keeps its name across the boundary: the type compares equal to
    /// `?`, so the round trip below would not see a lost name.
    #[test]
    fn registry_interface_keeps_the_names_of_extents() {
        let m = parse_and_resolve(
            "crate::m",
            "fn rows(t: &Tensor<f32, [?n, 4]>) -> usize requires n > 0 { return n; }\n",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let round = deserialize_registry_interface(&serialize_registry_interface(&reg))
            .expect("deserialize");
        let param = round.resolve_fn(&Symbol::from("rows")).unwrap().params[0].clone();
        let Type::Tensor(_, dims, _) = param.behind_refs() else {
            panic!("the parameter of rows is not a tensor: {param:?}");
        };
        assert_eq!(dims[0].extent_name().map(|n| n.as_ref()), Some("n"));
        assert_eq!(dims[1].literal(), Some("4"));
    }

    #[test]
    fn registry_interface_round_trips_functions_and_methods() {
        let m = parse_and_resolve(
            "crate::m",
            "struct Point { x: i32, y: i32 }\n\
             fn origin() -> Point { return Point { x: 0i32, y: 0i32 }; }\n\
             fn scale() -> f32 { return 2.0f32; }\n\
             fn zeros() -> Tensor<f32, [?, ?]> { return zeros(); }\n\
             fn pick(a: &Point, b: &Point) -> &i32 { return &b.x; }\n\
             unsafe fn peek(p: *mut i32) -> i32 { unsafe { return *p; } }\n\
             fn grow(p: *mut i32, n: i64) -> *mut i32 ensures valid(return, n) { return p; }\n\
             fn four(p: *mut i32) -> *mut i32 ensures valid(return, 4) { return p; }\n\
             impl Point { fn sum(self: Point) -> i32 { return self.x + self.y; } }\n\
             trait Sq { fn sq(self: Self) -> f32; }\n\
             impl Sq for f32 { fn sq(self: f32) -> f32 { return self * self; } }\n",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let bytes = serialize_registry_interface(&reg);
        let round = deserialize_registry_interface(&bytes).expect("deserialize");

        // Every fn_sig the original holds comes back with an identical GID + return type.
        assert!(!reg.fn_sigs.is_empty());
        assert_eq!(reg.fn_sigs.len(), round.fn_sigs.len());
        for (name, sig) in &reg.fn_sigs {
            let got = round
                .resolve_fn(name)
                .expect("fn resolves after round-trip");
            assert_eq!(got.gid, sig.gid, "fn GID parity for {name}");
            assert_eq!(got.ret_ty, sig.ret_ty, "fn return type parity for {name}");
            assert_eq!(got.params, sig.params, "fn param types parity for {name}");
            assert_eq!(got.ret_prov, sig.ret_prov, "fn ret_prov parity for {name}");
            assert_eq!(
                got.is_unsafe, sig.is_unsafe,
                "fn unsafe-ness parity for {name}"
            );
            assert_eq!(
                got.ret_valid, sig.ret_valid,
                "fn valid result parity for {name}"
            );
        }
        // The length of `ensures valid(return, n)` comes back, as a parameter or as a number.
        use crate::hir::check::pointer_clauses::Length;
        assert_eq!(
            round.resolve_fn(&Symbol::from("grow")).unwrap().ret_valid,
            Some(Length::Param(1)),
            "grow's result is valid for its parameter `n`"
        );
        assert_eq!(
            round.resolve_fn(&Symbol::from("four")).unwrap().ret_valid,
            Some(Length::Constant(4)),
            "four's result is valid for 4 elements"
        );
        // The unsafe flag carries a real value across the boundary, so an importing module can
        // refuse a call from safe code without seeing the body.
        assert!(
            round.resolve_fn(&Symbol::from("peek")).unwrap().is_unsafe,
            "`unsafe fn peek` comes back unsafe"
        );
        assert!(
            !round.resolve_fn(&Symbol::from("scale")).unwrap().is_unsafe,
            "a safe fn comes back safe"
        );
        // The provenance code carries a real value across the boundary: `pick(a, b) -> &b.x` derives
        // from parameter slot 1, encoded as `2` (#265 step 7).
        assert_eq!(
            round.resolve_fn(&Symbol::from("pick")).unwrap().ret_prov,
            2,
            "pick's return derives from parameter slot 1"
        );

        // Same for methods, keyed by (receiver GID, method name).
        assert!(!reg.methods.is_empty());
        assert_eq!(reg.methods.len(), round.methods.len());
        for ((recv, name), sig) in &reg.methods {
            let got = round
                .resolve_method(*recv, name)
                .expect("method resolves after round-trip");
            assert_eq!(got.gid, sig.gid, "method GID parity for {name}");
            assert_eq!(
                got.ret_ty, sig.ret_ty,
                "method return type parity for {name}"
            );
            assert_eq!(
                got.params, sig.params,
                "method param types parity for {name}"
            );
            assert_eq!(
                got.ret_prov, sig.ret_prov,
                "method ret_prov parity for {name}"
            );
        }

        // structs round-trip: the declared field AST types come back, so a downstream compile can
        // type member access on an imported struct (#219).
        assert!(!reg.structs.is_empty());
        assert_eq!(reg.structs.len(), round.structs.len());
        for (gid, sf) in &reg.structs {
            let got = round.structs.get(gid).expect("struct round-trips");
            assert_eq!(
                got.generics, sf.generics,
                "struct generics parity for {gid:?}"
            );
            assert_eq!(
                got.fields, sf.fields,
                "struct field-type parity for {gid:?}"
            );
        }
        // `Point.x` specifically survives with its exact declared type — the field an imported `p.x`
        // reads back from the interface. The table is GID-keyed (#291), so resolve the name first.
        let point_gid = round
            .resolve_unique_nominal(&Symbol::from("Point"))
            .expect("Point resolves to its GID");
        let point = round.structs.get(&point_gid).expect("Point round-trips");
        let point_orig = reg.structs.get(&point_gid).unwrap();
        assert_eq!(point.fields[0].0, Symbol::from("x"));
        assert_eq!(
            point.fields[0], point_orig.fields[0],
            "Point.x field type survives"
        );
    }

    /// Each trait and each `const` with a number or `bool` type comes back with its level. A
    /// float `const` written as arithmetic stays out, and the report says why.
    #[test]
    fn registry_interface_round_trips_traits_and_consts() {
        let m = parse_and_resolve(
            "crate::m",
            "pub sealed trait Shape { fn sides(self : &Self) -> i64; fn name(self : &Self) -> i64 { return 0; } }\n\
             pkg trait Helper { type Item; }\n\
             pub const LIMIT : i64 = 4 + 6;\n\
             pub const LOW : i32 = -3;\n\
             pub const RATE : f64 = -0.5;\n\
             pub const READY : bool = true;\n\
             const ON : bool = true;\n\
             pkg const RATIO : f64 = -0.5;\n\
             pub const HALF : f64 = 1.0 / 2.0;\n",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let (bytes, report) = serialize_registry_interface_reporting(&reg);
        let round = deserialize_registry_interface(&bytes).expect("deserialize");
        assert_eq!(round.traits, reg.traits);
        let shape = &round.traits[&Symbol::from("Shape")];
        let defaults: Vec<bool> = shape.methods.iter().map(|m| m.has_default).collect();
        assert_eq!(defaults, [false, true]);
        assert!(shape.sealed);
        let helper = &round.traits[&Symbol::from("Helper")];
        assert!(!helper.sealed);
        assert_eq!(helper.assoc_types, [Symbol::from("Item")]);
        let value = |name: &str| round.consts[&Symbol::from(name)].value.clone().ok();
        assert_eq!(value("LIMIT"), Some(Symbol::from("10")));
        assert_eq!(value("LOW"), Some(Symbol::from("-3")));
        assert_eq!(value("RATE"), Some(Symbol::from("-0.5")));
        assert_eq!(value("READY"), Some(Symbol::from("true")));
        // A program cannot name a `const` that is not `pub`, so the file keeps only its level.
        assert_eq!(value("ON"), None);
        assert_eq!(value("RATIO"), None);
        assert_eq!(
            round.consts[&Symbol::from("RATIO")].level.visibility,
            crate::gid::Visibility::Package
        );
        assert!(!round.consts.contains_key(&Symbol::from("HALF")));
        let consts = report.tables.iter().find(|t| t.table == "consts").unwrap();
        assert_eq!(consts.encoded, 6);
        assert_eq!(consts.skipped.len(), 1);
        assert_eq!(consts.skipped[0].0, "HALF");
    }

    /// The reader takes only `true`, `false` or a number as the value of a `const`. A name would
    /// resolve in the scope of the program that links the library.
    #[rstest::rstest]
    #[case("pub const LIMIT : i64 = 1;", "OTHER")]
    #[case("pub const LIMIT : i64 = 1;", "LIMIT")]
    #[case("pub const LIMIT : i64 = 1;", "0.5")]
    #[case("pub const LIMIT : f64 = 1.0;", "inf")]
    #[case("pub const LIMIT : bool = true;", "secret")]
    fn registry_interface_refuses_a_const_value_that_is_not_a_literal(
        #[case] source: &str,
        #[case] value: &str,
    ) {
        let m = parse_and_resolve("crate::m", source);
        let mut reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let limit = reg.consts.get_mut(&Symbol::from("LIMIT")).expect("LIMIT");
        limit.value = Ok(Symbol::from(value));
        let bytes = serialize_registry_interface(&reg);
        let error = deserialize_registry_interface(&bytes).expect_err(value);
        assert!(error.contains("is not a"), "{value}: {error}");
    }

    /// A data-free enum's variants come back in their order, so each keeps its number.
    #[test]
    fn registry_interface_round_trips_enum_variants() {
        let m = parse_and_resolve(
            "crate::m",
            "enum Color { Red, Green, Blue }\n\
             enum Zero { Only }\n\
             fn pick() -> Color { return Color::Blue; }\n",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let bytes = serialize_registry_interface(&reg);
        let round = deserialize_registry_interface(&bytes).expect("deserialize");
        assert_eq!(round.enum_variants, reg.enum_variants);
        let color: Vec<&str> = round.enum_variants[&Symbol::from("Color")]
            .iter()
            .map(|v| v.as_ref())
            .collect();
        assert_eq!(color, ["Red", "Green", "Blue"]);
    }

    /// The level of each struct and enum comes back, so a program that links the interface can
    /// name only the `pub` ones.
    #[test]
    fn registry_interface_round_trips_type_levels() {
        use crate::gid::Visibility::{Package, Private, Public};
        let m = parse_and_resolve(
            "crate::m",
            "struct Hidden { a : i32 }\n\
             pkg struct Inside { b : i32 }\n\
             pub enum Color { Red }\n\
             enum Mood { Calm }\n",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let round = deserialize_registry_interface(&serialize_registry_interface(&reg)).unwrap();
        let struct_level = |name: &str| {
            let mi: &dyn crate::registry::ModuleInterface = &round;
            let gid = mi.resolve_unique_nominal(&Symbol::from(name)).unwrap();
            round.structs[&gid].level.visibility
        };
        assert_eq!(struct_level("Hidden"), Private);
        assert_eq!(struct_level("Inside"), Package);
        assert_eq!(round.enum_levels[&Symbol::from("Color")].visibility, Public);
        assert_eq!(round.enum_levels[&Symbol::from("Mood")].visibility, Private);
        assert_eq!(round.enum_levels, reg.enum_levels);
    }

    /// The levels to read and to change each field come back, so a program that links the
    /// interface can use only the fields that a `pub` level reaches.
    #[test]
    fn registry_interface_round_trips_field_levels() {
        use crate::gid::Visibility::{Package, Private, Public};
        let m = parse_and_resolve(
            "crate::m",
            "pub struct Stream {\n  pub len : i32,\n  pub get pkg set cursor : i32,\n  \
             pkg get buf : i32,\n  secret : i32,\n}\n",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let round = deserialize_registry_interface(&serialize_registry_interface(&reg)).unwrap();
        let mi: &dyn crate::registry::ModuleInterface = &round;
        let gid = mi.resolve_unique_nominal(&Symbol::from("Stream")).unwrap();
        let level = |field: &str| {
            let level = round.structs[&gid].field_level(field).unwrap();
            (level.read, level.write)
        };
        assert_eq!(level("len"), (Public, Public));
        assert_eq!(level("cursor"), (Public, Package));
        assert_eq!(level("buf"), (Package, Private));
        assert_eq!(level("secret"), (Private, Private));
        assert_eq!(round.structs[&gid], reg.structs[&gid]);
    }

    /// The fields that name the elements of a struct come back with the struct, so an imported
    /// type can still be indexed through the annotated pointer field.
    #[test]
    fn registry_interface_round_trips_elements() {
        let m = parse_and_resolve(
            "crate::m",
            "#[elements(ptr, count)]\n\
             pub struct Buf<T> {\n  ptr : *mut T,\n  count : i32,\n}\n",
        );
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let round = deserialize_registry_interface(&serialize_registry_interface(&reg)).unwrap();
        let mi: &dyn crate::registry::ModuleInterface = &round;
        let gid = mi.resolve_unique_nominal(&Symbol::from("Buf")).unwrap();
        let elements = round.structs[&gid]
            .elements
            .as_ref()
            .expect("the elements attribute");
        assert_eq!(elements.data.as_ref(), "ptr");
        assert_eq!(elements.len.as_ref(), "count");
        assert_eq!(round.structs[&gid], reg.structs[&gid]);
    }

    /// A broken interface cannot say that a missing field gives the elements.
    #[test]
    fn an_elements_attribute_that_names_a_missing_field_is_a_broken_interface() {
        let m = parse_and_resolve(
            "crate::m",
            "pub struct Buf { data : *mut i32, len : i32 }\n",
        );
        let mut reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        for fields in reg.structs.values_mut() {
            fields.elements = Some(crate::syntax::StructElements {
                data: "missing".into(),
                len: "len".into(),
            });
        }
        let err = deserialize_registry_interface(&serialize_registry_interface(&reg)).unwrap_err();
        assert!(err.contains("names a missing field `missing`"), "{err}");
    }

    /// A field whose level to change is above its level to read it cannot come from source, so
    /// an interface file that says so is broken.
    #[test]
    fn a_field_that_can_be_changed_but_not_read_is_a_broken_interface() {
        let m = parse_and_resolve("crate::m", "pub struct Cell {\n  value : i32,\n}\n");
        let mut reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        for fields in reg.structs.values_mut() {
            fields.field_levels[0].write = crate::gid::Visibility::Public;
        }
        let err = deserialize_registry_interface(&serialize_registry_interface(&reg)).unwrap_err();
        assert!(
            err.contains("the field `value` has a level to change it above"),
            "{err}"
        );
    }

    /// A real function's flat-HIR body round-trips: lower `fn add(..)` to flat HIR, stash it as a
    /// `FnBody` keyed by the fn GID, serialize -> deserialize, and assert `body_of` returns the
    /// identical instruction stream, type stream, and signature (#220 stage 3).
    #[test]
    fn registry_interface_round_trips_a_flat_hir_body() {
        use std::sync::Arc;
        let mut m = parse_and_resolve(
            "crate::m",
            "fn add(a: i32, b: i32) -> i32 { return a + b; }",
        );
        crate::syntax::locals::number_locals_in(&mut m);
        let mut reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");

        // Lower `add` to flat HIR (a scalar body needs no populated registry).
        let func = m
            .functions
            .iter()
            .find(|f| f.name.as_ref() == "add")
            .unwrap();
        let mut worker =
            crate::session::LocalWorkerState::new(Arc::new(crate::session::GlobalSession::new(1)));
        assert!(
            crate::hir::flatten::lower_function_to_hir(func, &mut worker).is_ok(),
            "add lowers to flat HIR"
        );
        assert!(!worker.local_hir_stream.is_empty());

        let gid = reg.fn_sigs.get(&func.name).expect("add in fn_sigs").gid;
        let body = FnBody {
            name: func.name.clone(),
            params: func.params.iter().map(|(_, t)| t.clone()).collect(),
            ret_ty: func.return_type.clone(),
            exported: false,
            hir: worker.local_hir_stream.clone(),
            types: worker.local_type_stream.clone(),
        };
        reg.bodies.insert(gid, body.clone());

        let bytes = serialize_registry_interface(&reg);
        let round = deserialize_registry_interface(&bytes).expect("deserialize");
        let got = round.body_of(gid).expect("body_of after round-trip");
        assert_eq!(got.name, body.name);
        assert_eq!(got.params, body.params);
        assert_eq!(got.ret_ty, body.ret_ty);
        assert_eq!(got.hir, body.hir, "instruction stream parity");
        assert_eq!(got.types, body.types, "type stream parity");
    }

    /// The portability gate: a body whose type stream still holds a per-compilation *deferred* GID (a
    /// generic instantiation) is not portable, so it is *skipped* on serialize -- `body_of` then
    /// declines it rather than the artifact linking a body it can't resolve (#220, fail-closed).
    #[test]
    fn non_portable_generic_body_is_skipped() {
        let m = parse_and_resolve(
            "crate::m",
            "fn add(a: i32, b: i32) -> i32 { return a + b; }",
        );
        let mut reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let gid = reg.fn_sigs.get(&Symbol::from("add")).unwrap().gid;

        // A body whose type stream carries a deferred (word-3 escape-hatch) GID is non-portable.
        let deferred = TypeId::new(0xAAAA, 0xBBBB, 0, crate::gid::LOCAL_DEFERRED_BIT);
        assert!(deferred.is_local_deferred());
        reg.bodies.insert(
            gid,
            FnBody {
                name: Symbol::from("add"),
                params: vec![Type::Scalar(ElementType::I32)],
                ret_ty: Type::Scalar(ElementType::I32),
                exported: false,
                hir: Vec::new(),
                types: vec![deferred],
            },
        );

        let round = deserialize_registry_interface(&serialize_registry_interface(&reg))
            .expect("deserialize");
        assert!(
            round.body_of(gid).is_none(),
            "a body with a deferred GID must not be serialized"
        );
    }

    /// A bad magic, a stale format stamp, and a truncated buffer are all *detected* -- never misread.
    #[test]
    fn deserialize_rejects_corrupt_or_stale_buffers() {
        assert!(deserialize_registry_interface(b"not a vxlib").is_err());

        let m = parse_and_resolve("crate::m", "struct S { x: i32 }");
        let reg =
            crate::pipeline::build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let good = serialize_registry_interface(&reg);

        // Corrupt the format stamp (bytes 4..12): version mismatch, not a misread.
        let mut stale = good.clone();
        stale[4] ^= 0xFF;
        assert!(deserialize_registry_interface(&stale).is_err());

        // Truncated mid-stream: a bounds-checked read fails rather than panicking.
        assert!(deserialize_registry_interface(&good[..good.len() - 4]).is_err());
    }

    /// An interface with no modules, layouts, functions or methods, and one body that starts
    /// with the name `f` and continues with `rest`.
    fn interface_with_one_body(rest: &[u8]) -> Vec<u8> {
        let mut w = Writer::new();
        w.buf.extend_from_slice(VXLIB_MAGIC);
        w.u64(crate::hash::compute_module_hash(VXLIB_FORMAT_TAG));
        for _ in 0..4 {
            w.u64(0);
        }
        w.u64(1);
        w.typeid(&TypeId::new(1, 1, 0, 0));
        w.sym("f");
        w.buf.extend_from_slice(rest);
        w.buf
    }

    /// A short file, a count larger than the file, and a type nested too deep are errors. The
    /// decoder does not slice past the end, reserve memory for the count, or overflow the stack.
    #[rstest::rstest]
    #[case::empty_file(Vec::new(), "its header alone needs 8")]
    #[case::header_counts_too_many_types(
        u64::MAX.to_le_bytes().to_vec(),
        "too short for the 18446744073709551615 types"
    )]
    #[case::body_counts_too_many_parameters(
        [0u64.to_le_bytes().to_vec(), interface_with_one_body(&u64::MAX.to_le_bytes())].concat(),
        "a count of 18446744073709551615 items"
    )]
    #[case::type_nested_too_deep(
        [
            0u64.to_le_bytes().to_vec(),
            interface_with_one_body(&[1u64.to_le_bytes().to_vec(), vec![8u8; 100_000]].concat()),
        ]
        .concat(),
        "a type nested more than 256 deep"
    )]
    fn a_broken_file_is_an_error(#[case] file: Vec<u8>, #[case] expected: &str) {
        let decoded = VxMetadata::load_from_buffer(&file)
            .and_then(|m| deserialize_registry_interface(m.interface_data));
        let Err(error) = decoded else {
            panic!("a broken file decoded");
        };
        assert!(error.contains(expected), "unexpected error: {error}");
    }

    /// The #292 acceptance: a deliberately unencodable signature is skipped from the artifact AND
    /// reported — named, counted, with the codec's reason — instead of silently dropped.
    #[test]
    fn emit_reports_skipped_entries_per_table() {
        let mut reg = ImmutableGlobalRegistry::build_and_validate(vec![]).unwrap();
        reg.fn_sigs.insert(
            Symbol::from("good"),
            FnSig {
                gid: TypeId::new(1, 1, 0, 0),
                params: Vec::new(),
                ret_ty: Type::Scalar(ElementType::I32),
                ret_prov: 0,
                is_unsafe: false,
                ret_valid: None,
                visibility: crate::gid::Visibility::Public,
                file: None,
            },
        );
        // A tensor return whose dimension is a name belongs to a template, and `write_type`
        // rejects it; a literal or `?` would serialize.
        let dim = crate::syntax::Expr::Identifier(crate::syntax::IdentifierExpr {
            local: None,
            name: "N".into(),
            span: crate::syntax::Span::default(),
        });
        reg.fn_sigs.insert(
            Symbol::from("bad"),
            FnSig {
                gid: TypeId::new(1, 2, 0, 0),
                params: Vec::new(),
                ret_ty: Type::Tensor(
                    ElementType::F32,
                    vec![crate::syntax::Dim::Static(dim)],
                    None,
                ),
                ret_prov: 0,
                is_unsafe: false,
                ret_valid: None,
                visibility: crate::gid::Visibility::Public,
                file: None,
            },
        );

        let (bytes, report) = serialize_registry_interface_reporting(&reg);
        let fns = report
            .tables
            .iter()
            .find(|t| t.table == "fn_sigs")
            .expect("fn_sigs table reported");
        assert_eq!(fns.encoded, 1);
        assert_eq!(fns.skipped.len(), 1);
        assert_eq!(fns.skipped[0].0, "bad");
        assert!(
            fns.skipped[0].1.contains("tensor"),
            "reason names the offending type: {}",
            fns.skipped[0].1
        );
        assert_eq!(report.total_skipped(), 1);
        // The rendered summary carries the counts and the named skip.
        let rendered = report.to_string();
        assert!(rendered.contains("fn_sigs 1/2"), "{rendered}");
        assert!(rendered.contains("skipped fn_sigs 'bad'"), "{rendered}");

        // The artifact itself stays fail-closed: `good` crosses, `bad` is absent.
        let round = deserialize_registry_interface(&bytes).expect("deserialize");
        assert!(round.resolve_fn(&Symbol::from("good")).is_some());
        assert!(round.resolve_fn(&Symbol::from("bad")).is_none());
    }
}
