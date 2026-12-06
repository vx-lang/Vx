//===- mlir_ty.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// How a Vx type is spelled in MLIR.
//
// A leaf module. Both backends and the flattener need to agree on these spellings, and they used
// to agree by having the same code twice -- `flatten::element_mlir` and `flat::mlir_scalar` were
// identical, arm for arm, including the comment explaining why fp8 declines.
//
//===----------------------------------------------------------------------===//

use crate::syntax::ElementType;

/// The MLIR spelling of a scalar element type, or `None` when the flat path has no lowering for it.
/// LLVM has no type for the fp8 and fp4 types. The `vx-expand-narrow-floats` pass writes their
/// conversions as integer operations.
pub fn mlir_scalar(elem: &ElementType) -> Option<&'static str> {
    ScalarTy::of(elem).map(ScalarTy::spelling)
}

/// The operation that turns an integer of type `elem` into an `index`. An unsigned integer needs
/// `arith.index_castui`, because `arith.index_cast` copies the top bit into the new bits, so
/// `200u8` became -56.
pub fn index_cast_op(elem: &ElementType) -> &'static str {
    if elem.is_unsigned_int() {
        "arith.index_castui"
    } else {
        "arith.index_cast"
    }
}

/// The MLIR spelling of `<N x T>`: `vector<NxT>`. `None` when the element has no MLIR spelling
/// (a generic), which is the same condition that makes a scalar of it decline.
pub fn mlir_vector(elem: &ElementType, lanes: usize) -> Option<String> {
    VectorTy::new(elem, lanes).map(|v| v.to_string())
}

/// The type of a vector value: a number of lanes of one element type. It prints as its MLIR
/// spelling, `vector<NxT>`.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorTy {
    lanes: usize,
    elem: ElementType,
}

impl VectorTy {
    /// `None` when the element type has no MLIR spelling (a generic).
    pub fn new(elem: &ElementType, lanes: usize) -> Option<Self> {
        mlir_scalar(elem)?;
        Some(Self {
            lanes,
            elem: elem.clone(),
        })
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub fn elem(&self) -> &ElementType {
        &self.elem
    }

    /// The same number of lanes of another element type.
    pub fn with_elem(&self, elem: &ElementType) -> Option<Self> {
        Self::new(elem, self.lanes)
    }
}

impl std::fmt::Display for VectorTy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let et = mlir_scalar(&self.elem).expect("VectorTy::new takes only a spellable element");
        write!(f, "vector<{}x{et}>", self.lanes)
    }
}

/// The float element type an MLIR spelling names. Floats only.
pub fn float_elem_of_mlir(spelling: &str) -> Option<ElementType> {
    use ElementType::*;
    Some(match spelling {
        "f16" => F16,
        "f32" => F32,
        "f64" => F64,
        "bf16" => BF16,
        _ => return None,
    })
}

/// A scalar MLIR type. An MLIR integer has no sign, so `u32` and `i32` are both `i32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarTy {
    /// An integer of this many bits: 1, 4, 8, 16, 32, 64, 128 or 256. `ScalarTy::of` makes it.
    Int(u32),
    F16,
    BF16,
    F32,
    F64,
    F8E4M3FN,
    F8E5M2,
    F4E2M1FN,
    F8E8M0FNU,
}

impl ScalarTy {
    /// The MLIR type of a scalar element type. `None` for a generic.
    pub fn of(elem: &ElementType) -> Option<Self> {
        use ElementType::*;
        Some(match elem {
            F16 => Self::F16,
            F32 => Self::F32,
            F64 => Self::F64,
            BF16 => Self::BF16,
            Bool => Self::Int(1),
            I4 | U4 => Self::Int(4),
            I8 | U8 => Self::Int(8),
            I16 | U16 => Self::Int(16),
            I32 | U32 => Self::Int(32),
            I64 | U64 | USize => Self::Int(64),
            I128 | U128 => Self::Int(128),
            I256 | U256 => Self::Int(256),
            F8E4M3 => Self::F8E4M3FN,
            F8E5M2 => Self::F8E5M2,
            F4E2M1 => Self::F4E2M1FN,
            F8E8M0 => Self::F8E8M0FNU,
            Generic(_) => return None,
        })
    }

    /// The element type that this MLIR type holds. An integer gives its signed type, and `i1`
    /// gives `bool`.
    pub fn element(self) -> ElementType {
        use ElementType::*;
        match self {
            Self::Int(1) => Bool,
            Self::Int(4) => I4,
            Self::Int(8) => I8,
            Self::Int(16) => I16,
            Self::Int(32) => I32,
            Self::Int(64) => I64,
            Self::Int(128) => I128,
            Self::Int(256) => I256,
            Self::Int(bits) => panic!("no element type has {bits} bits"),
            Self::F16 => F16,
            Self::BF16 => BF16,
            Self::F32 => F32,
            Self::F64 => F64,
            Self::F8E4M3FN => F8E4M3,
            Self::F8E5M2 => F8E5M2,
            Self::F4E2M1FN => F4E2M1,
            Self::F8E8M0FNU => F8E8M0,
        }
    }

    /// The size of the type in bits.
    pub fn bits(self) -> u32 {
        match self {
            Self::Int(bits) => bits,
            Self::F4E2M1FN => 4,
            Self::F8E4M3FN | Self::F8E5M2 | Self::F8E8M0FNU => 8,
            Self::F16 | Self::BF16 => 16,
            Self::F32 => 32,
            Self::F64 => 64,
        }
    }

    pub fn is_float(self) -> bool {
        !matches!(self, Self::Int(_))
    }

    /// The scalar type that a program wrote, such as `f32` in an `mlir!` block.
    pub fn from_program_text(text: &str) -> Option<Self> {
        Some(match text {
            "i1" => Self::Int(1),
            "i4" => Self::Int(4),
            "i8" => Self::Int(8),
            "i16" => Self::Int(16),
            "i32" => Self::Int(32),
            "i64" => Self::Int(64),
            "i128" => Self::Int(128),
            "i256" => Self::Int(256),
            "f16" => Self::F16,
            "bf16" => Self::BF16,
            "f32" => Self::F32,
            "f64" => Self::F64,
            "f8E4M3FN" => Self::F8E4M3FN,
            "f8E5M2" => Self::F8E5M2,
            "f4E2M1FN" => Self::F4E2M1FN,
            "f8E8M0FNU" => Self::F8E8M0FNU,
            _ => return None,
        })
    }

    /// The MLIR spelling, such as `i32` or `f8E4M3FN`.
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Int(1) => "i1",
            Self::Int(4) => "i4",
            Self::Int(8) => "i8",
            Self::Int(16) => "i16",
            Self::Int(32) => "i32",
            Self::Int(64) => "i64",
            Self::Int(128) => "i128",
            Self::Int(256) => "i256",
            Self::Int(bits) => panic!("no element type has {bits} bits"),
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F8E4M3FN => "f8E4M3FN",
            Self::F8E5M2 => "f8E5M2",
            Self::F4E2M1FN => "f4E2M1FN",
            Self::F8E8M0FNU => "f8E8M0FNU",
        }
    }
}

impl std::fmt::Display for ScalarTy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.spelling())
    }
}

/// A strided layout: the stride of each dimension and the offset of the first element. `None`
/// is a value that is known only when the program runs, which MLIR spells `?`.
#[derive(Clone, Debug, PartialEq)]
pub struct Strided {
    pub strides: Vec<Option<i64>>,
    pub offset: Option<i64>,
}

/// The type of a tensor in the flat code generator: a memref with its extents, its element, an
/// optional strided layout and an optional memory space. `None` is an extent known only when
/// the program runs. It prints as its MLIR spelling, such as
/// `memref<4x?xf32, strided<[?, 1], offset: ?>, 3>`.
#[derive(Clone, Debug, PartialEq)]
pub struct MemrefTy {
    dims: Vec<Option<i64>>,
    elem: ScalarTy,
    layout: Option<Strided>,
    space: Option<i32>,
}

impl MemrefTy {
    /// A memref in host memory with no layout, so its strides are those of a row-major array.
    pub fn new(dims: Vec<Option<i64>>, elem: ScalarTy) -> Self {
        Self {
            dims,
            elem,
            layout: None,
            space: None,
        }
    }

    /// The same memref with a strided layout, one stride for each dimension.
    pub fn strided(self, strides: Vec<Option<i64>>, offset: Option<i64>) -> Self {
        assert_eq!(
            strides.len(),
            self.dims.len(),
            "one stride for each dimension"
        );
        Self {
            layout: Some(Strided { strides, offset }),
            ..self
        }
    }

    /// The same memref in memory space `space`, or in host memory for `None`.
    pub fn in_space(self, space: Option<i32>) -> Self {
        Self { space, ..self }
    }

    /// The same memref with no layout.
    pub fn without_layout(&self) -> Self {
        Self {
            layout: None,
            ..self.clone()
        }
    }

    pub fn dims(&self) -> &[Option<i64>] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn elem(&self) -> ScalarTy {
        self.elem
    }

    pub fn layout(&self) -> Option<&Strided> {
        self.layout.as_ref()
    }

    pub fn space(&self) -> Option<i32> {
        self.space
    }

    /// Whether every extent is known at compile time.
    pub fn has_static_shape(&self) -> bool {
        self.dims.iter().all(Option::is_some)
    }

    /// The memref type that a program wrote in an `mlir!` block, such as `memref<? x 4 x f32, 3>`.
    /// The flat code generator has no MLIR context to parse it with. This reads only the forms
    /// that `MemrefTy` prints, and gives `None` for any other text.
    pub fn from_program_text(text: &str) -> Option<Self> {
        let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        let body = text.strip_prefix("memref<")?.strip_suffix('>')?;
        let (shape, mut rest) = match body.split_once(',') {
            Some((shape, rest)) => (shape, Some(rest)),
            None => (body, None),
        };
        let mut parts: Vec<&str> = shape.split('x').collect();
        let elem = ScalarTy::from_program_text(parts.pop()?)?;
        let dims = parts.into_iter().map(read_extent).collect::<Option<_>>()?;
        let mut ty = Self::new(dims, elem);
        if let Some(layout) = rest.and_then(|r| r.strip_prefix("strided<[")) {
            let (strides, after) = layout.split_once("],offset:")?;
            let (offset, after) = after.split_once('>')?;
            let strides: Vec<Option<i64>> = if strides.is_empty() {
                Vec::new()
            } else {
                strides.split(',').map(read_extent).collect::<Option<_>>()?
            };
            if strides.len() != ty.rank() {
                return None;
            }
            ty = ty.strided(strides, read_extent(offset)?);
            rest = match after {
                "" => None,
                after => Some(after.strip_prefix(',')?),
            };
        }
        if let Some(space) = rest {
            ty = ty.in_space(Some(space.parse().ok()?));
        }
        Some(ty)
    }
}

/// An MLIR type that the flat code generator writes: the type of a field, an argument or a
/// result. It prints as its MLIR spelling.
#[derive(Clone, Debug, PartialEq)]
pub enum MlirTy {
    /// A number, such as `i32` or `f32`.
    Scalar(ScalarTy),
    /// `!llvm.ptr`.
    Ptr,
    /// `vector<4xf32>`.
    Vector { lanes: usize, elem: ScalarTy },
    /// A tensor, `memref<4xf32>`.
    Memref(MemrefTy),
    /// A function, `(i32) -> f32`.
    Function(Box<FunctionTy>),
    /// The descriptor of a memref of this rank, as the LLVM dialect makes it:
    /// `!llvm.struct<(ptr, ptr, i64, array<R x i64>, array<R x i64>)>`.
    Descriptor(usize),
    /// `!llvm.struct<(i32, !llvm.ptr)>`.
    Struct(Vec<MlirTy>),
    /// `!llvm.array<7 x i8>`.
    Array(u64, Box<MlirTy>),
}

impl MlirTy {
    /// Whether the type is an LLVM struct. A memref descriptor is one.
    pub fn is_struct(&self) -> bool {
        matches!(self, Self::Struct(_) | Self::Descriptor(_))
    }
}

/// The type of a function: the types of its parameters, and the type of its result or `None`
/// when it returns nothing. It prints as `(i32, !llvm.ptr) -> f32`, or `(i32) -> ()`.
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionTy {
    pub params: Vec<MlirTy>,
    pub ret: Option<MlirTy>,
}

impl FunctionTy {
    /// The parameter types, separated by commas, as a call or a declaration lists them.
    pub fn params_text(&self) -> String {
        let params: Vec<String> = self.params.iter().map(ToString::to_string).collect();
        params.join(", ")
    }

    /// Whether a parameter or the result is an LLVM struct.
    pub fn has_struct(&self) -> bool {
        self.params.iter().chain(&self.ret).any(MlirTy::is_struct)
    }
}

impl std::fmt::Display for FunctionTy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}) -> ", self.params_text())?;
        match &self.ret {
            Some(ret) => write!(f, "{ret}"),
            None => f.write_str("()"),
        }
    }
}

impl From<&VectorTy> for MlirTy {
    fn from(v: &VectorTy) -> Self {
        Self::Vector {
            lanes: v.lanes(),
            elem: ScalarTy::of(v.elem()).expect("VectorTy::new takes only a spellable element"),
        }
    }
}

impl std::fmt::Display for MlirTy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scalar(s) => write!(f, "{s}"),
            Self::Ptr => f.write_str("!llvm.ptr"),
            Self::Vector { lanes, elem } => write!(f, "vector<{lanes}x{elem}>"),
            Self::Memref(m) => write!(f, "{m}"),
            Self::Function(sig) => write!(f, "{sig}"),
            Self::Descriptor(0) => f.write_str("!llvm.struct<(ptr, ptr, i64)>"),
            Self::Descriptor(r) => write!(
                f,
                "!llvm.struct<(ptr, ptr, i64, array<{r} x i64>, array<{r} x i64>)>"
            ),
            Self::Struct(fields) => {
                f.write_str("!llvm.struct<(")?;
                for (k, field) in fields.iter().enumerate() {
                    if k > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{field}")?;
                }
                f.write_str(")>")
            }
            Self::Array(n, elem) => write!(f, "!llvm.array<{n} x {elem}>"),
        }
    }
}

/// A number, or `?` for a value known only when the program runs. `None` for any other text.
fn read_extent(text: &str) -> Option<Option<i64>> {
    match text {
        "?" => Some(None),
        n => n.parse().ok().map(Some),
    }
}

/// `n`, or `?` for a value known only when the program runs.
fn write_extent(f: &mut std::fmt::Formatter<'_>, n: Option<i64>) -> std::fmt::Result {
    match n {
        Some(n) => write!(f, "{n}"),
        None => f.write_str("?"),
    }
}

impl std::fmt::Display for MemrefTy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("memref<")?;
        for &d in &self.dims {
            write_extent(f, d)?;
            f.write_str("x")?;
        }
        write!(f, "{}", self.elem)?;
        if let Some(Strided { strides, offset }) = &self.layout {
            f.write_str(", strided<[")?;
            for (k, &s) in strides.iter().enumerate() {
                if k > 0 {
                    f.write_str(", ")?;
                }
                write_extent(f, s)?;
            }
            f.write_str("], offset: ")?;
            write_extent(f, *offset)?;
            f.write_str(">")?;
        }
        if let Some(space) = self.space {
            write!(f, ", {space}")?;
        }
        f.write_str(">")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scalar_type_keeps_its_width_and_loses_its_sign() {
        let u32_ty = ScalarTy::of(&ElementType::U32).unwrap();
        assert_eq!(u32_ty, ScalarTy::Int(32));
        assert_eq!(u32_ty.element(), ElementType::I32);
        assert_eq!(ScalarTy::of(&ElementType::Bool).unwrap().to_string(), "i1");
        let fp8 = ScalarTy::of(&ElementType::F8E4M3).unwrap();
        assert_eq!((fp8.to_string().as_str(), fp8.bits()), ("f8E4M3FN", 8));
        assert_eq!(ScalarTy::F4E2M1FN.bits(), 4);
        assert!(ScalarTy::BF16.is_float() && !ScalarTy::Int(8).is_float());
    }

    #[test]
    fn a_memref_type_prints_as_mlir_spells_it() {
        let f32_ty = ScalarTy::F32;
        assert_eq!(
            MemrefTy::new(vec![Some(2), Some(3)], f32_ty).to_string(),
            "memref<2x3xf32>"
        );
        assert_eq!(
            MemrefTy::new(Vec::new(), ScalarTy::Int(32)).to_string(),
            "memref<i32>"
        );
        assert_eq!(
            MemrefTy::new(vec![None, Some(4)], ScalarTy::F16).to_string(),
            "memref<?x4xf16>"
        );
        assert_eq!(
            MemrefTy::new(vec![Some(4)], f32_ty)
                .strided(vec![Some(1)], Some(0))
                .to_string(),
            "memref<4xf32, strided<[1], offset: 0>>"
        );
        assert_eq!(
            MemrefTy::new(vec![Some(4), None], f32_ty)
                .strided(vec![None, Some(1)], None)
                .in_space(Some(3))
                .to_string(),
            "memref<4x?xf32, strided<[?, 1], offset: ?>, 3>"
        );
    }

    #[test]
    fn a_field_type_prints_as_mlir_spells_it() {
        let i64_ty = MlirTy::Scalar(ScalarTy::Int(64));
        assert_eq!(MlirTy::Scalar(ScalarTy::F16).to_string(), "f16");
        assert_eq!(MlirTy::Ptr.to_string(), "!llvm.ptr");
        let v = VectorTy::new(&ElementType::U32, 4).unwrap();
        assert_eq!(MlirTy::from(&v).to_string(), "vector<4xi32>");
        assert_eq!(
            MlirTy::Descriptor(0).to_string(),
            "!llvm.struct<(ptr, ptr, i64)>"
        );
        assert_eq!(
            MlirTy::Descriptor(2).to_string(),
            "!llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>"
        );
        assert_eq!(MlirTy::Struct(Vec::new()).to_string(), "!llvm.struct<()>");
        let slot = MlirTy::Struct(vec![
            i64_ty.clone(),
            MlirTy::Array(3, Box::new(i64_ty.clone())),
        ]);
        assert_eq!(
            MlirTy::Struct(vec![MlirTy::Ptr, slot]).to_string(),
            "!llvm.struct<(!llvm.ptr, !llvm.struct<(i64, !llvm.array<3 x i64>)>)>"
        );
    }

    #[test]
    fn a_memref_descriptor_is_an_llvm_struct_and_a_pointer_is_not() {
        assert!(MlirTy::Descriptor(1).is_struct());
        assert!(MlirTy::Struct(Vec::new()).is_struct());
        assert!(!MlirTy::Ptr.is_struct());
        assert!(!MlirTy::Array(2, Box::new(MlirTy::Ptr)).is_struct());
        assert!(!MlirTy::Scalar(ScalarTy::F32).is_struct());
    }

    #[test]
    fn a_function_type_prints_as_mlir_spells_it() {
        let i32_ty = MlirTy::Scalar(ScalarTy::Int(32));
        let sig = FunctionTy {
            params: vec![i32_ty.clone(), MlirTy::Ptr],
            ret: Some(MlirTy::Scalar(ScalarTy::F32)),
        };
        assert_eq!(sig.to_string(), "(i32, !llvm.ptr) -> f32");
        let void = FunctionTy {
            params: vec![i32_ty],
            ret: None,
        };
        assert_eq!(void.to_string(), "(i32) -> ()");
        let tensor = MlirTy::Memref(MemrefTy::new(vec![Some(4)], ScalarTy::F32));
        let takes_a_function = FunctionTy {
            params: vec![MlirTy::Function(Box::new(void)), tensor],
            ret: None,
        };
        assert_eq!(takes_a_function.params_text(), "(i32) -> (), memref<4xf32>");
    }

    #[test]
    fn a_function_with_a_struct_parameter_or_result_has_a_struct() {
        let pair = MlirTy::Struct(vec![MlirTy::Ptr, MlirTy::Ptr]);
        let i64_ty = MlirTy::Scalar(ScalarTy::Int(64));
        let sig = |params: Vec<MlirTy>, ret: Option<MlirTy>| FunctionTy { params, ret };
        assert!(sig(vec![i64_ty.clone(), pair.clone()], None).has_struct());
        assert!(sig(vec![i64_ty.clone()], Some(pair)).has_struct());
        assert!(!sig(vec![i64_ty.clone(), MlirTy::Ptr], Some(i64_ty)).has_struct());
        // A tensor goes in as a memref, not as the struct of its descriptor.
        let tensor = MlirTy::Memref(MemrefTy::new(vec![None], ScalarTy::F32));
        assert!(!sig(vec![tensor], None).has_struct());
    }

    #[test]
    fn a_memref_type_that_a_program_wrote_reads_back() {
        let read = |text: &str| MemrefTy::from_program_text(text);
        assert_eq!(
            read("memref<? x ? x f32>"),
            Some(MemrefTy::new(vec![None, None], ScalarTy::F32))
        );
        assert_eq!(
            read("memref<32xi32, 3>"),
            Some(MemrefTy::new(vec![Some(32)], ScalarTy::Int(32)).in_space(Some(3)))
        );
        assert_eq!(
            read("memref<?x?xf16, strided<[?, 1], offset: ?>>"),
            Some(MemrefTy::new(vec![None, None], ScalarTy::F16).strided(vec![None, Some(1)], None))
        );
        assert_eq!(
            read("memref<i1>"),
            Some(MemrefTy::new(Vec::new(), ScalarTy::Int(1)))
        );
        let spaced_view = MemrefTy::new(vec![Some(4), None], ScalarTy::BF16)
            .strided(vec![None, Some(1)], Some(0))
            .in_space(Some(3));
        assert_eq!(read(&spaced_view.to_string()), Some(spaced_view));
    }

    #[test]
    fn a_written_type_that_memref_ty_cannot_hold_reads_as_none() {
        let read = |text: &str| MemrefTy::from_program_text(text);
        assert_eq!(read("memref<?xindex>"), None);
        assert_eq!(read("memref<4xvector<4xf32>>"), None);
        assert_eq!(read("memref<4xf32, strided<[1]>>"), None);
        assert_eq!(read("memref<4xf32, strided<[1, 1], offset: 0>>"), None);
        assert_eq!(read("memref<4xf32, #gpu.address_space<workgroup>>"), None);
        assert_eq!(read("tensor<4xf32>"), None);
    }
}
