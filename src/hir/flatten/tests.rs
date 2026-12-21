//===- tests.rs - Vx Compiler --------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

use super::*;
use crate::bytecode::{
    AFFINE_FOR_BRANCHES, AUTODIFF_FORWARD, AUTODIFF_MODE_SHIFT, AUTODIFF_REVERSE,
};
use crate::session::GlobalSession;
use std::sync::Arc;

fn test_identities() -> crate::layout::identity::AggregateIdentities {
    crate::layout::identity::AggregateIdentities::new(
        ["Opt", "Holder", "Sized", "Number", "Address"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| (TypeId::new(1, i as u64 + 1, 0, 0), name.into())),
    )
}

fn enum_instance_gid(base: &str, args: &[Type]) -> Option<TypeId> {
    super::enum_instance_gid(base, args, &test_identities())
}

fn struct_instance_gid(base: &str, args: &[Type]) -> Option<TypeId> {
    super::struct_instance_gid(base, args, &test_identities())
}

fn parse_fn(src: &str) -> Function {
    let mut lexer = crate::lexer::Lexer::new(src);
    let tokens = lexer.tokenize();
    let mut parser = crate::parser::Parser::new(&tokens, src);
    let prog = parser.parse().expect("parse failed");
    prog.functions.into_iter().next().expect("expected one fn")
}

fn worker() -> LocalWorkerState {
    LocalWorkerState::new(Arc::new(GlobalSession::new(1)))
}

fn opcodes(w: &LocalWorkerState) -> Vec<Opcode> {
    w.local_hir_stream.iter().map(|i| i.opcode).collect()
}

fn count(w: &LocalWorkerState, op: Opcode) -> usize {
    w.local_hir_stream.iter().filter(|i| i.opcode == op).count()
}

/// Parse a whole program, resolve names, build the *real* frozen registry (so aggregate layouts
/// exist), type-check (so `StructInit`s get their GID annotated), and attempt to lower `fn_name`.
/// Returns `(did_lower, worker)`.
fn lower_with_registry(src: &str, fn_name: &str) -> (bool, LocalWorkerState) {
    lower_with_registry_after(src, fn_name, |_| {})
}

/// [`lower_with_registry`], with `edit` applied to `fn_name` after the type check.
fn lower_with_registry_after(
    src: &str,
    fn_name: &str,
    edit: impl FnOnce(&mut Function),
) -> (bool, LocalWorkerState) {
    let mut lexer = crate::lexer::Lexer::new(src);
    let tokens = lexer.tokenize();
    let mut parser = crate::parser::Parser::new(&tokens, src);
    let mut prog = parser.parse().expect("parse failed");
    prog.module_path = "crate::t".into();
    let mut mods = vec![prog];
    let symbol_map = crate::resolver::build_symbol_map(&mods);
    mods[0].resolve_names(&symbol_map, &[]);
    let registry = crate::pipeline::build_frozen_registry(&mods).expect("registry builds");
    let mut worker = LocalWorkerState::new(Arc::new(GlobalSession::with_registry(1, registry)));

    // Type-check so the type checker annotates each `StructInit` with its struct GID.
    let env_mods: Vec<_> = mods.clone();
    let env = crate::hir::GlobalAstEnv::build(&env_mods);
    {
        let mut checker = crate::hir::TypeChecker::new(&env, &mut worker);
        for f in &mut mods[0].functions {
            checker.check_function(f);
        }
    }

    let mut func = mods
        .into_iter()
        .next()
        .unwrap()
        .functions
        .into_iter()
        .find(|f| f.name.as_ref() == fn_name)
        .expect("fn present");
    edit(&mut func);
    let did = lower_function_to_hir(&func, &mut worker).is_ok();
    (did, worker)
}

fn optional_code_registry() -> ImmutableGlobalRegistry {
    registry_of(
        "enum Maybe<T> { Some(T), None } struct Error { code: Maybe<i32> } struct Plain { value: i32 }",
    )
}

/// [`analyze_local_uses`] of `body`, in a module that declares `Option` and `Color`.
fn local_uses(body: &[Statement]) -> LocalUses {
    analyze_local_uses(
        body,
        &registry_of("enum Option<T> { Some(T), None } enum Color { Red, Blue }"),
    )
}

/// The frozen registry of a module that has only these declarations.
fn registry_of(declarations: &str) -> ImmutableGlobalRegistry {
    let mut lexer = crate::lexer::Lexer::new(declarations);
    let tokens = lexer.tokenize();
    let mut parser = crate::parser::Parser::new(&tokens, "");
    let mut mods = vec![parser.parse().expect("parse declarations")];
    mods[0].module_path = "crate::layouts".into();
    let symbols = crate::resolver::build_symbol_map(&mods);
    mods[0].resolve_names(&symbols, &[]);
    crate::pipeline::build_frozen_registry(&mods).expect("freeze declarations")
}

#[test]
fn struct_with_option_field_keeps_its_id() {
    let registry = optional_code_registry();
    let id = registry.resolve_unique_nominal(&"Error".into()).unwrap();
    let mut lowerer = Lowerer::new(&registry);
    let ty = Type::Struct("Error".into(), Some(id));
    assert_eq!(
        lowerer.resolve_concrete_layout(&ty),
        Some(id),
        "keep the declared struct ID"
    );
    let layout = lowerer
        .generated_layout(id)
        .expect("the struct has a complete layout");
    let field = &layout.fields[0];
    let nested_id = field
        .aggregate_id
        .expect("the option field keeps its type ID");
    assert_eq!(
        field.layout.ty,
        FieldTy::Nominal(nested_id),
        "the field uses the option type ID in its layout"
    );
    let nested = lowerer
        .generated_layout(nested_id)
        .expect("the option field has a complete layout");
    for (id, layout) in [(nested_id, nested), (id, layout)] {
        let allocation = lowerer
            .instance_layouts
            .get(&id)
            .expect("allocation layout exists");
        assert_eq!(
            (
                allocation.id,
                allocation.size_bytes as u64,
                allocation.align_bytes as u64,
                &allocation.fields
            ),
            (
                id,
                layout.size_bytes,
                layout.align_bytes,
                &layout.type_definition().fields
            ),
            "allocation and field access use the same layout for {}",
            layout.name
        );
    }
    assert_eq!(
        registry.layouts[&id].align_bytes, 0,
        "the struct layout in the registry remains unchanged"
    );
}

#[test]
fn struct_layout_reuses_generated_and_registry_layouts() {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let ty = Type::Struct("Error".into(), None);
    let id = lowerer.resolve_concrete_layout(&ty).unwrap();
    let records = lowerer.agg_layouts.clone();
    assert_eq!(
        lowerer.resolve_concrete_layout(&ty),
        Some(id),
        "reuse the same type ID"
    );
    assert_eq!(
        lowerer.agg_layouts, records,
        "reusing a layout must not add another layout"
    );
    let plain = registry.resolve_unique_nominal(&"Plain".into()).unwrap();
    assert_eq!(
        lowerer.resolve_concrete_layout(&Type::Struct("Plain".into(), Some(plain))),
        Some(plain),
        "reuse the struct layout that the registry already has"
    );
    assert_eq!(
        lowerer.agg_layouts, records,
        "a complete struct layout in the registry needs no generated layout"
    );
    assert!(
        lowerer.resolving_layouts.is_empty(),
        "no layouts remain in progress after success"
    );
}

#[test]
fn struct_with_option_field_is_an_enum_payload() {
    let registry = optional_code_registry();
    let id = registry.resolve_unique_nominal(&"Error".into()).unwrap();
    let mut lowerer = Lowerer::new(&registry);
    let payload = lowerer
        .payload_size_align(&Type::Struct("Error".into(), Some(id)))
        .expect("a struct with an option field can be an enum payload");
    let layout = lowerer
        .generated_layout(id)
        .expect("the payload uses the layout of this worker");
    assert_eq!(
        payload,
        (layout.size_bytes, layout.align_bytes),
        "the payload has the size and alignment of the struct layout"
    );
    assert_eq!(payload, (8, 4), "an i32 tag, then an i32 value");
}

// A run cannot catch a wrong alignment here: ARM64 and x86 load from a misaligned address
// without an error. So this test checks the offsets.
#[test]
fn struct_with_option_field_after_a_byte_starts_at_its_alignment() {
    let registry = registry_of(
        "enum Maybe<T> { Some(T), None } \
         struct Wide { code: Maybe<i64> } \
         enum Two { Pair(u8, Wide), Number(u8) }",
    );
    let two = registry.resolve_unique_nominal(&"Two".into()).unwrap();
    let mut lowerer = Lowerer::new(&registry);
    let gid = lowerer
        .resolve_concrete_layout(&Type::Enum("Two".into(), Some(two)))
        .expect("an enum with a struct payload has a layout");
    let layout = lowerer.generated_layout(gid).unwrap();
    let slots: Vec<_> = layout
        .fields
        .iter()
        .map(|field| (field.layout.offset, field.layout.size))
        .collect();
    // `Wide` is an i32 tag, 4 bytes of padding and an i64: 16 bytes, aligned to 8. The u8 slot
    // ends at offset 5, so only the alignment of `Wide` moves it to 8.
    assert_eq!(
        slots,
        [(0, 4), (4, 1), (8, 16)],
        "the tag, then the u8, then `Wide` at offset 8"
    );
    assert_eq!(
        (layout.size_bytes, layout.align_bytes),
        (24, 8),
        "the enum takes the alignment of `Wide`"
    );
}

#[test]
fn struct_with_unsupported_field_is_not_an_enum_payload() {
    let mut registry = optional_code_registry();
    let id = registry.resolve_unique_nominal(&"Error".into()).unwrap();
    registry
        .structs
        .get_mut(&id)
        .unwrap()
        .fields
        .push(("unsupported".into(), Type::Generic("Missing".into(), None)));
    let mut lowerer = Lowerer::new(&registry);
    assert_eq!(
        lowerer.payload_size_align(&Type::Struct("Error".into(), Some(id))),
        None,
        "a struct with an unsupported field has no payload layout"
    );
}

#[test]
fn struct_with_unsupported_field_has_no_completed_layout() {
    let mut registry = optional_code_registry();
    let id = registry.resolve_unique_nominal(&"Error".into()).unwrap();
    registry
        .structs
        .get_mut(&id)
        .unwrap()
        .fields
        .push(("unsupported".into(), Type::Generic("Missing".into(), None)));
    let mut lowerer = Lowerer::new(&registry);
    assert_eq!(
        lowerer.resolve_concrete_layout(&Type::Struct("Error".into(), Some(id))),
        None,
        "an unsupported field rejects the whole struct"
    );
    assert!(
        lowerer.generated_layout(id).is_none(),
        "a struct with an unsupported field has no generated layout"
    );
    assert!(
        !lowerer.instance_layouts.contains_key(&id),
        "a struct with an unsupported field has no allocation layout"
    );
    assert!(
        !lowerer.completed_layout_identities.contains_key(&id),
        "a struct with an unsupported field has no completed layout entry"
    );
    assert!(
        lowerer.resolving_layouts.is_empty(),
        "no layouts remain in progress after failure"
    );
    let child_count = lowerer.instance_layouts.len();
    assert_eq!(
        child_count, 1,
        "only the completed option field has an allocation layout"
    );
}

#[test]
fn struct_layout_rejects_value_cycles_and_accepts_pointer_cycles() {
    let mut registry = optional_code_registry();
    let id = registry.resolve_unique_nominal(&"Error".into()).unwrap();
    let ty = Type::Struct("Error".into(), Some(id));
    registry.structs.get_mut(&id).unwrap().fields = vec![("cycle".into(), ty.clone())];
    let mut lowerer = Lowerer::new(&registry);
    assert_eq!(
        lowerer.resolve_concrete_layout(&ty),
        None,
        "a struct cannot contain itself by value"
    );
    assert!(
        lowerer.resolving_layouts.is_empty(),
        "no layouts remain in progress after a value cycle"
    );
    assert!(
        lowerer.agg_layouts.is_empty(),
        "a value cycle creates no layouts"
    );
    registry.structs.get_mut(&id).unwrap().fields = vec![(
        "next".into(),
        Type::Pointer(Box::new(ty.clone()), None, false),
    )];
    let mut lowerer = Lowerer::new(&registry);
    assert_eq!(
        lowerer.resolve_concrete_layout(&ty),
        Some(id),
        "a struct can contain a pointer to itself"
    );
    let field = &lowerer.generated_layout(id).unwrap().fields[0];
    assert_eq!(
        field.pointer_target_id,
        Some(id),
        "the pointer keeps the declared struct ID as its target"
    );
}

fn maybe_layout_type(argument: Type) -> Type {
    Type::GenericInstance(Box::new(Type::Enum("Maybe".into(), None)), vec![argument])
}

#[rstest::rstest]
#[case::generated(false)]
#[case::frozen(true)]
#[should_panic(expected = "a cached layout ID must keep the same declaration and type arguments")]
fn cached_layout_rejects_a_different_declaration(#[case] frozen: bool) {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let ty = if frozen {
        Type::Struct("Plain".into(), None)
    } else {
        maybe_layout_type(Type::Scalar(ElementType::I32))
    };
    let id = lowerer.resolve_concrete_layout(&ty).unwrap();
    // Simulate two declarations receiving the same layout ID.
    lowerer
        .completed_layout_identities
        .get_mut(&id)
        .unwrap()
        .declaration = registry.resolve_unique_nominal(&"Error".into()).unwrap();
    lowerer.resolve_concrete_layout(&ty);
}

#[test]
#[should_panic(expected = "a cached layout must keep its declaration and type arguments")]
fn cached_layout_requires_its_declaration_and_type_arguments() {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let ty = maybe_layout_type(Type::Scalar(ElementType::I32));
    let id = lowerer.resolve_concrete_layout(&ty).unwrap();
    lowerer.completed_layout_identities.remove(&id);
    lowerer.resolve_concrete_layout(&ty);
}

#[test]
#[should_panic(expected = "a cached layout ID must keep the same declaration and type arguments")]
fn cached_layout_rejects_different_type_arguments() {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let ty = maybe_layout_type(Type::Scalar(ElementType::I32));
    let id = lowerer.resolve_concrete_layout(&ty).unwrap();
    // Simulate distinct arguments receiving the same layout ID.
    lowerer
        .completed_layout_identities
        .get_mut(&id)
        .unwrap()
        .arguments = vec![Type::Scalar(ElementType::I64)];
    lowerer.resolve_concrete_layout(&ty);
}

#[rstest::rstest]
#[case::declaration(true)]
#[case::arguments(false)]
#[should_panic(
    expected = "a layout ID being resolved must keep the same declaration and type arguments"
)]
fn layout_being_resolved_rejects_a_different_declaration_or_type_arguments(
    #[case] other_declaration: bool,
) {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let declaration = registry.resolve_unique_nominal(&"Maybe".into()).unwrap();
    let args = vec![Type::Scalar(ElementType::I32)];
    let id = super::enum_instance_gid(declaration, &args, registry.aggregate_identities()).unwrap();
    let identity = ConcreteLayoutIdentity {
        declaration: if other_declaration {
            registry.resolve_unique_nominal(&"Error".into()).unwrap()
        } else {
            declaration
        },
        arguments: if other_declaration {
            args
        } else {
            vec![Type::Scalar(ElementType::I64)]
        },
    };
    lowerer.resolving_layouts.push((id, identity));
    lowerer.resolve_concrete_layout(&maybe_layout_type(Type::Scalar(ElementType::I32)));
}

#[test]
fn layout_cycle_uses_declaration_and_type_arguments_even_with_different_ids() {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let declaration = registry.resolve_unique_nominal(&"Maybe".into()).unwrap();
    lowerer.resolving_layouts.push((
        TypeId::new(99, 99, 0, 0),
        ConcreteLayoutIdentity {
            declaration,
            arguments: vec![Type::Scalar(ElementType::I32)],
        },
    ));
    assert_eq!(
        lowerer.resolve_concrete_layout(&maybe_layout_type(Type::Scalar(ElementType::I32))),
        None,
        "the same declaration and type arguments form a cycle even with different IDs"
    );
    assert!(
        lowerer
            .resolve_concrete_layout(&maybe_layout_type(Type::Scalar(ElementType::I64)))
            .is_some(),
        "different type arguments of the same declaration do not form a cycle"
    );
}

#[test]
fn cached_layout_type_arguments_ignore_borrow_regions() {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let borrowed = |region_id| Type::Borrow {
        inner: Box::new(Type::Scalar(ElementType::I32)),
        mem_space: None,
        is_mut: false,
        region_id,
    };
    let id = lowerer
        .resolve_concrete_layout(&maybe_layout_type(borrowed(17)))
        .unwrap();
    let identity = &lowerer.completed_layout_identities[&id];
    assert_eq!(
        identity.arguments,
        vec![borrowed(0)],
        "cached type arguments must ignore borrow regions from individual functions"
    );
    assert_eq!(
        lowerer.resolve_concrete_layout(&maybe_layout_type(borrowed(29))),
        Some(id),
        "type arguments that differ only in borrow regions reuse their layout"
    );
}

#[test]
#[should_panic(expected = "a layout ID must keep the same fields, size, and alignment")]
fn struct_layout_rejects_different_field_sizes_for_the_same_id() {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let id = lowerer
        .resolve_concrete_layout(&Type::Struct("Error".into(), None))
        .unwrap();
    let mut conflicting = lowerer.generated_layout(id).unwrap().clone();
    conflicting.fields[0].layout.size += 1;
    lowerer.record_generated_layout(conflicting);
}

#[test]
fn struct_layout_reuses_the_same_fields_with_a_different_name() {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let id = lowerer
        .resolve_concrete_layout(&Type::Struct("Error".into(), None))
        .unwrap();
    let records = lowerer.agg_layouts.clone();
    let mut equivalent = lowerer.generated_layout(id).unwrap().clone();
    equivalent.name = "Alias".into();
    lowerer.record_generated_layout(equivalent);
    assert_eq!(
        lowerer.agg_layouts, records,
        "the same fields, size, and alignment reuse the original layout"
    );
}

#[test]
fn enum_type_arguments_substitute_trait_self() {
    let concrete = Type::Scalar(ElementType::I32);
    let mapping = HashMap::from([("Self".into(), concrete.clone())]);
    for variant in ["None", "None()"] {
        let function = parse_fn(&format!(
            "fn make() -> Opt<Self> {{ return Opt<Self>::{variant}; }}"
        ));
        let Statement::Return(ret) = &function.body[0] else {
            panic!("expected return");
        };
        let substituted = ret.expr.as_ref().unwrap().substitute(&mapping);
        let args = match &substituted {
            Expr::EnumVariant(expr) => expr.type_args.as_ref(),
            Expr::FunctionCall(expr) => expr.owner_type_args.as_ref(),
            _ => panic!("expected enum construction"),
        }
        .expect("construction keeps its parsed type arguments");
        assert_eq!(
            enum_instance_gid("Opt", args),
            enum_instance_gid("Opt", std::slice::from_ref(&concrete)),
            "substitution resolves Self in {variant}"
        );
    }
}

#[test]
fn enum_type_arguments_survive_substitution() {
    let concrete =
        crate::parser::types::parse_type_text("*const Tensor<f32, [4], Memory::GPU_HBM>").unwrap();
    let mapping = HashMap::from([("T".into(), Type::Scalar(ElementType::F32))]);
    for variant in ["None", "Some(p)"] {
        let function = parse_fn(&format!("fn make<T>(p: *const Tensor<T, [4], Memory::GPU_HBM>) -> Opt<*const Tensor<T, [4], Memory::GPU_HBM>> {{ return Opt<*const Tensor<T, [4], Memory::GPU_HBM>>::{variant}; }}"));
        let Statement::Return(ret) = &function.body[0] else {
            panic!("expected return");
        };
        let substituted = ret.expr.as_ref().unwrap().substitute(&mapping);
        let args = match &substituted {
            Expr::EnumVariant(expr) => expr.type_args.as_ref(),
            Expr::FunctionCall(expr) => expr.owner_type_args.as_ref(),
            _ => panic!("expected enum construction"),
        }
        .expect("construction keeps its parsed type arguments");
        assert_eq!(
            enum_instance_gid("Opt", args),
            enum_instance_gid("Opt", std::slice::from_ref(&concrete)),
            "substitution replaces tensor type parameters in {variant}"
        );
    }
}

#[test]
fn enum_construction_and_matching_keep_tensor_types() {
    let source =
        include_str!("../../../tests/backend/pass/enum_tensor_pointers_construct_and_match.vx");
    for name in ["read_host", "read_gpu"] {
        let (ok, worker) = lower_with_registry(source, name);
        assert!(ok, "{name} must lower");
        assert_eq!(
            worker.local_agg_layouts.len(),
            1,
            "{name} must use one enum layout for parameters, construction, and matching"
        );
        let payload = &worker.local_agg_layouts[0].variant_payloads[0][0].ty;
        let Type::Pointer(inner, _, false) = payload else {
            panic!("{name} must retain its pointer payload");
        };
        let Type::Tensor(ElementType::F32, dims, placement) = inner.as_ref() else {
            panic!("{name} must retain the tensor type inside its pointer");
        };
        assert_eq!(dims.len(), 1, "tensor rank retained in {name}");
        assert_eq!(
            crate::syntax::types::const_value_text(dims[0].as_static().unwrap()),
            Some("4".into()),
            "tensor dimension retained in {name}"
        );
        assert_eq!(
            placement.as_ref().map(|p| &p.space),
            if name == "read_gpu" {
                Some(&crate::syntax::MemorySpace::GpuHbm)
            } else {
                None
            },
            "tensor placement retained in {name}"
        );
    }
}

#[test]
fn generated_struct_layout_records_nested_values_and_pointer_targets() {
    let (did, worker) = lower_with_registry(
        "struct Inner { value: i64 }\n\
         struct Holder<T> { flag: i8, value: T, pointer: *const Inner }\n\
         fn inspect(value: Holder<Inner>) -> void {}",
        "inspect",
    );
    assert!(
        did,
        "the function with a generic struct parameter must lower"
    );
    let inner = worker
        .global
        .registry
        .layout_gid_by_base_name("Inner")
        .unwrap();
    let inner_ty = Type::Struct("Inner".into(), Some(inner));
    let layout = worker
        .local_agg_layouts
        .iter()
        .find(|l| {
            l.type_id
                == super::struct_instance_gid(
                    "Holder",
                    std::slice::from_ref(&inner_ty),
                    worker.global.registry.aggregate_identities(),
                )
                .unwrap()
        })
        .expect("the worker contains the Holder layout");
    assert_eq!(
        layout,
        &crate::layout::GeneratedAggregateLayout {
            type_id: layout.type_id,
            name: "Holder".into(),
            size_bytes: 24,
            align_bytes: 8,
            fields: vec![
                crate::layout::GeneratedFieldLayout {
                    layout: crate::layout::FieldLayout {
                        name: "flag".into(),
                        offset: 0,
                        size: 1,
                        ty: FieldTy::Scalar(ElementType::I8)
                    },
                    mlir_type: crate::mlir_ty::MlirTy::Scalar(crate::mlir_ty::ScalarTy::Int(8)),
                    aggregate_id: None,
                    pointer_target_id: None,
                },
                crate::layout::GeneratedFieldLayout {
                    layout: crate::layout::FieldLayout {
                        name: "value".into(),
                        offset: 8,
                        size: 8,
                        ty: FieldTy::Nominal(inner)
                    },
                    mlir_type: crate::mlir_ty::MlirTy::Struct(vec![
                        crate::mlir_ty::MlirTy::Scalar(crate::mlir_ty::ScalarTy::Int(64))
                    ]),
                    aggregate_id: Some(inner),
                    pointer_target_id: None,
                },
                crate::layout::GeneratedFieldLayout {
                    layout: crate::layout::FieldLayout {
                        name: "pointer".into(),
                        offset: 16,
                        size: 8,
                        ty: FieldTy::Opaque
                    },
                    mlir_type: crate::mlir_ty::MlirTy::Ptr,
                    aggregate_id: None,
                    pointer_target_id: Some(inner),
                },
            ],
            variant_payloads: vec![],
            null_variant: None,
        },
        "the worker must retain the struct's complete generated layout"
    );
}

#[test]
fn aggregate_identity_preserves_declarations_in_bases_and_arguments() {
    use crate::layout::identity::{AggregateBase, AggregateIdentities};
    let first = TypeId::new(10, 1, 0, 0);
    let second = TypeId::new(20, 1, 0, 0);
    let holder = TypeId::new(10, 2, 0, 0);
    let other_holder = TypeId::new(20, 2, 0, 0);
    let identities = AggregateIdentities::new([
        (first, "Node".into()),
        (second, "Node".into()),
        (holder, "Holder".into()),
        (other_holder, "Holder".into()),
        (TypeId::new(10, 3, 0, 0), "Unique".into()),
    ]);
    let pointer =
        |name: &str, id| Type::Pointer(Box::new(Type::Struct(name.into(), id)), None, false);
    for is_enum in [false, true] {
        let identity = |base: AggregateBase<'_>, ty: &Type| {
            if is_enum {
                super::enum_instance_gid(base, std::slice::from_ref(ty), &identities)
            } else {
                super::struct_instance_gid(base, std::slice::from_ref(ty), &identities)
            }
        };
        let key = |base, ty: &Type| {
            identity(AggregateBase::Declaration(base), ty).expect("resolved type has an identity")
        };
        let node = pointer("Node", Some(first));
        assert_ne!(
            key(holder, &node),
            key(holder, &pointer("Node", Some(second))),
            "same-named argument declarations retain different identities"
        );
        assert_ne!(
            key(holder, &node),
            key(other_holder, &node),
            "same-named aggregate declarations retain different identities"
        );
        assert_eq!(
            key(holder, &node),
            key(holder, &pointer("module::Node", Some(first))),
            "attached declaration identity ignores name spelling"
        );
        let attached_base = Type::Struct("module::Holder".into(), Some(holder));
        assert_eq!(
            identity(AggregateBase::Type(&attached_base), &node),
            Some(key(holder, &node)),
            "attached base declaration identity ignores name spelling"
        );
        assert_eq!(
            identity(AggregateBase::Declaration(holder), &pointer("Node", None)),
            None,
            "ambiguous argument names must decline"
        );
        assert_eq!(
            identity(AggregateBase::Name("Holder"), &node),
            None,
            "ambiguous aggregate names must decline"
        );
        assert_eq!(
            identity(
                AggregateBase::Declaration(holder),
                &pointer("Unique", Some(TypeId::new(99, 1, 0, 0)))
            ),
            None,
            "unknown attached IDs must not fall back to a name"
        );
    }
}

#[rstest::rstest]
#[case("Unique", Some(1), Some(1), Some(1))]
#[case("Alias", Some(1), Some(1), Some(1))]
#[case("Unique", None, Some(1), Some(1))]
#[case("Unique", Some(99), None, None)]
#[case("Shared", None, None, None)]
#[case("Shared", Some(2), Some(2), Some(2))]
#[case("Shared", Some(3), None, Some(3))]
#[case("Incomplete", None, None, Some(4))]
#[case("Missing", None, None, None)]
fn nominal_lookup_resolves_declarations_before_storage(
    #[case] name: &str,
    #[case] attached: Option<u64>,
    #[case] storage: Option<u64>,
    #[case] declaration: Option<u64>,
) {
    let id = |n| TypeId::new(1, n, 0, 0);
    let definitions = [
        ("Unique", 1, 4),
        ("Shared", 2, 8),
        ("Shared", 3, 0),
        ("Incomplete", 4, 0),
    ]
    .into_iter()
    .map(|(name, n, align)| crate::registry::TypeDefinition {
        id: id(n),
        name: name.into(),
        size_bytes: align,
        align_bytes: align,
        fields: vec![],
        by_value_dependencies: vec![],
    })
    .collect();
    let mut registry = ImmutableGlobalRegistry::build_and_validate(definitions).unwrap();
    for n in 1..=4 {
        registry.structs.insert(
            id(n),
            crate::registry::StructFields {
                generics: vec![],
                level: crate::registry::TypeLevel {
                    visibility: crate::gid::Visibility::Public,
                    file: None,
                },
                fields: vec![],
                field_levels: vec![],
            },
        );
    }
    let mut lowerer = Lowerer::new(&registry);
    let ty = Type::Struct(name.into(), attached.map(id));
    let expected_storage = storage.map(id);
    // A payload without registry storage gets a layout from the declared fields. These structs
    // have no fields, so it is (0, 1). The registry never leaves a real empty struct incomplete:
    // these definitions do it only to test the lookup order.
    let expected_payload = match (storage, declaration) {
        (Some(n), _) => Some(if n == 1 { (4, 4) } else { (8, 8) }),
        (None, Some(_)) => Some((0, 1)),
        (None, None) => None,
    };
    assert_eq!(
        (
            registry.nominal_layout_id(&ty),
            lowered_ty(&ty, &registry).map(|ty| match ty {
                LoweredTy::Aggregate(id) => Some(id),
                _ => None,
            }),
            agg_gid_of_ty(&ty, &registry),
            lowerer.known_aggregate_id(&ty),
            lowerer.payload_size_align(&ty),
        ),
        (
            expected_storage,
            expected_storage.map(Some),
            expected_storage,
            declaration.map(id),
            expected_payload,
        ),
        "all typed lookups must use the same declaration before requiring storage"
    );
    if attached.is_none() {
        assert_eq!(
            registry.layout_gid_by_base_name(name),
            expected_storage,
            "bare-name storage lookup must use the same ambiguity rule"
        );
    }
}

#[rstest::rstest]
#[case("Data", false, true)]
#[case("Alias", false, true)]
#[case("Data", true, false)]
fn enum_lookup_uses_the_attached_declaration(
    #[case] name: &str,
    #[case] unknown: bool,
    #[case] resolves: bool,
    #[values(false, true)] struct_spelling: bool,
) {
    let source = "enum Data<T> { Some(T), None }";
    let mut lexer = crate::lexer::Lexer::new(source);
    let tokens = lexer.tokenize();
    let mut parser = crate::parser::Parser::new(&tokens, source);
    let mut module = parser.parse().unwrap();
    module.module_path = "crate::lookup".into();
    let registry = crate::pipeline::build_frozen_registry(&[module]).unwrap();
    let declaration = registry
        .layouts
        .values()
        .find(|def| def.name == "Data")
        .unwrap()
        .id;
    let attached = Some(if unknown {
        TypeId::new(99, 99, 0, 0)
    } else {
        declaration
    });
    let base = if struct_spelling {
        Type::Struct(name.into(), attached)
    } else {
        Type::Enum(name.into(), attached)
    };
    let args = vec![Type::Scalar(ElementType::I32)];
    let expected = resolves.then(|| {
        super::enum_instance_gid(declaration, &args, registry.aggregate_identities()).unwrap()
    });
    let ty = Type::GenericInstance(Box::new(base.clone()), args.clone());
    let mut lowerer = Lowerer::new(&registry);
    assert_eq!(
        (
            lowerer.known_aggregate_id(&ty),
            lowerer.enum_instance_layout_of(&base, &args),
            lowerer.lower_ty_synth(&ty).map(|ty| match ty {
                LoweredTy::Aggregate(id) => Some(id),
                _ => None,
            }),
            agg_gid_of_ty(&ty, &registry),
        ),
        (expected, expected, expected.map(Some), expected),
        "enum lookup must preserve attached IDs through layout synthesis"
    );
}

#[test]
fn generic_struct_layout_uses_its_attached_base_declaration() {
    let first = TypeId::new(10, 1, 0, 0);
    let second = TypeId::new(20, 1, 0, 0);
    let definition = |id| crate::registry::TypeDefinition {
        id,
        name: "Holder".into(),
        size_bytes: 0,
        align_bytes: 0,
        fields: vec![],
        by_value_dependencies: vec![],
    };
    let mut registry =
        ImmutableGlobalRegistry::build_and_validate(vec![definition(first), definition(second)])
            .unwrap();
    let fields = |extra| crate::registry::StructFields {
        generics: vec!["T".into()],
        level: crate::registry::TypeLevel {
            visibility: crate::gid::Visibility::Public,
            file: None,
        },
        fields: if extra {
            vec![
                ("value".into(), Type::Generic("T".into(), None)),
                ("extra".into(), Type::Scalar(ElementType::I64)),
            ]
        } else {
            vec![("value".into(), Type::Generic("T".into(), None))]
        },
        field_levels: vec![crate::syntax::FieldLevel::PUBLIC; if extra { 2 } else { 1 }],
    };
    registry.structs.insert(first, fields(false));
    registry.structs.insert(second, fields(true));
    let mut lowerer = Lowerer::new(&registry);
    let args = [Type::Scalar(ElementType::I32)];
    let first_layout = lowerer
        .struct_instance_layout_of(&Type::Struct("Holder".into(), Some(first)), &args)
        .expect("first declaration layout");
    let second_layout = lowerer
        .struct_instance_layout_of(&Type::Struct("Holder".into(), Some(second)), &args)
        .expect("second declaration layout");
    assert_ne!(
        first_layout, second_layout,
        "different base declarations use different layout IDs"
    );
    assert_eq!(
        lowerer.generated_layout(first_layout).unwrap().size_bytes,
        4,
        "first declaration supplies its fields"
    );
    assert_eq!(
        lowerer.generated_layout(second_layout).unwrap().size_bytes,
        16,
        "second declaration supplies its fields"
    );
    assert!(
        lowerer.struct_instance_layout_of("Holder", &args).is_none(),
        "ambiguous base names must not choose a declaration"
    );
}

#[rstest::rstest]
#[case(false)]
#[case(true)]
fn generic_struct_borrowed_tensor_storage_matches_the_registry(#[case] precomputed: bool) {
    let outer = if precomputed {
        "struct Outer { inner: Holder<i32> }"
    } else {
        ""
    };
    let source = format!("struct Holder<T> {{ value: T, tensor: &Tensor<f32,[4]>, tail: i64 }} {outer} fn inspect() -> void {{}}");
    let (ok, worker) = lower_with_registry(&source, "inspect");
    assert!(ok);
    let registry = &worker.global.registry;
    let args = [Type::Scalar(ElementType::I32)];
    let gid = super::struct_instance_gid("Holder", &args, registry.aggregate_identities()).unwrap();
    assert_eq!(
        registry.layouts.contains_key(&gid),
        precomputed,
        "the test controls whether registry storage exists"
    );
    let mut lowerer = Lowerer::new(registry);
    lowerer
        .struct_instance_layout_of("Holder", &args)
        .expect("Holder storage");
    let record = lowerer.generated_layout(gid).unwrap();
    assert_eq!(
        record.size_bytes, 56,
        "borrowed tensor storage retains the complete descriptor size"
    );
    assert_eq!(
        record.align_bytes, 8,
        "borrowed tensor storage retains descriptor alignment"
    );
    assert_eq!(
        record.field_offsets(),
        vec![0, 8, 48],
        "the trailing field follows the complete tensor descriptor"
    );
    assert_eq!(
        record.fields[1].layout.size, 40,
        "a rank-one tensor descriptor occupies 40 bytes"
    );
    assert_eq!(
        record.fields[1].layout.ty,
        FieldTy::Tensor(ElementType::F32, 1),
        "borrowed tensor storage retains its tensor kind"
    );
    assert_eq!(
        record.fields[1].mlir_type,
        crate::mlir_ty::MlirTy::Descriptor(1),
        "borrowed tensor storage uses the descriptor LLVM type"
    );
    if let Some(expected) = registry.layouts.get(&gid) {
        assert_eq!(
            lowerer.layout_of(&gid).unwrap().name,
            expected.name,
            "the lowerer retains the registry instance name"
        );
        assert_eq!(
            record.type_layout().fields,
            expected.fields,
            "generated storage fields match the frozen registry"
        );
    }
}

#[test]
fn generic_struct_preserves_authoritative_registry_padding() {
    let (ok, worker) = lower_with_registry(
        "struct Holder<T> { value: T, tail: i64 } struct Outer { inner: Holder<i32> } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    let mut registry = (*worker.global.registry).clone();
    let args = [Type::Scalar(ElementType::I32)];
    let gid = super::struct_instance_gid("Holder", &args, registry.aggregate_identities()).unwrap();
    let expected = registry.layouts.get_mut(&gid).unwrap();
    // Extra padding distinguishes reuse from another calculation of natural layout.
    expected.size_bytes = 64;
    expected.align_bytes = 16;
    expected.fields[1].offset = 32;
    expected.fields[1].size = 16;
    let expected = expected.clone();
    let mut lowerer = Lowerer::new(&registry);
    lowerer
        .struct_instance_layout_of("Holder", &args)
        .expect("Holder storage");
    let record = lowerer.generated_layout(gid).unwrap();
    assert_eq!(
        record.size_bytes, 64,
        "registry total size takes precedence over recalculation"
    );
    assert_eq!(
        record.align_bytes, 16,
        "registry alignment takes precedence over recalculation"
    );
    assert_eq!(
        record.fields[1].layout.offset, 32,
        "registry field offsets take precedence over recalculation"
    );
    assert_eq!(
        record.fields[1].layout.size, 16,
        "registry field sizes take precedence over recalculation"
    );
    assert_eq!(
        lowerer.layout_of(&gid).unwrap().fields,
        expected.fields,
        "the cached definition retains authoritative storage fields"
    );
}

#[rstest::rstest]
#[case("field_count")]
#[case("field_name")]
fn generic_struct_declines_registry_fields_that_do_not_match_the_declaration(
    #[case] mismatch: &str,
) {
    let (ok, worker) = lower_with_registry(
        "struct Holder<T> { value: T } struct Outer { inner: Holder<i32> } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    let mut registry = (*worker.global.registry).clone();
    let args = [Type::Scalar(ElementType::I32)];
    let gid = super::struct_instance_gid("Holder", &args, registry.aggregate_identities()).unwrap();
    let storage = registry.layouts.get_mut(&gid).unwrap();
    if mismatch == "field_count" {
        storage.fields.push(storage.fields[0].clone());
    } else {
        storage.fields[0].name = "wrong".into();
    }
    let mut lowerer = Lowerer::new(&registry);
    assert!(
        lowerer.struct_instance_layout_of("Holder", &args).is_none(),
        "incompatible registry fields must decline: {mismatch}"
    );
}

#[test]
fn generic_struct_synthesizes_storage_when_the_registry_has_only_a_stub() {
    let (ok, worker) = lower_with_registry(
        "struct Holder<T> { value: T } struct Outer { inner: Holder<i32> } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    let mut registry = (*worker.global.registry).clone();
    let args = [Type::Scalar(ElementType::I32)];
    let gid = super::struct_instance_gid("Holder", &args, registry.aggregate_identities()).unwrap();
    let stub = registry.layouts.get_mut(&gid).unwrap();
    stub.align_bytes = 0;
    stub.size_bytes = 0;
    stub.fields.clear();
    let mut lowerer = Lowerer::new(&registry);
    assert!(
        lowerer.struct_instance_layout_of("Holder", &args).is_some(),
        "a registry stub must allow concrete storage synthesis"
    );
    assert_eq!(
        lowerer.generated_layout(gid).unwrap().size_bytes,
        4,
        "the concrete layout replaces the stub size"
    );
}

#[test]
fn generic_struct_reuses_storage_from_an_argument_independent_base() {
    let (ok, worker) = lower_with_registry(
        "struct Holder<T> { pointer: *const T, tail: i64 } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    let mut registry = (*worker.global.registry).clone();
    let args = [Type::Scalar(ElementType::I32)];
    let gid = super::struct_instance_gid("Holder", &args, registry.aggregate_identities()).unwrap();
    assert!(
        !registry.layouts.contains_key(&gid),
        "this test has only base storage"
    );
    let base = registry.resolve_unique_nominal(&"Holder".into()).unwrap();
    let expected = registry.layouts.get_mut(&base).unwrap();
    expected.size_bytes = 64;
    expected.align_bytes = 16;
    expected.fields[1].offset = 32;
    let expected = expected.clone();
    let mut lowerer = Lowerer::new(&registry);
    lowerer
        .struct_instance_layout_of("Holder", &args)
        .expect("Holder storage");
    let record = lowerer.generated_layout(gid).unwrap();
    assert_eq!(
        record.size_bytes, 64,
        "argument-independent base storage supplies the total size"
    );
    assert_eq!(
        record.align_bytes, 16,
        "argument-independent base storage supplies the alignment"
    );
    assert_eq!(
        record.type_layout().fields,
        expected.fields,
        "argument-independent base storage supplies the fields"
    );
    assert_eq!(
        lowerer.layout_of(&gid).unwrap().id,
        gid,
        "reused base storage retains the concrete instance ID"
    );
}

#[rstest::rstest]
#[case(false)]
#[case(true)]
fn nested_generic_field_metadata_uses_its_storage_id(#[case] precomputed: bool) {
    let outer = if precomputed {
        "struct Outer { inner: Pair<i32> }"
    } else {
        ""
    };
    let source = format!("struct Node {{ value: i32 }} struct Buffer<T> {{ data: *const T, len: i32 }} struct Pair<T> {{ first: T, items: Buffer<T>, pointer: *const Node }} {outer} fn inspect(value: Pair<i32>) -> void {{}}");
    let (ok, worker) = lower_with_registry(&source, "inspect");
    assert!(ok, "the nested generic parameter lowers");
    let registry = &worker.global.registry;
    let parent = worker
        .local_agg_layouts
        .iter()
        .find(|layout| layout.name == "Pair")
        .expect("Pair layout");
    let field = &parent.fields[1];
    let FieldTy::Nominal(storage_id) = field.layout.ty else {
        panic!("the nested field has nominal storage");
    };
    let base = registry.resolve_unique_nominal(&"Buffer".into()).unwrap();
    assert_eq!(
        storage_id == base,
        precomputed,
        "the test covers base storage and concrete generated storage"
    );
    assert_eq!(
        field.aggregate_id,
        Some(storage_id),
        "nested field metadata must identify its resolved storage"
    );
    let storage_type = if let Some(layout) = worker
        .local_agg_layouts
        .iter()
        .find(|layout| layout.type_id == storage_id)
    {
        crate::codegen::flat::generated_storage_type(layout)
    } else {
        crate::codegen::flat::agg_struct_ty_of(storage_id, registry, &mut Vec::new())
            .expect("registry storage type")
    };
    assert_eq!(
        field.mlir_type, storage_type,
        "nested field LLVM storage must match the metadata target"
    );
    assert_eq!(
        field.pointer_target_id, None,
        "a nested value must not acquire pointer target metadata"
    );
    assert_eq!(
        parent.fields[2].aggregate_id, None,
        "a pointer field must not acquire a by-value aggregate ID"
    );
    let node = registry.resolve_unique_nominal(&"Node".into()).unwrap();
    assert_eq!(
        parent.fields[2].pointer_target_id,
        Some(node),
        "pointer fields retain their independent pointee ID"
    );
}

#[test]
fn payload_free_enum_fields_retain_scalar_metadata() {
    let (ok, worker) = lower_with_registry(
        "enum Color { Red, Blue } struct Holder<T> { value: T, color: Color } struct Outer { inner: Holder<i32> } fn inspect(value: Holder<i32>) -> void {}", "inspect",
    );
    assert!(ok);
    let holder = worker
        .local_agg_layouts
        .iter()
        .find(|layout| layout.name == "Holder")
        .expect("Holder layout");
    let field = &holder.fields[1];
    assert_eq!(
        field.aggregate_id, None,
        "a payload-free enum tag must not become an aggregate value"
    );
    assert_eq!(
        field.mlir_type,
        crate::mlir_ty::MlirTy::Scalar(crate::mlir_ty::ScalarTy::Int(32)),
        "a payload-free enum retains integer storage"
    );
}

#[test]
fn enum_layouts_canonicalize_nominal_spellings() {
    let (ok, worker) = lower_with_registry(
        "struct Node { value: i32 } enum Opt<T> { Some(T), None } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    let node = worker
        .global
        .registry
        .resolve_unique_nominal(&"Node".into())
        .unwrap();
    let record = |inner| {
        let mut lowerer = Lowerer::new(&worker.global.registry);
        lowerer
            .enum_instance_layout_of("Opt", &[Type::Pointer(Box::new(inner), None, false)])
            .unwrap();
        lowerer.agg_layouts.remove(0)
    };
    let expected = record(Type::Struct("Node".into(), Some(node)));
    for ty in [
        Type::Struct("Node".into(), None),
        Type::Enum("module::Node".into(), Some(node)),
        Type::Struct("void".into(), Some(node)),
    ] {
        assert_eq!(
            record(ty),
            expected,
            "nominal declaration spellings do not change retained metadata"
        );
    }
}

#[test]
fn enum_layouts_erase_local_borrow_regions() {
    let (ok, worker) = lower_with_registry(
        "struct Node { value: i32 } enum Opt<T> { Some(T), None } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    let node = worker
        .global
        .registry
        .resolve_unique_nominal(&"Node".into())
        .unwrap();
    let borrowed = |region_id| Type::Borrow {
        inner: Box::new(Type::Struct("Node".into(), Some(node))),
        mem_space: None,
        is_mut: false,
        region_id,
    };
    let record = |ty| {
        let mut lowerer = Lowerer::new(&worker.global.registry);
        lowerer
            .enum_instance_layout_of("Opt", &[ty])
            .expect("borrowed enum layout");
        lowerer.agg_layouts.remove(0)
    };
    let first = record(borrowed(17));
    let second = record(borrowed(41));
    assert_eq!(
        first.type_id, second.type_id,
        "local borrow regions do not change aggregate identity"
    );
    assert_eq!(
        first, second,
        "local borrow regions do not change retained layout metadata"
    );
    let mut mutable = borrowed(17);
    if let Type::Borrow { is_mut, .. } = &mut mutable {
        *is_mut = true;
    }
    for (label, ty) in [
        ("borrow mutability", mutable),
        (
            "borrow memory",
            Type::Borrow {
                inner: Box::new(Type::Struct("Node".into(), Some(node))),
                mem_space: Some(crate::syntax::MemorySpace::GpuHbm),
                is_mut: false,
                region_id: 17,
            },
        ),
        (
            "reference kind",
            Type::Ref(
                Box::new(Type::Struct("Node".into(), Some(node))),
                crate::syntax::MemorySpace::CPUDRAM,
            ),
        ),
        (
            "raw pointer kind",
            Type::Pointer(
                Box::new(Type::Struct("Node".into(), Some(node))),
                None,
                false,
            ),
        ),
    ] {
        assert_ne!(
            first.type_id,
            record(ty).type_id,
            "{label} retains a different identity"
        );
    }
    let pointer = |mutable| {
        Type::Pointer(
            Box::new(Type::Struct("Node".into(), Some(node))),
            None,
            mutable,
        )
    };
    assert_ne!(
        record(pointer(false)).type_id,
        record(pointer(true)).type_id,
        "raw pointer permissions retain different identities"
    );
}

#[test]
fn aggregate_identity_ignores_named_expression_source_locations() {
    use crate::syntax::{IdentifierExpr, Placement, Span, Topology};
    let name = |text: &str, column| {
        Expr::Identifier(IdentifierExpr::new(
            text.into(),
            Span {
                line: 4,
                column,
                length: text.len(),
                expansion: 0,
            },
        ))
    };
    let arguments = |text: &str, column| {
        vec![
            Type::Tensor(
                ElementType::F32,
                vec![Dim::Static(name(text, column))],
                None,
            ),
            Type::Const(crate::syntax::ConstArg::new(Expr::BinaryOp(
                crate::syntax::BinaryOpExpr::new(
                    Box::new(name(text, column)),
                    BinaryOp::Mul,
                    Box::new(Expr::Number(NumberExpr::new(
                        "4".into(),
                        None,
                        Span::default(),
                    ))),
                    Span {
                        column,
                        ..Span::default()
                    },
                ),
            ))),
            Type::Pointer(
                Box::new(Type::Scalar(ElementType::I32)),
                Some(Placement::on(Topology::GPU(Box::new(name(text, column))))),
                false,
            ),
        ]
    };
    let (ok, worker) = lower_with_registry(
        "enum Opt<T> { Some(*const T), None } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    for (first, moved) in arguments("N", 2).iter().zip(arguments("N", 20)) {
        let record = |argument: Type| {
            let mut lowerer = Lowerer::new(&worker.global.registry);
            lowerer
                .enum_instance_layout_of("Opt", &[argument])
                .expect("supported layout");
            lowerer.agg_layouts.remove(0)
        };
        assert_eq!(
            record(first.clone()),
            record(moved),
            "source locations do not change retained layout metadata"
        );
    }
    for identity in [enum_instance_gid, struct_instance_gid] {
        for ((first, moved), different) in arguments("N", 2)
            .iter()
            .zip(arguments("N", 20))
            .zip(arguments("M", 2))
        {
            let key = |ty: &Type| {
                identity("Holder", std::slice::from_ref(ty))
                    .expect("supported argument has an identity")
            };
            assert_eq!(
                key(first),
                key(&moved),
                "source locations do not change aggregate identity"
            );
            assert_ne!(
                key(first),
                key(&different),
                "different names retain different aggregate identities"
            );
        }
    }
}

#[test]
fn aggregate_identity_declines_unsupported_constant_expressions() {
    let argument = Type::Const(crate::syntax::ConstArg::new(Expr::FunctionCall(
        crate::syntax::FunctionCallExpr::new(
            "calculate".into(),
            None,
            Vec::new(),
            crate::syntax::Span::default(),
        ),
    )));
    for identity in [enum_instance_gid, struct_instance_gid] {
        assert_eq!(
            identity("Holder", std::slice::from_ref(&argument)),
            None,
            "unsupported expressions must not receive an unstable aggregate ID"
        );
    }
    let (ok, worker) = lower_with_registry(
        "enum Opt<T> { Some(*const T), None } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok);
    let mut lowerer = Lowerer::new(&worker.global.registry);
    assert!(
        lowerer
            .enum_instance_layout_of("Opt", &[argument])
            .is_none(),
        "unsupported identity must decline layout generation"
    );
    assert!(lowerer.agg_layouts.is_empty());
}

#[test]
fn aggregate_identity_preserves_tensor_placement() {
    use crate::syntax::{MemorySpace, Placement, Topology};
    let pointer = |placement| {
        Type::Pointer(
            Box::new(Type::Tensor(
                ElementType::F32,
                vec![Dim::Static(Expr::Number(NumberExpr::new(
                    "4".into(),
                    None,
                    crate::syntax::Span::default(),
                )))],
                placement,
            )),
            None,
            false,
        )
    };
    let host = pointer(None);
    let gpu = pointer(Some(Placement::at(MemorySpace::GpuHbm)));
    let same_gpu = pointer(Some(Placement::on(Topology::gpu(0))));
    let other_gpu = pointer(Some(Placement::on(Topology::gpu(1))));
    for (name, identity) in [
        (
            "enum",
            enum_instance_gid as fn(&str, &[Type]) -> Option<TypeId>,
        ),
        (
            "struct",
            struct_instance_gid as fn(&str, &[Type]) -> Option<TypeId>,
        ),
    ] {
        let id = |ty| identity("Holder", std::slice::from_ref(ty));
        assert_ne!(id(&host), id(&gpu), "{name} distinguishes tensor memories");
        let explicit_host = pointer(Some(Placement::at(MemorySpace::CPUDRAM)));
        assert_ne!(
            id(&host),
            id(&explicit_host),
            "{name} retains explicit placement for the calling convention"
        );
        assert_eq!(
            id(&gpu),
            id(&same_gpu),
            "{name} recognizes the same placement"
        );
        assert_ne!(
            id(&gpu),
            id(&other_gpu),
            "{name} distinguishes device indices"
        );
    }
}

#[test]
fn aggregate_identity_uses_constant_values() {
    let constant = |text: &str| {
        Type::Const(crate::syntax::ConstArg::new(Expr::Number(NumberExpr::new(
            text.into(),
            None,
            crate::syntax::Span::default(),
        ))))
    };
    let leading_zero = [Type::Scalar(ElementType::I32), constant("03")];
    let ordinary = [Type::Scalar(ElementType::I32), constant("3")];
    let different = [Type::Scalar(ElementType::I32), constant("4")];
    assert_eq!(
        struct_instance_gid("Sized", &leading_zero),
        struct_instance_gid("Sized", &ordinary),
        "equal constants identify the same struct layout"
    );
    assert_ne!(
        struct_instance_gid("Sized", &ordinary),
        struct_instance_gid("Sized", &different),
        "different constants identify different struct layouts"
    );
}

#[test]
fn aggregate_identity_keeps_nested_field_layouts_registered() {
    let source =
        include_str!("../../../tests/backend/pass/nested_struct_with_a_leading_zero_constant.vx");
    let (ok, worker) = lower_with_registry(source, "main");
    assert!(ok, "the function with a nested struct lowers");
    let holder = worker
        .local_agg_layouts
        .iter()
        .find(|layout| layout.name == "Holder")
        .expect("Holder layout");
    let inner = holder.fields[0].aggregate_id.expect("nested struct ID");
    assert_eq!(
        holder.fields[0].layout.ty,
        FieldTy::Nominal(inner),
        "the nested constant-argument field uses one storage and metadata ID"
    );
    assert!(
        worker
            .local_agg_layouts
            .iter()
            .any(|layout| layout.type_id == inner)
            || worker.global.registry.layouts.contains_key(&inner),
        "the nested field's aggregate ID identifies a registered layout"
    );
}

#[test]
fn aggregate_identity_ignores_tensor_dimension_source_annotations() {
    let (ok, worker) = lower_with_registry(
        "enum Opt<T> { Some(T), None } fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok, "the setup function lowers");
    let pointer = |value: &str, column, annotation| {
        Type::Pointer(
            Box::new(Type::Tensor(
                ElementType::F32,
                vec![Dim::Static(Expr::Number(NumberExpr::new(
                    value.into(),
                    annotation,
                    crate::syntax::Span {
                        line: 3,
                        column,
                        length: value.len(),
                        expansion: 0,
                    },
                )))],
                None,
            )),
            None,
            false,
        )
    };
    let mut first = Lowerer::new(&worker.global.registry);
    let mut second = Lowerer::new(&worker.global.registry);
    assert!(first
        .enum_instance_layout_of("Opt", &[pointer("04", 7, None)])
        .is_some());
    assert!(second
        .enum_instance_layout_of("Opt", &[pointer("4", 19, Some(ElementType::I32))])
        .is_some());
    assert_eq!(
        first.agg_layouts, second.agg_layouts,
        "equal tensor dimensions retain equal metadata across source locations"
    );
}

#[test]
fn enum_layouts_ignore_constant_argument_source_locations() {
    let (ok, worker) = lower_with_registry(
        "struct Grid<const N: i32> { value: i32 }\n\
         enum Opt<T> { Some(T), None }\n\
         fn inspect() -> void {}",
        "inspect",
    );
    assert!(ok, "the setup function lowers");
    let payload_type = |value: &str, column, annotation| {
        Type::Pointer(
            Box::new(Type::GenericInstance(
                Box::new(Type::Struct("Grid".into(), None)),
                vec![Type::Const(crate::syntax::ConstArg::new(Expr::Number(
                    crate::syntax::NumberExpr::new(
                        value.into(),
                        annotation,
                        crate::syntax::Span {
                            line: 3,
                            column,
                            length: 1,
                            expansion: 0,
                        },
                    ),
                )))],
            )),
            None,
            false,
        )
    };
    let mut layouts = Vec::new();
    for ty in [
        payload_type("3", 7, None),
        payload_type("3", 19, Some(ElementType::I32)),
        payload_type("4", 7, None),
    ] {
        let mut lowerer = Lowerer::new(&worker.global.registry);
        assert!(lowerer.enum_instance_layout_of("Opt", &[ty]).is_some());
        assert_eq!(lowerer.agg_layouts.len(), 1, "one enum layout");
        layouts.push(lowerer.agg_layouts.remove(0));
    }
    assert_eq!(
        layouts[0], layouts[1],
        "equal constant arguments share a layout across source locations"
    );
    assert_ne!(
        layouts[0].variant_payloads[0][0].ty, layouts[2].variant_payloads[0][0].ty,
        "different constant arguments retain different payload types"
    );
}

#[rstest::rstest]
#[case::unused(false)]
#[case::used(true)]
fn enum_variant_metadata_does_not_keep_a_tensor_temporary_alive(#[case] real_use: bool) {
    let (_, worker) = lower_with_registry("fn inspect() -> void {}", "inspect");
    {
        let mut lowerer = Lowerer::new(&worker.global.registry);
        lowerer.emit_effect(Opcode::Nop, Register(0), Register(0), 0);
        let tensor = lowerer.emit_typed(
            Opcode::TensorAlloc,
            Register(0),
            Register(0),
            LoweredTy::Tensor {
                elem: ElementType::F32,
                shape: vec!["4".into()],
            },
            0,
        );
        // The variant index equals the temporary's register, but it is an immediate.
        lowerer.emit_typed(
            Opcode::EnumPayloadLoad,
            if real_use { tensor.reg } else { Register(0) },
            Register(0),
            LoweredTy::Scalar(ElementType::I32),
            EnumPayloadIndex {
                variant: 1,
                field: 0,
            }
            .encode(),
        );
        lowerer.drop_temps_here(None);
        let drops: Vec<_> = lowerer
            .code
            .iter()
            .filter(|ins| ins.opcode == Opcode::TensorDrop)
            .map(|ins| ins.operand1)
            .collect();
        let expected = if real_use { vec![] } else { vec![tensor.reg] };
        assert_eq!(drops, expected, "tensor cleanup with real use: {real_use}");
    }
}

#[test]
fn generated_enum_layouts_agree_with_or_without_attached_type_ids() {
    let (did, worker) = lower_with_registry(
        "struct Item { value: i32 }\n\
         struct Holder<T> { value: T }\n\
         enum Opt<T> { Some(T), None }\n\
         fn inspect() -> void {}",
        "inspect",
    );
    assert!(did, "the setup function lowers");
    let registry = &worker.global.registry;
    let item = registry.resolve_unique_nominal(&"Item".into()).unwrap();
    let holder = registry.resolve_unique_nominal(&"Holder".into()).unwrap();
    let missing = Type::Struct("Item".into(), None);
    let attached = Type::Struct("Item".into(), Some(item));
    for (name, first, second) in [
        ("plain struct", missing.clone(), attached.clone()),
        (
            "pointer target",
            Type::Pointer(Box::new(missing.clone()), None, false),
            Type::Pointer(Box::new(attached.clone()), None, false),
        ),
        (
            "generic struct arguments",
            Type::GenericInstance(Box::new(Type::Struct("Holder".into(), None)), vec![missing]),
            Type::GenericInstance(
                Box::new(Type::Struct("Holder".into(), Some(holder))),
                vec![attached],
            ),
        ),
    ] {
        let mut first_worker = Lowerer::new(registry);
        let mut second_worker = Lowerer::new(registry);
        assert!(first_worker
            .enum_instance_layout_of("Opt", &[first])
            .is_some());
        assert!(second_worker
            .enum_instance_layout_of("Opt", &[second])
            .is_some());
        assert_eq!(
            first_worker.agg_layouts, second_worker.agg_layouts,
            "canonical layout for {name}"
        );
    }
}

#[test]
fn generated_enum_layout_keeps_variant_types_separate_from_storage() {
    let (did, worker) = lower_with_registry(
        "enum Number<T> { Small(T), Large(u64), Empty }\n\
         fn inspect(value: Number<i8>) -> void {}",
        "inspect",
    );
    assert!(did, "the function with an enum parameter must lower");
    let gid = super::enum_instance_gid(
        "Number",
        &[Type::Scalar(ElementType::I8)],
        worker.global.registry.aggregate_identities(),
    )
    .unwrap();
    let layout = worker
        .local_agg_layouts
        .iter()
        .find(|l| l.type_id == gid)
        .expect("the worker contains the Number layout");
    let payload = |ty| crate::layout::GeneratedPayloadLayout {
        ty: Type::Scalar(ty),
        aggregate_id: None,
        pointer_target_id: None,
    };
    assert_eq!(
        layout,
        &crate::layout::GeneratedAggregateLayout {
            type_id: gid,
            name: "Number".into(),
            size_bytes: 16,
            align_bytes: 8,
            fields: vec![
                crate::layout::GeneratedFieldLayout {
                    layout: crate::layout::FieldLayout {
                        name: "tag".into(),
                        offset: 0,
                        size: 4,
                        ty: FieldTy::Scalar(ElementType::I32)
                    },
                    mlir_type: crate::mlir_ty::MlirTy::Scalar(crate::mlir_ty::ScalarTy::Int(32)),
                    aggregate_id: None,
                    pointer_target_id: None,
                },
                crate::layout::GeneratedFieldLayout {
                    layout: crate::layout::FieldLayout {
                        name: "payload_0".into(),
                        offset: 8,
                        size: 8,
                        ty: FieldTy::Opaque
                    },
                    mlir_type: crate::mlir_ty::MlirTy::Scalar(crate::mlir_ty::ScalarTy::Int(64)),
                    aggregate_id: None,
                    pointer_target_id: None,
                },
            ],
            variant_payloads: vec![
                vec![payload(ElementType::I8)],
                vec![payload(ElementType::U64)],
                vec![]
            ],
            null_variant: None,
        },
        "a shared i64 slot must retain the actual i8 and u64 variant types"
    );
}

#[test]
fn generated_enum_layout_keeps_each_variants_pointer_target() {
    let (did, worker) = lower_with_registry(
        "struct Left { value: i32 }\n\
         struct Right { value: i64 }\n\
         enum Address { First(*const Left), Second(*const Right) }\n\
         fn inspect(value: Address) -> void {}",
        "inspect",
    );
    assert!(did, "the function with a pointer payload must lower");
    let registry = &worker.global.registry;
    let left = registry.layout_gid_by_base_name("Left").unwrap();
    let right = registry.layout_gid_by_base_name("Right").unwrap();
    let layout = worker
        .local_agg_layouts
        .iter()
        .find(|l| {
            l.type_id
                == super::enum_instance_gid(
                    "Address",
                    &[],
                    worker.global.registry.aggregate_identities(),
                )
                .unwrap()
        })
        .expect("the worker contains the Address layout");
    let payload = |name: &str, gid| crate::layout::GeneratedPayloadLayout {
        ty: Type::Pointer(Box::new(Type::Struct(name.into(), Some(gid))), None, false),
        aggregate_id: None,
        pointer_target_id: Some(gid),
    };
    assert_eq!(
        layout.variant_payloads,
        vec![vec![payload("Left", left)], vec![payload("Right", right)]],
        "variants sharing a pointer slot must retain distinct pointer targets"
    );
}

#[test]
fn an_enum_of_a_reference_or_nothing_has_no_tag() {
    // A reference is never null, so `None` of `Maybe<&i32>` is a null pointer, with no tag. A
    // raw pointer can be null. This module's `Box` is not the standard one, so it can be null too.
    let (did, worker) = lower_with_registry(
        "struct Box<T> { ptr: *mut T }\n\
         enum Maybe<T> { None, Some(T) }\n\
         fn inspect(a: Maybe<&i32>, b: Maybe<*const i32>, c: Maybe<Box<i32>>) -> void {}",
        "inspect",
    );
    assert!(did, "the function with three Maybe parameters must lower");
    let mut layouts: Vec<String> = worker
        .local_agg_layouts
        .iter()
        .filter(|l| l.name == "Maybe")
        .map(|l| {
            let payload = match &l.variant_payloads[1][0].ty {
                Type::Borrow { .. } => "reference",
                Type::Pointer(..) => "raw pointer",
                _ => "box",
            };
            format!("{payload} {} {:?}", l.size_bytes, l.null_variant)
        })
        .collect();
    layouts.sort();
    assert_eq!(
        layouts,
        ["box 16 None", "raw pointer 16 None", "reference 8 Some(0)"]
    );
}

#[test]
fn the_control_flow_scan_sees_nested_and_trailing_positions() {
    // Each shape here hid a value-`if` from an earlier version of the scan; the register
    // path then let a branch's rebind escape its block. The scan is pinned directly, since
    // an end-to-end repro exists only for shapes the checker admits.
    let has = |src: &str| body_has_control_flow(&parse_fn(src).body);
    // A value-if nested in a call argument -- the shape that panicked as invalid MLIR.
    assert!(has(
            "fn f() -> i32 { let mut y = 5; let r = g(if y > 1 { y = 7; 1 } else { 0 }); return y + r; }"
        ));
    // A compound assignment whose right side branches.
    assert!(has(
        "fn f(c : bool) -> i32 { let mut x = 1; x += if c { 10 } else { 20 }; return x; }"
    ));
    // A binary operand.
    assert!(has(
        "fn f(c : bool) -> i32 { let v = (if c { 1 } else { 2 }) + 3; return v; }"
    ));
    // An array element.
    assert!(has(
        "fn f(c : bool) -> i32 { let a = [if c { 1 } else { 2 }, 3]; return a[0]; }"
    ));
    // A block's trailing expression, at any nesting.
    assert!(has(
        "fn f(c : bool) -> i32 { let mut x = 1; unsafe { if c { x = 0; } } return x; }"
    ));
    // And straight-line code still reads as straight-line.
    assert!(!has(
        "fn f() -> i32 { let a = 1; let b = a + 2; return b; }"
    ));
}

#[test]
fn the_struct_scan_sees_branches_and_trailing_positions() {
    let has = |src: &str| body_constructs_struct(&parse_fn(src).body);
    assert!(has(
        "struct P { x: i32 }\nfn f() -> i32 { let p = unsafe { P { x: 1 } }; return p.x; }"
    ));
    assert!(has(
            "struct P { x: i32 }\nfn f(c : bool) -> i32 { let p = if c { P { x: 1 } } else { P { x: 2 } }; return p.x; }"
        ));
    assert!(!has("fn f() -> i32 { return 3; }"));
}

#[test]
fn matmul_result_is_the_product_shape_not_the_left_operand() {
    // `[2, 3] @ [3, 4]` is `[2, 4]`. The generic binary rule gives the result the LEFT
    // operand's type, which is right for an elementwise op and wrong for a matmul.
    let f = parse_fn(
        "fn f() -> i32 { let a = Tensor<f32>([2, 3]); \
             let b = Tensor<f32>([3, 4]); let c = a @ b; return 0; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("a static matmul should lower");
    let ins = w
        .local_hir_stream
        .iter()
        .position(|i| i.opcode == Opcode::Matmul)
        .expect("the Matmul instruction");
    let gid = w.local_type_stream[w.local_hir_stream[ins].type_idx.0 as usize];
    let shape = w
        .local_tensor_types
        .iter()
        .find(|(g, _, _)| *g == gid)
        .map(|(_, _, s)| s.clone())
        .expect("the result's shape is recorded");
    assert_eq!(shape, vec!["2".to_string(), "4".to_string()]);
    verify_hir_stream(&w);
}

#[test]
fn half_matmul_keeps_its_element_type() {
    // Elementwise arithmetic on half operands is done in f32, so the generic rule widens the
    // result. A matmul accumulates in f32 but stores half, so it must not.
    let f = parse_fn(
        "fn f() -> i32 { let a = Tensor<f16>([2, 2]); \
             let b = Tensor<f16>([2, 2]); let c = a @ b; return 0; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("a half matmul should lower");
    let ins = w
        .local_hir_stream
        .iter()
        .position(|i| i.opcode == Opcode::Matmul)
        .expect("the Matmul instruction");
    let gid = w.local_type_stream[w.local_hir_stream[ins].type_idx.0 as usize];
    let elem = w
        .local_tensor_types
        .iter()
        .find(|(g, _, _)| *g == gid)
        .map(|(_, e, _)| e.clone())
        .expect("the result's element type is recorded");
    assert_eq!(elem, ElementType::F16);
    verify_hir_stream(&w);
}

#[test]
fn autodiff_lowers_to_one_opcode_per_mode() {
    // `grad` and `jvp` differ only by the mode packed into `imm`, and `jvp` carries its tangent
    // as a trailing argument. `vjp` reuses reverse mode and multiplies by the cotangent, so it
    // adds a `Mul` rather than a mode of its own.
    for (call, mode, args, muls) in [
        ("grad(cube, x)", AUTODIFF_REVERSE, 1, 0),
        ("vjp(cube, x, x)", AUTODIFF_REVERSE, 1, 1),
        ("jvp(cube, x, x)", AUTODIFF_FORWARD, 2, 0),
    ] {
        let src = format!(
            "fn cube(v: f32) -> f32 {{ return v * v * v; }}\n\
                 fn f(x: f32) -> f32 {{ return {call}; }}"
        );
        let (did, w) = lower_with_registry(&src, "f");
        assert!(did, "{call} should lower");
        assert_eq!(count(&w, Opcode::AutoDiff), 1, "{call}: one AutoDiff");
        let ins = w
            .local_hir_stream
            .iter()
            .find(|i| i.opcode == Opcode::AutoDiff)
            .expect("the AutoDiff instruction");
        assert_eq!(
            ins.imm >> AUTODIFF_MODE_SHIFT,
            mode,
            "{call}: differentiation mode"
        );
        assert_eq!(ins.imm & 0xffff_ffff, args, "{call}: argument count");
        assert_eq!(count(&w, Opcode::Arg), args as usize, "{call}: Arg count");
        assert_eq!(count(&w, Opcode::Mul), muls, "{call}: seed multiply");
        verify_hir_stream(&w);
    }
}

#[test]
fn indirect_call_borrow_materializes_its_argument() {
    let function =
        parse_fn("fn f() -> i32 { let x = 10; let read = |p : &i32| *p; return (read)(&x); }");
    let Statement::Return(return_stmt) = function.body.last().expect("return statement") else {
        panic!("function ends with a return statement");
    };
    let Expr::IndirectCall(call) = return_stmt.expr.as_ref().expect("return value") else {
        panic!("parenthesized callee parses as an indirect call");
    };
    assert!(
        matches!(call.args.as_slice(), [Expr::Borrow(_)]),
        "the indirect call has one borrowed argument"
    );

    let uses = local_uses(&function.body);

    assert!(
        uses.materialized
            .iter()
            .any(|(name, _)| name.as_ref() == "x"),
        "an indirect call passing &x must materialize x"
    );
}

#[test]
fn indirect_call_reference_argument_escapes_its_place_binding() {
    let function = parse_fn(
        "fn f() -> i32 { let x = 10; let r = &x; let read = |p : &i32| *p; return (read)(r); }",
    );

    let uses = local_uses(&function.body);

    assert!(
        !has_place(&uses, "r"),
        "a reference passed to an indirect call escapes its place binding"
    );
}

#[test]
fn struct_param_lowers_as_aggregate_slot() {
    // A struct parameter forces the memory model: its `Alloca` is sized from the registry
    // layout (Point = two i32s = 8 bytes) and its aggregate GID flows through the type stream.
    let (did, w) = lower_with_registry(
        "struct Point { x: i32, y: i32 }\nfn id(p: Point) -> Point { return p; }",
        "id",
    );
    assert!(did, "struct-param identity fn should lower");
    let alloca = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::Alloca)
        .expect("an Alloca slot for the aggregate param");
    assert_eq!(alloca.imm, 8, "Point Alloca sized from its 8-byte layout");
    // A scalar's GID lives in module 0; an aggregate GID carries the (nonzero) module hash, so
    // its presence proves the aggregate type reached the flat type stream.
    assert!(
        w.local_type_stream.iter().any(|t| t.module_id() != 0),
        "the Point aggregate GID is in the type stream"
    );
    assert_eq!(count(&w, Opcode::Store), 1, "the incoming struct is stored");
    assert!(count(&w, Opcode::SlotLoad) >= 1, "return reads the slot");
    assert_eq!(count(&w, Opcode::Ret), 1);
    verify_hir_stream(&w);
}

#[test]
fn generic_aggregate_param_resolves_via_base_layout() {
    // A monomorphized generic struct instance (`Wrap<i32>`) resolves to its base nominal's layout
    // when that layout is instance-independent — a pointer field is 8 bytes for any `T`, so
    // `Wrap<T> { data: *mut T, n: i32 }` has a concrete layout regardless of `T`. So a function
    // taking and returning `Wrap<i32>` HIR-lowers as an aggregate: the type-level foundation the
    // `Vec<T>` surface builds on. (The flat *emitter* still declines an aggregate with a pointer
    // field — a later layer — so this asserts the HIR lowering only.)
    let (did, w) = lower_with_registry(
        "struct Wrap<T> { data: *mut T, n: i32 }\n\
             fn id(w: Wrap<i32>) -> Wrap<i32> { return w; }",
        "id",
    );
    assert!(
        did,
        "generic-aggregate identity fn should HIR-lower via the base layout"
    );
    // The aggregate GID (nonzero module hash) reached the type stream — the generic instance
    // resolved to a concrete layout rather than declining.
    assert!(
        w.local_type_stream.iter().any(|t| t.module_id() != 0),
        "the Wrap<i32> aggregate GID is in the type stream"
    );
    verify_hir_stream(&w);
}

#[test]
fn pointer_field_and_raw_index_lower_through_self_pointer() {
    // The `Vec` surface in miniature (#242): a `&mut Buf` self pointer whose fields are read/
    // written through the pointer (`FieldLoad`/`FieldStore`) and whose raw-pointer field is
    // indexed (`PtrIndex` place + `PtrStore`). `b.data[0] = v` is a raw-pointer element store;
    // `b.len = b.len + 1` reads then writes the scalar field.
    let (did, w) = lower_with_registry(
        "struct Buf { data: *mut i32, len: i32 }\n\
             fn bump(b: &mut Buf, v: i32) -> i32 { unsafe { b.data[0] = v; } \
             b.len = b.len + 1; return 0; }",
        "bump",
    );
    assert!(
        did,
        "field access + raw-pointer index through a self pointer should lower"
    );
    // `b.data` (a pointer field) -> a `FieldLoad`; `b.data[0] = v` -> a `PtrIndex` place + a
    // `PtrStore`; `b.len` read -> a `FieldLoad`; `b.len = ...` -> a `FieldStore`.
    assert_eq!(
        count(&w, Opcode::PtrIndex),
        1,
        "one raw-pointer element place"
    );
    assert_eq!(
        count(&w, Opcode::PtrStore),
        1,
        "one raw-pointer element store"
    );
    assert!(
        count(&w, Opcode::FieldLoad) >= 2,
        "b.data and b.len are read"
    );
    assert_eq!(count(&w, Opcode::FieldStore), 1, "b.len is written");
    // The self pointer binds as an SSA register (no aggregate `Alloca` for it), so the only
    // slots are the memory-mode scalar locals — never the `&mut Buf` itself.
    verify_hir_stream(&w);
}

#[test]
fn struct_field_read_lowers_to_field_load() {
    // `p.y` selects field 1, independently of its byte offset.
    let (did, w) = lower_with_registry(
        "struct Point { x: i32, y: i32 }\nfn gety(p: Point) -> i32 { return p.y; }",
        "gety",
    );
    assert!(did, "a scalar field read should lower");
    let fl = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::FieldLoad)
        .expect("a FieldLoad instruction");
    assert_eq!(fl.imm, encode_field_index(1), "y is field 1");
    assert_eq!(count(&w, Opcode::FieldLoad), 1);
    assert_eq!(count(&w, Opcode::Ret), 1);
    verify_hir_stream(&w);
}

#[rstest::rstest]
#[case::first_empty(1)]
#[case::second_empty(2)]
#[case::number(3)]
fn enum_constructor_distinguishes_payloads_at_the_same_offset(#[case] field: usize) {
    let (did, worker) = lower_with_registry(
        "struct First {}\nstruct Second {}\n\
         enum Value { Values(First, Second, i32) }\n\
         fn make(number: i32) -> Value { return Value::Values(First {}, Second {}, number); }",
        "make",
    );
    assert!(did, "the enum constructor lowers");
    let layout = worker
        .local_agg_layouts
        .iter()
        .find(|layout| layout.name == "Value")
        .expect("Value has a generated layout");
    assert_eq!(
        layout.field_offsets(),
        vec![0, 4, 4, 4],
        "all three payload slots must share offset four"
    );
    let stores: Vec<_> = worker
        .local_hir_stream
        .iter()
        .filter(|instruction| instruction.opcode == Opcode::FieldStore)
        .collect();
    assert_eq!(
        stores.len(),
        4,
        "the constructor stores the tag and all three payloads"
    );
    assert_eq!(
        stores[field].imm,
        encode_field_index(field),
        "constructor payload field {field} must retain its own index"
    );
    verify_hir_stream(&worker);
}

#[test]
fn field_read_index_is_independent_of_alignment_padding() {
    // Padding changes the byte offset, but b remains field 1.
    let (did, w) = lower_with_registry(
        "struct Rec { a: i8, b: i32 }\nfn getb(r: Rec) -> i32 { return r.b; }",
        "getb",
    );
    assert!(did);
    let fl = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::FieldLoad)
        .expect("a FieldLoad instruction");
    assert_eq!(
        fl.imm,
        encode_field_index(1),
        "b remains field 1 after padding"
    );
    verify_hir_stream(&w);
}

#[test]
fn struct_construction_lowers_to_alloca_and_field_stores() {
    // Construction stores each field by index. The later read uses the same slot.
    let (did, w) = lower_with_registry(
        "struct Point { x: i32, y: i32 }\n\
             fn build() -> i32 { let p = Point { x: 7i32, y: 9i32 }; return p.y; }",
        "build",
    );
    assert!(did, "struct construction + field read should lower");
    assert_eq!(count(&w, Opcode::Alloca), 1, "one aggregate slot for p");
    let alloca = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::Alloca)
        .unwrap();
    assert_eq!(alloca.imm, 8, "Point slot sized from its layout");
    assert_eq!(count(&w, Opcode::FieldStore), 2, "x and y stored");
    let store_indices: Vec<u64> = w
        .local_hir_stream
        .iter()
        .filter(|i| i.opcode == Opcode::FieldStore)
        .map(|i| i.imm)
        .collect();
    assert!(
        store_indices.contains(&encode_field_index(0))
            && store_indices.contains(&encode_field_index(1)),
        "fields stored at explicit indices 0 and 1, got {store_indices:?}"
    );
    assert_eq!(count(&w, Opcode::FieldLoad), 1, "p.y read");
    verify_hir_stream(&w);
}

#[test]
fn tensor_param_binds_as_ssa_reg_with_tensor_gid() {
    // A tensor parameter is a reference value (memref): it binds as an SSA register (no Alloca),
    // and its element+shape GID enters the flat type stream.
    let f = parse_fn("fn f(q: Tensor<f32, [2, 4]>) -> i32 { return 0; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("tensor-param fn should lower");
    assert_eq!(
        count(&w, Opcode::Alloca),
        0,
        "a tensor param is a reference, not stack-allocated"
    );
    let expected = tensor_gid(&ElementType::F32, &["2".to_string(), "4".to_string()]);
    assert!(
        w.local_type_stream.contains(&expected),
        "the tensor GID is in the type stream"
    );
    verify_hir_stream(&w);
}

#[test]
fn tensor_full_index_yields_scalar_element() {
    // `q[0][1]` on a rank-2 tensor rank-reduces twice: [2,4] -> [4] -> scalar f32.
    let f = parse_fn("fn f(q: Tensor<f32, [2, 4]>) -> f32 { return q[0][1]; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("tensor element read should lower");
    assert_eq!(
        count(&w, Opcode::TensorIndex),
        2,
        "two rank-reducing indexes"
    );
    assert_eq!(count(&w, Opcode::Alloca), 0);
    // The intermediate row type and the final scalar element are both in the type stream.
    let row = tensor_gid(&ElementType::F32, &["4".to_string()]);
    assert!(
        w.local_type_stream.contains(&row),
        "row (rank-1) tensor GID present"
    );
    assert!(
        w.local_type_stream.contains(&scalar_gid(&ElementType::F32)),
        "scalar element GID present"
    );
    verify_hir_stream(&w);
}

#[test]
fn tensor_partial_index_yields_row_view() {
    // `q[0]` on [2,4] yields a rank-1 row view [4] (one TensorIndex, tensor result).
    let f = parse_fn("fn f(q: Tensor<f32, [2, 4]>) -> Tensor<f32, [4]> { return q[0]; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("row view should lower");
    assert_eq!(count(&w, Opcode::TensorIndex), 1);
    let row = tensor_gid(&ElementType::F32, &["4".to_string()]);
    assert!(w.local_type_stream.contains(&row), "row tensor GID present");
    verify_hir_stream(&w);
}

/// The result-type GID of the first instruction with `op`.
fn result_gid(w: &LocalWorkerState, op: Opcode) -> TypeId {
    let ins = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == op)
        .expect("op present");
    w.local_type_stream[ins.type_idx.0 as usize]
}

#[test]
fn tensor_elementwise_mul_yields_a_tensor() {
    // `a * b` on two tensors is elementwise: a `Mul` whose *result type* is the tensor.
    let f = parse_fn(
        "fn f(a: Tensor<f32, [4]>, b: Tensor<f32, [4]>) -> Tensor<f32, [4]> { return a * b; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("elementwise mul should lower");
    assert_eq!(count(&w, Opcode::Mul), 1);
    assert_eq!(
        result_gid(&w, Opcode::Mul),
        tensor_gid(&ElementType::F32, &["4".to_string()]),
        "elementwise result is the tensor type"
    );
    verify_hir_stream(&w);
}

#[test]
fn scalar_times_tensor_broadcasts_to_a_tensor() {
    // `s * a` (scalar on the left) still yields the tensor type -- the result-type pick must
    // follow the tensor operand, not the lhs.
    let f = parse_fn("fn f(a: Tensor<f32, [4]>, s: f32) -> Tensor<f32, [4]> { return s * a; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("scalar*tensor should lower");
    assert_eq!(
        result_gid(&w, Opcode::Mul),
        tensor_gid(&ElementType::F32, &["4".to_string()]),
        "scalar broadcasts: result is the tensor type"
    );
    verify_hir_stream(&w);
}

#[test]
fn broadcast_write_path_composes() {
    // Allocate the output, weight v by a scaled score, and store the row back -- alloc +
    // elementwise + index + store, the whole non-scalar surface in one flat stream.
    let f = parse_fn(
        "fn attn(score: f32, v: Tensor<f32, [4]>, scale: f32) -> Tensor<f32, [2, 4]> \
             { let o = Tensor<f32>([2, 4]); o[0] = v * (score * scale); return o; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("the FA write path should lower");
    assert_eq!(count(&w, Opcode::TensorAlloc), 1, "output buffer");
    assert_eq!(count(&w, Opcode::TensorIndex), 1, "o[0]");
    assert_eq!(count(&w, Opcode::Mul), 2, "scale the score, then weight v");
    assert_eq!(count(&w, Opcode::TensorStore), 1, "o[0] = ...");
    verify_hir_stream(&w);
}

#[test]
fn a_run_time_extent_rides_on_an_arg_before_the_alloc() {
    // `Tensor<f32>([n])` with `n` a parameter: the extent is an `Arg` immediately before the
    // `TensorAlloc`, the shape says `?` there, and the byte size is 0 -- there is none to
    // state. The typed form `Tensor<f32, [?, 4]>::uninit([n, 4])` reads its `?` off the array.
    let f =
        parse_fn("fn build(n: i32) -> Tensor<f32, [?]> { let a = Tensor<f32>([n]); return a; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("a run-time allocation lowers");
    assert_eq!(count(&w, Opcode::Arg), 1, "one extent");
    assert_eq!(count(&w, Opcode::TensorAlloc), 1);
    assert_eq!(
        op_imm(&w, Opcode::TensorAlloc),
        Some(0),
        "no static byte size"
    );
    let (i, _) = w
        .local_hir_stream
        .iter()
        .enumerate()
        .find(|(_, ins)| ins.opcode == Opcode::TensorAlloc)
        .unwrap();
    assert_eq!(
        w.local_hir_stream[i - 1].opcode,
        Opcode::Arg,
        "the extent precedes the alloc"
    );
    verify_hir_stream(&w);

    let f = parse_fn(
            "fn build(n: i32) -> Tensor<f32, [?, 4]> { let a = Tensor<f32, [?, 4]>::uninit([n, 4]); return a; }",
        );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("the typed form lowers");
    assert_eq!(
        count(&w, Opcode::Arg),
        1,
        "only the `?` position is an extent"
    );
    assert_eq!(op_imm(&w, Opcode::TensorAlloc), Some(0));
    verify_hir_stream(&w);
}

#[test]
fn a_tensor_view_rides_its_pointer_and_its_run_time_extents() {
    // `tensor_view_2d(p, 2, n)`: the pointer is the view's operand, the literal row count
    // is in the type, and the run-time column count is an `Arg` before the view.
    let f = parse_fn(
        "fn view(p: *mut f32, n: i32) -> Tensor<f32, [2, ?]> { \
               let v = unsafe { tensor_view_2d(p, 2, n) }; return v; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("a view lowers");
    assert_eq!(count(&w, Opcode::TensorView), 1);
    assert_eq!(count(&w, Opcode::Arg), 1, "one run-time extent");
    assert_eq!(
        count(&w, Opcode::TensorAlloc),
        0,
        "a view allocates nothing"
    );
    verify_hir_stream(&w);
}

fn op_imm(w: &LocalWorkerState, op: Opcode) -> Option<u64> {
    w.local_hir_stream
        .iter()
        .find(|i| i.opcode == op)
        .map(|i| i.imm)
}

#[test]
fn tensor_alloc_sizes_storage_for_the_receiver() {
    // `Tensor<f32>([2, 4])` allocates a buffer sized for every element (2*4*4 = 32 bytes), so a
    // later store has room.
    let f = parse_fn("fn f() -> Tensor<f32, [2, 4]> { let o = Tensor<f32>([2, 4]); return o; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("tensor alloc should lower");
    assert_eq!(count(&w, Opcode::TensorAlloc), 1);
    assert_eq!(
        op_imm(&w, Opcode::TensorAlloc),
        Some(32),
        "byte size = 2*4*4"
    );
    assert_eq!(
        result_gid(&w, Opcode::TensorAlloc),
        tensor_gid(&ElementType::F32, &["2".to_string(), "4".to_string()]),
    );
    verify_hir_stream(&w);
}

#[test]
fn a_bool_tensor_takes_a_byte_per_element() {
    let f = parse_fn(
        "fn f() -> Tensor<bool, [3]> \
             { let o : Tensor<bool, [3]> = [true, false, true]; return o; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("a bool literal should lower");
    assert_eq!(
        op_imm(&w, Opcode::TensorAlloc),
        Some(3),
        "3 bools are 3 bytes"
    );
    verify_hir_stream(&w);
}

#[test]
fn a_nested_bool_initializer_takes_a_byte_per_element() {
    let f = parse_fn(
        "fn f() -> Tensor<bool, [2, 3]> \
             { let o = Tensor<bool>([[true, false, true], [false, true, false]]); return o; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("a nested bool literal should lower");
    assert_eq!(
        op_imm(&w, Opcode::TensorAlloc),
        Some(6),
        "6 bools are 6 bytes"
    );
    verify_hir_stream(&w);
}

#[test]
fn tensor_row_store_writes_through_the_slice() {
    // `o[0] = v` stores the row slice `v` into the allocated buffer `o`: alloc + index + store.
    let f = parse_fn(
        "fn f(v: Tensor<f32, [4]>) -> Tensor<f32, [2, 4]> \
             { let o = Tensor<f32>([2, 4]); o[0] = v; return o; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("row store should lower");
    assert_eq!(count(&w, Opcode::TensorAlloc), 1, "the destination buffer");
    assert_eq!(count(&w, Opcode::TensorIndex), 1, "the row place o[0]");
    assert_eq!(count(&w, Opcode::TensorStore), 1, "the store into it");
    verify_hir_stream(&w);
}

#[test]
fn scalar_element_store_into_rank1_marks_a_place() {
    // `q[0] = 1.0` into a rank-1 tensor: the whole tensor is the base, the index is a scalar-
    // element *place* (imm 1), and one `TensorStore` writes the scalar through it.
    let f = parse_fn("fn f() -> f32 { let q = Tensor<f32>([4]); q[0] = 1.0; return q[1]; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("scalar-element store should lower");
    assert_eq!(count(&w, Opcode::TensorStore), 1);
    let places = w
        .local_hir_stream
        .iter()
        .filter(|i| i.opcode == Opcode::TensorIndex && i.imm == 1)
        .count();
    assert_eq!(places, 1, "the element index is a place (imm = 1)");
    verify_hir_stream(&w);
}

#[test]
fn scalar_element_store_rank2_indexes_row_then_element_place() {
    // `q[0][0] = 1.0`: `q[0]` is a value sub-view index (imm 0), the final `[0]` an element
    // place (imm 1); exactly one index carries the place flag.
    let f = parse_fn("fn f(q: Tensor<f32, [2, 4]>) -> f32 { q[0][0] = 1.0; return q[1][1]; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("nested scalar-element store should lower");
    assert_eq!(count(&w, Opcode::TensorStore), 1);
    let places = w
        .local_hir_stream
        .iter()
        .filter(|i| i.opcode == Opcode::TensorIndex && i.imm == 1)
        .count();
    assert_eq!(places, 1, "exactly one element place among the indices");
    verify_hir_stream(&w);
}

#[test]
fn transfer_rehomes_a_tensor_to_a_memory_space() {
    // `transfer(a, Memory::NPU_HBM)` -> a Transfer carrying the space's dispatch id (100);
    // the result keeps the shape, so the receiving buffer is sized to hold it.
    let f = parse_fn(
            "fn f(a: Tensor<f32, [2, 4]>) -> Tensor<f32, [2, 4]> { return transfer(a, Memory::NPU_HBM); }",
        );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("transfer should lower");
    assert_eq!(count(&w, Opcode::Transfer), 1);
    assert_eq!(
        op_imm(&w, Opcode::Transfer),
        Some(100),
        "NPU_HBM dispatch id"
    );
    assert_eq!(
        result_gid(&w, Opcode::Transfer),
        tensor_gid(&ElementType::F32, &["2".to_string(), "4".to_string()]),
        "same shape -> the destination holds the source",
    );
    verify_hir_stream(&w);
}

#[test]
fn scalar_under_a_rank_0_tensor_annotation_materializes_rank_0() {
    // `let t : Tensor<f32, []> = 1.0` allocates a rank-0 buffer and stores the scalar, so
    // the transfer receives a tensor, not the initializer's scalar (Vx#396). The shape is
    // written out now that the dims-less spelling is gone (Vx#399).
    let f = parse_fn(
            "fn f() -> i32 { let t : Tensor<f32, []> = 1.0; let d = transfer(t, Memory::NPU_HBM); return 0; }",
        );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("rank-0 wrap should lower");
    assert_eq!(count(&w, Opcode::TensorAlloc), 1);
    assert_eq!(count(&w, Opcode::TensorStore), 1);
    assert_eq!(count(&w, Opcode::Transfer), 1);
    assert_eq!(
        result_gid(&w, Opcode::Transfer),
        tensor_gid(&ElementType::F32, &[]),
        "the transferred value is the rank-0 tensor",
    );
    verify_hir_stream(&w);
}

#[test]
fn wrapper_types_peel_to_their_runtime_type() {
    // `Verified<Ref<Tensor<f32,[2,2]>, Memory>>` is a memref at runtime; the checker
    // wrappers peel exactly as the AST codegen's `lower_type` peels them.
    let session = GlobalSession::new(1);
    let registry = session.registry.as_ref();
    let num = |v: &str| {
        Expr::Number(crate::syntax::NumberExpr::new(
            v.to_string(),
            None,
            crate::syntax::Span::default(),
        ))
    };
    let dims = vec![Dim::Static(num("2")), Dim::Static(num("2"))];
    let tensor = Type::Tensor(ElementType::F32, dims, None);
    let wrapped = Type::Verified(Box::new(Type::Ref(
        Box::new(tensor),
        crate::syntax::MemorySpace::NPUHBM,
    )));
    assert!(
        matches!(
            lowered_ty(&wrapped, registry),
            Some(LoweredTy::Tensor { .. })
        ),
        "wrappers peel to the tensor",
    );
}

#[test]
fn tensor_gid_distinguishes_element_and_shape() {
    let a = tensor_gid(&ElementType::F32, &["2".to_string(), "4".to_string()]);
    let b = tensor_gid(&ElementType::F32, &["4".to_string(), "4".to_string()]);
    let c = tensor_gid(&ElementType::F64, &["2".to_string(), "4".to_string()]);
    assert_ne!(a, b, "different shape => different GID");
    assert_ne!(a, c, "different element => different GID");
    // Deterministic, and distinct from the scalar element GID.
    assert_eq!(
        a,
        tensor_gid(&ElementType::F32, &["2".to_string(), "4".to_string()])
    );
    assert_ne!(a, scalar_gid(&ElementType::F32));
}

#[test]
fn compound_assign_desugars_to_op_and_store() {
    // `s += a` == `s = s + a`: the current value is read, combined, and stored back. In memory
    // mode (the loop forces it) that's a `SlotLoad` + `Add` + `Store`.
    let f = parse_fn("fn f(a: i32) -> i32 { let mut s = 0; for i in 0..a { s += a; } return s; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("compound assign should lower");
    assert!(
        count(&w, Opcode::Add) >= 1,
        "the += combine (plus the loop step)"
    );
    assert!(count(&w, Opcode::Store) >= 1, "s is stored back");
    verify_hir_stream(&w);
}

#[test]
fn fixed_arity_call_lowers_to_args_and_call() {
    // `add(3, 4)` -> two `Arg`s then a `Call` whose type_idx is the callee's GID.
    let (did, w) = lower_with_registry(
        "fn add(a: i32, b: i32) -> i32 { return a + b; }\n\
             fn main() -> i32 { return add(3i32, 4i32); }",
        "main",
    );
    assert!(did, "a call to a known scalar-returning fn should lower");
    assert_eq!(count(&w, Opcode::Arg), 2, "two arguments");
    assert_eq!(count(&w, Opcode::Call), 1);
    let call = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::Call)
        .unwrap();
    assert_eq!(call.imm, 2, "arg count in imm");
    // The Call's type_idx is the callee GID (a real function identity: nonzero module hash),
    // not a scalar type (whose GID lives in module 0).
    let callee = w.local_type_stream[call.type_idx.0 as usize];
    assert_ne!(callee.module_id(), 0, "type_idx is the callee's GID");
    verify_hir_stream(&w);
}

#[test]
fn call_to_unknown_fn_declines() {
    // `mystery` isn't a known function -> not in the registry's fn_sigs -> the call declines,
    // so the whole function declines (atomic no-op).
    let (did, w) = lower_with_registry("fn main() -> i32 { return mystery(1i32); }", "main");
    assert!(!did);
    assert!(w.local_hir_stream.is_empty());
}

#[test]
fn a_tensor_inside_a_payload_enum_has_a_layout() {
    // The payload of `Nested` is the tensor's memref descriptor.
    let (did, w) = lower_with_registry(
        "enum Outer { Nested(Tensor<f32, [2]>), Empty } fn f(value: Outer) -> i32 { return 0; }",
        "f",
    );
    assert!(did, "a tensor payload has a layout");
    verify_hir_stream(&w);
}

#[test]
fn unmodelled_aggregate_param_is_declined() {
    // A closure inside a payload enum has no supported storage layout.
    let (did, w) = lower_with_registry(
        "enum Outer { Nested(Closure1<i32, i32>), Empty } fn f(value: Outer) -> i32 { return 0; }",
        "f",
    );
    assert!(
        !did,
        "an unmodelled aggregate param should decline lowering"
    );
    assert!(
        w.local_hir_stream.is_empty(),
        "no partial lowering committed"
    );
}

#[test]
fn an_enum_inside_a_payload_enum_has_a_layout() {
    // The payload of `Nested` is the whole storage of `Inner`, as for a generic struct.
    let (did, w) = lower_with_registry(
        "enum Inner { Code(i32), Empty } enum Outer { Nested(Inner), Empty } fn f(value: Outer) -> i32 { return 0; }",
        "f",
    );
    assert!(
        did,
        "a parameter whose enum holds another enum did not lower"
    );
    assert!(
        !w.local_hir_stream.is_empty(),
        "the lowering committed nothing"
    );
}

#[test]
fn if_else_slots_only_the_mutated_local() {
    // Per-local rule (step 2): control flow no longer slots *every* local. `x` is reassigned in
    // both branches (its value must cross the merge), so it gets a slot; the param `a` is only read
    // (a dominating entry value), so it stays a register. One `Alloca`, not two — strictly less
    // memory traffic than the old function-global memory mode. (#230)
    let f = parse_fn(
        "fn c(a: i32) -> i32 { let mut x = a; if a < 0 { x = 0; } else { x = 1; } return x; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(
        count(&w, Opcode::Alloca),
        1,
        "only the mutated `x` gets a slot"
    );
    assert!(
        count(&w, Opcode::SlotLoad) >= 1,
        "`x` is read back after the merge"
    );
    assert_eq!(count(&w, Opcode::CondBr), 1);
    assert_eq!(
        count(&w, Opcode::Br),
        2,
        "then and else each branch to merge"
    );
    assert_eq!(count(&w, Opcode::BlockStart), 4, "entry, then, else, merge");
    verify_hir_stream(&w);
}

#[test]
fn if_without_else_targets_merge_directly() {
    let f = parse_fn("fn c(a: i32) -> i32 { let mut x = a; if a < 0 { x = 0; } return x; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(count(&w, Opcode::CondBr), 1);
    assert_eq!(
        count(&w, Opcode::Br),
        1,
        "then branches to merge; else edge is merge"
    );
    assert_eq!(count(&w, Opcode::BlockStart), 3, "entry, then, merge");
    verify_hir_stream(&w);
}

#[test]
fn early_return_in_branch_emits_no_trailing_branch() {
    let f = parse_fn("fn c(a: i32) -> i32 { if a < 0 { return 0; } return a; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    // The then-block terminates with Ret, so no `Br` to the merge is appended.
    assert_eq!(
        count(&w, Opcode::Br),
        0,
        "returning branch emits no trailing Br"
    );
    assert_eq!(count(&w, Opcode::Ret), 2);
    assert_eq!(count(&w, Opcode::CondBr), 1);
    verify_hir_stream(&w);
}

#[test]
fn straight_line_reassignment_stays_pure_ssa() {
    // No control flow -> SSA mode: reassignment is a rebind, no memory ops or blocks.
    let f = parse_fn("fn c(a: i32) -> i32 { let mut x = a; x = a + a; return x; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(count(&w, Opcode::Alloca), 0);
    assert_eq!(count(&w, Opcode::Store), 0);
    assert_eq!(count(&w, Opcode::BlockStart), 0);
    assert_eq!(
        opcodes(&w),
        vec![Opcode::Load, Opcode::Add, Opcode::Ret],
        "a materialized once, x rebinds to a+a"
    );
    verify_hir_stream(&w);
}

#[test]
fn non_escaping_borrow_binds_a_place_with_no_alloca() {
    // §5 Example A (#275): `let r = &x; return *r` where the borrow never escapes. `r` binds as a
    // symbolic `Binding::Place` aliasing `x`, `*r` reads `x` directly, and `x` — no longer forced
    // to materialize an address — stays a register. No `Alloca`, no `Store`, no `PtrIndex`: the
    // whole reference round-trip compiles to `const 5; ret`. This is the alloca that should not
    // exist, gone.
    let f = parse_fn("fn f() -> i32 { let x : i32 = 5; let r : &i32 = &x; return *r; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("non-escaping scalar borrow+deref lowers");
    assert_eq!(
        count(&w, Opcode::Alloca),
        0,
        "the base stays a register — no materialized address"
    );
    assert_eq!(
        count(&w, Opcode::Store),
        0,
        "no store: nothing spilled to memory"
    );
    assert_eq!(
        count(&w, Opcode::PtrIndex),
        0,
        "`*r` reads the local directly, not via a pointer"
    );
    assert_eq!(count(&w, Opcode::Ret), 1);
    verify_hir_stream(&w);
}

#[test]
fn escaping_borrow_materializes_a_flagged_slot() {
    // The counterpart: when the reference *escapes* (here as a call argument), the base must
    // materialize a real address — an `llvm.alloca` flagged `imm = 1`, and `&x` a `PtrIndex`-able
    // pointer. `r` is used as `id(r)`, not `*r`, so the escape analysis keeps `x` materialized. (#275)
    let (did, w) = lower_with_registry(
        "fn id(p : &i32) -> i32 { return *p; }\n\
             fn f() -> i32 { let x : i32 = 5; let r : &i32 = &x; return id(r); }",
        "f",
    );
    assert!(did, "the escaping borrow lowers via materialization");
    let alloca = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::Alloca)
        .expect("the escaping base gets a materialized slot");
    assert_eq!(
        alloca.imm,
        crate::bytecode::IMM_ADDRESS_TAKEN,
        "an addressable `llvm.alloca`, not a memref"
    );
}

/// The number of slots that `&x` can pass as a pointer: `Alloca`s with `IMM_ADDRESS_TAKEN`.
fn address_taken_slots(w: &LocalWorkerState) -> usize {
    w.local_hir_stream
        .iter()
        .filter(|i| i.opcode == Opcode::Alloca && i.imm == crate::bytecode::IMM_ADDRESS_TAKEN)
        .count()
}

#[test]
fn a_borrowed_variable_set_by_an_if_gets_a_slot_that_has_an_address() {
    // `read(&t)` passes the address of `t`. So the slot of `t` must be a real pointer, not a
    // rank-0 memref.
    let (did, w) = lower_with_registry(
        "fn read(p : &i32) -> i32 { return *p; }\n\
         fn pick(c : bool, a : i32, b : i32) -> i32 { let t = if c { a } else { b }; return read(&t); }",
        "pick",
    );
    assert!(did, "the function lowers");
    assert_eq!(address_taken_slots(&w), 1, "the slot of `t` has an address");
    verify_hir_stream(&w);

    // Nothing borrows `t` here, so its slot stays a memref.
    let (did, w) = lower_with_registry(
        "fn pick(c : bool, a : i32, b : i32) -> i32 { let t = if c { a } else { b }; return t; }",
        "pick",
    );
    assert!(did, "the function with no borrow lowers");
    assert_eq!(count(&w, Opcode::Alloca), 1, "`t` has one slot");
    assert_eq!(
        address_taken_slots(&w),
        0,
        "the slot of a `t` that nothing borrows is a memref"
    );
}

#[test]
fn a_borrowed_for_loop_variable_gets_a_slot_that_has_an_address() {
    // The inner loop starts at `lo`, which the outer loop changes. So the inner loop is not an
    // affine loop, and `key` lives in a slot. `read(&key)` passes the address of that slot.
    let (did, w) = lower_with_registry(
        "fn read(x : &i64) -> i64 { return *x; }\n\
         fn main() -> i64 {\n\
           let mut s = 0i64;\n\
           let mut lo = 0i64;\n\
           for _round in 0..2 { for key in lo..lo + 3i64 { s += read(&key); } lo = lo + 3i64; }\n\
           return s;\n\
         }",
        "main",
    );
    assert!(did, "the function lowers");
    assert_eq!(
        count(&w, Opcode::AffineFor),
        1,
        "only the outer loop is an affine loop"
    );
    assert_eq!(
        address_taken_slots(&w),
        1,
        "the slot of `key` has an address"
    );
    verify_hir_stream(&w);

    // The same loops with no borrow of `key`.
    let (did, w) = lower_with_registry(
        "fn main() -> i64 {\n\
           let mut s = 0i64;\n\
           let mut lo = 0i64;\n\
           for _round in 0..2 { for key in lo..lo + 3i64 { s += key; } lo = lo + 3i64; }\n\
           return s;\n\
         }",
        "main",
    );
    assert!(did, "the function with no borrow lowers");
    assert_eq!(
        count(&w, Opcode::AffineFor),
        1,
        "only the outer loop is an affine loop"
    );
    assert_eq!(
        address_taken_slots(&w),
        0,
        "no slot has an address when nothing is borrowed"
    );
}

#[test]
fn a_borrowed_variable_of_an_unrolled_for_loop_gets_a_slot_that_has_an_address() {
    // The checker unrolls a loop whose variable indexes a tensor in registers. That needs a
    // machine file, so this test marks the loop as the checker would. The unrolled loop calls
    // `read` once for each of its four passes, and `read(&i)` passes the address of `i`.
    let (did, w) = lower_with_registry_after(
        "fn read(x : &i32) -> i32 { return *x; }\n\
         fn sum() -> i32 { let mut s = 0; for i in 0..4 { s += read(&i); } return s; }",
        "sum",
        |f| {
            let Some(Statement::ForLoop(l)) = f.body.get_mut(1) else {
                panic!("the second statement of `sum` is the loop");
            };
            l.unroll = Some((0, 4));
        },
    );
    assert!(did, "the function lowers");
    assert_eq!(count(&w, Opcode::Call), 4, "the loop is unrolled");
    assert_eq!(address_taken_slots(&w), 1, "the slot of `i` has an address");
    verify_hir_stream(&w);
}

#[test]
fn a_borrowed_match_payload_gets_a_slot_that_has_an_address() {
    let (did, w) = lower_with_registry(
        "enum Option<T> { Some(T), None }\n\
         fn read(p : &i32) -> i32 { return *p; }\n\
         fn payload(o : Option<i32>) -> i32 {\n\
           match o {\n\
             Option<i32>::Some(v) => { return read(&v); },\n\
             Option<i32>::None() => { return -1; }\n\
           }\n\
         }",
        "payload",
    );
    assert!(did, "the function lowers");
    assert_eq!(address_taken_slots(&w), 1, "the slot of `v` has an address");
    verify_hir_stream(&w);
}

#[test]
fn a_borrowed_vector_set_by_an_if_gets_a_slot_that_has_an_address() {
    let (did, w) = lower_with_registry(
        "fn lane0(v : &<4 x f32>) -> f32 { let w = *v; return w[0]; }\n\
         fn pick(c : bool, a : <4 x f32>, b : <4 x f32>) -> f32 {\n\
           let v = if c { a } else { b };\n\
           return lane0(&v);\n\
         }",
        "pick",
    );
    assert!(did, "the function lowers");
    assert_eq!(address_taken_slots(&w), 1, "the slot of `v` has an address");
    verify_hir_stream(&w);
}

#[test]
fn only_the_borrowed_one_of_two_variables_with_the_same_name_gets_an_address() {
    // The loop variable `t` and the later `let t` are two variables. Only one of them is
    // borrowed, so only one slot has an address. The other slot stays a memref.
    for (borrowed, src) in [
        (
            "the loop variable",
            "fn read(p : &i32) -> i32 { return *p; }\n\
             fn f(c : bool) -> i32 {\n\
               let mut total = 0;\n\
               for t in 0..2 { total += read(&t); }\n\
               let t = if c { 5 } else { 7 };\n\
               return total + t;\n\
             }",
        ),
        (
            "the variable set by the `if`",
            "fn read(p : &i32) -> i32 { return *p; }\n\
             fn f(c : bool) -> i32 {\n\
               let mut total = 0;\n\
               for t in 0..2 { total += t; }\n\
               let t = if c { 5 } else { 7 };\n\
               return total + read(&t);\n\
             }",
        ),
    ] {
        let (did, w) = lower_with_registry(src, "f");
        assert!(did, "the function that borrows {borrowed} lowers");
        assert_eq!(
            address_taken_slots(&w),
            1,
            "only the slot of {borrowed} has an address"
        );
        verify_hir_stream(&w);
    }
}

#[test]
fn a_borrowed_loop_variable_does_not_give_an_address_to_a_loop_variable_in_a_spawn() {
    // The host loop borrows its `i`. The loop in the `spawn` has its own `i`, which nothing
    // borrows, so it keeps the slot that a GPU kernel can use.
    let (did, w) = lower_with_registry(
        "fn read(p : &i32) -> i32 { return *p; }\n\
         fn kern(out : &mut Tensor<i32, [?], Memory::HBM>, n : i32) -> i32 {\n\
           let mut total = 0;\n\
           for i in 0..4 { total += read(&i); }\n\
           spawn on(Topology::Device) { for i in 0..n { out[i] = i; } }\n\
           return total;\n\
         }",
        "kern",
    );
    assert!(did, "the function lowers");
    assert_eq!(
        address_taken_slots(&w),
        1,
        "only the slot of the host `i` has an address"
    );
    verify_hir_stream(&w);
}

/// The variables that `analyze_local_uses` says need an address, as `(name, line)` pairs.
fn borrowed_variables(src: &str) -> Vec<(String, usize)> {
    let function = parse_fn(src);
    let mut found: Vec<(String, usize)> = local_uses(&function.body)
        .materialized
        .iter()
        .map(|(name, span)| (name.to_string(), span.line))
        .collect();
    found.sort();
    found
}

#[test]
fn a_borrow_finds_the_variable_that_its_name_refers_to() {
    // Each function has two or more variables named `t` (or `r`). Line 1 is the `fn` line. The
    // expected line is the line where the borrowed variable starts. Line 0 is a parameter. Each
    // local has its own key, so another variable named `r` does not make an outer `r` escape.
    type Borrowed = &'static [(&'static str, usize)];
    let cases: &[(&str, &str, Borrowed)] = &[
        (
            "a `let` in an `if` and in an `else` ends with its block",
            "fn f(c : bool) -> i32 {\n\
               let t = 1;\n\
               if c { let t = 2; } else { let t = 3; }\n\
               return read(&t);\n\
             }",
            &[("t", 2)],
        ),
        (
            "a `let` in a `loop` ends with the loop",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               loop { let t = 2; break; }\n\
               return read(&t);\n\
             }",
            &[("t", 2)],
        ),
        (
            "a `for` variable ends with the loop",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               let mut s = 0;\n\
               for t in 0..2 { s += t; }\n\
               return read(&t);\n\
             }",
            &[("t", 2)],
        ),
        (
            "a borrow in the body of a `for` loop finds the loop variable",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               let mut s = 0;\n\
               for t in 0..2 { s += read(&t); }\n\
               return s + t;\n\
             }",
            &[("t", 4)],
        ),
        (
            "a borrow in the range of a `for` loop finds the variable before the loop",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               let mut s = 0;\n\
               for t in 0..read(&t) { s += t; }\n\
               return s;\n\
             }",
            &[("t", 2)],
        ),
        (
            "a borrow in the value of a `let` finds the variable before the `let`",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               let t = read(&t);\n\
               return t;\n\
             }",
            &[("t", 2)],
        ),
        (
            "a borrow in a `match` arm finds the name that the arm binds",
            "fn f(o : Option<i32>) -> i32 {\n\
               let t = 1;\n\
               match o {\n\
                 Option<i32>::Some(t) => { return read(&t); },\n\
                 Option<i32>::None() => { return t; }\n\
               }\n\
             }",
            &[("t", 4)],
        ),
        (
            "a name that a `match` arm binds ends with the arm",
            "fn f(o : Option<i32>) -> i32 {\n\
               let t = 1;\n\
               match o {\n\
                 Option<i32>::Some(t) => { return t; },\n\
                 Option<i32>::None() => { return read(&t); }\n\
               }\n\
             }",
            &[("t", 2)],
        ),
        (
            "a `let` in an `unsafe` block ends with the block",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               let u = unsafe { let t = 2; t };\n\
               return read(&t) + u;\n\
             }",
            &[("t", 2)],
        ),
        (
            "a `let` in a `comptime` block ends with the block",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               let u = comptime { let t = 2; t };\n\
               return read(&t) + u;\n\
             }",
            &[("t", 2)],
        ),
        (
            "a `let` in a `spawn` ends with the `spawn`",
            "fn f() -> i32 {\n\
               let t = 1;\n\
               spawn on(Topology::CPU) { let t = 2; }\n\
               return read(&t);\n\
             }",
            &[("t", 2)],
        ),
        (
            "a borrow of a parameter finds the parameter",
            "fn f(t : i32) -> i32 {\n\
               if true { let t = 2; }\n\
               return read(&t);\n\
             }",
            &[("t", 0)],
        ),
        (
            "a reference passed to a call after a block finds the `let` before the block",
            "fn f(c : bool) -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               if c { let r = 5; }\n\
               return id(r);\n\
             }",
            &[("x", 2)],
        ),
        (
            "a reference passed to a call after a `loop` finds the `let` before the loop",
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               loop { let r = 5; break; }\n\
               return id(r);\n\
             }",
            &[("x", 2)],
        ),
        (
            "a reference passed to a call after an `unsafe` block finds the `let` before the block",
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               let u = unsafe { let r = 5; r };\n\
               return id(r) + u;\n\
             }",
            &[("x", 2)],
        ),
        (
            "a reference passed to a call after a `comptime` block finds the `let` before the block",
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               let u = comptime { let r = 5; r };\n\
               return id(r) + u;\n\
             }",
            &[("x", 2)],
        ),
        (
            "a reference passed to a call after a `spawn` finds the `let` before the `spawn`",
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               spawn on(Topology::CPU) { let r = 5; }\n\
               return id(r);\n\
             }",
            &[("x", 2)],
        ),
        (
            "a block variable with the name of a reference does not make the reference escape",
            "fn f(c : bool) -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               if c { let r = 5; return id(r); }\n\
               return *r;\n\
             }",
            &[],
        ),
        (
            "a `for` variable with the name of a reference ends with the loop",
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               let mut s = 0;\n\
               for r in 0..2 { s += r; }\n\
               return id(r) + s;\n\
             }",
            &[("x", 2)],
        ),
        (
            "a `for` variable with the name of a reference does not make the reference escape",
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               let mut s = 0;\n\
               for r in 0..2 { s += r; }\n\
               return *r + s;\n\
             }",
            &[],
        ),
        (
            "a name that a `match` arm binds ends with the arm, also for a reference",
            "fn f(o : Option<i32>) -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               match o {\n\
                 Option<i32>::Some(r) => { let _u = r; },\n\
                 Option<i32>::None() => {}\n\
               }\n\
               return id(r);\n\
             }",
            &[("x", 2)],
        ),
        (
            "a `match` arm variable with the name of a reference does not make the reference escape",
            "fn f(o : Option<i32>) -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               match o {\n\
                 Option<i32>::Some(r) => { return id(r); },\n\
                 Option<i32>::None() => { return *r; }\n\
               }\n\
             }",
            &[],
        ),
    ];
    for (what, src, expected) in cases {
        let expected: Vec<(String, usize)> =
            expected.iter().map(|(n, l)| (n.to_string(), *l)).collect();
        assert_eq!(borrowed_variables(src), expected, "{what}");
    }
}

/// The names of the variables that `uses` says need an address, sorted.
fn materialized_names(uses: &LocalUses) -> Vec<&str> {
    let mut names: Vec<&str> = uses
        .materialized
        .iter()
        .map(|(name, _)| name.as_ref())
        .collect();
    names.sort();
    names
}

/// Whether `uses` has a place binding named `name`.
fn has_place(uses: &LocalUses, name: &str) -> bool {
    uses.place_bindings.iter().any(|(n, _)| n.as_ref() == name)
}

/// The line numbers of the place bindings named `name` in `uses`, sorted.
fn place_lines(uses: &LocalUses, name: &str) -> Vec<usize> {
    let mut lines: Vec<usize> = uses
        .place_bindings
        .iter()
        .filter(|(n, _)| n.as_ref() == name)
        .map(|(_, s)| s.line)
        .collect();
    lines.sort();
    lines
}

#[test]
fn three_references_with_one_name_stay_places_unless_two_share_a_span() {
    // Three `let`s bind `r`. Each `let` starts at its own place in the source, so the lowerer
    // can tell them apart, and each `r` stays a place. Code that the compiler writes can give two
    // or more `let`s one span. Only the `let`s that share that span cannot stay places.
    for (what, same_span, expected_places, expected_materialized) in [
        (
            "each `let` has its own span",
            &[][..],
            &[5, 6, 7][..],
            &[][..],
        ),
        (
            "the three `let`s have one span",
            &[4, 5][..],
            &[][..],
            &["a", "b", "c"][..],
        ),
        (
            "the first two `let`s have one span",
            &[4][..],
            &[7][..],
            &["a", "b"][..],
        ),
    ] {
        let mut function = parse_fn(
            "fn f() -> i32 {\n\
               let a = 1;\n\
               let b = 2;\n\
               let c = 3;\n\
               let r = &a;\n\
               let r = &b;\n\
               let r = &c;\n\
               return *r;\n\
             }",
        );
        let Statement::LetDecl(first) = &function.body[3] else {
            panic!("the fourth statement is the first `let r`");
        };
        let span = first.span;
        for &i in same_span {
            let Statement::LetDecl(l) = &mut function.body[i] else {
                panic!("statements five and six are `let r`");
            };
            l.span = span;
        }
        let uses = local_uses(&function.body);
        assert_eq!(
            place_lines(&uses, "r"),
            expected_places,
            "place lines for `r` ({what})"
        );
        assert_eq!(
            materialized_names(&uses),
            expected_materialized,
            "variables that need an address ({what})"
        );
    }
}

#[test]
fn two_references_with_one_name_in_two_loops_stay_places() {
    let src = "fn f(n : i32) -> i32 {\n\
                 let mut s = 0;\n\
                 for i in 0..n { let a = i + 1; let r = &a; s += *r; }\n\
                 for j in 0..n { let b = j * 2; let r = &b; s += *r; }\n\
                 return s;\n\
               }";
    let uses = local_uses(&parse_fn(src).body);
    assert_eq!(place_lines(&uses, "r"), [3, 4], "both `r`s are places");
    assert!(
        uses.materialized.is_empty(),
        "neither `a` nor `b` needs an address"
    );
    let (did, w) = lower_with_registry(src, "f");
    assert!(did, "the function lowers");
    assert_eq!(address_taken_slots(&w), 0, "no slot has an address");
    verify_hir_stream(&w);
}

#[test]
fn another_variable_with_the_same_name_does_not_disqualify_a_place_reference() {
    // `read(&a)` gives `a` an address, so the `r` that borrows `a` cannot be a place. The other
    // `r` borrows `b`, so it stays a place and `b` needs no address.
    let uses = local_uses(
        &parse_fn(
            "fn f(c : bool) -> i32 {\n\
               let a = 1;\n\
               let mut s = read(&a);\n\
               if c {\n\
                 let r = &a;\n\
                 s += *r;\n\
               } else {\n\
                 let b = 2;\n\
                 let r = &b;\n\
                 s += *r;\n\
               }\n\
               return s;\n\
             }",
        )
        .body,
    );
    assert_eq!(place_lines(&uses, "r"), [9], "the `else` `r` stays a place");
    assert_eq!(
        materialized_names(&uses),
        ["a"],
        "only `a` needs an address"
    );

    // Dereferencing a parameter, an iterator item or a `match` payload named `r`, or writing
    // through a field reference named `r`, does not make an unrelated `let r = &a` escape.
    for (what, src, expected_places) in [
        (
            "a parameter named `r`",
            "fn f(r : &i32, n : i32) -> i32 {\n\
               let mut s = *r;\n\
               for i in 0..n {\n\
                 let a = i + 1;\n\
                 let r = &a;\n\
                 s += *r;\n\
               }\n\
               return s;\n\
             }",
            &[5][..],
        ),
        (
            "an iterator variable named `r`",
            "fn f(v : &Vec<i32>) -> i32 {\n\
               let mut s = 0;\n\
               for r in v.iter() { s += *r; }\n\
               let a = 1;\n\
               let r = &a;\n\
               return s + *r;\n\
             }",
            &[5][..],
        ),
        (
            "a `match` payload named `r`",
            "fn f(o : Option<&i32>) -> i32 {\n\
               let mut s = match o {\n\
                 Option<&i32>::Some(r) => { *r },\n\
                 Option<&i32>::None() => { 0 }\n\
               };\n\
               let a = 1;\n\
               let r = &a;\n\
               return s + *r;\n\
             }",
            &[7][..],
        ),
        (
            "a mutable field reference named `r`",
            "fn f() -> i32 {\n\
               let mut p = Pair { a : 1, b : 2 };\n\
               let mut s = 0;\n\
               if true {\n\
                 let r = &mut p.a;\n\
                 *r = 50;\n\
               }\n\
               let a = 6;\n\
               let r = &a;\n\
               s += *r;\n\
               return p.a + s;\n\
             }",
            &[5, 9][..],
        ),
    ] {
        let uses = local_uses(&parse_fn(src).body);
        assert_eq!(
            place_lines(&uses, "r"),
            expected_places,
            "`r` stays a place with {what}"
        );
        assert!(
            uses.materialized.is_empty(),
            "no local needs an address with {what}"
        );
    }

    let (did, w) = lower_with_registry(
        "fn f(r : &i32, n : i32) -> i32 {\n\
           let mut s = *r;\n\
           for i in 0..n {\n\
             let a = i + 1;\n\
             let r = &a;\n\
             s += *r;\n\
           }\n\
           return s;\n\
         }",
        "f",
    );
    assert!(did, "the function with parameter `r` and local `r` lowers");
    assert_eq!(address_taken_slots(&w), 0, "no slot has an address");
    verify_hir_stream(&w);
}

#[test]
fn a_match_on_a_number_or_a_plain_enum_through_a_reference_keeps_the_reference_a_place() {
    // `match *r` on a number or on an enum without data reads only the value of `*r`. So `r`
    // stays a place. A test above checks that a `match` on an `Option` needs a pointer.
    for (what, src) in [
        (
            "a number",
            "fn f(n : i32) -> i32 {\n\
               let x = n;\n\
               let r = &x;\n\
               return match *r { 1 => { 10 }, _ => { 20 } };\n\
             }",
        ),
        (
            "an enum without data",
            "fn f(x : Color) -> i32 {\n\
               let r = &x;\n\
               return match *r { Color::Red => { 10 }, Color::Blue => { 20 } };\n\
             }",
        ),
    ] {
        let uses = local_uses(&parse_fn(src).body);
        assert!(has_place(&uses, "r"), "`r` is a place ({what})");
    }
    let (did, w) = lower_with_registry(
        "fn f(n : i32) -> i32 {\n\
           let x = n;\n\
           let r = &x;\n\
           let mut s = 0;\n\
           match *r { 1 => { s = 5; }, _ => { s = 7; } }\n\
           let y = match *r { 1 => { 10 }, _ => { 20 } };\n\
           return s + y;\n\
         }",
        "f",
    );
    assert!(did, "the function with a `match` on a number lowers");
    assert_eq!(address_taken_slots(&w), 0, "no slot has an address");
    verify_hir_stream(&w);
}

#[test]
fn a_reference_whose_borrowed_variable_is_hidden_gets_a_pointer() {
    // Once a later `let` hides `x`, `*r` cannot read `x` by name. So `r` must not stay a place,
    // and the first `x` must get an address.
    let f = parse_fn(
        "fn f() -> i32 {\n\
           let x = 1;\n\
           let r = &x;\n\
           let x = 2;\n\
           return *r;\n\
         }",
    );
    let uses = local_uses(&f.body);
    assert!(
        uses.place_bindings.is_empty(),
        "`r` cannot stay a place after `x` is hidden"
    );
    let lines: Vec<usize> = uses.materialized.iter().map(|(_, s)| s.line).collect();
    assert_eq!(lines, [2], "the first `x` gets an address");

    // The same rule applies to `*r = ..` and `*r += ..` on a field reference.
    for write in ["*r = 5;", "*r += 5;"] {
        let src = format!(
            "fn f(c : bool) -> i32 {{\n\
               let mut p = Pair {{ a : 1, b : 2 }};\n\
               let r = &mut p.a;\n\
               if c {{ let mut p = Pair {{ a : 9, b : 9 }}; {write} }}\n\
               return p.a;\n\
             }}"
        );
        let f = parse_fn(&src);
        let uses = local_uses(&f.body);
        assert!(
            uses.place_bindings.is_empty(),
            "`r` cannot stay a place when `{write}` runs while `p` is hidden"
        );
    }
}

#[test]
fn a_reference_used_as_a_whole_value_gets_a_pointer() {
    // In each function, `*r` is the whole object of a method call, a field read, a `match` on an
    // enum with data, or a borrow. The lowerer needs a pointer for `r` there, so `r` is not a place.
    for (what, use_of_r) in [
        ("a method call", "let y = (*r).sum();"),
        ("a field read", "let y = (*r).a;"),
        (
            "a match on an `Option`",
            "let y = match *r { Option<i32>::Some(v) => { v }, Option<i32>::None() => { 0 } };",
        ),
        ("a borrow", "let y = read(&*r);"),
    ] {
        let src =
            format!("fn f(x : Option<i32>) -> i32 {{\n let r = &x;\n {use_of_r}\n return y;\n}}");
        let uses = local_uses(&parse_fn(&src).body);
        assert!(!has_place(&uses, "r"), "`r` in {what} is not a place");
    }
    // `*r + 1` reads the value only, so `r` stays a place.
    let uses = local_uses(
        &parse_fn("fn f() -> i32 {\n let x = 1;\n let r = &x;\n return *r + 1;\n}").body,
    );
    assert!(
        has_place(&uses, "r"),
        "`r` that only gives a value is a place"
    );
}

#[test]
fn a_field_read_through_a_reference_lowers_with_a_pointer() {
    let (did, w) = lower_with_registry(
        "struct Pair { a : i64, b : i64 }\n\
         fn f() -> i64 {\n\
           let pair = Pair { a : 31i64, b : 40i64 };\n\
           let p : &Pair = &pair;\n\
           let q = (*p).a;\n\
           return q;\n\
         }",
        "f",
    );
    assert!(did, "the function lowers");
    assert_eq!(count(&w, Opcode::FieldLoad), 1, "`(*p).a` reads one field");
    verify_hir_stream(&w);
}

#[test]
fn a_reference_read_while_its_variable_is_hidden_gets_a_pointer() {
    // The `match` arm and the second `let x` hide the first `x`. `*r` reads the first `x`, so `r`
    // must be a pointer and the first `x` needs an address.
    for (what, src) in [
        (
            "a `match` arm",
            "fn f(o : Option<i32>) -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               match o {\n\
                 Option<i32>::Some(x) => { return *r + x; },\n\
                 Option<i32>::None() => { return 0; }\n\
               }\n\
             }",
        ),
        (
            "the range of a `for` loop",
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               let x = 10;\n\
               let mut s = 0;\n\
               for i in 0..*r { s += 1; }\n\
               return s + x;\n\
             }",
        ),
        (
            "an inline `mlir!` input",
            "fn f() -> i32 {\n\
               let x : i32 = 1;\n\
               let r = &x;\n\
               let x : i32 = 255;\n\
               return mlir!(inputs : (%a = *r : i32), returns : i32, dialects : [\"math\"]) {\n\
                 %r = math.ctpop %a : i32\n\
                 macro.yield %r : i32\n\
               } + x * 0;\n\
             }",
        ),
        (
            "a `grad` argument",
            "fn f() -> f64 {\n\
               let x : f64 = 3.0;\n\
               let r = &x;\n\
               let x : f64 = 10.0;\n\
               return grad(square, *r) + x * 0.0;\n\
             }",
        ),
    ] {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut prog = parser.parse().expect("parse failed");
        let macros = crate::parser::MacroTable::new(std::slice::from_ref(&prog));
        let traits = crate::resolver::collect_trait_defaults(std::iter::once(&prog));
        crate::parser::MacroExpander::new(&macros, &traits)
            .expand_module(&mut prog)
            .expect("macro expansion failed");
        let uses = local_uses(&prog.functions[0].body);
        assert!(
            uses.place_bindings.is_empty(),
            "`r` in {what} is not a place"
        );
        let lines: Vec<usize> = uses.materialized.iter().map(|(_, s)| s.line).collect();
        assert_eq!(lines, [2], "the first `x` needs an address ({what})");
    }
    // With no second `x`, the `*r` in the range only reads `x`, so `r` stays a place.
    let uses = local_uses(
        &parse_fn(
            "fn f() -> i32 {\n\
               let x = 1;\n\
               let r = &x;\n\
               let mut s = 0;\n\
               for i in 0..*r { s += 1; }\n\
               return s;\n\
             }",
        )
        .body,
    );
    assert!(
        has_place(&uses, "r"),
        "`r` stays a place when nothing hides `x`"
    );
}

#[test]
fn borrow_inside_a_struct_literal_materializes_its_base() {
    // #275: a `&x` inside an aggregate literal (`Holder { r : &x }`, a reference-typed field)
    // escapes into the struct, so the escape scan must descend into the literal and materialize `x`
    // — an addressable `llvm.alloca` (`imm = 1`). Without the StructInit arm in the scan, `x` stayed
    // a register and the `&x` declined. The whole reference-field program then lowers.
    let (did, w) = lower_with_registry(
        "struct Holder { r : &i32 }\n\
             fn main() -> i32 { let x = 5; let h = Holder { r : &x }; return *h.r; }",
        "main",
    );
    assert!(did, "the reference-typed-field program lowers");
    assert_eq!(
        address_taken_slots(&w),
        1,
        "`&x` inside the struct literal materializes `x` as an addressable slot"
    );
}

#[test]
fn field_places_resolve_writes_to_field_stores() {
    // §5 Example C (#275): `&mut p.x` / `&mut p.y` bind *field places*; each `*b = v` re-lowers as a
    // `FieldStore` through `p` — no pointer materialized, no `PtrStore`. The disjoint borrows lower.
    let (did, w) = lower_with_registry(
            "struct Point { x : i32, y : i32 }\n\
             fn update(p : &mut Point) -> void { let bx = &mut p.x; let by = &mut p.y; *bx = 1; *by = 2; }",
            "update",
        );
    assert!(
        did,
        "the disjoint field-borrow mutator lowers on the flat path"
    );
    assert_eq!(
        count(&w, Opcode::FieldStore),
        2,
        "each `*b = v` is a FieldStore through p"
    );
    assert_eq!(
        count(&w, Opcode::PtrStore),
        0,
        "the field places materialize no pointer"
    );
}

#[test]
fn disjoint_place_writes_reduce_to_mutual_noalias_siblings() {
    // §5.4 (M2b-2): the two disjoint place-writes above reduce to a numeric alias table — each store
    // gets its own group, and (same base `p`, disjoint fields `x`/`y`) each lists the other as a
    // sibling. The two FieldStores sit at distinct stream positions; the table pairs them mutually.
    let (did, w) = lower_with_registry(
            "struct Point { x : i32, y : i32 }\n\
             fn update(p : &mut Point) -> void { let bx = &mut p.x; let by = &mut p.y; *bx = 1; *by = 2; }",
            "update",
        );
    assert!(did, "the mutator lowers");
    let table = &w.local_place_alias_stores;
    assert_eq!(table.len(), 2, "both place-writes are tagged: {table:?}");
    // Two distinct groups (`p.x` and `p.y` are different fields).
    let groups: std::collections::HashSet<usize> = table.iter().map(|(_, g, _)| *g).collect();
    assert_eq!(
        groups.len(),
        2,
        "distinct fields => distinct groups: {table:?}"
    );
    // Each store names the *other* store's group as its lone disjoint sibling.
    for (_, own, sibs) in table {
        assert_eq!(sibs.len(), 1, "one disjoint sibling per store: {table:?}");
        assert_ne!(sibs[0], *own, "a store is not its own noalias sibling");
    }
    // The two positions are the two FieldStores in the stream.
    let fs_positions: Vec<usize> = w
        .local_hir_stream
        .iter()
        .enumerate()
        .filter(|(_, i)| i.opcode == Opcode::FieldStore)
        .map(|(p, _)| p)
        .collect();
    let tagged: std::collections::HashSet<usize> = table.iter().map(|(p, _, _)| *p).collect();
    assert_eq!(
        tagged,
        fs_positions.into_iter().collect(),
        "tagged positions are exactly the FieldStores"
    );
}

#[test]
fn a_lone_place_write_has_no_noalias_sibling() {
    // A single place-write has nothing proven disjoint from it: it still gets its own group, but an
    // empty sibling set — the reduction only pairs stores the frontend actually proved disjoint.
    let (did, w) = lower_with_registry(
            "struct P { x : i32, y : i32 }\n\
             fn main() -> i32 { let mut p = P { x : 1, y : 2 }; let r = &mut p.x; *r = 42; return *r; }",
            "main",
        );
    assert!(did, "the single-field mutator lowers");
    assert_eq!(w.local_place_alias_stores.len(), 1, "one tagged store");
    assert!(
        w.local_place_alias_stores[0].2.is_empty(),
        "a lone place-write has no disjoint sibling"
    );
}

#[test]
fn pointer_local_under_control_flow_stays_a_register() {
    // M3b (§11's remainder): a `*mut` pointer local under control flow that is not reassigned binds
    // as an SSA register, not a slot — the same per-local rule scalars got. `ptr` here is the
    // `let ptr = self.data` shape from `Vec::push`'s grow branch: a raw-pointer field read inside an
    // `if`, read once (`b.data = ptr`), never reassigned. It gets no `Alloca`.
    let (did, w) = lower_with_registry(
            "struct Buf { data : *mut i32, n : i32 }\n\
             fn grow(b : &mut Buf, c : i32) -> i32 { if c > 0 { let ptr : *mut i32 = b.data; b.data = ptr; } return 0; }",
            "grow",
        );
    assert!(did, "the raw-pointer mutator lowers");
    assert_eq!(
        count(&w, Opcode::Alloca),
        0,
        "the non-reassigned pointer local under control flow stays a register, no slot"
    );
}

#[test]
fn direct_field_assignment_is_not_tagged() {
    // A *direct* `p.x = v` (not through a `&mut` place) is a plain field store, not a disjoint
    // place-write, so it carries no alias metadata — only reference-mediated writes are tagged.
    let (did, w) = lower_with_registry(
            "struct P { x : i32, y : i32 }\n\
             fn main() -> i32 { let mut p = P { x : 0, y : 0 }; p.x = 1; p.y = 2; return p.x + p.y; }",
            "main",
        );
    assert!(did, "the direct-assignment fn lowers");
    assert!(
        w.local_place_alias_stores.is_empty(),
        "direct field assignments are untagged: {:?}",
        w.local_place_alias_stores
    );
}

#[test]
fn non_address_taken_scalar_stays_a_register() {
    // The demotion is *scoped*: a scalar local whose address is never taken stays pure-SSA (no
    // slot), so the pre-pass does not regress straight-line functions into memory traffic. (#230)
    let f = parse_fn("fn g() -> i32 { let x : i32 = 5; return x; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(
        count(&w, Opcode::Alloca),
        0,
        "no `&x`, so `x` stays a register"
    );
}

#[test]
fn reference_param_derefs_without_a_slot() {
    // A `&i32` parameter arrives already materialized (it crossed a call boundary), so it is a
    // pointer register on entry — never demoted. `*a` is a `PtrIndex` straight off the param, with
    // no `Alloca`. (design doc §3.2 NOTE: only *locals* are demoted.) (#230)
    let f = parse_fn("fn load(a : &i32) -> i32 { return *a; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("reference param derefs");
    assert_eq!(
        count(&w, Opcode::Alloca),
        0,
        "the param is a pointer register, not a slot"
    );
    assert_eq!(
        count(&w, Opcode::PtrIndex),
        1,
        "`*a` is a PtrIndex read off the param"
    );
    verify_hir_stream(&w);
}

#[test]
fn void_call_lowers_and_mutates_through_a_reference() {
    // A `&mut` mutator returns `void`; calling it in statement position (`bump(&mut x);`) lowers
    // rather than declining — the call is a pure effect whose result is discarded. `x` is
    // address-taken, so it is an `llvm.alloca` slot (imm = 1) the pointer mutates; `return x`
    // reads the mutated value back through the same slot. (#230)
    let (did, w) = lower_with_registry(
        "fn bump(p : &mut i32) -> void { *p = *p + 1; }\n\
             fn main() -> i32 { let mut x = 41; bump(&mut x); return x; }",
        "main",
    );
    assert!(did, "the void call + read-back lowers on the flat path");
    assert_eq!(count(&w, Opcode::Call), 1, "one call to the void mutator");
    let alloca = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::Alloca)
        .expect("the address-taken `x` gets a slot");
    assert_eq!(
        alloca.imm,
        crate::bytecode::IMM_ADDRESS_TAKEN,
        "x is an address-taken llvm.alloca slot"
    );
}

#[test]
fn for_range_loop_lowers_as_an_affine_loop() {
    let f =
        parse_fn("fn sum(n: i32) -> i32 { let mut s = 0; for i in 0..n { s = s + i; } return s; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(count(&w, Opcode::AffineFor), 1);
    assert_eq!(count(&w, Opcode::AffineForEnd), 1);
    assert_eq!(count(&w, Opcode::CondBr), 0, "no loop condition test");
    let open = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::AffineFor)
        .unwrap();
    assert_eq!(open.imm & AFFINE_FOR_BRANCHES, 0, "the body is one block");
    verify_hir_stream(&w);
}

#[test]
fn affine_loop_with_an_if_marks_its_branches() {
    let f = parse_fn(
        "fn f(n: i32) -> i32 { let mut s = 0; for i in 0..n { if i < 3 { s = s + i; } } return s; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    let open = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::AffineFor)
        .expect("an affine loop");
    assert_eq!(open.imm & AFFINE_FOR_BRANCHES, AFFINE_FOR_BRANCHES);
    verify_hir_stream(&w);
}

#[test]
fn loop_that_break_leaves_keeps_its_blocks() {
    let f = parse_fn(
        "fn f(n: i32) -> i32 { let mut s = 0; for i in 0..n { if i == 3 { break; } s = s + i; } return s; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(count(&w, Opcode::AffineFor), 0);
    verify_hir_stream(&w);
}

#[test]
fn for_range_loop_lowers_header_body_latch_exit() {
    // An unsigned range is not an affine loop, so it keeps its blocks.
    let f = parse_fn(
        "fn sum(n: u32) -> u32 { let mut s = 0u32; for i in 0u32..n { s = s + i; } return s; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(count(&w, Opcode::CondBr), 1, "loop condition test");
    assert_eq!(
        count(&w, Opcode::BlockStart),
        5,
        "entry, header, body, latch, exit"
    );
    // entry->header, body->latch, latch->header
    assert_eq!(count(&w, Opcode::Br), 3);
    // The induction var increments: an Add feeding a Store in the latch.
    assert!(
        count(&w, Opcode::Add) >= 2,
        "body add + induction increment"
    );
    verify_hir_stream(&w);
}

#[test]
fn infinite_loop_with_break_verifies() {
    let f = parse_fn(
        "fn f(a: i32) -> i32 { let mut x = a; loop { x = x - 1; if x < 0 { break; } } return x; }",
    );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert!(count(&w, Opcode::CondBr) >= 1, "the if condition");
    // loop header/exit + entry + the if's then/merge blocks.
    assert!(count(&w, Opcode::BlockStart) >= 4);
    verify_hir_stream(&w); // every branch (incl. the break) targets a declared block
}

#[test]
fn for_loop_with_continue_verifies() {
    let f = parse_fn(
            "fn f(n: i32) -> i32 { let mut s = 0; for i in 0..n { if i < 2 { continue; } s = s + i; } return s; }",
        );
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    verify_hir_stream(&w);
}

#[test]
fn for_over_non_range_aborts() {
    // A non-range iterable (here a call) is outside the supported subset -> atomic abort.
    let f = parse_fn("fn f(a: i32) -> i32 { for i in gen() { } return a; }");
    let mut w = worker();
    assert!(lower_function_to_hir(&f, &mut w).is_err());
    assert!(w.local_hir_stream.is_empty());
}

#[test]
fn break_outside_loop_aborts() {
    let f = parse_fn("fn f() -> i32 { break; return 0; }");
    let mut w = worker();
    assert!(lower_function_to_hir(&f, &mut w).is_err());
    assert!(w.local_hir_stream.is_empty());
}

#[test]
fn a_blocked_spawn_region_is_grid_stridable() {
    // The bench template's shape in miniature: thread-private scratch before the loop, scalar
    // accumulators inside it, an if-expression, and every captured write leading with the
    // induction variable. (No `.exp()` here — the harness loads no stdlib, so a method call
    // cannot resolve at all; the `f32$exp` whitelist is exercised by the real template, which
    // fails to tag if it regresses.) `parallel_outer_for` must accept: the trip count rides
    // the SpawnEnd, and exactly one Store and one Add carry the stride tags.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut q = Tensor<f32>([4, 8]);\n\
               let mut o = Tensor<f32>([4, 8]);\n\
               let scale : f32 = 0.5;\n\
               spawn on (Topology::GPU) {\n\
                 let mut ts = Tensor<f32>([1, 8]);\n\
                 for i in 0..4 {\n\
                   let mut m : f32 = 0.0;\n\
                   for d in 0..8 {\n\
                     ts[0][d] = q[i][d] * scale;\n\
                     let t : f32 = if ts[0][d] > m { ts[0][d] } else { m };\n\
                     m = t;\n\
                   }\n\
                   for d in 0..8 {\n\
                     o[i][d] = m;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "the region lowers on the flat path");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(end.imm, 4, "the proved trip count rides the SpawnEnd");
    let inits = w
        .local_hir_stream
        .iter()
        .filter(|i| i.opcode == Opcode::Store && i.imm == IMM_PARALLEL_INIT)
        .count();
    let steps = w
        .local_hir_stream
        .iter()
        .filter(|i| i.opcode == Opcode::Add && i.imm == IMM_PARALLEL_STEP)
        .count();
    assert_eq!((inits, steps), (1, 1), "exactly the outer loop is tagged");
}

/// A placement in the type puts the space's dispatch id on the allocation, which is exactly
/// where `.with_memory(Memory::X)` used to put it (Vx#429).
///
/// The two spellings have to agree, because one replaces the other: a `scope: sm` space is
/// what turns the allocation into a space-3 alloca, and that decision is made from this
/// operand alone. If the placement stopped reaching it, every shared tile would quietly
/// become an ordinary allocation and the region would still compile.
#[test]
fn a_placed_tensor_carries_its_space_on_the_allocation() {
    let alloc_space = |src: &str| {
        let (did, w) = lower_with_registry(src, "main");
        assert!(did, "lowers: {src}");
        w.local_hir_stream
            .iter()
            .find(|i| i.opcode == Opcode::TensorAlloc)
            .expect("an allocation")
            .operand2
            .0
    };
    let by_type = alloc_space(
        "fn main() -> i32 { let mut t = Tensor<f32, [2, 4], Memory::SMEM>::uninit(); \
             t[0][0] = 1.0; return 0; }",
    );
    let by_method = alloc_space(
        "fn main() -> i32 { let mut t = Tensor<f32, [2, 4], Memory::SMEM>::uninit(); \
             t[0][0] = 1.0; return 0; }",
    );
    assert_eq!(by_type, by_method, "one spelling replaces the other");
    assert_eq!(
        by_type,
        crate::arch::memory_space_dispatch_id(&crate::syntax::MemorySpace::from_name("SMEM"))
            as u32
    );
    // A tensor with no placement leaves the operand alone, so a nonzero id above means the
    // space was carried rather than defaulted into.
    assert_eq!(
        alloc_space(
            "fn main() -> i32 { let mut t = Tensor<f32, [2, 4]>::uninit(); \
                         t[0][0] = 1.0; return 0; }"
        ),
        0
    );
}

#[test]
fn a_cooperative_tile_region_gets_the_two_level_plan() {
    // The FA-2 grammar in miniature (Vx#379 stage B): a shared tile filled by one thread
    // loop, rewritten in place by thread loops inside a sequential loop (each phase
    // barrier-terminated), and an affine writeback. The regression this pins: a sequential
    // loop's LAST inner thread loop leaked its shared-write ledger to the outer walk, which
    // then demanded a barrier the sequence had already provided -- and the whole region
    // silently fell back to a 1x1 serial launch.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut q = Tensor<f32>([8, 4]);\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut qs = Tensor<f32, [2, 4], Memory::SMEM>::uninit();\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     qs[qi] = q[bq * 2 + qi] * 1.0;\n\
                   }\n\
                   barrier();\n\
                   for t in 0..3 {\n\
                     for r in 0..2 {\n\
                       qs[r] = qs[r] * 1.0;\n\
                     }\n\
                     barrier();\n\
                   }\n\
                   for qi in 0..2 {\n\
                     o[bq * 2 + qi] = qs[qi] * 1.0;\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_ne!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "two-level fired: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_shared_tile_made_inside_unsafe_gets_the_two_level_plan() {
    // The region above, with its shared tile made inside `unsafe { .. }`, where
    // `::uninit()` belongs: the same allocation, so the same plan.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut q = Tensor<f32>([8, 4]);\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut qs = unsafe { Tensor<f32, [2, 4], Memory::SMEM>::uninit() };\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     qs[qi] = q[bq * 2 + qi] * 1.0;\n\
                   }\n\
                   barrier();\n\
                   for qi in 0..2 {\n\
                     o[bq * 2 + qi] = qs[qi] * 1.0;\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_ne!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "two-level fired: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_block_thread_region_gets_the_two_level_plan() {
    // The Vx#379 shape in miniature: a block loop of 2, a thread loop of 4 whose captured
    // write leads with `bq * 4 + qi` (multiplier == the thread trip), and a barrier. The
    // SpawnEnd must carry the block trip with the two-level bit; exactly one block pair and
    // one thread pair of stride tags must exist.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 for bq in 0..2 {\n\
                   for qi in 0..4 {\n\
                     o[bq * 4 + qi][0] = 1.0;\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "the two-level region lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(end.imm & 0xffff_ffff, 2, "block trip rides the SpawnEnd");
    assert_ne!(end.imm & SPAWN_TWO_LEVEL, 0, "with the two-level bit");
    let count_imm = |op: Opcode, imm: u64| {
        w.local_hir_stream
            .iter()
            .filter(|i| i.opcode == op && i.imm == imm)
            .count()
    };
    assert_eq!(
        count_imm(Opcode::Store, IMM_BLOCK_INIT),
        1,
        "one block init"
    );
    assert_eq!(count_imm(Opcode::Add, IMM_BLOCK_STEP), 1, "one block step");
    assert_eq!(
        count_imm(Opcode::Store, IMM_THREAD_INIT),
        1,
        "one thread init"
    );
    assert_eq!(
        count_imm(Opcode::Add, IMM_THREAD_STEP),
        1,
        "one thread step"
    );
    assert_eq!(
        w.local_hir_stream
            .iter()
            .filter(|i| i.opcode == Opcode::Barrier)
            .count(),
        1,
        "the barrier lowered"
    );
}

#[test]
fn a_register_accumulator_coop_region_gets_the_plan() {
    // Vx#379 stage C in miniature: ONE thread loop with the barriers inside it, a serial
    // tile loop between them, a thread-private accumulator, an own-row shared fill and a
    // nonown consume on the far side of a barrier. The two-level bit must fire with the
    // coop loop's trip as the launch width -- this is the FA-2 register-accumulator form,
    // and its silent fallback is invisible except as a severalfold slowdown.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut q = Tensor<f32>([8, 4]);\n\
               let mut k = Tensor<f32>([6, 4]);\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut kt = Tensor<f32, [2, 4], Memory::SMEM>::uninit();\n\
                 let mut acc = Tensor<f32>([1, 4]);\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     acc[0] = q[bq * 2 + qi] * 0.0;\n\
                     for t in 0..3 {\n\
                       kt[qi] = k[t * 2 + qi] * 1.0;\n\
                       barrier();\n\
                       for jj in 0..2 {\n\
                         acc[0] = acc[0] + kt[jj] * 1.0;\n\
                       }\n\
                       barrier();\n\
                     }\n\
                     o[bq * 2 + qi] = acc[0] * 1.0;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_ne!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "two-level fired: imm={:#x}",
        end.imm
    );
    assert_eq!(end.imm & 0xffff_ffff, 4, "block trip rides the SpawnEnd");
    assert_eq!(
        (end.imm >> 32) & 0xffff,
        2,
        "the coop trip is the launch width"
    );
}

#[test]
fn a_coop_region_with_a_barrier_in_a_match_arm_stays_serial() {
    // The region above, with its first barrier in a `match` arm. The threads of a block may
    // take different arms, so some may never reach the barrier, and the others wait forever.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut q = Tensor<f32>([8, 4]);\n\
               let mut k = Tensor<f32>([6, 4]);\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut kt = Tensor<f32, [2, 4], Memory::SMEM>::uninit();\n\
                 let mut acc = Tensor<f32>([1, 4]);\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     acc[0] = q[bq * 2 + qi] * 0.0;\n\
                     for t in 0..3 {\n\
                       kt[qi] = k[t * 2 + qi] * 1.0;\n\
                       match qi {\n\
                         0 => { barrier(); }\n\
                         _ => {}\n\
                       }\n\
                       for jj in 0..2 {\n\
                         acc[0] = acc[0] + kt[jj] * 1.0;\n\
                       }\n\
                       barrier();\n\
                     }\n\
                     o[bq * 2 + qi] = acc[0] * 1.0;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "still lowers -- serially");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "no two-level bit: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_coop_region_that_writes_through_another_name_stays_serial() {
    // The register-accumulator region, but each thread writes `o[0]` through `r`, another name
    // for `o`. The threads race on that element.
    let (did, w) = lower_with_registry(
        "fn f(o : &mut Tensor<f32, [8, 4]>) -> i32 {\n\
               let mut q = Tensor<f32>([8, 4]);\n\
               let mut k = Tensor<f32>([6, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut kt = Tensor<f32, [2, 4], Memory::SMEM>::uninit();\n\
                 let mut acc = Tensor<f32>([1, 4]);\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     acc[0] = q[bq * 2 + qi] * 0.0;\n\
                     for t in 0..3 {\n\
                       kt[qi] = k[t * 2 + qi] * 1.0;\n\
                       barrier();\n\
                       for jj in 0..2 {\n\
                         acc[0] = acc[0] + kt[jj] * 1.0;\n\
                       }\n\
                       barrier();\n\
                     }\n\
                     let r = o;\n\
                     r[0] = acc[0] * 1.0;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "f",
    );
    assert!(did, "still lowers -- serially");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "no two-level bit: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_coop_region_missing_the_tail_barrier_stays_serial() {
    // The same shape minus the barrier AFTER the consume. One pass sees nothing wrong --
    // fill, barrier, consume is a legal order -- the wrap is the bug: the next tile's
    // fill overwrites rows a lagging thread is still reading. The walk's second pass
    // meets that fill with the consume's read ledger still dirty and refuses.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut q = Tensor<f32>([8, 4]);\n\
               let mut k = Tensor<f32>([6, 4]);\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut kt = Tensor<f32, [2, 4], Memory::SMEM>::uninit();\n\
                 let mut acc = Tensor<f32>([1, 4]);\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     acc[0] = q[bq * 2 + qi] * 0.0;\n\
                     for t in 0..3 {\n\
                       kt[qi] = k[t * 2 + qi] * 1.0;\n\
                       barrier();\n\
                       for jj in 0..2 {\n\
                         acc[0] = acc[0] + kt[jj] * 1.0;\n\
                       }\n\
                     }\n\
                     o[bq * 2 + qi] = acc[0] * 1.0;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "still lowers -- serially");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "no two-level bit: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_barrier_under_a_variable_bound_stays_serial() {
    // The tile loop's bound is a local, not a literal. Nothing here varies per thread,
    // but the walk cannot know that: a per-thread trip means per-thread barrier counts,
    // which is a hang. Literal bounds are the price of a barrier inside a loop.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut k = Tensor<f32>([6, 4]);\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut kt = Tensor<f32, [2, 4], Memory::SMEM>::uninit();\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     let n : i64 = 3;\n\
                     for t in 0..n {\n\
                       kt[qi] = k[t * 2 + qi] * 1.0;\n\
                       barrier();\n\
                     }\n\
                     o[bq * 2 + qi] = kt[qi] * 1.0;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "still lowers -- serially");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "no two-level bit: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_block_row_column_strided_write_gets_the_plan() {
    // Vx#379 R3's last piece in miniature: the BLOCK owns row `i`, the threads partition
    // its columns by residue (`t + jj*K`, K == the thread trip), with an SMEM partial and
    // a barrier between sweep and consume -- the block-per-row reduction shape a coalesced
    // softmax is made of. The 1-trip `z` loop is the reduce step: one thread, own-column
    // write at `lrow[i][z]`.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut s = Tensor<f32>([4, 4]);\n\
               let mut lrow = Tensor<f32>([4, 1]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut pm = Tensor<f32, [2, 1], Memory::SMEM>::uninit();\n\
                 for i in 0..4 {\n\
                   for t in 0..2 {\n\
                     let mut m : f32 = -1000000.0;\n\
                     for jj in 0..2 {\n\
                       let x : f32 = s[i][t + jj * 2];\n\
                       let m2 : f32 = if x > m {\n\
                         x\n\
                       } else {\n\
                         m\n\
                       };\n\
                       m = m2;\n\
                     }\n\
                     pm[t][0] = m;\n\
                   }\n\
                   barrier();\n\
                   for t in 0..2 {\n\
                     let mx : f32 = pm[0][0];\n\
                     for jj in 0..2 {\n\
                       s[i][t + jj * 2] = s[i][t + jj * 2] - mx;\n\
                     }\n\
                   }\n\
                   for z in 0..1 {\n\
                     lrow[i][z] = 1.0;\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_ne!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "two-level fired: imm={:#x}",
        end.imm
    );
    assert_eq!(end.imm & 0xffff_ffff, 4, "block trip rides the SpawnEnd");
    assert_eq!((end.imm >> 32) & 0xffff, 2, "threads = the sweep width");
    assert_eq!(
        end.imm & SPAWN_COOP,
        0,
        "stage B shape: host-safe, no coop bit"
    );
}

#[test]
fn a_column_stride_not_the_trip_stays_serial() {
    // Same shape, but the column stride is 3 against a thread trip of 2: residues collide
    // (t=0,jj=2 lands on column 6; t=... the partition is simply not mod-K) and the region
    // must fall back to serial rather than race.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut s = Tensor<f32>([4, 8]);\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   for t in 0..2 {\n\
                     for jj in 0..2 {\n\
                       s[i][t + jj * 3] = 1.0;\n\
                     }\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "still lowers -- serially");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "no two-level bit: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_column_write_without_the_thread_iv_stays_serial() {
    // `s[i][jj * 2]`: the residue class is constant, so every thread writes the same
    // columns. No ownership, no plan.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut s = Tensor<f32>([4, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   for t in 0..2 {\n\
                     for jj in 0..2 {\n\
                       s[i][jj * 2] = 1.0;\n\
                     }\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "still lowers -- serially");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "no two-level bit: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_matmul_region_lowers_flat_and_stays_serial() {
    // `matmul_into` in a spawn must lower on the FLAT path (one MatmulInto op, dst in the
    // imm) and must NOT be strided -- the region is classified and routed, not launched
    // wide. The regression this pins: the call used to evict the whole program to the AST
    // path, taking every OTHER region's parallel proof with it -- a program lost its
    // softmax kernel's grid-stride to the mere presence of a GEMM.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut a = Tensor<f32>([4, 3]);\n\
               let mut b = Tensor<f32>([3, 5]);\n\
               let mut c = Tensor<f32>([4, 5]);\n\
               spawn on (Topology::GPU) {\n\
                 matmul_into(&mut c, &a, &b);\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "the matmul region lowers on the flat path");
    let mm = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::MatmulInto)
        .expect("a MatmulInto op");
    assert_ne!(mm.imm, 0, "the destination register rides the imm");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(end.imm, 0, "routed, not strided: imm={:#x}", end.imm);
}

#[test]
fn a_break_inside_a_synchronizing_loop_stays_serial() {
    // A `break` whose innermost loop contains a barrier lets one thread leave while the
    // rest wait at the bar. The guard is the innermost frame, so a break in a nested
    // barrier-free walk stays legal -- this one is directly in the tile loop.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut k = Tensor<f32>([6, 4]);\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 let mut kt = Tensor<f32, [2, 4], Memory::SMEM>::uninit();\n\
                 for bq in 0..4 {\n\
                   for qi in 0..2 {\n\
                     for t in 0..3 {\n\
                       kt[qi] = k[t * 2 + qi] * 1.0;\n\
                       barrier();\n\
                       break;\n\
                     }\n\
                     o[bq * 2 + qi] = kt[qi] * 1.0;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "still lowers -- serially");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm & SPAWN_TWO_LEVEL,
        0,
        "no two-level bit: imm={:#x}",
        end.imm
    );
}

#[test]
fn a_wrong_affine_multiplier_keeps_the_region_serial() {
    // `bq * 8 + qi` with `qi in 0..4` leaves rows unowned: the partition is not exact, so
    // the two-level prover must reject -- and the single-level prover cannot accept the
    // outer loop either (its body writes are not led by `bq`), so the region stays serial.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([16, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 for bq in 0..2 {\n\
                   for qi in 0..4 {\n\
                     o[bq * 8 + qi][0] = 1.0;\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "the rejected region still lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(
        end.imm, 0,
        "no plan of either kind for an inexact partition"
    );
}

#[test]
fn a_captured_scalar_write_keeps_the_region_serial() {
    // `acc` lives outside the spawn, so every strided thread would race on it: the analysis
    // must reject, and rejection must be invisible — the region lowers exactly as before, with
    // a zero trip count and no tags.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([4, 8]);\n\
               let mut acc : f32 = 0.0;\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   for d in 0..8 {\n\
                     acc = acc + o[i][d];\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "the rejected region still lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(end.imm, 0, "no trip count for a racy region");
    assert!(
        !w.local_hir_stream
            .iter()
            .any(|i| i.opcode == Opcode::Store && i.imm == IMM_PARALLEL_INIT),
        "no stride tags either"
    );
}

#[test]
fn a_captured_scalar_written_after_an_inner_let_of_its_name_keeps_the_region_serial() {
    // The `acc` declared inside the `if` ends with it, so the write after the `if` is to the
    // captured `acc`, which every strided thread would race on: the analysis must reject.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([4, 8]);\n\
               let mut acc : f32 = 0.0;\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   if i > 10 {\n\
                     let acc : f32 = 1.0;\n\
                   }\n\
                   acc = o[i][0];\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did, "the rejected region still lowers");
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(end.imm, 0, "no trip count for a racy region");
}

#[test]
fn a_captured_write_not_led_by_the_iv_keeps_the_region_serial() {
    // `o[0][d]` writes the same row from every iteration — the first-index rule is the whole
    // proof, so this must reject.
    let (did, w) = lower_with_registry(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([4, 8]);\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   for d in 0..8 {\n\
                     o[0][d] = 1.0;\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
        "main",
    );
    assert!(did);
    let end = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    assert_eq!(end.imm, 0, "a fixed-row write is not disjoint");
}

/// The `SpawnEnd` of the only spawn region in `main` of `src`: its trip count when the region
/// runs in parallel, 0 when it stays serial.
fn spawn_trip(src: &str) -> u64 {
    let (did, w) = lower_with_registry(src, "main");
    assert!(did, "the region lowers on the flat path");
    w.local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd")
        .imm
}

#[test]
fn a_write_at_an_offset_from_the_loop_variable_still_strides() {
    // `lo` is fixed for the whole loop, so `lo + r` is a different row on every pass.
    let trip = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([1024, 1]);\n\
               let lo = 512;\n\
               spawn on (Topology::GPU) {\n\
                 for r in 0..512 {\n\
                   o[lo + r][0] = o[lo + r][0] + 2.0;\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_eq!(trip, 512, "an offset row is the pass's own row");
}

#[test]
fn a_tensor_reached_through_two_row_forms_stays_serial() {
    // Pass `r` reads row `r`, which pass `r - lo` writes.
    let trip = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([1024, 1]);\n\
               let lo = 512;\n\
               spawn on (Topology::GPU) {\n\
                 for r in 0..512 {\n\
                   o[lo + r][0] = o[r][0];\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_eq!(
        trip, 0,
        "`o[r]` and `o[lo + r]` are rows of different passes"
    );
}

#[test]
fn two_writes_through_different_offsets_stay_serial() {
    let trip = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([1024, 1]);\n\
               let lo = 512;\n\
               spawn on (Topology::GPU) {\n\
                 for r in 0..512 {\n\
                   o[r][0] = 1.0;\n\
                   o[lo + r][0] = 2.0;\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_eq!(
        trip, 0,
        "pass `r` writes rows `r` and `lo + r`, and pass `r + lo` writes row `r + lo`"
    );
}

#[test]
fn an_offset_made_inside_the_loop_stays_serial() {
    // `k` is a local of the loop, so `k + r` need not be a different row on every pass.
    let trip = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([1024, 1]);\n\
               spawn on (Topology::GPU) {\n\
                 for r in 0..512 {\n\
                   let k = 511 - r;\n\
                   o[k + r][0] = 1.0;\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_eq!(
        trip, 0,
        "an offset that changes with the pass is not a row the pass owns"
    );
}

#[test]
fn two_thread_loops_over_the_same_rows_keep_the_two_level_plan() {
    // The two thread loops have their own variables, `qi` and `qj`, but `bq * 4 + qi` and
    // `bq * 4 + qj` are the same row for the same thread: one row form, not two.
    let imm = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([8, 4]);\n\
               spawn on (Topology::GPU) {\n\
                 for bq in 0..2 {\n\
                   for qi in 0..4 {\n\
                     o[bq * 4 + qi][0] = 1.0;\n\
                   }\n\
                   barrier();\n\
                   for qj in 0..4 {\n\
                     o[bq * 4 + qj][1] = 2.0;\n\
                   }\n\
                   barrier();\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_ne!(
        imm & SPAWN_TWO_LEVEL,
        0,
        "the two loops reach the same rows"
    );
}

#[test]
fn a_read_of_another_iterations_row_keeps_the_region_serial() {
    // Iteration `i` reads row `i + 1`, which iteration `i + 1` writes: split across
    // workers, the read races with that write.
    let trip = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([5, 8]);\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   for d in 0..8 {\n\
                     o[i][d] = o[i + 1][d];\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_eq!(
        trip, 0,
        "a read of a row another iteration writes is not disjoint"
    );
}

#[test]
fn a_whole_read_of_a_written_tensor_keeps_the_region_serial() {
    let trip = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([4, 8]);\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   let all = o;\n\
                   o[i][0] = 1.0;\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_eq!(
        trip, 0,
        "reading the whole tensor reads every iteration's row"
    );
}

#[test]
fn reads_of_the_own_row_and_of_unwritten_tensors_still_stride() {
    // `o` is read only at row `i`, and `w` at any row, since nothing in the loop writes `w`.
    let trip = spawn_trip(
        "fn main() -> i32 {\n\
               let mut o = Tensor<f32>([4, 8]);\n\
               let w = Tensor<f32>([5, 8]);\n\
               spawn on (Topology::GPU) {\n\
                 for i in 0..4 {\n\
                   for d in 0..8 {\n\
                     o[i][d] = o[i][d] + w[i + 1][d];\n\
                   }\n\
                 }\n\
               };\n\
               return 0;\n\
             }",
    );
    assert_eq!(
        trip, 4,
        "own-row reads and reads of unwritten tensors are disjoint"
    );
}

/// A body lowered straight from the parser has not been through the checker, so its `spawn`
/// carries `SpawnSplit::NotRecorded`, and the code generator asserts that a lowered body has a
/// recorded decision. These tests are about the lowering, not the decision, so they say so.
fn mark_splits_recorded(f: &mut crate::syntax::Function) {
    crate::syntax::visit_exprs_mut(&mut f.body, &mut |e| {
        if let crate::syntax::Expr::SpawnOn(sp) = e {
            sp.split = crate::syntax::SpawnSplit::NotOffered;
        }
    });
}

#[test]
fn spawn_wraps_body_in_region_markers() {
    let mut f =
        parse_fn("fn k(a: i32) -> i32 { spawn on (Topology::GPU) { let x = a + 1; } return a; }");
    mark_splits_recorded(&mut f);
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(count(&w, Opcode::Spawn), 1);
    assert_eq!(count(&w, Opcode::SpawnEnd), 1);
    // The Spawn carries the topology dispatch id, and the body (`a + 1`) lowered between the
    // region markers.
    let spawn = w
        .local_hir_stream
        .iter()
        .find(|i| i.opcode == Opcode::Spawn)
        .unwrap();
    assert_eq!(
        spawn.imm & 0xffff_ffff,
        crate::arch::topology_dispatch_id(&crate::syntax::Topology::gpu(0)) as u64
    );
    assert!(
        count(&w, Opcode::Add) >= 1,
        "body arithmetic lowered inside the region"
    );
    verify_hir_stream(&w);
}

#[test]
fn value_producing_spawn_yields_through_its_end() {
    // A spawn that yields a value (no trailing `;`): the region's tail is lowered inside
    // it, the `SpawnEnd` carries the value as `operand1` and is typed with it, and that
    // instruction's register is what the function returns.
    let mut f = parse_fn("fn k(a: i32) -> i32 { spawn on (Topology::GPU) { a + 1 } }");
    mark_splits_recorded(&mut f);
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("a value-producing spawn lowers");
    let end = w
        .local_hir_stream
        .iter()
        .position(|i| i.opcode == Opcode::SpawnEnd)
        .expect("a SpawnEnd");
    let ins = w.local_hir_stream[end];
    assert_ne!(ins.type_idx.0, NO_TYPE, "the end is typed with the value");
    assert_eq!(
        w.local_hir_stream[ins.operand1.0 as usize].opcode,
        Opcode::Add,
        "the value is the region's tail"
    );
    verify_hir_stream(&w);
}

#[test]
fn lowers_params_arithmetic_and_return() {
    let f = parse_fn("fn add(a: i32, b: i32) -> i32 { return a + b; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");

    // Load a, Load b, Add(a,b), Ret(add).
    assert_eq!(
        opcodes(&w),
        vec![Opcode::Load, Opcode::Load, Opcode::Add, Opcode::Ret]
    );
    let add = w.local_hir_stream[2];
    assert_eq!(
        (add.operand1.0, add.operand2.0),
        (0, 1),
        "Add reads the two params"
    );
    assert_eq!(
        w.local_hir_stream[3].operand1.0, 2,
        "Ret reads the Add result"
    );
    // One type per instruction, all in bounds.
    assert_eq!(w.local_type_stream.len(), 4);
    verify_hir_stream(&w);
}

#[test]
fn lowers_let_binding_and_reuse() {
    // y = x * x; return y + x  ->  Load x, Mul(0,0), (let y=1), Add(1,0), Ret(2)
    let f = parse_fn("fn sq(x: i32) -> i32 { let y = x * x; return y + x; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(
        opcodes(&w),
        vec![Opcode::Load, Opcode::Mul, Opcode::Add, Opcode::Ret]
    );
    let mul = w.local_hir_stream[1];
    assert_eq!(
        (mul.operand1.0, mul.operand2.0),
        (0, 0),
        "x * x reads param twice"
    );
    let add = w.local_hir_stream[2];
    assert_eq!(
        (add.operand1.0, add.operand2.0),
        (1, 0),
        "y + x reads Mul result and x"
    );
    verify_hir_stream(&w);
}

#[test]
fn lowers_integer_literal_immediate() {
    // The literal lowers to a single `Const` (no coercion in the flat lowerer anymore, #240): in
    // real compilation the checker would type `7` to the `i64` return, but this test lowers the
    // raw parsed AST without the checker, so the `Const` keeps its spelling default and `Ret`
    // carries it directly.
    let f = parse_fn("fn seven() -> i64 { return 7; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(opcodes(&w), vec![Opcode::Const, Opcode::Ret]);
    assert_eq!(
        w.local_hir_stream[0].imm, 7,
        "Const carries the literal value"
    );
    verify_hir_stream(&w);
}

#[test]
fn lowers_float_literal_as_bit_pattern() {
    let f = parse_fn("fn half() -> f64 { return 0.5; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(w.local_hir_stream[0].imm, 0.5f64.to_bits());
}

#[test]
fn lowers_comparison_to_bool() {
    let f = parse_fn("fn lt(a: i32, b: i32) -> bool { return a < b; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(
        opcodes(&w),
        vec![Opcode::Load, Opcode::Load, Opcode::Cmp, Opcode::Ret]
    );
    let cmp = w.local_hir_stream[2];
    assert_eq!((cmp.operand1.0, cmp.operand2.0), (0, 1));
    assert_eq!(cmp.imm, 2, "Lt relation code");
    // The Cmp result type is bool.
    assert_eq!(
        w.local_type_stream[cmp.type_idx.0 as usize],
        scalar_gid(&ElementType::Bool)
    );
    verify_hir_stream(&w);
}

#[test]
fn lowers_scalar_cast_with_target_type() {
    let f = parse_fn("fn widen(a: i32) -> i64 { return a as i64; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(opcodes(&w), vec![Opcode::Load, Opcode::Cast, Opcode::Ret]);
    let cast = w.local_hir_stream[1];
    assert_eq!(cast.operand1.0, 0, "cast reads the source");
    assert_eq!(
        w.local_type_stream[cast.type_idx.0 as usize],
        scalar_gid(&ElementType::I64),
        "cast result carries the target type"
    );
    verify_hir_stream(&w);
}

#[test]
fn lowers_unary_negation() {
    let f = parse_fn("fn neg(a: i32) -> i32 { return -a; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("lowers");
    assert_eq!(opcodes(&w), vec![Opcode::Load, Opcode::Neg, Opcode::Ret]);
    assert_eq!(w.local_hir_stream[1].operand1.0, 0);
    verify_hir_stream(&w);
}

#[test]
fn aborts_atomically_on_unsupported_construct() {
    // A call is outside the supported subset -> abort, worker untouched.
    let f = parse_fn("fn f(a: i32) -> i32 { return g(a); }");
    let mut w = worker();
    assert!(lower_function_to_hir(&f, &mut w).is_err());
    assert!(w.local_hir_stream.is_empty(), "no partial stream on abort");
    assert!(w.local_type_stream.is_empty(), "no partial types on abort");
}

#[test]
fn aborts_on_non_scalar_parameter() {
    let f = parse_fn("fn f(s: Widget) -> i32 { return 0; }");
    let mut w = worker();
    assert!(lower_function_to_hir(&f, &mut w).is_err());
    assert!(w.local_hir_stream.is_empty());
}

#[test]
fn unsafe_block_lowers_transparently() {
    // `unsafe` is transparent to lowering (safety was checked upstream): `return unsafe { a * a }`
    // lowers exactly as `return a * a`. This is what lets a stdlib wrapper body like
    // `return unsafe { sqrtf(self) }` lower through the flat path (#217).
    let f = parse_fn("fn sq(a: f32) -> f32 { return unsafe { a * a }; }");
    let mut w = worker();
    lower_function_to_hir(&f, &mut w).expect("unsafe-block body lowers");
    assert!(w.local_hir_stream.iter().any(|i| i.opcode == Opcode::Mul));
    assert_eq!(w.local_hir_stream.last().unwrap().opcode, Opcode::Ret);
    verify_hir_stream(&w);
}

#[test]
fn enum_payload_loads_keep_indices_out_of_register_operands() {
    let (did_lower, worker) = lower_with_registry(
        "enum Value { First(i32, i32), Second(i32, i32), Empty }
         fn inspect(value: Value) -> i32 { match value {
           Value::First(a, b) => { return a + b; },
           Value::Second(a, b) => { return a - b; },
           Value::Empty => { return 0; }
         } }",
        "inspect",
    );
    assert!(did_lower, "the enum match must lower");
    let payloads: Vec<_> = worker
        .local_hir_stream
        .iter()
        .filter(|ins| ins.opcode == Opcode::EnumPayloadLoad)
        .map(|ins| (ins.operand2.0, ins.imm))
        .collect();
    assert_eq!(
        payloads,
        vec![(0, 0), (0, 1 << 32), (0, 1), (0, (1 << 32) | 1)],
        "payload indices belong in the immediate, with no second register"
    );
    let tags: Vec<_> = worker
        .local_hir_stream
        .iter()
        .filter(|ins| ins.opcode == Opcode::FieldLoad)
        .map(|ins| (ins.operand2.0, ins.imm))
        .collect();
    // Two loads: the last arm, `Value::Empty`, is the only variant left, so it tests no tag.
    assert_eq!(
        tags,
        vec![(0, encode_field_index(0)); 2],
        "enum tags use an explicit field index without a second register"
    );
    verify_hir_stream(&worker);
}

#[rstest::rstest]
#[case::field(Opcode::FieldLoad)]
#[case::payload(Opcode::EnumPayloadLoad)]
#[case::address(Opcode::FieldAddr)]
#[should_panic(expected = "HIR field access has an unexpected second operand")]
fn field_accesses_reject_a_second_register(#[case] opcode: Opcode) {
    let mut worker = worker();
    worker.local_hir_stream.push(HirInstruction::new(
        Opcode::Nop,
        Register(0),
        Register(0),
        TypeIdx(NO_TYPE),
        0,
    ));
    worker.local_hir_stream.push(HirInstruction::new(
        opcode,
        Register(0),
        Register(9),
        TypeIdx(NO_TYPE),
        0,
    ));
    verify_hir_stream(&worker);
}

#[test]
fn iterator_payload_load_keeps_the_variant_in_the_immediate() {
    let (_, original) = lower_with_registry(
        "enum Option<T> { None, Some(T) }
         struct Counter { current: i32 }
         impl Counter { fn next(self: &mut Counter) -> Option<i32> { return Option<i32>::None; } }
         fn inspect() -> i32 { return 0; }",
        "inspect",
    );
    let mut registry = (*original.global.registry).clone();
    // Install the concrete next signature, as the pipeline does after checking methods.
    let next = registry
        .methods
        .values()
        .next()
        .expect("Counter has a next method")
        .clone();
    registry.fn_sigs.insert("Counter$next".into(), next);
    let mut worker = LocalWorkerState::new(Arc::new(GlobalSession::with_registry(1, registry)));
    let function = parse_fn("fn inspect(counter: Counter) -> i32 { let mut sum: i32 = 0; for value in counter { sum = sum + value; } return sum; }");
    lower_function_to_hir(&function, &mut worker).expect("the iterator loop must lower");
    let payloads: Vec<_> = worker
        .local_hir_stream
        .iter()
        .filter(|ins| ins.opcode == Opcode::EnumPayloadLoad)
        .map(|ins| (ins.operand2.0, ins.imm))
        .collect();
    assert_eq!(
        payloads,
        vec![(0, 1)],
        "iterator payload loads must select the second variant without a register operand"
    );
    verify_hir_stream(&worker);
}

#[test]
fn enum_payload_immediate_is_not_a_register() {
    let mut worker = worker();
    worker.local_hir_stream.push(HirInstruction::new(
        Opcode::Nop,
        Register(0),
        Register(0),
        TypeIdx(NO_TYPE),
        0,
    ));
    worker.local_hir_stream.push(HirInstruction::new(
        Opcode::EnumPayloadLoad,
        Register(0),
        Register(0),
        TypeIdx(NO_TYPE),
        u64::MAX,
    ));
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| verify_hir_stream(&worker)))
            .is_ok(),
        "enum payload indices are immediate values, without register dominance requirements"
    );
}

#[rstest::rstest]
#[case::load(Opcode::FieldLoad)]
#[case::store(Opcode::FieldStore)]
#[case::address(Opcode::FieldAddr)]
#[should_panic(expected = "HIR field instruction is missing FIELD_INDEX_FLAG")]
fn field_instructions_require_an_encoded_index(#[case] opcode: Opcode) {
    let mut worker = worker();
    worker.local_hir_stream.push(HirInstruction::new(
        Opcode::Nop,
        Register(0),
        Register(0),
        TypeIdx(NO_TYPE),
        0,
    ));
    worker.local_hir_stream.push(HirInstruction::new(
        opcode,
        Register(0),
        Register(0),
        TypeIdx(NO_TYPE),
        1,
    ));
    verify_hir_stream(&worker);
}

#[test]
fn a_pointer_field_base_function_is_called_once() {
    let (lowered, worker) = lower_with_registry(
        "struct Item { value: i32 } struct Holder { pointer: *const Item } fn make_holder() -> Holder { return Holder { pointer: 0 as *const Item }; } fn inspect() -> i32 { return make_holder().pointer.value; }", "inspect");
    assert!(lowered, "a field through a returned holder must lower");
    assert_eq!(
        count(&worker, Opcode::Call),
        1,
        "the base function must run exactly once"
    );
}

#[rstest::rstest]
#[case::missing_tag(0, 0)]
#[case::missing_payload(1, 1)]
fn missing_enum_fields_keep_the_named_decline(#[case] field_count: usize, #[case] index: usize) {
    let registry = optional_code_registry();
    let mut lowerer = Lowerer::new(&registry);
    let gid = lowerer
        .enum_instance_layout_of("Maybe", &[Type::Scalar(ElementType::I32)])
        .unwrap();
    lowerer
        .instance_layouts
        .get_mut(&gid)
        .unwrap()
        .fields
        .truncate(field_count);
    assert!(
        matches!(
            lowerer.enum_field_index(gid, index),
            Err(Decline::TypeNotModelled {
                what: "an enum payload offset that is not laid out",
            })
        ),
        "a missing enum storage field must keep its named decline"
    );
}

#[rstest::rstest]
#[case("scalar", "vector")]
#[case("vector", "unknown")]
#[case("unknown", "vector")]
fn a_vector_on_either_side_of_a_product_gives_its_type(#[case] lhs: &str, #[case] rhs: &str) {
    let registry = registry_of("");
    let mut lowerer = Lowerer::new(&registry);
    let vector = LoweredTy::Vector {
        elem: ElementType::U32,
        lanes: 4,
    };
    lowerer.scope.insert(
        "vector".into(),
        Binding::Reg(Val {
            reg: Register(0),
            ty: vector.clone(),
        }),
    );
    lowerer.scope.insert(
        "scalar".into(),
        Binding::Reg(Val {
            reg: Register(1),
            ty: LoweredTy::Scalar(ElementType::U32),
        }),
    );
    let id = |name: &str| {
        Box::new(Expr::Identifier(crate::syntax::IdentifierExpr::new(
            name.into(),
            crate::syntax::Span::default(),
        )))
    };
    let mut product = crate::syntax::BinaryOpExpr::new(
        id(lhs),
        BinaryOp::Mul,
        id(rhs),
        crate::syntax::Span::default(),
    );
    product.operand_ty = Some(ElementType::U32);
    assert!(matches!(
        lowerer.infer_expr_ty(&Expr::BinaryOp(product)),
        Some(LoweredTy::Vector {
            elem: ElementType::U32,
            lanes: 4,
        })
    ));
}
