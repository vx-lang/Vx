//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The checks that are about the whole program rather than about one function. They ran
// inside `check/transfer.rs`, which is where the *expression* checks live; these never were.
//
//===----------------------------------------------------------------------===//

use super::*;

mod assoc_types;
mod bounds;
mod conflicts;
mod copy_impls;
mod impl_files;
mod item_levels;
mod memory;
mod placement;
pub(crate) use item_levels::linked_item_message;
pub(crate) use placement::DeviceEnd;
mod safe_externs;
mod sealed_traits;
mod thread_safety_impls;
mod topology;

/// The file name of `file`, for a message.
pub(super) fn file_name(file: &str) -> String {
    let name = std::path::Path::new(file).file_name();
    name.map_or(file.to_string(), |n| n.to_string_lossy().into_owned())
}

impl TypeChecker<'_> {
    /// Every check that is about the program as a whole rather than about one function: names
    /// declared twice, transfer lowerings, topology coherence, memory coherence.
    ///
    /// One method because there are two frontends. The driver ran these four and the parallel
    /// pipeline ran none, so a machine model the driver refused compiled without a diagnostic on
    /// the other path -- a 250-space corpus whose spaces collided onto shared dispatch ids went
    /// through clean. Both callers now run the same list in the same order, and adding a fifth
    /// check reaches both.
    ///
    /// Runs before any body is checked: these read the collapsed declaration tables, and a body
    /// checked against an ambiguous table has been checked against a coin flip.
    pub fn check_whole_program_declarations(&mut self) {
        // A name declared by two inputs (e.g. a `--machine` file and the program) is ambiguous.
        self.check_declaration_conflicts();
        // A safe method of a trait impl with a pointer clause, or one that adds a `!frees`.
        self.check_trait_impl_pointer_clauses();
        // An `invariant` of a struct that names something other than `self` and its fields.
        self.check_type_invariants_are_well_formed();
        // The `ensures` of an `extern` function.
        self.check_extern_clauses();
        // `impl Copy for X` where one of X's fields moves rather than copies.
        self.check_copy_impls();
        // `impl Send for X` with no `unsafe`, and `unsafe impl` of another trait.
        self.check_thread_safety_impls();
        // A plain `impl` outside the file of its type, or an `extern impl` in it.
        self.check_impl_files();
        // An impl of a sealed trait outside the package of the trait.
        self.check_sealed_trait_impls();
        // A `pub` signature that names a `pkg` or private type.
        self.check_signatures_name_visible_items();
        // An impl binds every associated type its trait declares. Nothing downstream can catch
        // this: the binding is substituted into the signatures before name resolution runs.
        self.check_associated_type_bindings();
        // An impl writes every method its trait gives no default body.
        self.check_impls_write_required_methods();
        self.check_no_projections_in_fields();
        // `T : NoSuchTrait` on any declaration, called or not.
        self.check_bounds_name_a_trait();
        // Structural validity of transfer lowerings: duplicate edge, empty body.
        self.check_transfer_impls();
        // Declared topologies, read from the env rather than one program: a topology arriving via
        // `--machine` is the primary case and is not in any single module's list.
        //
        // Sorted, because `env.topologies` is a HashMap: the coherence loop reports per
        // declaration, so an unsorted walk would emit the same diagnostics in a different order
        // on every run.
        let mut declared: Vec<crate::arch::TopologyDecl> =
            self.env.topologies.values().map(|t| (*t).clone()).collect();
        declared.sort_by(|a, b| a.name.as_ref().cmp(b.name.as_ref()));
        self.check_topology_coherence(&declared);
        // A `where Reachable<A, B>` clause names a topology parameter or a known topology.
        self.check_where_reachable_clauses();
        // Declared memory spaces: `within:` cycles, oversized sub-spaces, colliding ids.
        self.check_memory_coherence();
        // Placements written in signatures and struct fields name a space some topology holds.
        // After the two coherence checks, so a program whose declarations are wrong is told that
        // first rather than told its placements are unheld as a consequence.
        self.check_placements_name_a_place();
        // An `extern` signature has to be spellable in C, and a tensor is not.
        self.check_extern_signatures();
        // Two `extern` declarations of one C function with different types.
        self.check_extern_declarations_agree();
        // A `safe` extern function that gives out or changes a type with an invariant.
        self.check_safe_externs_keep_invariants();
        // A `const` whose value does not fit its type, or has no value while compiling, is
        // reported once here. Uses only substitute the value.
        self.check_const_declarations();
        // A `requires` or an `ensures` that names a `static`.
        self.check_contracts_name_no_static();
    }

    /// E3044 for a `requires` or an `ensures` that names a `static`.
    ///
    /// A caller proves a clause of the function it calls with its own names. A local of the
    /// caller with the name of the `static` would take the place of the `static`, and a false
    /// clause would pass.
    fn check_contracts_name_no_static(&mut self) {
        use crate::symbol::Symbol;
        use crate::syntax::{DeclPlace, Expr, GenericParam};
        let statics: std::collections::HashSet<&Symbol> = self
            .env
            .consts
            .values()
            .filter(|c| c.is_static)
            .map(|c| &c.name)
            .collect();
        if statics.is_empty() {
            return;
        }
        // Sorted by file, line, column and name. A map, because a function can be listed twice.
        let mut found = std::collections::BTreeMap::new();
        let mut scan = |file: &Option<Symbol>, hidden: &[&Symbol], clauses: &[Expr]| {
            for clause in clauses {
                crate::syntax::visit_expr(clause, &mut |e| {
                    if let Expr::Identifier(id) = e {
                        if statics.contains(&id.name) && !hidden.contains(&&id.name) {
                            found.insert(
                                (
                                    file.as_ref().map(|f| f.to_string()),
                                    id.span.line,
                                    id.span.column,
                                    id.name.to_string(),
                                ),
                                DeclPlace {
                                    file: file.clone(),
                                    span: id.span,
                                },
                            );
                        }
                    }
                });
            }
        };
        // A parameter or a generic parameter with the name of a `static` hides the `static`.
        fn names<'n>(
            generics: &[&'n [GenericParam]],
            params: &'n [(Symbol, crate::syntax::Type)],
        ) -> Vec<&'n Symbol> {
            let generics = generics.iter().flat_map(|g| g.iter()).map(|g| match g {
                GenericParam::Type { name, .. } | GenericParam::Const { name, .. } => name,
            });
            generics.chain(params.iter().map(|(n, _)| n)).collect()
        }
        let functions = self
            .env
            .syntax_functions
            .values()
            .copied()
            .chain(self.env.generic_functions.values().map(|(f, _)| *f));
        for f in functions {
            let hidden = names(&[&f.generics], &f.params);
            scan(&f.file, &hidden, &f.requires);
            scan(&f.file, &hidden, &f.ensures);
        }
        for block in self.env.impls.values().flatten() {
            for m in &block.methods {
                let hidden = names(&[&block.generics, &m.generics], &m.params);
                scan(&m.file, &hidden, &m.requires);
                scan(&m.file, &hidden, &m.ensures);
            }
        }
        for t in &self.env.transfer_impls {
            for m in &t.methods {
                let hidden = names(&[&m.generics], &m.params);
                scan(&m.file, &hidden, &m.requires);
                scan(&m.file, &hidden, &m.ensures);
            }
        }
        for t in self.env.traits.values() {
            for m in &t.methods {
                let hidden = names(&[&t.generics, &m.generics], &m.params);
                scan(&t.place.file, &hidden, &m.ensures);
            }
        }
        for ext in &self.env.externs {
            scan(&ext.file, &names(&[], &ext.params), &ext.ensures);
        }
        let outside = self.errors.here();
        for ((_, _, _, name), place) in found {
            self.errors.point_at(&place, &outside);
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3044,
                format!(
                    "a `requires` or an `ensures` cannot name static '{name}' yet. Write the \
                     value of '{name}' in its place"
                ),
                None,
            );
        }
        self.errors.point_back(outside);
    }

    /// Report E3044 once per scalar `const` that has no usable value, at the declaration.
    ///
    /// The check used to run when a use asked for the value, so a `const` used twice got two
    /// errors and an unused overflowing `const` got none. Tables stay checked at the use that
    /// names them, where the diagnostic says how to read them.
    fn check_const_declarations(&mut self) {
        let mut consts: Vec<&crate::syntax::ConstDecl> =
            self.env.consts.values().copied().collect();
        // Source order, so FileCheck on multi-const fixtures stays stable.
        consts.sort_by(|a, b| {
            (a.span.line, a.span.column, a.name.as_ref()).cmp(&(
                b.span.line,
                b.span.column,
                b.name.as_ref(),
            ))
        });
        for decl in consts {
            match crate::registry::ConstTable::from_decl(decl) {
                Ok(None) => {
                    let _ = self.const_literal(decl, &decl.span, true);
                }
                Ok(Some(_)) => {}
                // A `static` that this compiler cannot store is reported here, used or not.
                Err(why) if decl.is_static => {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3044,
                        format!("static '{}' {}", decl.name, why),
                        Some(crate::diagnostic::SourceSpan::from_ast_span(&decl.span)),
                    );
                }
                // Bad tables are reported when named; an unused bad table is rare and the use
                // site message says how to read a table.
                Err(_) => {}
            }
        }
    }

    /// Refuse a tensor anywhere in an `extern` signature, and a 256-bit integer.
    ///
    /// Lowering expands a memref into its seven descriptor scalars, so such a declaration names a
    /// C symbol with a signature no C source could have written, and the mismatch shows up as
    /// corrupt arguments at run time rather than as a link error.
    fn check_extern_signatures(&mut self) {
        for ext in &self.env.externs {
            let span = crate::diagnostic::SourceSpan::from_ast_span(&ext.span);
            for (name, ty) in &ext.params {
                if let Some(found) = tensor_within(ty) {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3022,
                        format!(
                            "parameter `{}` of extern fn `{}` is {}; an extern signature cannot \
                             mention a tensor -- take a raw pointer and build the tensor in Vx",
                            name,
                            ext.name,
                            Self::short_type_name(found)
                        ),
                        Some(span.clone()),
                    );
                }
            }
            if let Some(found) = tensor_within(&ext.return_type) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3022,
                    format!(
                        "extern fn `{}` returns {}; an extern signature cannot mention a tensor \
                         -- return a raw pointer and build the tensor in Vx",
                        ext.name,
                        Self::short_type_name(found)
                    ),
                    Some(span.clone()),
                );
            }
            // C passes a 256-bit `_BitInt` in memory, and LLVM passes an `i256` in registers.
            let wide = |ty: &crate::syntax::Type| matches!(ty, crate::syntax::Type::Scalar(e) if e.int_bits() == Some(256));
            for (name, ty) in ext.params.iter().filter(|(_, ty)| wide(ty)) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3075,
                    format!(
                        "parameter `{name}` of the C function `{}` is `{ty}`, and this compiler \
                         cannot pass a 256-bit integer to C. Pass a pointer to it",
                        ext.name
                    ),
                    Some(span.clone()),
                );
            }
            if wide(&ext.return_type) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3075,
                    format!(
                        "the C function `{}` returns `{}`, and this compiler cannot get a 256-bit \
                         integer from C. Return it through a pointer",
                        ext.name, ext.return_type
                    ),
                    Some(span.clone()),
                );
            }
            if let Some(c_type) = c_allocator_mismatch(ext) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3059,
                    format!(
                        "extern fn `{}` does not have the type of C's `{}`. Declare it as \
                         `{}`. A size can also be `i64` or `u64`, and a pointer can be any raw \
                         pointer to host memory.",
                        ext.name, ext.name, c_type
                    ),
                    Some(span),
                );
            }
        }
    }
}

impl TypeChecker<'_> {
    /// E3072 for an `extern` declaration of a C function that another `extern` declaration
    /// gives another type. Both name one C symbol, so only one of the types can be right. The
    /// error is at the later declaration in source order, because the order of `env.externs`
    /// changes from run to run.
    fn check_extern_declarations_agree(&mut self) {
        // A raw pointer or a reference is a C pointer of any type, as for E3059.
        fn c_type(ty: &crate::syntax::Type) -> String {
            match ty {
                crate::syntax::Type::Pointer(..) | crate::syntax::Type::Borrow { .. } => {
                    "a pointer".to_string()
                }
                ty => ty.to_string(),
            }
        }
        fn signature(ext: &crate::syntax::ExternDecl) -> String {
            let params: Vec<String> = ext.params.iter().map(|(_, t)| t.to_string()).collect();
            format!(
                "fn {}({}) -> {}",
                ext.name,
                params.join(", "),
                ext.return_type
            )
        }
        let mut externs = self.env.externs.clone();
        externs.sort_by_key(|e| (e.file.clone(), e.span.line, e.span.column));
        // The first declaration of each name.
        let mut first = std::collections::HashMap::new();
        let outside = self.errors.here();
        for ext in externs {
            let Some(earlier) = first.get(&ext.name).copied() else {
                first.insert(ext.name.clone(), ext);
                continue;
            };
            let shape = |e: &crate::syntax::ExternDecl| {
                let params: Vec<String> = e.params.iter().map(|(_, t)| c_type(t)).collect();
                (params, c_type(&e.return_type))
            };
            if shape(earlier) == shape(ext) {
                continue;
            }
            let place = crate::syntax::DeclPlace {
                file: ext.file.clone(),
                span: ext.span,
            };
            self.errors.point_at(&place, &outside);
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3072,
                format!(
                    "the C function `{}` has another declaration at {}:{}:{}, with a different \
                     type. Both declarations name one C function, so give them one type. Here it \
                     is `{}`, and there it is `{}`.",
                    ext.name,
                    earlier.file.as_deref().unwrap_or("this file"),
                    earlier.span.line,
                    earlier.span.column,
                    signature(ext),
                    signature(earlier)
                ),
                None,
            );
        }
        self.errors.point_back(outside);
    }
}

/// For a declaration of a C allocation function whose type is not C's, the declaration to write.
/// The compiler calls these functions itself, with C's type, and LLVM has one declaration of each.
fn c_allocator_mismatch(ext: &crate::syntax::ExternDecl) -> Option<&'static str> {
    use crate::syntax::{ElementType, Type};
    // Each parameter is a size (`true`) or a pointer (`false`); the bool after is whether the
    // function returns a pointer.
    let (params, returns_pointer, c_type): (&[bool], bool, &'static str) = match ext.name.as_ref() {
        "malloc" => (&[true], true, "fn malloc(size : usize) -> *mut i8"),
        "calloc" => (
            &[true, true],
            true,
            "fn calloc(count : usize, size : usize) -> *mut i8",
        ),
        "realloc" => (
            &[false, true],
            true,
            "fn realloc(ptr : *mut i8, size : usize) -> *mut i8",
        ),
        "aligned_alloc" => (
            &[true, true],
            true,
            "fn aligned_alloc(alignment : usize, size : usize) -> *mut i8",
        ),
        "free" => (&[false], false, "fn free(ptr : *mut i8) -> void"),
        _ => return None,
    };
    let is_size = |ty: &Type| {
        matches!(
            ty,
            Type::Scalar(ElementType::I64 | ElementType::U64 | ElementType::USize)
        )
    };
    let is_host_pointer = |ty: &Type| matches!(ty, Type::Pointer(_, None, _));
    let params_match = ext.params.len() == params.len()
        && ext.params.iter().zip(params).all(|((_, ty), size)| {
            if *size {
                is_size(ty)
            } else {
                is_host_pointer(ty)
            }
        });
    let result_matches = if returns_pointer {
        is_host_pointer(&ext.return_type)
    } else {
        crate::syntax::types::is_void_ty(&ext.return_type)
    };
    (!(params_match && result_matches)).then_some(c_type)
}

/// The tensor inside a type, through the wrappers that restate where a value lives, and through
/// one level of pointer or borrow -- `*mut Tensor<f32, [?, ?]>` is a descriptor pointer, which is no
/// more spellable in C than the descriptor itself.
fn tensor_within(ty: &crate::syntax::Type) -> Option<&crate::syntax::Type> {
    use crate::syntax::Type;
    match ty {
        Type::Tensor(..) => Some(ty),
        Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Pinned(inner, _)
        | Type::Ref(inner, _) => tensor_within(inner),
        Type::Borrow { inner, .. } => tensor_within(inner),
        Type::Pointer(inner, _, _) => tensor_within(inner),
        _ => None,
    }
}
