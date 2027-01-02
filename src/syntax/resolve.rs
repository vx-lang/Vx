//===- resolve.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Name resolution passes for the AST, resolving variable shadowing and lifetimes.
//
//===----------------------------------------------------------------------===//

use super::*;
use crate::gid::TypeId;

use crate::symbol::Symbol;
use std::collections::HashMap;

/// Everything the name-resolution walk needs to attach a GID to a nominal type: the *current*
/// module's symbol table (local defs), the full cross-module symbol map, and this module's import
/// index. Bundled into one reference so the recursive `resolve_names` walk threads a single value
/// and cross-module lookup is centralized in [`ResolutionScope::resolve_nominal`] rather than
/// bolted onto each AST arm.
pub struct ResolutionScope<'a> {
    current: Option<&'a SymbolTable>,
    /// The current module's path (`symbol_map` key for `current`). Lets a qualified reference to the
    /// *current* module (`A::Foo` inside module `A`) short-circuit to the local table instead of a
    /// second `symbol_map` lookup — module-local references are the common case. Owned (a cheap
    /// `Arc<str>` bump) so the scope doesn't borrow the `Program` during the mutable walk.
    current_path: Option<Symbol>,
    symbol_map: &'a SymbolMap,
    imports: ImportIndex,
    /// Every topology this compilation declares, indexed by kind, so a placement written as a
    /// device can be given the space that device actually holds. Owned for the same reason
    /// `ImportIndex` is: the scope must not borrow the `Program` during the mutable walk, and a
    /// `--machine` file's declarations arrive from a *different* program in the array anyway.
    topologies: HashMap<TopologyKind, crate::arch::TopologyDescriptor>,
}

/// A module's `import` declarations, pre-indexed for the two resolution shapes.
struct ImportIndex {
    /// `import a::b::Name;` -> an *unqualified* `Name` resolves to module `a::b`.
    leaf_to_module: HashMap<Symbol, Symbol>,
    /// `import a::b;` -> the last segment `b` aliases module path `a::b`; used to expand the leading
    /// segment of a *qualified* reference (`b::Name`) to its full defining-module path.
    alias_to_module: HashMap<Symbol, Symbol>,
}

fn join_path(segs: &[Symbol]) -> String {
    segs.iter()
        .map(|s| s.as_ref())
        .collect::<Vec<_>>()
        .join("::")
}

impl<'a> ResolutionScope<'a> {
    fn new(
        current: Option<&'a SymbolTable>,
        current_path: Option<Symbol>,
        symbol_map: &'a SymbolMap,
        imports: &[crate::syntax::ImportDecl],
        topologies: &[crate::arch::TopologyDecl],
    ) -> Self {
        let mut leaf_to_module = HashMap::new();
        let mut alias_to_module = HashMap::new();
        for imp in imports {
            // `import a::b::Name;` -> unqualified `Name` comes from module `a::b`.
            if let Some((leaf, module_segs)) = imp.path.split_last() {
                if !module_segs.is_empty() {
                    leaf_to_module
                        .insert(leaf.clone(), Symbol::from(join_path(module_segs).as_ref()));
                }
                // The whole path also names a module reachable by its last segment as an alias:
                // `import a::b;` -> alias `b` = module `a::b`.
                alias_to_module.insert(leaf.clone(), Symbol::from(join_path(&imp.path).as_ref()));
            }
        }
        Self {
            current,
            current_path,
            symbol_map,
            imports: ImportIndex {
                leaf_to_module,
                alias_to_module,
            },
            topologies: topologies
                .iter()
                .map(|d| (TopologyKind::Custom(d.name.clone()), d.descriptor.clone()))
                .collect(),
        }
    }

    /// Resolve a nominal type name (possibly a `::`-qualified path) to its *defining* module's GID.
    /// Qualified names route straight to the named module; unqualified names take local definitions
    /// first, then imported names. Returns `None` (leaving the id unresolved) if nothing matches.
    fn resolve_nominal(&self, name: &Symbol) -> Option<TypeId> {
        let s = name.as_ref();
        if let Some(idx) = s.rfind("::") {
            // Qualified `Mod::...::Name`: the leaf is the type, the prefix names the module. Never
            // fall back to a same-named local type -- a qualified reference is explicit (#194).
            let module_part = &s[..idx];
            let leaf = Symbol::from(&s[idx + 2..]);
            let module_key = self.resolve_module_path(module_part);
            // Fast path: a qualified reference to the *current* module hits the local table
            // directly, skipping the outer `symbol_map` lookup (`current` *is*
            // `symbol_map[current_path]`). Module-local references dominate.
            if self.current_path.as_deref() == Some(&*module_key) {
                return self.current.and_then(|m| m.get(&leaf)).copied();
            }
            return self.symbol_map.get(&module_key)?.get(&leaf).copied();
        }
        // Unqualified: a local definition wins (as before), else an imported name.
        if let Some(id) = self.current.and_then(|m| m.get(name)) {
            return Some(*id);
        }
        let module_key = self.imports.leaf_to_module.get(name)?;
        self.symbol_map.get(module_key)?.get(name).copied()
    }

    /// Turn the module portion of a qualified path into a real `symbol_map` key: try it literally
    /// (already fully qualified, e.g. `crate::a`), else expand its leading segment through an
    /// `import a::b;` alias (`b::...` -> `a::b::...`).
    fn resolve_module_path(&self, module_part: &str) -> Symbol {
        let literal = Symbol::from(module_part);
        if self.symbol_map.contains_key(&literal) {
            return literal;
        }
        let mut segs = module_part.split("::");
        if let Some(head) = segs.next() {
            if let Some(full_head) = self.imports.alias_to_module.get(&Symbol::from(head)) {
                let tail: Vec<&str> = segs.collect();
                let expanded = if tail.is_empty() {
                    full_head.as_ref().to_string()
                } else {
                    format!("{}::{}", full_head.as_ref(), tail.join("::"))
                };
                return Symbol::from(expanded.as_ref());
            }
        }
        literal
    }
}

impl Type {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        match self {
            Type::Struct(name, id) | Type::Enum(name, id) => {
                if let Some(tid) = scope.resolve_nominal(name) {
                    *id = Some(tid);
                }
            }
            // A `Type::Generic` is a generic *parameter* — a type variable the parser already
            // classified as such from the in-scope generic list (`parser/types.rs`). It is not a
            // nominal type, so it must NOT bind to a same-named struct/enum (that would conflate a
            // type variable with a concrete type). Its `id` is unused downstream (every consumer
            // binds it to `_`); leave it None.
            Type::Generic(..) => {}
            Type::Tensor(_, dims, top) => {
                for dim in dims.iter_mut().filter_map(|d| match d {
                    Dim::Static(e) => Some(e),
                    Dim::Dyn(_) => None,
                }) {
                    dim.resolve_names(scope);
                }
                if let Some(p) = top {
                    p.resolve_names(scope);
                }
            }
            Type::Pointer(inner, place, _) => {
                inner.resolve_names(scope);
                if let Some(p) = place {
                    p.resolve_names(scope);
                }
            }
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => {
                inner.resolve_names(scope);
            }
            Type::Pinned(inner, top) => {
                inner.resolve_names(scope);
                top.resolve_names(scope);
            }
            Type::GenericInstance(base, args) => {
                base.resolve_names(scope);
                for arg in args {
                    arg.resolve_names(scope);
                }
            }
            Type::Module(_, exported) => {
                for ty in exported.values_mut() {
                    ty.resolve_names(scope);
                }
            }
            Type::Function(arg_tys, ret_ty, _) => {
                for t in arg_tys {
                    t.resolve_names(scope);
                }
                ret_ty.resolve_names(scope);
            }
            Type::Closure(arg_tys, ret_ty) => {
                for t in arg_tys {
                    t.resolve_names(scope);
                }
                ret_ty.resolve_names(scope);
            }
            Type::Const(c) => c.resolve_names(scope),
            Type::Scalar(_) | Type::Simd(_, _) => {}
            Type::Unknown => {}
        }
    }
}

impl Placement {
    /// Resolve the names inside the device, then fill in whichever projection the source did not
    /// write. This is the pass with program-wide scope, so it is the first point at which
    /// `Topology SmemDev { memory: Memory::SMEM }` can say what `Topology::SmemDev` holds.
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        self.topology.resolve_names(scope);
        self.complete(&scope.topologies);
    }
}

impl Topology {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        match self {
            Topology::NPU(e) | Topology::AccCore(e) | Topology::GPU(e) => e.resolve_names(scope),
            Topology::Custom(_, index) => {
                if let Some(e) = index {
                    e.resolve_names(scope);
                }
            }
            Topology::Slice(t, e1, e2) => {
                t.resolve_names(scope);
                e1.resolve_names(scope);
                e2.resolve_names(scope);
            }
            Topology::CPU
            | Topology::AMX
            | Topology::ANE
            | Topology::CpuAvx512
            | Topology::CpuNeon
            | Topology::Current => {}
        }
    }
}

impl Pattern {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        match self {
            Pattern::Wildcard | Pattern::Identifier(_, _) => {}
            Pattern::Literal(e) => e.resolve_names(scope),
            Pattern::Tuple(parts) => {
                for part in parts {
                    part.resolve_names(scope);
                }
            }
            Pattern::EnumVariant {
                type_args, payload, ..
            } => {
                for arg in type_args.iter_mut().flatten() {
                    arg.resolve_names(scope);
                }
                for p in payload.iter_mut().flatten() {
                    p.resolve_names(scope);
                }
            }
        }
    }
}

impl Expr {
    /// Resolves the names in each type and expression that the program wrote.
    ///
    /// The type checker writes `AsCast::source_ty`, `MemberAccess::struct_ty`,
    /// `Dereference::ty`, `StructInit::type_id` and `IndirectCall::target_func_ty`. This can run
    /// before or after the type checker, so it does not change them.
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        match self {
            Expr::EnumVariant(e) => {
                for arg in e.type_args.iter_mut().flatten() {
                    arg.resolve_names(scope);
                }
                for value in e.payload.iter_mut().flatten() {
                    value.resolve_names(scope);
                }
            }
            Expr::Transfer(e) => {
                e.expr.resolve_names(scope);
                if let Some(device) = &mut e.device {
                    device.resolve_names(scope);
                }
            }
            Expr::TransferPredicate(e) => {
                e.from.resolve_names(scope);
                e.to.resolve_names(scope);
            }
            Expr::MemberAccess(e) => e.base.resolve_names(scope),
            Expr::UnaryOp(e) => e.expr.resolve_names(scope),
            Expr::Borrow(e) => e.expr.resolve_names(scope),
            Expr::Dereference(e) => e.expr.resolve_names(scope),
            Expr::FunctionCall(e) => {
                for arg in e.owner_type_args.iter_mut().flatten() {
                    arg.resolve_names(scope);
                }
                for arg in e.type_args.iter_mut().flatten() {
                    arg.resolve_names(scope);
                }
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
            }
            Expr::IndirectCall(e) => {
                e.callee.resolve_names(scope);
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
            }
            Expr::MethodCall(e) => {
                e.base.resolve_names(scope);
                for arg in e.type_args.iter_mut().flatten() {
                    arg.resolve_names(scope);
                }
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
            }
            Expr::Array(e) => {
                for a in &mut e.elements {
                    a.resolve_names(scope);
                }
            }
            Expr::IndexAccess(e) => {
                e.base.resolve_names(scope);
                e.index.resolve_names(scope);
            }
            Expr::BinaryOp(e) => {
                e.lhs.resolve_names(scope);
                e.rhs.resolve_names(scope);
            }
            Expr::RelationalOp(e) => {
                e.lhs.resolve_names(scope);
                e.rhs.resolve_names(scope);
            }
            Expr::LogicalOp(e) => {
                e.lhs.resolve_names(scope);
                e.rhs.resolve_names(scope);
            }
            Expr::Range(e) => {
                e.start.resolve_names(scope);
                e.end.resolve_names(scope);
            }
            Expr::StructInit(e) => {
                for arg in &mut e.type_args {
                    arg.resolve_names(scope);
                }
                for (_, ex) in &mut e.fields {
                    ex.resolve_names(scope);
                }
            }
            Expr::UnsafeBlock(e) => {
                for s in &mut e.stmts {
                    s.resolve_names(scope);
                }
                if let Some(r) = &mut e.ret {
                    r.resolve_names(scope);
                }
            }
            Expr::TaskBlock(e) => {
                for s in &mut e.stmts {
                    s.resolve_names(scope);
                }
                if let Some(r) = &mut e.ret {
                    r.resolve_names(scope);
                }
            }
            Expr::ComptimeBlock(e) => {
                for s in &mut e.stmts {
                    s.resolve_names(scope);
                }
                if let Some(r) = &mut e.ret {
                    r.resolve_names(scope);
                }
            }
            Expr::If(e) => {
                e.cond.resolve_names(scope);
                for s in &mut e.then_block {
                    s.resolve_names(scope);
                }
                if let Some(eb) = &mut e.else_block {
                    for s in eb {
                        s.resolve_names(scope);
                    }
                }
            }
            Expr::Match(e) => {
                e.expr.resolve_names(scope);
                for arm in &mut e.arms {
                    arm.pattern.resolve_names(scope);
                    for s in &mut arm.body {
                        s.resolve_names(scope);
                    }
                }
            }
            Expr::Grad(e) => {
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
            }
            Expr::Vjp(e) => {
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
                e.cotangent.resolve_names(scope);
            }
            Expr::Jvp(e) => {
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
                e.tangent.resolve_names(scope);
            }
            Expr::VecMacro(e) => {
                for a in &mut e.elements {
                    a.resolve_names(scope);
                }
            }
            Expr::Closure(e) => {
                for (_, ty) in e.params.iter_mut().chain(&mut e.captures) {
                    ty.resolve_names(scope);
                }
                if let Some(ty) = &mut e.ret_ty {
                    ty.resolve_names(scope);
                }
                e.body.resolve_names(scope);
            }
            Expr::AsCast(e) => {
                e.expr.resolve_names(scope);
                e.target_ty.resolve_names(scope);
            }
            Expr::Print(e) => {
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
            }
            Expr::Println(e) => {
                for a in &mut e.args {
                    a.resolve_names(scope);
                }
            }
            Expr::SizeOf(e) => e.target_ty.resolve_names(scope),
            // In a generic function, `returns : T` is parsed as a struct with the name `T`.
            // `substitute_mlir_returns` replaces it only while it has no ID, so `returns` stays
            // as it is. `ensures` is not resolved here.
            Expr::InlineMlir(e) => {
                for (_, input, _) in &mut e.inputs {
                    input.resolve_names(scope);
                }
                for c in &mut e.clobbers {
                    c.resolve_names(scope);
                }
            }
            Expr::Topology(e) => e.top.resolve_names(scope),
            Expr::SpawnOn(e) => {
                e.top.resolve_names(scope);
                for s in &mut e.stmts {
                    s.resolve_names(scope);
                }
                if let Some(r) = &mut e.ret {
                    r.resolve_names(scope);
                }
            }
            Expr::Identifier(_)
            | Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::MemorySpace(_)
            | Expr::MacroCall(_) => {}
        }
    }
}

impl Statement {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        match self {
            Statement::LetDecl(e) => {
                if let Some(t) = &mut e.ty_ann {
                    t.resolve_names(scope);
                }
                e.expr.resolve_names(scope);
            }
            Statement::Return(e) => {
                if let Some(x) = e.expr.as_mut() {
                    x.resolve_names(scope);
                }
            }
            Statement::ExprStmt(e) => e.expr.resolve_names(scope),
            Statement::Assert(e) => e.expr.resolve_names(scope),
            Statement::ForLoop(e) => {
                e.iterable.resolve_names(scope);
                for s in &mut e.body {
                    s.resolve_names(scope);
                }
            }
            Statement::Assign(e) => {
                e.lhs.resolve_names(scope);
                e.rhs.resolve_names(scope);
            }
            Statement::CompoundAssign(e) => {
                e.lhs.resolve_names(scope);
                e.rhs.resolve_names(scope);
            }
            Statement::Loop(e) => {
                for s in &mut e.body {
                    s.resolve_names(scope);
                }
            }
            Statement::Break(_) => {}
            Statement::Continue(_) => {}
            Statement::Drop(_) => {}
            Statement::MacroCall(_) => panic!("Macros should be expanded before name resolution"),
            Statement::Error(_) => {}
        }
    }
}

impl Function {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        for (_, ty) in &mut self.params {
            ty.resolve_names(scope);
        }
        self.return_type.resolve_names(scope);
        for s in &mut self.body {
            s.resolve_names(scope);
        }
    }
}

impl StructDecl {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        for (_, ty) in &mut self.fields {
            ty.resolve_names(scope);
        }
    }
}

impl EnumDecl {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        // Resolve nominal GIDs inside variant payloads (`Node(Tree, i32)`), so the frozen registry
        // sees enum by-value dependencies (recursive-layout / cross-module cycle detection) and the
        // flat type stream carries the payload identity. Previously a no-op — fine for the AST
        // type-checker, which re-resolves, but the flat pipeline relies on these GIDs being attached.
        for (_, payload) in &mut self.variants {
            if let Some(types) = payload {
                for ty in types {
                    ty.resolve_names(scope);
                }
            }
        }
    }
}

impl TraitDecl {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        for method in &mut self.methods {
            for (_, p_ty) in &mut method.params {
                p_ty.resolve_names(scope);
            }
            method.return_type.resolve_names(scope);
        }
    }
}

impl ImplBlock {
    pub fn resolve_names(&mut self, scope: &ResolutionScope) {
        self.target_type.resolve_names(scope);
        for (_, bound) in &mut self.assoc_bindings {
            bound.resolve_names(scope);
        }
        for f in &mut self.methods {
            f.resolve_names(scope);
        }
    }
}

impl Program {
    /// `topologies` is every topology *the compilation* declares, which is not the same as this
    /// module's: a `--machine` file is a separate program in the array and is where a fleet's
    /// topologies are declared. This module's own are folded in here, so a caller with a single
    /// module can pass `&[]`.
    pub fn resolve_names(
        &mut self,
        symbol_map: &crate::syntax::SymbolMap,
        topologies: &[crate::arch::TopologyDecl],
    ) {
        // Build the scope up front: it borrows only `symbol_map` (and owns indexes cloned from the
        // imports and topologies), so it no longer borrows `self` and we can mutably walk the
        // declarations below.
        let current = symbol_map.get(&self.module_path);
        let mut decls = topologies.to_vec();
        decls.extend(self.topologies.iter().cloned());
        let scope = ResolutionScope::new(
            current,
            Some(self.module_path.clone()),
            symbol_map,
            &self.imports,
            &decls,
        );
        for s in &mut self.structs {
            s.resolve_names(&scope);
        }
        for e in &mut self.enums {
            e.resolve_names(&scope);
        }
        for t in &mut self.traits {
            t.resolve_names(&scope);
        }
        for i in &mut self.impls {
            i.resolve_names(&scope);
        }
        for f in &mut self.functions {
            f.resolve_names(&scope);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POINT_ID: TypeId = TypeId {
        words: [1, 2, 3, 4],
    };

    /// The type `fn(Point, Tensor<f32, [], Topology::Gpu[1]>) -> i32`. `Topology::Gpu` declares
    /// `memory: Memory::HBM`, but the parser guesses the memory from the name `Gpu`. With
    /// `resolved`, the type has the ID of `Point` and the declared memory.
    fn written_type(resolved: bool) -> Type {
        let mut place = Placement::on(Topology::declared_device("Gpu".into(), 1));
        assert_eq!(place.space, MemorySpace::Custom("Gpu".into()));
        if resolved {
            place.space = MemorySpace::Custom("HBM".into());
        }
        Type::Function(
            vec![
                Type::Struct("Point".into(), resolved.then_some(POINT_ID)),
                Type::Tensor(ElementType::F32, vec![], Some(place)),
            ],
            Box::new(Type::Scalar(ElementType::I32)),
            false,
        )
    }

    fn with_scope<R>(run: impl FnOnce(&ResolutionScope) -> R) -> R {
        let table = SymbolTable::from([("Point".into(), POINT_ID)]);
        let hbm = MemorySpace::Custom("HBM".into());
        let gpu = crate::arch::TopologyDescriptor {
            default_space: hbm.clone(),
            visibility: vec![hbm],
            arch: None,
            transfers: Vec::new(),
            dtypes: None,
            chip: None,
            levels: None,
            offload: false,
            count: Some(2),
            isa: None,
            features: None,
        };
        run(&ResolutionScope {
            current: Some(&table),
            current_path: None,
            symbol_map: &SymbolMap::new(),
            imports: ImportIndex {
                leaf_to_module: HashMap::new(),
                alias_to_module: HashMap::new(),
            },
            topologies: HashMap::from([(TopologyKind::Custom("Gpu".into()), gpu)]),
        })
    }

    fn size_of(ty: &Type) -> Expr {
        Expr::SizeOf(SizeOfExpr::new(ty.clone(), Span::default()))
    }

    fn number() -> Expr {
        Expr::Number(NumberExpr::new("0".to_string(), None, Span::default()))
    }

    fn on_device(top: Topology) -> Expr {
        Expr::Topology(TopologyExpr::new(top, Span::default()))
    }

    fn match_on(value: Expr, pattern: Pattern, body: Vec<Statement>) -> Expr {
        let span = Span::default();
        let arm = MatchArm {
            pattern,
            body,
            span,
        };
        Expr::Match(MatchExpr::new(Box::new(value), vec![arm], span))
    }

    fn some_of(type_args: Option<Vec<Type>>, payload: Pattern) -> Pattern {
        Pattern::EnumVariant {
            enum_name: "Option".into(),
            type_args,
            variant_name: "Some".into(),
            payload: Some(vec![payload]),
        }
    }

    fn mlir_block(input: Expr, clobber: Expr, returns: Type) -> Expr {
        Expr::InlineMlir(InlineMlirExpr {
            inputs: vec![("%a".into(), input, "i32".to_string())],
            clobbers: vec![clobber],
            returns: Some(returns),
            dialects: Vec::new(),
            ensures: Vec::new(),
            threads: None,
            block_str: String::new(),
            span: Span::default(),
        })
    }

    /// Each expression with a type in one place. The function gets the type to write there.
    type Case = (&'static str, fn(&Type) -> Expr);

    const CASES: &[Case] = &[
        ("sizeof", size_of),
        ("type argument of a call", |t| {
            let args = Some(vec![t.clone()]);
            Expr::FunctionCall(FunctionCallExpr::new(
                "f".into(),
                args,
                vec![],
                Span::default(),
            ))
        }),
        ("type argument of a method call", |t| {
            Expr::MethodCall(MethodCallExpr::new(
                Box::new(number()),
                "m".into(),
                Some(vec![t.clone()]),
                vec![],
                Span::default(),
            ))
        }),
        ("type argument of a struct literal", |t| {
            let mut init = StructInitExpr::new("Holder".into(), vec![], Span::default());
            init.type_args = vec![t.clone()];
            Expr::StructInit(init)
        }),
        ("device of a transfer", |t| {
            let space = MemorySpace::CPUDRAM;
            let mut e = TransferExpr::new(Box::new(number()), space, Span::default());
            e.device = Some(Topology::GPU(Box::new(size_of(t))));
            Expr::Transfer(e)
        }),
        ("first side of Reachable", |t| {
            Expr::TransferPredicate(TransferPredicateExpr {
                from: Topology::GPU(Box::new(size_of(t))),
                to: Topology::CPU,
                span: Span::default(),
            })
        }),
        ("second side of Reachable", |t| {
            Expr::TransferPredicate(TransferPredicateExpr {
                from: Topology::CPU,
                to: Topology::GPU(Box::new(size_of(t))),
                span: Span::default(),
            })
        }),
        ("function value of a call", |t| {
            let callee = Box::new(size_of(t));
            Expr::IndirectCall(IndirectCallExpr::new(callee, vec![], Span::default()))
        }),
        ("argument of a call of a function value", |t| {
            let args = vec![size_of(t)];
            Expr::IndirectCall(IndirectCallExpr::new(
                Box::new(number()),
                args,
                Span::default(),
            ))
        }),
        ("left side of <", |t| {
            Expr::RelationalOp(RelationalOpExpr::new(
                Box::new(size_of(t)),
                RelationalOp::Lt,
                Box::new(number()),
                Span::default(),
            ))
        }),
        ("right side of <", |t| {
            Expr::RelationalOp(RelationalOpExpr::new(
                Box::new(number()),
                RelationalOp::Lt,
                Box::new(size_of(t)),
                Span::default(),
            ))
        }),
        ("left side of &&", |t| {
            Expr::LogicalOp(LogicalOpExpr::new(
                Box::new(size_of(t)),
                LogicalOp::And,
                Box::new(number()),
                Span::default(),
            ))
        }),
        ("right side of &&", |t| {
            Expr::LogicalOp(LogicalOpExpr::new(
                Box::new(number()),
                LogicalOp::And,
                Box::new(size_of(t)),
                Span::default(),
            ))
        }),
        ("start of a range", |t| {
            let (start, end) = (Box::new(size_of(t)), Box::new(number()));
            Expr::Range(RangeExpr::new(start, end, Span::default()))
        }),
        ("end of a range", |t| {
            let (start, end) = (Box::new(number()), Box::new(size_of(t)));
            Expr::Range(RangeExpr::new(start, end, Span::default()))
        }),
        ("value of a match", |t| {
            match_on(size_of(t), Pattern::Wildcard, vec![])
        }),
        ("body of a match arm", |t| {
            let value = Some(size_of(t));
            let span = Span::default();
            let body = vec![Statement::Return(ReturnStmt { expr: value, span })];
            match_on(number(), Pattern::Wildcard, body)
        }),
        ("literal pattern", |t| {
            match_on(number(), Pattern::Literal(Box::new(size_of(t))), vec![])
        }),
        ("type argument of a pattern", |t| {
            let pattern = some_of(Some(vec![t.clone()]), Pattern::Wildcard);
            match_on(number(), pattern, vec![])
        }),
        ("pattern inside a pattern", |t| {
            let inner = some_of(Some(vec![t.clone()]), Pattern::Wildcard);
            match_on(number(), some_of(None, inner), vec![])
        }),
        ("argument of grad", |t| {
            Expr::Grad(GradExpr::new("f".into(), vec![size_of(t)], Span::default()))
        }),
        ("argument of vjp", |t| {
            let args = vec![size_of(t)];
            Expr::Vjp(VjpExpr::new(
                "f".into(),
                args,
                Box::new(number()),
                Span::default(),
            ))
        }),
        ("cotangent of vjp", |t| {
            let cotangent = Box::new(size_of(t));
            Expr::Vjp(VjpExpr::new("f".into(), vec![], cotangent, Span::default()))
        }),
        ("argument of jvp", |t| {
            let args = vec![size_of(t)];
            Expr::Jvp(JvpExpr::new(
                "f".into(),
                args,
                Box::new(number()),
                Span::default(),
            ))
        }),
        ("tangent of jvp", |t| {
            let tangent = Box::new(size_of(t));
            Expr::Jvp(JvpExpr::new("f".into(), vec![], tangent, Span::default()))
        }),
        ("element of vec!", |t| {
            Expr::VecMacro(VecMacroExpr::new(vec![size_of(t)], Span::default()))
        }),
        ("parameter of a closure", |t| {
            let params = vec![("x".into(), t.clone())];
            Expr::Closure(ClosureExpr::new(
                params,
                Box::new(number()),
                Span::default(),
            ))
        }),
        ("body of a closure", |t| {
            Expr::Closure(ClosureExpr::new(
                vec![],
                Box::new(size_of(t)),
                Span::default(),
            ))
        }),
        ("capture of a closure", |t| {
            let mut e = ClosureExpr::new(vec![], Box::new(number()), Span::default());
            e.captures = vec![("x".into(), t.clone())];
            Expr::Closure(e)
        }),
        ("return type of a closure", |t| {
            let mut e = ClosureExpr::new(vec![], Box::new(number()), Span::default());
            e.ret_ty = Some(t.clone());
            Expr::Closure(e)
        }),
        ("value of a cast", |t| {
            Expr::AsCast(AsCastExpr {
                expr: Box::new(size_of(t)),
                target_ty: Type::Scalar(ElementType::I64),
                source_ty: None,
                span: Span::default(),
            })
        }),
        ("type of a cast", |t| {
            Expr::AsCast(AsCastExpr {
                expr: Box::new(number()),
                target_ty: t.clone(),
                source_ty: None,
                span: Span::default(),
            })
        }),
        ("argument of print", |t| {
            Expr::Print(PrintExpr::new(vec![size_of(t)], Span::default()))
        }),
        ("argument of println", |t| {
            Expr::Println(PrintlnExpr::new(vec![size_of(t)], Span::default()))
        }),
        ("input of an mlir! block", |t| {
            mlir_block(size_of(t), number(), Type::Unknown)
        }),
        ("clobber of an mlir! block", |t| {
            mlir_block(number(), size_of(t), Type::Unknown)
        }),
        ("index of a built-in GPU", |t| {
            on_device(Topology::GPU(Box::new(size_of(t))))
        }),
        ("index of a declared topology", |t| {
            on_device(Topology::Custom("Gpu".into(), Some(Box::new(size_of(t)))))
        }),
        ("type in Pinned", |t| {
            size_of(&Type::Pinned(Box::new(t.clone()), Topology::CPU))
        }),
        ("device index in Pinned", |t| {
            let top = Topology::GPU(Box::new(size_of(t)));
            size_of(&Type::Pinned(Box::new(Type::Unknown), top))
        }),
        ("constant argument of a type", |t| {
            size_of(&Type::Const(ConstArg::new(size_of(t))))
        }),
    ];

    /// Each type that a program writes in an expression gets the ID of its struct and the memory
    /// that its topology declares.
    #[test]
    fn a_type_in_each_expression_gets_its_struct_and_its_memory() {
        let mut wrong = Vec::new();
        for (place, expr_with) in CASES {
            let mut expr = expr_with(&written_type(false));
            let expected = expr_with(&written_type(true));
            assert_ne!(expr, expected, "{place}: this case checks nothing");
            with_scope(|scope| expr.resolve_names(scope));
            if expr != expected {
                wrong.push(*place);
            }
        }
        assert!(
            wrong.is_empty(),
            "types with no struct or memory: {wrong:?}"
        );
    }

    /// In a generic function, `returns : T` names a type parameter, also when the program has a
    /// struct with that name.
    #[test]
    fn the_return_type_of_an_mlir_block_does_not_change() {
        let mut expr = mlir_block(number(), number(), written_type(false));
        let before = expr.clone();
        with_scope(|scope| expr.resolve_names(scope));
        assert_eq!(expr, before);
    }

    /// The type checker writes these types, and name resolution can run after it.
    #[test]
    fn a_type_from_the_type_checker_does_not_change() {
        let (ty, span) = (written_type(false), Span::default());
        let mut member = MemberAccessExpr::new(Box::new(number()), "x".into(), span);
        member.struct_ty = Some(ty.clone());
        let mut pointee = DereferenceExpr::new(Box::new(number()), span);
        pointee.ty = Some(ty.clone());
        let mut indirect = IndirectCallExpr::new(Box::new(number()), vec![], span);
        indirect.target_func_ty = Some(ty.clone());
        let cast = AsCastExpr {
            expr: Box::new(number()),
            target_ty: Type::Scalar(ElementType::I64),
            source_ty: Some(ty),
            span,
        };
        let mut wrong = Vec::new();
        for (field, mut expr) in [
            ("struct_ty", Expr::MemberAccess(member)),
            ("ty", Expr::Dereference(pointee)),
            ("target_func_ty", Expr::IndirectCall(indirect)),
            ("source_ty", Expr::AsCast(cast)),
        ] {
            let before = expr.clone();
            with_scope(|scope| expr.resolve_names(scope));
            if expr != before {
                wrong.push(field);
            }
        }
        assert!(wrong.is_empty(), "fields that changed: {wrong:?}");
    }
}
