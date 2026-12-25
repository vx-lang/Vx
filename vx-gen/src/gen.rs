//! Makes a program in the model from a list of decisions.
//!
//! The generator builds each expression from the type that it must have, so every program type
//! checks. It keeps a record of which struct variables were moved and which were borrowed, and
//! its rules are stricter than the rules of Vx:
//!
//! - A moved variable is never used again.
//! - A borrowed variable is never moved afterwards, in the whole function.
//! - A function returns references only into what its parameters point to.
//!
//! So a program that `vxc` refuses is a finding.

use std::collections::BTreeSet;

use crate::choices::{Choices, SpanKind};
use crate::features::{Feature, Features};
use crate::ir::*;

const MAX_STRUCTS: u32 = 4;
const MAX_FIELDS: u32 = 4;
const MAX_FUNCS: usize = 6;
const MAX_PARAMS: u32 = 3;
const MAX_STMTS: usize = 6;
const MAX_DEPTH: u32 = 2;
const MAX_NESTING: u32 = 2;
/// Literals are in -1000..=1000.
const LITERALS: u32 = 2001;

/// A bound on every lane of a vector or element of a tensor made from scalars: each `i64` value
/// of a program is below 1000003 in size.
const SCALAR_BOUND: u128 = 1 << 20;
/// The bound for a vector or tensor in a parameter, a result or a struct field. A value there
/// must stay below it. The product of two values made from scalars fits.
const STORED_BOUND: u128 = 1 << 40;
/// The bound for a vector or tensor in a local `let`. An `i64` lane holds it with no overflow.
const LOCAL_BOUND: u128 = 1 << 62;
/// The lanes of a vector, and the elements of a tensor.
const VECTOR_LANES: [u8; 3] = [2, 4, 8];
const TENSOR_LENGTHS: [u8; 3] = [2, 3, 4];
/// Divisors of a vector or a tensor: not 0, and not -1, so a division never stops the program.
const DIVISORS: [i64; 8] = [1, 2, 3, 5, 7, -2, -3, -7];

/// Where a reference inside a value may point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Origin {
    /// Into the local variable with this index (a parameter's own slot counts as local).
    Local(usize),
    /// Into what the parameter with this index points to, which the caller owns.
    Param(usize),
}

type Borrows = BTreeSet<Origin>;

struct Var {
    ty: Ty,
    mutable: bool,
    moved: bool,
    /// The variable was borrowed with `&`, a raw pointer was made to it, or a reference to it
    /// was stored. It is never moved again, and cannot be mutably borrowed or pointed to again.
    pinned: bool,
    /// The variable was mutably borrowed by a call argument. It is never moved again, but it
    /// can be mutably borrowed again after the call.
    mut_borrowed: bool,
    /// Whether this variable holds a raw pointer known to be valid.
    valid_ptr: bool,
    /// Where the references inside the variable's value may point.
    borrows: Borrows,
    /// A variable that a `match` arm binds, or a loop variable. Its scope ends with the arm or
    /// loop, so it is not borrowed or moved by later statements.
    arm_local: bool,
    /// A `while` loop counter: it is assigned by the loop, not by the generator's statements.
    loop_counter: bool,
    /// For a vector or a tensor: a bound on the size of each lane or element.
    bound: u128,
}

/// The variables of the function that the generator is writing.
#[derive(Default)]
struct FnScope {
    vars: Vec<Var>,
    /// The variables in scope at this point, by index into `vars`.
    visible: Vec<usize>,
    in_main: bool,
    /// True while the generator writes the value that a function returns. A reference into a
    /// local variable must not escape, so no expression may then borrow a local.
    no_local: bool,
    /// How many loops enclose the current statement.
    loop_depth: u32,
    /// For each loop being written, the variable count at its body. A variable declared before
    /// a loop must not move inside it, or the next pass uses it after the move.
    loop_outer: Vec<usize>,
    /// The result type of the function being written, or None in `main`.
    ret_ty: Option<Ty>,
    /// Variables mutably borrowed in the call whose arguments are being made. Such a borrow
    /// lasts until the call returns, so another argument cannot borrow or move the variable.
    group_mut: BTreeSet<usize>,
}

struct Generator<'a> {
    c: &'a mut Choices,
    features: Features,
    prog: Program,
    scope: FnScope,
    /// True for a function whose body the generator is still writing. Such a function cannot
    /// be called, so no function calls itself, directly or through others.
    in_progress: Vec<bool>,
    /// Set when the generator needed a value that it could not make. The program is then
    /// thrown away, because it may not be valid.
    stuck: bool,
    /// How often each expression rule is chosen, in the order of `Rule`. Each program picks its
    /// own weights, so some programs lean hard on a few rules, and long chains of those rules
    /// appear. Weight 1 for every rule (option 0) is the plain uniform choice.
    weights: [u32; RULES],
    /// The variable that the current `match` arm binds. A field read favours it, as real code
    /// uses what a `match` binds.
    prefer: Option<usize>,
    /// True while the top level of one call argument of type `&mut` is made. A `&mut` there is
    /// a temporary borrow for the call, unless the function returns a reference from it.
    temp_mut_arg: bool,
    /// The largest bound that the vector or tensor being made may have. Lane-by-lane
    /// arithmetic is not reduced, so the generator keeps each value below this.
    limit: u128,
    /// True in target mode when the features make a raw pointer into a struct with a reference
    /// field and a mutable borrow of the struct that holds that pointer.
    target_pointer: bool,
}

/// The number of expression rules.
const RULES: usize = 12;

/// The variable that a place is read from: `v` in `v`, `v.x0.x1` and `&v`.
pub fn place_root(e: &Expr) -> Option<usize> {
    match e {
        Expr::Var(v) | Expr::Borrow(v) | Expr::BorrowMut(v) => Some(*v),
        Expr::PtrOf { var, .. } => Some(*var),
        Expr::Field(b, _) => place_root(b),
        _ => None,
    }
}

/// Makes one program. Returns the program and the features that it was allowed to use, or None
/// when the generator could not finish a valid program from these decisions.
pub fn generate(c: &mut Choices, forced: Features) -> Option<(Program, Features)> {
    let features = Features::pick(c, forced);
    let target_mode = forced.has(Feature::RawPointers) || forced.has(Feature::MutRefs);
    let target_pointer = target_mode
        && features.has(Feature::RawPointers)
        && features.has(Feature::MutRefs)
        && features.has(Feature::Refs)
        && features.has(Feature::Structs)
        && c.pick(3) == 0;
    let mut g = Generator {
        c,
        features,
        prog: Program::default(),
        scope: FnScope {
            in_main: true,
            ..FnScope::default()
        },
        in_progress: Vec::new(),
        stuck: false,
        weights: [1; RULES],
        prefer: None,
        temp_mut_arg: false,
        limit: STORED_BOUND,
        target_pointer,
    };
    for w in g.weights.iter_mut() {
        *w = [1, 3, 10][g.c.pick(3) as usize];
    }
    g.structs();
    if g.target_pointer {
        g.target_setup();
    }
    let rest = g.block(0);
    g.prog.main.extend(rest);
    g.prog.main_var_count = g.scope.vars.len();
    (!g.stuck).then_some((g.prog, features))
}

impl Generator<'_> {
    fn has(&self, f: Feature) -> bool {
        self.features.has(f)
    }

    /// Adds the shape of a pointer call between two mutable borrows: a struct with a reference
    /// field, a struct with a raw pointer to it, a function that reads through the pointer, a
    /// function that takes `&mut` of the pointer's owner and calls the pointer function, and a
    /// function that takes `&mut` of the same owner. Main then calls the last two in order.
    fn target_setup(&mut self) {
        let base = self.prog.structs.len();
        self.prog.structs.push(StructDef {
            fields: vec![Ty::I64],
        });
        let holder = base + 1;
        self.prog.structs.push(StructDef {
            fields: vec![Ty::Ref(base)],
        });
        let stack = holder + 1;
        self.prog.structs.push(StructDef {
            fields: vec![Ty::Ptr(holder), Ty::I64],
        });
        let read = self.prog.funcs.len();
        self.prog.funcs.push(FnDef {
            var_count: 1,
            params: vec![Ty::Ptr(holder)],
            ret: Ty::Struct(holder),
            requires: vec![0],
            body: vec![],
            ret_value: Expr::Unsafe(Box::new(Expr::PtrRead(Box::new(Expr::Var(0))))),
            method_of: None,
            not_reaches: vec![],
            ret_from: vec![],
        });
        let take = self.prog.funcs.len();
        self.prog.funcs.push(FnDef {
            var_count: 1,
            params: vec![Ty::MutRef(stack)],
            ret: Ty::Struct(holder),
            requires: vec![],
            body: vec![],
            ret_value: Expr::Unsafe(Box::new(Expr::Call(
                read,
                vec![Expr::Field(Box::new(Expr::Var(0)), 0)],
            ))),
            method_of: None,
            not_reaches: vec![],
            ret_from: vec![],
        });
        let grow = self.prog.funcs.len();
        self.prog.funcs.push(FnDef {
            var_count: 1,
            params: vec![Ty::MutRef(stack)],
            ret: Ty::I64,
            requires: vec![],
            body: vec![],
            ret_value: Expr::Int(0),
            method_of: None,
            not_reaches: vec![],
            ret_from: vec![],
        });
        self.in_progress.resize(self.prog.funcs.len(), false);

        let base_var = self.new_var(Ty::Struct(base), false, Borrows::new());
        self.prog.main.push(Stmt::Let {
            var: base_var,
            ty: Ty::Struct(base),
            mutable: false,
            write_ty: true,
            value: Expr::StructLit(base, vec![Expr::Int(7)]),
        });
        self.scope.vars[base_var].pinned = true;
        let holder_var = self.new_var(Ty::Struct(holder), true, [Origin::Local(base_var)].into());
        self.prog.main.push(Stmt::Let {
            var: holder_var,
            ty: Ty::Struct(holder),
            mutable: true,
            write_ty: true,
            value: Expr::StructLit(holder, vec![Expr::Borrow(base_var)]),
        });
        let stack_var = self.new_var(Ty::Struct(stack), true, Borrows::new());
        self.scope.vars[holder_var].pinned = true;
        self.scope.vars[holder_var].mut_borrowed = true;
        self.scope.group_mut.insert(holder_var);
        self.prog.main.push(Stmt::Let {
            var: stack_var,
            ty: Ty::Struct(stack),
            mutable: true,
            write_ty: true,
            value: Expr::StructLit(
                stack,
                vec![
                    Expr::PtrOf {
                        var: holder_var,
                        s: holder,
                    },
                    Expr::Int(1),
                ],
            ),
        });
        let first_var = self.new_var(Ty::Struct(holder), false, Borrows::new());
        self.prog.main.push(Stmt::Let {
            var: first_var,
            ty: Ty::Struct(holder),
            mutable: false,
            write_ty: true,
            value: Expr::Call(take, vec![Expr::BorrowMut(stack_var)]),
        });
        let r_var = self.new_var(Ty::Ref(base), false, Borrows::new());
        self.prog.main.push(Stmt::Let {
            var: r_var,
            ty: Ty::Ref(base),
            mutable: false,
            write_ty: true,
            value: Expr::Field(Box::new(Expr::Var(first_var)), 0),
        });
        self.prog.main.push(Stmt::Mix {
            ty: Ty::I64,
            value: Expr::Call(grow, vec![Expr::BorrowMut(stack_var)]),
        });
        let r2_var = self.new_var(Ty::Ref(base), false, Borrows::new());
        self.prog.main.push(Stmt::Let {
            var: r2_var,
            ty: Ty::Ref(base),
            mutable: false,
            write_ty: true,
            value: Expr::Field(Box::new(Expr::Var(first_var)), 0),
        });
    }

    fn pick_from<T: Copy>(&mut self, options: &[T]) -> T {
        assert!(!options.is_empty(), "a decision needs at least one option");
        options[self.c.pick(options.len() as u32) as usize]
    }

    fn structs(&mut self) {
        if !self.has(Feature::Structs) {
            return;
        }
        let count = 1 + self.c.pick(MAX_STRUCTS) as usize;
        for s in 0..count {
            let field_count = 1 + self.c.pick(MAX_FIELDS);
            let mut fields = Vec::new();
            let mut has_ptr = false;
            for _ in 0..field_count {
                // A field can name an earlier struct only, so no struct contains itself.
                let mut options = vec![Ty::I64, Ty::Bool];
                if self.has(Feature::NestedStructs) {
                    options.extend((0..s).map(Ty::Struct));
                }
                if self.has(Feature::Refs) {
                    options.extend((0..s).map(Ty::Ref));
                }
                if self.has(Feature::RawPointers) {
                    options.extend((0..s).map(Ty::Ptr));
                }
                if has_ptr {
                    options.retain(|ty| !self.ty_has_ptr(*ty));
                }
                let vectors = self.vector_types();
                let ty = if !vectors.is_empty() && self.c.pick(4) == 1 {
                    self.pick_from(&vectors)
                } else {
                    let ty = self.pick_from(&options);
                    if matches!(ty, Ty::MutRef(_) | Ty::Ptr(_)) {
                        ty
                    } else {
                        self.maybe_option(ty)
                    }
                };
                if self.ty_has_ptr(ty) {
                    has_ptr = true;
                }
                fields.push(ty);
            }
            self.prog.structs.push(StructDef { fields });
        }
    }

    /// Whether a value of `ty` holds or points to data through a raw pointer.
    fn ty_has_ptr(&self, ty: Ty) -> bool {
        match ty {
            Ty::Ptr(_) => true,
            Ty::Struct(s) => self.prog.structs[s]
                .fields
                .iter()
                .any(|f| self.ty_has_ptr(*f)),
            Ty::Option(_) => self.ty_has_ptr(ty.inner().expect("an Option")),
            Ty::I64 | Ty::Bool | Ty::Vector(_) | Ty::Tensor(_) | Ty::Ref(_) | Ty::MutRef(_) => {
                false
            }
        }
    }

    /// Whether a value of `ty` needs a mutable local or raw pointer target. Shared-reference
    /// targets can be reserved without a conflict, but these cannot.
    fn ty_needs_owned_target(&self, ty: Ty) -> bool {
        match ty {
            Ty::Ptr(_) | Ty::MutRef(_) => true,
            Ty::Struct(s) => self.prog.structs[s]
                .fields
                .iter()
                .any(|f| self.ty_needs_owned_target(*f)),
            Ty::Option(_) => self.ty_needs_owned_target(ty.inner().expect("an Option")),
            Ty::I64 | Ty::Bool | Ty::Vector(_) | Ty::Tensor(_) | Ty::Ref(_) => false,
        }
    }

    /// The vector and tensor types that the program may use.
    fn vector_types(&self) -> Vec<Ty> {
        let mut out = Vec::new();
        if self.has(Feature::Vectors) {
            out.extend(VECTOR_LANES.map(Ty::Vector));
        }
        if self.has(Feature::Tensors) {
            out.extend(TENSOR_LENGTHS.map(Ty::Tensor));
        }
        out
    }

    /// The types that a lane read can read from: every tensor type, and the vector types of
    /// the vector variables in scope.
    fn lane_types(&self) -> Vec<Ty> {
        self.vector_types()
            .into_iter()
            .filter(|t| matches!(t, Ty::Tensor(_)) || !self.readable_vars(*t).is_empty())
            .collect()
    }

    /// Whether a value of `ty` can hold a reference.
    fn contains_ref(&self, ty: Ty) -> bool {
        match ty {
            Ty::I64 | Ty::Bool | Ty::Vector(_) | Ty::Tensor(_) | Ty::Ptr(_) => false,
            Ty::Ref(_) | Ty::MutRef(_) => true,
            Ty::Struct(s) => self.prog.structs[s]
                .fields
                .iter()
                .any(|f| self.contains_ref(*f)),
            Ty::Option(_) => self.contains_ref(ty.inner().expect("an Option")),
        }
    }

    /// The structs that a value of `ty` holds shared references to. Mutable references and raw
    /// pointers do not need a reserved target.
    fn refs_in(&self, ty: Ty, out: &mut BTreeSet<usize>) {
        match ty {
            Ty::I64 | Ty::Bool | Ty::Vector(_) | Ty::Tensor(_) | Ty::MutRef(_) | Ty::Ptr(_) => {}
            Ty::Ref(s) => {
                out.insert(s);
            }
            Ty::Struct(s) => {
                for f in &self.prog.structs[s].fields {
                    self.refs_in(*f, out);
                }
            }
            Ty::Option(_) => self.refs_in(ty.inner().expect("an Option"), out),
        }
    }

    /// The structs that a value of `ty` holds raw pointers to.
    fn ptrs_in(&self, ty: Ty, out: &mut BTreeSet<usize>) {
        match ty {
            Ty::I64 | Ty::Bool | Ty::Vector(_) | Ty::Tensor(_) | Ty::Ref(_) | Ty::MutRef(_) => {}
            Ty::Ptr(s) => {
                out.insert(s);
            }
            Ty::Struct(s) => {
                for f in &self.prog.structs[s].fields {
                    self.ptrs_in(*f, out);
                }
            }
            Ty::Option(_) => self.ptrs_in(ty.inner().expect("an Option"), out),
        }
    }

    /// A variable that is not moved, and whose value may be used here.
    fn usable(&self, v: usize) -> bool {
        let var = &self.scope.vars[v];
        let escapes =
            self.scope.no_local && var.borrows.iter().any(|o| matches!(o, Origin::Local(_)));
        !var.moved && !escapes
    }

    /// The variables of type `ty` that an expression may use as a value. A struct variable used
    /// as a value moves, so it also must not be borrowed.
    fn value_vars(&self, ty: Ty) -> Vec<usize> {
        self.scope
            .visible
            .iter()
            .copied()
            .filter(|v| {
                let var = &self.scope.vars[*v];
                let can_move = ty.is_copy()
                    || (!var.pinned && !var.mut_borrowed && !self.scope.group_mut.contains(v));
                let small = ty.lanes().is_none() || var.bound <= self.limit;
                let moves_outer_in_loop = !ty.is_copy()
                    && self
                        .scope
                        .loop_outer
                        .last()
                        .is_some_and(|outer| *v < *outer);
                var.ty == ty && self.usable(*v) && can_move && small && !moves_outer_in_loop
            })
            .collect()
    }

    /// The struct variables of struct `s` that `&v` may borrow here.
    fn borrowable_vars(&self, s: usize) -> Vec<usize> {
        if self.scope.no_local {
            return Vec::new();
        }
        self.scope
            .visible
            .iter()
            .copied()
            .filter(|v| {
                let var = &self.scope.vars[*v];
                var.ty == Ty::Struct(s)
                    && !var.moved
                    && !var.arm_local
                    && !var.mut_borrowed
                    && !self.scope.group_mut.contains(v)
            })
            .collect()
    }

    /// The mutable struct variables of struct `s` that `&mut v` may borrow here.
    fn mut_borrowable_vars(&self, s: usize) -> Vec<usize> {
        if self.scope.no_local {
            return Vec::new();
        }
        self.scope
            .visible
            .iter()
            .copied()
            .filter(|v| {
                let var = &self.scope.vars[*v];
                var.ty == Ty::Struct(s)
                    && var.mutable
                    && !var.moved
                    && !var.pinned
                    && !var.mut_borrowed
                    && !var.arm_local
                    && !self.scope.group_mut.contains(v)
            })
            .collect()
    }

    /// The mutable struct variables of struct `s` that a raw pointer may point to.
    fn ptr_from_vars(&self, s: usize) -> Vec<usize> {
        if self.scope.no_local {
            return Vec::new();
        }
        self.scope
            .visible
            .iter()
            .copied()
            .filter(|v| {
                let var = &self.scope.vars[*v];
                var.ty == Ty::Struct(s)
                    && var.mutable
                    && !var.moved
                    && !var.pinned
                    && !var.mut_borrowed
                    && !var.arm_local
                    && !self.scope.group_mut.contains(v)
            })
            .collect()
    }

    /// Whether a visible variable of a struct with a raw pointer field can give that field.
    fn ptr_field_owner_visible(&self, s: usize) -> bool {
        self.prog.structs.iter().enumerate().any(|(t, def)| {
            def.fields.contains(&Ty::Ptr(s))
                && (!self.readable_vars(Ty::Struct(t)).is_empty()
                    || !self.readable_vars(Ty::Ref(t)).is_empty()
                    || !self.readable_vars(Ty::MutRef(t)).is_empty())
        })
    }

    fn can_make_ptr(&self, s: usize) -> bool {
        !self.ptr_from_vars(s).is_empty()
            || !self.value_vars(Ty::Ptr(s)).is_empty()
            || self.ptr_field_owner_visible(s)
    }

    /// The variables of type `ty` whose fields may be read. Reading a field does not move the
    /// variable. While the generator writes a function's result, a variable that holds a
    /// reference into a local is left out, because a reference field read from it could escape.
    fn readable_vars(&self, ty: Ty) -> Vec<usize> {
        self.scope
            .visible
            .iter()
            .copied()
            .filter(|v| self.scope.vars[*v].ty == ty && self.usable(*v))
            .collect()
    }

    /// Whether `leaf` can make a value of `ty` here, without a call.
    fn can_make(&self, ty: Ty) -> bool {
        match ty {
            Ty::I64 | Ty::Bool => true,
            Ty::Ref(s) => {
                !self.value_vars(Ty::Ref(s)).is_empty() || !self.borrowable_vars(s).is_empty()
            }
            Ty::MutRef(s) => !self.mut_borrowable_vars(s).is_empty(),
            Ty::Ptr(s) => self.can_make_ptr(s),
            Ty::Struct(s) => {
                !self.value_vars(ty).is_empty()
                    || self.can_make_literal(s)
                    || (self.has(Feature::RawPointers) && !self.value_vars(Ty::Ptr(s)).is_empty())
            }
            // `None` needs nothing. `splat` and `fill` need only a scalar.
            Ty::Option(_) | Ty::Vector(_) | Ty::Tensor(_) => true,
        }
    }

    /// Whether a leaf expression of type `want` can be made here.
    fn leaf_can_make(&self, want: Ty) -> bool {
        match want {
            Ty::I64 | Ty::Bool | Ty::Option(_) | Ty::Vector(_) | Ty::Tensor(_) => true,
            Ty::Ref(s) => !self.value_vars(want).is_empty() || !self.borrowable_vars(s).is_empty(),
            Ty::MutRef(s) => !self.mut_borrowable_vars(s).is_empty(),
            Ty::Ptr(s) => !self.value_vars(want).is_empty() || !self.ptr_from_vars(s).is_empty(),
            Ty::Struct(s) => {
                self.can_make_literal(s)
                    || !self.value_vars(want).is_empty()
                    || (self.has(Feature::RawPointers) && !self.value_vars(Ty::Ptr(s)).is_empty())
            }
        }
    }

    /// Whether each field of struct `s` can be made by a leaf expression.
    fn can_make_literal(&self, s: usize) -> bool {
        self.prog.structs[s]
            .fields
            .iter()
            .all(|f| self.leaf_can_make(*f))
    }

    /// Any type that the program can make a value of here.
    fn any_ty(&mut self) -> Ty {
        self.any_ty_with(true)
    }

    /// A scalar, vector, tensor, or option of a scalar. Random function parameters use this
    /// form, so a call does not have to build a struct or point at one for every parameter.
    fn plain_ty(&mut self) -> Ty {
        let mut options = vec![Ty::I64, Ty::Bool];
        if self.has(Feature::Refs) {
            for s in 0..self.prog.structs.len() {
                if self.can_make(Ty::Ref(s)) {
                    options.push(Ty::Ref(s));
                }
            }
        }
        let vectors = self.vector_types();
        if !vectors.is_empty() && self.c.pick(4) == 1 {
            return self.pick_from(&vectors);
        }
        if self.has(Feature::Options) && self.c.pick(4) == 1 {
            let inner = if self.c.flip() { Ty::I64 } else { Ty::Bool };
            return Ty::option(inner);
        }
        self.pick_from(&options)
    }

    fn any_ty_with(&mut self, borrows: bool) -> Ty {
        let mut options = vec![Ty::I64, Ty::Bool];
        for s in 0..self.prog.structs.len() {
            if self.can_make(Ty::Struct(s)) {
                options.push(Ty::Struct(s));
            }
            if self.has(Feature::Refs) && self.can_make(Ty::Ref(s)) {
                options.push(Ty::Ref(s));
            }
            if borrows && self.has(Feature::MutRefs) && self.can_make(Ty::MutRef(s)) {
                options.push(Ty::MutRef(s));
            }
            if borrows && self.has(Feature::RawPointers) && self.can_make(Ty::Ptr(s)) {
                options.push(Ty::Ptr(s));
            }
        }
        // A vector or a tensor is its own decision, so that their six types do not crowd out
        // the others. Option 0 is not to use one.
        let vectors = self.vector_types();
        if !vectors.is_empty() && self.c.pick(4) == 1 {
            return self.pick_from(&vectors);
        }
        // `None` needs nothing, so an `Option` of a type that cannot be made yet is fine too.
        let mut inners: Vec<Ty> = options
            .iter()
            .copied()
            .filter(|t| matches!(t, Ty::I64 | Ty::Bool | Ty::Struct(_) | Ty::Ref(_)))
            .collect();
        for s in 0..self.prog.structs.len() {
            inners.push(Ty::Struct(s));
            if self.has(Feature::Refs) {
                inners.push(Ty::Ref(s));
            }
        }
        inners.sort();
        inners.dedup();
        if self.has(Feature::Options) && self.c.pick(4) == 1 {
            let inner = self.pick_from(&inners);
            return Ty::option(inner);
        }
        self.pick_from(&options)
    }

    /// `ty`, or `Option<ty>` with a chance of 1 in 4 when options are on. Option 0 keeps `ty`.
    fn maybe_option(&mut self, ty: Ty) -> Ty {
        if self.has(Feature::Options) && self.c.pick(4) == 1 {
            Ty::option(ty)
        } else {
            ty
        }
    }

    /// The types that may be inside an `Option`. `None` needs no value, so every type may.
    fn option_inners(&self) -> Vec<Ty> {
        let mut out = vec![Ty::I64, Ty::Bool];
        for s in 0..self.prog.structs.len() {
            out.push(Ty::Struct(s));
            if self.has(Feature::Refs) {
                out.push(Ty::Ref(s));
            }
        }
        out
    }

    fn new_var(&mut self, ty: Ty, mutable: bool, borrows: Borrows) -> usize {
        let id = self.scope.vars.len();
        self.scope.vars.push(Var {
            ty,
            mutable,
            moved: false,
            pinned: false,
            mut_borrowed: false,
            valid_ptr: false,
            borrows,
            arm_local: false,
            loop_counter: false,
            bound: if ty.lanes().is_some() {
                STORED_BOUND
            } else {
                0
            },
        });
        self.scope.visible.push(id);
        id
    }

    /// The `let mut` variables in scope whose type `want` accepts, that are not moved.
    fn mutable_vars(&self, want: impl Fn(Ty) -> bool) -> Vec<usize> {
        self.scope
            .visible
            .iter()
            .copied()
            .filter(|v| {
                let var = &self.scope.vars[*v];
                var.mutable && !var.loop_counter && want(var.ty) && !var.moved
            })
            .collect()
    }

    /// A bound on each lane or element of the vector or tensor that `e` makes.
    fn bound_of(&self, e: &Expr) -> u128 {
        match e {
            Expr::Splat(..) | Expr::Fill(..) | Expr::TensorLit(_) => SCALAR_BOUND,
            Expr::Var(v) => self.scope.vars[*v].bound,
            Expr::VArith(op, a, b) => {
                let (x, y) = (self.bound_of(a), self.bound_of(b));
                match op {
                    ArithOp::Mul => x.saturating_mul(y),
                    ArithOp::Add | ArithOp::Sub => x.saturating_add(y),
                }
            }
            Expr::VDiv(a, ..) => self.bound_of(a),
            Expr::If(_, a, b)
            | Expr::Match {
                some: a, none: b, ..
            } => self.bound_of(a).max(self.bound_of(b)),
            // A call or a field: a stored value.
            _ => STORED_BOUND,
        }
    }

    /// Runs `f` with the limit for vectors and tensors set to `limit`.
    fn with_limit<T>(&mut self, limit: u128, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.limit, limit);
        let out = f(self);
        self.limit = outer;
        out
    }

    fn moved_flags(&self) -> Vec<bool> {
        self.scope.vars.iter().map(|v| v.moved).collect()
    }

    fn set_moved_flags(&mut self, flags: &[bool]) {
        for (v, m) in self.scope.vars.iter_mut().zip(flags) {
            v.moved = *m;
        }
    }

    /// After two branches: a variable that either branch moved counts as moved.
    fn merge_moved_flags(&mut self, other_branch: &[bool]) {
        for (v, m) in self.scope.vars.iter_mut().zip(other_branch) {
            v.moved |= *m;
        }
    }

    /// Where the references inside the value of `e` may point. It is a safe over-estimate: a
    /// call's result may point wherever its arguments point.
    fn borrows_of(&self, e: &Expr) -> Borrows {
        match e {
            Expr::Int(_) | Expr::Bool(_) => Borrows::new(),
            Expr::Var(v) => self.scope.vars[*v].borrows.clone(),
            // `&v` points into `v`, and a reference read through it can point wherever the
            // references inside `v` point.
            Expr::Borrow(v) | Expr::BorrowMut(v) => {
                let mut out = self.scope.vars[*v].borrows.clone();
                out.insert(Origin::Local(*v));
                out
            }
            Expr::PtrOf { .. } | Expr::PtrRead(_) => Borrows::new(),
            Expr::Unsafe(inner) => self.borrows_of(inner),
            Expr::Field(base, _) => self.borrows_of(base),
            // A call's result points only where the arguments of the parameters in the
            // function's summary point.
            Expr::Call(f, args) => self.prog.funcs[*f]
                .ret_from
                .iter()
                .flat_map(|p| self.borrows_of(&args[*p]))
                .collect(),
            Expr::StructLit(_, args) => args.iter().flat_map(|a| self.borrows_of(a)).collect(),
            Expr::Arith(..) | Expr::Compare(..) | Expr::Logic(..) | Expr::Not(_) => Borrows::new(),
            Expr::If(_, a, b)
            | Expr::Match {
                some: a, none: b, ..
            } => {
                let mut out = self.borrows_of(a);
                out.extend(self.borrows_of(b));
                out
            }
            Expr::Some(e, _) => self.borrows_of(e),
            Expr::None(_) => Borrows::new(),
            // Vectors and tensors hold no references.
            Expr::Splat(..)
            | Expr::Fill(..)
            | Expr::TensorLit(_)
            | Expr::Lane(..)
            | Expr::VArith(..)
            | Expr::VDiv(..) => Borrows::new(),
        }
    }

    fn block(&mut self, nesting: u32) -> Block {
        let mark = self.scope.visible.len();
        let mut out = Vec::new();
        while out.len() < MAX_STMTS {
            let start = self.c.begin_span();
            if !self.c.more(3) {
                break;
            }
            let s = self.stmt(nesting);
            let stop = matches!(s, Stmt::Return { .. } | Stmt::Break);
            out.push(s);
            self.c.end_span(start, SpanKind::Stmt);
            if stop {
                break;
            }
        }
        self.scope.visible.truncate(mark);
        out
    }

    fn stmt(&mut self, nesting: u32) -> Stmt {
        #[derive(Clone, Copy)]
        enum Kind {
            Let,
            Mix,
            Assign,
            If,
            SetLane,
            While,
            For,
            Break,
            Return,
        }
        let mut kinds = vec![Kind::Let];
        if self.scope.in_main {
            kinds.push(Kind::Mix);
        }
        if self.has(Feature::MutAssign) && !self.mutable_vars(|t| t == Ty::I64).is_empty() {
            kinds.push(Kind::Assign);
        }
        if !self.mutable_vars(|t| t.lanes().is_some()).is_empty() {
            kinds.push(Kind::SetLane);
        }
        if self.has(Feature::IfStmt) && nesting < MAX_NESTING {
            kinds.push(Kind::If);
        }
        if self.has(Feature::Loops) && nesting < MAX_NESTING {
            kinds.push(Kind::While);
            kinds.push(Kind::For);
        }
        if self.has(Feature::Break) && self.scope.loop_depth > 0 {
            kinds.push(Kind::Break);
        }
        if self.has(Feature::EarlyReturn)
            && self.scope.ret_ty.is_some()
            && !self.scope.in_main
            && nesting > 0
        {
            kinds.push(Kind::Return);
        }
        match self.pick_from(&kinds) {
            Kind::Let => {
                let ty = self.any_ty();
                let value = self.with_limit(LOCAL_BOUND, |g| g.expr(ty, MAX_DEPTH));
                let new_borrows = self.has(Feature::MutRefs) || self.has(Feature::RawPointers);
                let can_change = ty == Ty::I64
                    || ty.lanes().is_some()
                    || (new_borrows && matches!(ty, Ty::Struct(_)));
                let mutable = can_change && self.has(Feature::MutAssign) && self.c.flip();
                // `splat(x)` needs a written type to know its lanes.
                let untyped = self.has(Feature::UntypedLets) && self.c.flip();
                let write_ty = !untyped || !value.has_own_type();
                let borrows = if self.contains_ref(ty) {
                    self.borrows_of(&value)
                } else {
                    Borrows::new()
                };
                if new_borrows {
                    for o in &borrows {
                        if let Origin::Local(v) = o {
                            self.scope.vars[*v].pinned = true;
                        }
                    }
                }
                let bound = self.bound_of(&value);
                let var = self.new_var(ty, mutable, borrows);
                if ty.lanes().is_some() {
                    self.scope.vars[var].bound = bound;
                }
                if self.proves_valid_ptr(&value) {
                    self.scope.vars[var].valid_ptr = true;
                }
                Stmt::Let {
                    var,
                    ty,
                    mutable,
                    write_ty,
                    value,
                }
            }
            Kind::Mix => {
                let ty = if self.c.flip() { Ty::Bool } else { Ty::I64 };
                let value = self.expr(ty, MAX_DEPTH);
                Stmt::Mix { value, ty }
            }
            Kind::SetLane => {
                // The value runs first, and it may move the variable. So it is made first, and
                // the variable is picked from those still not moved.
                let value = self.expr(Ty::I64, MAX_DEPTH);
                let vars = self.mutable_vars(|t| t.lanes().is_some());
                if vars.is_empty() {
                    self.stuck = true;
                    return Stmt::Mix { value, ty: Ty::I64 };
                }
                let var = self.pick_from(&vars);
                let lanes = self.scope.vars[var]
                    .ty
                    .lanes()
                    .expect("a vector or a tensor");
                let lane = self.c.pick(lanes as u32) as u8;
                let v = &mut self.scope.vars[var];
                v.bound = v.bound.max(SCALAR_BOUND);
                Stmt::SetLane { var, lane, value }
            }
            Kind::Assign => {
                let vars = self.mutable_vars(|t| t == Ty::I64);
                let var = self.pick_from(&vars);
                let value = self.expr(Ty::I64, MAX_DEPTH);
                Stmt::Assign { var, value }
            }
            Kind::If => {
                let cond = self.expr(Ty::Bool, MAX_DEPTH);
                let before = self.moved_flags();
                let then = self.block(nesting + 1);
                let after_then = self.moved_flags();
                self.set_moved_flags(&before);
                let els = self.block(nesting + 1);
                self.merge_moved_flags(&after_then);
                Stmt::If { cond, then, els }
            }
            Kind::While => {
                let limit = self.c.pick(4) as i64;
                let counter = self.new_var(Ty::I64, true, Borrows::new());
                self.scope.vars[counter].loop_counter = true;
                self.scope.loop_depth += 1;
                let outer = self.scope.vars.len();
                self.scope.loop_outer.push(outer);
                let body = self.block(nesting + 1);
                self.scope.loop_outer.pop();
                self.scope.loop_depth -= 1;
                Stmt::While {
                    counter,
                    limit,
                    body,
                }
            }
            Kind::For => {
                let lo = 0i64;
                let hi = self.c.pick(4) as i64;
                let mark = self.scope.visible.len();
                let bind = self.new_var(Ty::I64, false, Borrows::new());
                self.scope.vars[bind].arm_local = true;
                self.scope.loop_depth += 1;
                let outer = self.scope.vars.len();
                self.scope.loop_outer.push(outer);
                let body = self.block(nesting + 1);
                self.scope.loop_outer.pop();
                self.scope.loop_depth -= 1;
                self.scope.visible.truncate(mark);
                Stmt::For { bind, lo, hi, body }
            }
            Kind::Break => Stmt::Break,
            Kind::Return => {
                let ret = self.scope.ret_ty.expect("a return type");
                let no_local = self.scope.no_local;
                self.scope.no_local = true;
                let value = self.with_limit(STORED_BOUND, |g| g.expr(ret, MAX_DEPTH));
                self.scope.no_local = no_local;
                Stmt::Return { value }
            }
        }
    }

    fn proves_valid_ptr(&self, e: &Expr) -> bool {
        match e {
            Expr::PtrOf { .. } => true,
            Expr::Var(v) => self.scope.vars[*v].valid_ptr,
            Expr::Unsafe(inner) => self.proves_valid_ptr(inner),
            _ => false,
        }
    }

    /// An expression of type `want`. Option 0 is always a literal, a variable or `&v`.
    /// The caller makes sure that `can_make(want)` holds.
    fn expr(&mut self, want: Ty, depth: u32) -> Expr {
        let temp_mut = std::mem::replace(&mut self.temp_mut_arg, false);
        let start = self.c.begin_span();
        let e = self.expr_inner(want, depth, temp_mut);
        self.c.end_span(start, SpanKind::Expr);
        e
    }

    fn expr_inner(&mut self, want: Ty, depth: u32, temp_mut: bool) -> Expr {
        #[derive(Clone, Copy)]
        enum Rule {
            Leaf = 0,
            Field,
            Call,
            Arith,
            Compare,
            Logic,
            Not,
            If,
            Match,
            Lane,
            VArith,
            VDiv,
        }
        let mut rules = Vec::new();
        if self.leaf_can_make(want) {
            rules.push(Rule::Leaf);
        }
        // A call's result and a field hold a stored vector, which may be up to the stored bound.
        let stored_fits = want.lanes().is_none() || self.limit >= STORED_BOUND;
        if depth > 0 {
            if stored_fits && !self.field_sites(want).is_empty() {
                rules.push(Rule::Field);
            }
            if stored_fits && self.has(Feature::Calls) && self.can_call(want) {
                rules.push(Rule::Call);
            }
            if want == Ty::I64 && !self.lane_types().is_empty() {
                rules.push(Rule::Lane);
            }
            if want.lanes().is_some() {
                if self.limit / 2 >= SCALAR_BOUND {
                    rules.push(Rule::VArith);
                }
                rules.push(Rule::VDiv);
            }
            match want {
                Ty::I64 if self.has(Feature::Arith) => rules.push(Rule::Arith),
                Ty::Bool => {
                    if self.has(Feature::Compare) {
                        rules.push(Rule::Compare);
                    }
                    if self.has(Feature::Logic) {
                        rules.push(Rule::Logic);
                        rules.push(Rule::Not);
                    }
                }
                _ => {}
            }
            if self.has(Feature::IfExpr)
                && !self.ty_needs_owned_target(want)
                && self.can_make(want)
                && (depth > 1 || self.leaf_can_make(want))
            {
                rules.push(Rule::If);
            }
            if self.has(Feature::Options)
                && !self.ty_needs_owned_target(want)
                && self.can_make(want)
                && (depth > 1 || self.leaf_can_make(want))
            {
                rules.push(Rule::Match);
            }
        }
        if rules.is_empty() {
            self.stuck = true;
            return Expr::Int(0);
        }
        let d = depth.saturating_sub(1);
        let total: u32 = rules.iter().map(|r| self.weights[*r as usize]).sum();
        let mut k = self.c.pick(total);
        let mut rule = rules[0];
        for r in &rules {
            let w = self.weights[*r as usize];
            if k < w {
                rule = *r;
                break;
            }
            k -= w;
        }
        match rule {
            Rule::Leaf => self.leaf(want, depth, temp_mut),
            Rule::Field => {
                let sites = self.field_sites(want);
                let (s, i) = self.pick_from(&sites);
                let base = if want.is_copy() {
                    self.place(s, d)
                } else {
                    self.temp_place(s, d)
                };
                Expr::Field(Box::new(base), i)
            }
            Rule::Call => self.call(want, d),
            Rule::Arith => {
                let op = self.pick_from(&[ArithOp::Add, ArithOp::Sub, ArithOp::Mul]);
                let a = self.expr(Ty::I64, d);
                let b = self.expr(Ty::I64, d);
                Expr::Arith(op, Box::new(a), Box::new(b))
            }
            Rule::Compare => {
                let ops = [
                    CmpOp::Lt,
                    CmpOp::Le,
                    CmpOp::Eq,
                    CmpOp::Ne,
                    CmpOp::Gt,
                    CmpOp::Ge,
                ];
                let op = self.pick_from(&ops);
                let a = self.expr(Ty::I64, d);
                let b = self.expr(Ty::I64, d);
                Expr::Compare(op, Box::new(a), Box::new(b))
            }
            Rule::Logic => {
                let op = self.pick_from(&[LogicOp::And, LogicOp::Or]);
                let a = self.expr(Ty::Bool, d);
                let b = self.expr(Ty::Bool, d);
                Expr::Logic(op, Box::new(a), Box::new(b))
            }
            Rule::Not => Expr::Not(Box::new(self.expr(Ty::Bool, d))),
            Rule::If => {
                self.reserve_refs(&[want]);
                let cond = self.expr(Ty::Bool, d);
                let before = self.moved_flags();
                let before_group = self.scope.group_mut.clone();
                let a = self.expr(want, d);
                let after_a = self.moved_flags();
                let after_a_group = std::mem::replace(&mut self.scope.group_mut, before_group);
                self.set_moved_flags(&before);
                let b = self.expr(want, d);
                self.merge_moved_flags(&after_a);
                self.scope.group_mut.extend(after_a_group);
                Expr::If(Box::new(cond), Box::new(a), Box::new(b))
            }
            Rule::Lane => {
                let types = self.lane_types();
                let ty = self.pick_from(&types);
                let lanes = ty.lanes().expect("a vector or a tensor");
                // Reading an element does not move a tensor variable. A vector is read only from
                // a variable: `splat(x)` there would not know its lanes.
                let readable = self.readable_vars(ty);
                let from_var = matches!(ty, Ty::Vector(_)) || self.c.flip();
                let base = if from_var && !readable.is_empty() {
                    let v = self.pick_from(&readable);
                    Expr::Var(v)
                } else {
                    self.with_limit(LOCAL_BOUND, |g| g.expr(ty, d))
                };
                let lane = self.c.pick(lanes as u32) as u8;
                Expr::Lane(Box::new(base), lane)
            }
            Rule::VArith => {
                let mut ops = vec![ArithOp::Add, ArithOp::Sub];
                if isqrt(self.limit) >= SCALAR_BOUND {
                    ops.push(ArithOp::Mul);
                }
                let op = self.pick_from(&ops);
                let part = match op {
                    ArithOp::Mul => isqrt(self.limit),
                    ArithOp::Add | ArithOp::Sub => self.limit / 2,
                };
                let (a, b) = self.with_limit(part, |g| (g.expr(want, d), g.expr(want, d)));
                Expr::VArith(op, Box::new(a), Box::new(b))
            }
            Rule::VDiv => {
                let k = self.pick_from(&DIVISORS);
                let a = self.expr(want, d);
                Expr::VDiv(Box::new(a), k, want)
            }
            Rule::Match => {
                // Favour a struct with a field of the wanted type, so the arm can read it from
                // the bound value.
                let mut inners = self.option_inners();
                for (s, def) in self.prog.structs.iter().enumerate() {
                    if def.fields.contains(&want) {
                        inners.extend([Ty::Struct(s), Ty::Struct(s), Ty::Struct(s)]);
                    }
                }
                let inner = self.pick_from(&inners);
                self.reserve_refs(&[want]);
                let scrutinee = self.expr(Ty::option(inner), d);
                let borrows = if self.contains_ref(inner) {
                    self.borrows_of(&scrutinee)
                } else {
                    Borrows::new()
                };
                let before = self.moved_flags();
                let before_group = self.scope.group_mut.clone();
                let mark = self.scope.visible.len();
                let bind = self.new_var(inner, false, borrows);
                self.scope.vars[bind].arm_local = true;
                let outer = self.prefer.replace(bind);
                let some = self.expr(want, d);
                self.prefer = outer;
                self.scope.visible.truncate(mark);
                let after_some = self.moved_flags();
                let after_some_group = std::mem::replace(&mut self.scope.group_mut, before_group);
                self.set_moved_flags(&before);
                let none = self.expr(want, d);
                self.merge_moved_flags(&after_some);
                self.scope.group_mut.extend(after_some_group);
                Expr::Match {
                    scrutinee: Box::new(scrutinee),
                    inner,
                    bind,
                    some: Box::new(some),
                    none: Box::new(none),
                }
            }
        }
    }

    fn leaf(&mut self, want: Ty, depth: u32, temp_mut: bool) -> Expr {
        match want {
            Ty::I64 => {
                let vars = self.value_vars(want);
                match self.c.pick(1 + vars.len() as u32) as usize {
                    0 => {
                        // 0, -1, 1, -2, 2, ...: option 0 is the literal 0.
                        let n = self.c.pick(LITERALS) as i64;
                        Expr::Int(if n % 2 == 0 { n / 2 } else { -(n + 1) / 2 })
                    }
                    k => Expr::Var(vars[k - 1]),
                }
            }
            Ty::Bool => {
                let vars = self.value_vars(want);
                match self.c.pick(2 + vars.len() as u32) as usize {
                    0 => Expr::Bool(false),
                    1 => Expr::Bool(true),
                    k => Expr::Var(vars[k - 2]),
                }
            }
            Ty::Ref(s) => {
                // A reference is copied, not moved, so a reference variable stays usable.
                let borrows = self.borrowable_vars(s);
                let vars = self.value_vars(want);
                if borrows.is_empty() && vars.is_empty() {
                    self.stuck = true;
                    return Expr::Int(0);
                }
                let k = self.c.pick((borrows.len() + vars.len()) as u32) as usize;
                if k < borrows.len() {
                    let v = borrows[k];
                    self.scope.vars[v].pinned = true;
                    Expr::Borrow(v)
                } else {
                    Expr::Var(vars[k - borrows.len()])
                }
            }
            Ty::MutRef(s) => {
                let targets = self.mut_borrowable_vars(s);
                if targets.is_empty() {
                    self.stuck = true;
                    return Expr::Int(0);
                }
                let v = self.pick_from(&targets);
                self.scope.group_mut.insert(v);
                if !temp_mut {
                    self.scope.vars[v].pinned = true;
                    self.scope.vars[v].mut_borrowed = true;
                }
                Expr::BorrowMut(v)
            }
            Ty::Ptr(s) => {
                let targets = self.ptr_from_vars(s);
                let vars = self.value_vars(want);
                if targets.is_empty() && vars.is_empty() {
                    self.stuck = true;
                    return Expr::Int(0);
                }
                let k = self.c.pick((targets.len() + vars.len()) as u32) as usize;
                if k < targets.len() {
                    let var = targets[k];
                    self.scope.vars[var].pinned = true;
                    self.scope.vars[var].mut_borrowed = true;
                    self.scope.group_mut.insert(var);
                    Expr::PtrOf { var, s }
                } else {
                    Expr::Var(vars[k - targets.len()])
                }
            }
            Ty::Option(_) => {
                let inner = want.inner().expect("an Option");
                let vars = self.value_vars(want);
                let inner_depth = depth.saturating_sub(1);
                let some = (self.leaf_can_make(inner)
                    || (inner_depth > 0
                        && (self.can_make(inner)
                            || (self.has(Feature::Calls) && self.can_call(inner))
                            || !self.field_sites(inner).is_empty())))
                    as usize;
                let k = self.c.pick((1 + some + vars.len()) as u32) as usize;
                if k == 0 {
                    Expr::None(inner)
                } else if k <= some {
                    let value = self.expr(inner, depth.saturating_sub(1));
                    Expr::Some(Box::new(value), inner)
                } else {
                    // An Option given by value moves its variable.
                    let v = vars[k - 1 - some];
                    self.scope.vars[v].moved = true;
                    Expr::Var(v)
                }
            }
            Ty::Vector(n) => {
                let vars = self.value_vars(want);
                match self.c.pick(1 + vars.len() as u32) as usize {
                    0 => Expr::Splat(Box::new(self.expr(Ty::I64, depth.saturating_sub(1))), n),
                    k => Expr::Var(vars[k - 1]),
                }
            }
            Ty::Tensor(n) => {
                let vars = self.value_vars(want);
                let d = depth.saturating_sub(1);
                match self.c.pick(2 + vars.len() as u32) as usize {
                    0 => Expr::Fill(Box::new(self.expr(Ty::I64, d)), n),
                    1 => {
                        let mut values = Vec::new();
                        for _ in 0..n {
                            values.push(self.expr(Ty::I64, d));
                        }
                        Expr::TensorLit(values)
                    }
                    k => {
                        // A tensor moves.
                        let v = vars[k - 2];
                        self.scope.vars[v].moved = true;
                        Expr::Var(v)
                    }
                }
            }
            Ty::Struct(s) => {
                let vars = self.value_vars(want);
                let literal = self.can_make_literal(s) as usize;
                let ptr_read = (self.has(Feature::RawPointers)
                    && !self.value_vars(Ty::Ptr(s)).is_empty())
                    as usize;
                if literal + vars.len() + ptr_read == 0 {
                    self.stuck = true;
                    return Expr::Int(0);
                }
                let k = self.c.pick((literal + vars.len() + ptr_read) as u32) as usize;
                if k < literal {
                    self.struct_lit(s, depth)
                } else if k < literal + vars.len() {
                    // A struct given by value moves its variable.
                    let v = vars[k - literal];
                    self.scope.vars[v].moved = true;
                    Expr::Var(v)
                } else {
                    let ptr = self.expr(Ty::Ptr(s), depth.saturating_sub(1));
                    Expr::Unsafe(Box::new(Expr::PtrRead(Box::new(ptr))))
                }
            }
        }
    }

    /// Before the parts of a struct literal or a call are made in order: for each struct that a
    /// part needs a reference to, keep one variable of that struct from being moved by an
    /// earlier part. Without this, `S2 { x0: v1, x1: &v1 }` could happen.
    fn reserve_refs(&mut self, parts: &[Ty]) {
        let mut refs = BTreeSet::new();
        for ty in parts {
            self.refs_in(*ty, &mut refs);
        }
        for t in refs {
            if self.value_vars(Ty::Ref(t)).is_empty() {
                if let Some(v) = self.borrowable_vars(t).first() {
                    self.scope.vars[*v].pinned = true;
                }
            }
        }
    }

    fn struct_lit(&mut self, s: usize, depth: u32) -> Expr {
        let fields = self.prog.structs[s].fields.clone();
        self.reserve_refs(&fields);
        let d = depth.saturating_sub(1);
        let mut values = Vec::new();
        for ty in fields {
            // A field is stored, so a vector there stays below the stored bound.
            let v = self.with_limit(STORED_BOUND, |g| g.expr(ty, d));
            values.push(v);
        }
        Expr::StructLit(s, values)
    }

    /// The (struct, field) pairs whose field has type `want`, for a struct that the program can
    /// read that field from. A copied field can be read from any struct value. A field that
    /// moves can be read only from a temporary value.
    fn field_sites(&self, want: Ty) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (s, def) in self.prog.structs.iter().enumerate() {
            for (i, ty) in def.fields.iter().enumerate() {
                // A field that needs a drop cannot move out of a value with no name (E4013).
                let readable = if want.is_copy() {
                    self.can_place(s)
                } else {
                    !self.prog.needs_drop(want) && self.can_temp_place(s)
                };
                if *ty == want && readable {
                    out.push((s, i));
                }
            }
        }
        out
    }

    /// Whether `temp_place` can make a temporary value of struct `s`.
    fn can_temp_place(&self, s: usize) -> bool {
        (self.has(Feature::FieldOfCall) && self.can_call(Ty::Struct(s)))
            || self.can_make_literal(s)
            || self
                .prog
                .structs
                .iter()
                .enumerate()
                .any(|(t, def)| def.fields.contains(&Ty::Struct(s)) && self.can_temp_place(t))
    }

    /// A temporary value of struct `s`, which no variable owns: a call, a struct literal, or a
    /// struct field of such a value. A field that moves can be read out of it.
    fn temp_place(&mut self, s: usize, depth: u32) -> Expr {
        #[derive(Clone, Copy)]
        enum Base {
            Call,
            Literal,
            Field(usize, usize),
        }
        let mut options = Vec::new();
        if self.has(Feature::FieldOfCall) && self.can_call(Ty::Struct(s)) {
            options.push(Base::Call);
        }
        if self.can_make_literal(s) {
            options.push(Base::Literal);
        }
        for (t, def) in self.prog.structs.iter().enumerate() {
            for (i, ty) in def.fields.iter().enumerate() {
                if *ty == Ty::Struct(s) && self.can_temp_place(t) {
                    options.push(Base::Field(t, i));
                }
            }
        }
        match self.pick_from(&options) {
            Base::Call => self.call(Ty::Struct(s), depth),
            Base::Literal => self.struct_lit(s, depth),
            Base::Field(t, i) => Expr::Field(Box::new(self.temp_place(t, depth)), i),
        }
    }

    /// The (struct, field) pairs whose field holds a struct `s`, or a reference to one.
    fn struct_fields_of(&self, s: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (t, def) in self.prog.structs.iter().enumerate() {
            for (i, ty) in def.fields.iter().enumerate() {
                if *ty == Ty::Struct(s) || *ty == Ty::Ref(s) || *ty == Ty::MutRef(s) {
                    out.push((t, i));
                }
            }
        }
        out
    }

    /// Whether `place` can make a value of struct `s`, or a reference to one.
    fn can_place(&self, s: usize) -> bool {
        self.can_make_literal(s)
            || !self.readable_vars(Ty::Struct(s)).is_empty()
            || !self.readable_vars(Ty::Ref(s)).is_empty()
            || !self.readable_vars(Ty::MutRef(s)).is_empty()
            || (self.has(Feature::FieldOfCall) && self.can_call(Ty::Struct(s)))
            || self
                .struct_fields_of(s)
                .iter()
                .any(|(t, _)| self.can_place(*t))
    }

    /// A struct value, or a reference to one, to read a field of: a variable, a call, a struct
    /// literal or a field. Reading the field does not move the value.
    fn place(&mut self, s: usize, depth: u32) -> Expr {
        #[derive(Clone, Copy)]
        enum Base {
            Var(usize),
            Call,
            Literal,
            Field(usize, usize),
        }
        let mut options: Vec<Base> = self
            .readable_vars(Ty::Struct(s))
            .into_iter()
            .chain(self.readable_vars(Ty::Ref(s)))
            .chain(self.readable_vars(Ty::MutRef(s)))
            .map(Base::Var)
            .collect();
        if let Some(v) = self.prefer {
            if options.iter().any(|o| matches!(o, Base::Var(x) if *x == v)) {
                options.extend([Base::Var(v), Base::Var(v), Base::Var(v)]);
            }
        }
        if self.has(Feature::FieldOfCall) && self.can_call(Ty::Struct(s)) {
            options.push(Base::Call);
        }
        if self.can_make_literal(s) {
            options.push(Base::Literal);
        }
        for (t, i) in self.struct_fields_of(s) {
            if self.can_place(t) {
                options.push(Base::Field(t, i));
            }
        }
        match self.pick_from(&options) {
            Base::Var(v) => Expr::Var(v),
            Base::Call => self.call(Ty::Struct(s), depth),
            Base::Literal => self.struct_lit(s, depth),
            Base::Field(t, i) => Expr::Field(Box::new(self.place(t, depth)), i),
        }
    }

    /// The functions that can be called now, return `ret`, and take arguments that can be made.
    fn callable(&self, ret: Ty) -> Vec<usize> {
        (0..self.prog.funcs.len())
            .filter(|f| {
                let def = &self.prog.funcs[*f];
                !self.in_progress[*f]
                    && def.ret == ret
                    && def.params.iter().all(|p| self.can_make(*p))
            })
            .collect()
    }

    /// Whether a new function can return `ret`. Its result may hold references only into its
    /// parameters, so the caller must be able to make a reference to each struct in `ret`.
    fn can_add_fn(&self, ret: Ty) -> bool {
        if self.prog.funcs.len() >= MAX_FUNCS || matches!(ret, Ty::MutRef(_) | Ty::Ptr(_)) {
            return false;
        }
        if self.has(Feature::RawPointers) {
            if let Ty::Struct(s) = ret {
                if self.contains_ref(ret) && self.can_make(Ty::Ptr(s)) {
                    return true;
                }
            }
        }
        let mut refs = BTreeSet::new();
        self.refs_in(ret, &mut refs);
        let mut ptrs = BTreeSet::new();
        self.ptrs_in(ret, &mut ptrs);
        refs.iter().all(|s| self.can_make(Ty::Ref(*s)))
            && ptrs.iter().all(|s| self.can_make(Ty::Ptr(*s)))
    }

    fn can_call(&self, ret: Ty) -> bool {
        self.can_add_fn(ret) || !self.callable(ret).is_empty()
    }

    /// A call that returns `want`. It can add a new function.
    fn call(&mut self, want: Ty, depth: u32) -> Expr {
        let existing = self.callable(want);
        let room = self.can_add_fn(want);
        let k = self.c.pick(existing.len() as u32 + room as u32) as usize;
        let f = if k < existing.len() {
            existing[k]
        } else {
            self.new_fn(want)
        };
        let params = self.prog.funcs[f].params.clone();
        let method = self.prog.funcs[f].method_of.is_some();
        let requires = self.prog.funcs[f].requires.clone();
        let ret_from = self.prog.funcs[f].ret_from.clone();
        self.reserve_refs(&params);
        let saved_group = self.scope.group_mut.clone();
        let mut args = Vec::new();
        for ty in params {
            self.temp_mut_arg = matches!(ty, Ty::MutRef(_));
            let arg = self.with_limit(STORED_BOUND, |g| g.expr(ty, depth));
            self.temp_mut_arg = false;
            // Vx uses a method's receiver after the other arguments run, so they must not move
            // the variable that the receiver is read from.
            if method && args.is_empty() {
                if let Some(v) = place_root(&arg) {
                    self.scope.vars[v].pinned = true;
                }
            }
            args.push(arg);
        }
        self.scope.group_mut = saved_group;
        for p in &ret_from {
            if let Some(Expr::BorrowMut(v)) = args.get(*p) {
                self.scope.vars[*v].pinned = true;
                self.scope.vars[*v].mut_borrowed = true;
            }
        }
        let needs_unsafe = requires
            .iter()
            .any(|p| args.get(*p).is_some_and(|a| !self.proves_valid_ptr(a)));
        let call = Expr::Call(f, args);
        if needs_unsafe {
            Expr::Unsafe(Box::new(call))
        } else {
            call
        }
    }

    /// A receiver type for a new method: a struct by value or a reference to one.
    fn receiver(&mut self) -> Option<(usize, Ty)> {
        if !self.has(Feature::Methods) || !self.c.flip() {
            return None;
        }
        let mut options = Vec::new();
        for s in 0..self.prog.structs.len() {
            if self.can_make(Ty::Struct(s)) {
                options.push((s, Ty::Struct(s)));
            }
            if self.has(Feature::Refs) && self.can_make(Ty::Ref(s)) {
                options.push((s, Ty::Ref(s)));
            }
        }
        if options.is_empty() {
            return None;
        }
        Some(self.pick_from(&options))
    }

    /// A small leaf expression of `ty` that needs no calls or field reads. Used for a local
    /// value whose only purpose is to give the escape-of-a-local mistake a site.
    fn simple_value(&mut self, ty: Ty) -> Option<Expr> {
        match ty {
            Ty::I64 => Some(Expr::Int(0)),
            Ty::Bool => Some(Expr::Bool(false)),
            Ty::Vector(n) => Some(Expr::Splat(Box::new(Expr::Int(0)), n)),
            Ty::Tensor(n) => Some(Expr::Fill(Box::new(Expr::Int(0)), n)),
            Ty::Option(_) => Some(Expr::None(ty.inner().expect("an Option"))),
            Ty::Ref(s) => {
                if let Some(v) = self.value_vars(ty).first().copied() {
                    Some(Expr::Var(v))
                } else {
                    let v = self.borrowable_vars(s).first().copied()?;
                    self.scope.vars[v].pinned = true;
                    Some(Expr::Borrow(v))
                }
            }
            Ty::MutRef(s) => {
                let v = self.mut_borrowable_vars(s).first().copied()?;
                self.scope.vars[v].pinned = true;
                self.scope.vars[v].mut_borrowed = true;
                Some(Expr::BorrowMut(v))
            }
            Ty::Ptr(s) => {
                if let Some(v) = self.value_vars(ty).first().copied() {
                    Some(Expr::Var(v))
                } else {
                    let v = self.ptr_from_vars(s).first().copied()?;
                    self.scope.vars[v].pinned = true;
                    self.scope.vars[v].mut_borrowed = true;
                    self.scope.group_mut.insert(v);
                    Some(Expr::PtrOf { var: v, s })
                }
            }
            Ty::Struct(s) => {
                let fields = self.prog.structs[s].fields.clone();
                let mut values = Vec::new();
                for f in fields {
                    values.push(self.simple_value(f)?);
                }
                Some(Expr::StructLit(s, values))
            }
        }
    }

    fn new_fn(&mut self, ret: Ty) -> usize {
        // The parameters are chosen in the caller's scope, so the caller can pass each one.
        let receiver = self.receiver();
        let mut params: Vec<Ty> = receiver.iter().map(|(_, ty)| *ty).collect();
        for _ in 0..self.c.pick(MAX_PARAMS + 1) {
            let ty = self.plain_ty();
            params.push(ty);
        }
        let mut refs = BTreeSet::new();
        self.refs_in(ret, &mut refs);
        let mut ptrs = BTreeSet::new();
        self.ptrs_in(ret, &mut ptrs);
        if self.has(Feature::RawPointers) {
            for s in ptrs {
                if !params.contains(&Ty::Ptr(s)) {
                    params.push(Ty::Ptr(s));
                }
            }
        }
        let ptr_ret = if self.has(Feature::RawPointers) {
            match ret {
                Ty::Struct(s) if self.contains_ref(ret) && self.can_make(Ty::Ptr(s)) => Some(s),
                _ => None,
            }
        } else {
            None
        };
        let ret_refs = refs.clone();
        if let Some(s) = ptr_ret {
            if !params.contains(&Ty::Ptr(s)) {
                params.push(Ty::Ptr(s));
            }
        } else {
            for s in refs {
                if !params.contains(&Ty::Ref(s)) {
                    params.push(Ty::Ref(s));
                }
            }
        }
        if ptr_ret.is_none() && self.has(Feature::BorrowClauses) && self.contains_ref(ret) {
            if let Some(t) = (0..self.prog.structs.len()).find(|t| {
                !ret_refs.contains(t)
                    && self.can_make(Ty::Ref(*t))
                    && !params.iter().any(|ty| matches!(ty, Ty::Ref(r) if *r == *t))
            }) {
                params.push(Ty::Ref(t));
            }
        }
        if self.has(Feature::MutRefs)
            && !params.iter().any(|t| matches!(t, Ty::MutRef(_)))
            && self.c.pick(3) == 0
        {
            let targets: Vec<usize> = (0..self.prog.structs.len())
                .filter(|s| {
                    !self.mut_borrowable_vars(*s).is_empty()
                        && !params.iter().any(|t| {
                            matches!(t, Ty::Ptr(r) | Ty::Struct(r) | Ty::Ref(r) | Ty::MutRef(r) if *r == *s)
                        })
                })
                .collect();
            if !targets.is_empty() {
                let s = self.pick_from(&targets);
                params.push(Ty::MutRef(s));
            }
        }
        let requires: Vec<usize> = params
            .iter()
            .enumerate()
            .filter(|(_, ty)| matches!(ty, Ty::Ptr(_)))
            .map(|(i, _)| i)
            .collect();

        let f = self.prog.funcs.len();
        self.prog.funcs.push(FnDef {
            params: params.clone(),
            ret,
            requires,
            body: Vec::new(),
            ret_value: Expr::Int(0),
            method_of: receiver.map(|(s, _)| s),
            not_reaches: Vec::new(),
            ret_from: Vec::new(),
            var_count: 0,
        });
        self.in_progress.push(true);
        let caller = std::mem::take(&mut self.scope);
        self.scope = FnScope {
            ret_ty: Some(ret),
            ..FnScope::default()
        };
        for ty in &params {
            let id = self.scope.vars.len();
            let borrows = if self.contains_ref(*ty) {
                [Origin::Param(id)].into()
            } else {
                Borrows::new()
            };
            self.new_var(*ty, false, borrows);
            if matches!(ty, Ty::Ptr(_)) {
                self.scope.vars[id].valid_ptr = true;
            }
        }
        let mut body = self.block(0);
        self.scope.no_local = true;
        let ret_value = self.with_limit(STORED_BOUND, |g| g.expr(ret, MAX_DEPTH));
        if let Ty::Ref(s) = ret {
            let has_local = body
                .iter()
                .any(|st| matches!(st, Stmt::Let { ty: Ty::Struct(t), .. } if *t == s));
            if !has_local {
                if let Some(value) = self.simple_value(Ty::Struct(s)) {
                    let var = self.new_var(Ty::Struct(s), false, Borrows::new());
                    body.push(Stmt::Let {
                        var,
                        ty: Ty::Struct(s),
                        mutable: false,
                        write_ty: true,
                        value,
                    });
                }
            }
        }
        let mut return_exprs = Vec::new();
        collect_return_exprs(&body, &mut return_exprs);
        let mut reached = self.borrows_of(&ret_value);
        for e in &return_exprs {
            reached.extend(self.borrows_of(e));
        }
        let not_reaches = self.borrow_clauses(&params, ret, &reached);
        let ret_from: Vec<usize> = (0..params.len())
            .filter(|p| reached.contains(&Origin::Param(*p)))
            .collect();
        let var_count = self.scope.vars.len();
        self.scope = caller;
        self.in_progress[f] = false;
        let def = &mut self.prog.funcs[f];
        def.body = body;
        def.ret_value = ret_value;
        def.not_reaches = not_reaches;
        def.ret_from = ret_from;
        def.var_count = var_count;
        f
    }

    /// The reference parameters that the result cannot point into. The generator adds the
    /// clause `ensures !reaches(return, *p)` for some of them.
    fn borrow_clauses(&mut self, params: &[Ty], ret: Ty, reached: &Borrows) -> Vec<usize> {
        if !self.has(Feature::BorrowClauses) || !self.contains_ref(ret) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (p, ty) in params.iter().enumerate() {
            if matches!(ty, Ty::Ref(_)) && !reached.contains(&Origin::Param(p)) && self.c.more(4) {
                out.push(p);
            }
        }
        out
    }
}

fn collect_return_exprs<'a>(block: &'a Block, out: &mut Vec<&'a Expr>) {
    for s in block {
        match s {
            Stmt::Return { value } => out.push(value),
            Stmt::If { then, els, .. } => {
                collect_return_exprs(then, out);
                collect_return_exprs(els, out);
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => collect_return_exprs(body, out),
            _ => {}
        }
    }
}

/// The integer square root of `n`, rounded down.
fn isqrt(n: u128) -> u128 {
    let mut r = (n as f64).sqrt() as u128;
    while r * r > n {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= n {
        r += 1;
    }
    r
}
