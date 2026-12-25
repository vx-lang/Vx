//! The generator's own small model of a program.
//!
//! It holds only what the generator writes, and it knows the type of every expression. Each
//! struct, function and variable is a number: `S0`, `fn3` and `v12` in the printed source.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ty {
    I64,
    Bool,
    /// The struct with this index.
    Struct(usize),
    /// A shared reference to the struct with this index: `&S2`.
    Ref(usize),
    /// A mutable reference to the struct with this index: `&mut S2`.
    MutRef(usize),
    /// A raw pointer to the struct with this index: `*mut S2`.
    Ptr(usize),
    /// `Option<T>` of a type that is not itself an `Option`.
    Option(OptionOf),
    /// A vector of `i64` with this many lanes: `<4 x i64>`. A vector is copied, not moved.
    Vector(u8),
    /// A one-dimensional tensor of `i64` with this many elements: `Tensor<i64, [3]>`. A tensor
    /// moves.
    Tensor(u8),
}

/// The type inside an `Option`. It is its own enum, so `Ty` stays `Copy` and has no
/// `Option<Option<..>>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OptionOf {
    I64,
    Bool,
    Struct(usize),
    Ref(usize),
}

impl Ty {
    /// `Option<inner>`. `inner` must not be an `Option`.
    pub fn option(inner: Ty) -> Ty {
        Ty::Option(match inner {
            Ty::I64 => OptionOf::I64,
            Ty::Bool => OptionOf::Bool,
            Ty::Struct(s) => OptionOf::Struct(s),
            Ty::Ref(s) => OptionOf::Ref(s),
            Ty::Option(_) | Ty::Vector(_) | Ty::Tensor(_) | Ty::MutRef(_) | Ty::Ptr(_) => {
                panic!("the model has no Option of an Option, a vector, a tensor, a mutable reference or a raw pointer")
            }
        })
    }

    /// The type inside an `Option`, or None for any other type.
    pub fn inner(self) -> Option<Ty> {
        match self {
            Ty::Option(i) => Some(match i {
                OptionOf::I64 => Ty::I64,
                OptionOf::Bool => Ty::Bool,
                OptionOf::Struct(s) => Ty::Struct(s),
                OptionOf::Ref(s) => Ty::Ref(s),
            }),
            _ => None,
        }
    }

    /// A value of this type is copied, not moved, when it is read.
    pub fn is_copy(self) -> bool {
        matches!(
            self,
            Ty::I64 | Ty::Bool | Ty::Ref(_) | Ty::Ptr(_) | Ty::Vector(_)
        )
    }

    /// The number of lanes of a vector, or of elements of a tensor.
    pub fn lanes(self) -> Option<u8> {
        match self {
            Ty::Vector(n) | Ty::Tensor(n) => Some(n),
            _ => None,
        }
    }

    /// The struct that this type names, if any: `S2`, `&S2`, `Option<S2>` and `Option<&S2>`.
    pub fn named_struct(self) -> Option<usize> {
        match self {
            Ty::Struct(s) | Ty::Ref(s) | Ty::MutRef(s) | Ty::Ptr(s) => Some(s),
            Ty::Option(_) => self.inner().and_then(Ty::named_struct),
            Ty::I64 | Ty::Bool | Ty::Vector(_) | Ty::Tensor(_) => None,
        }
    }

    /// This type with its struct index changed by `f`.
    pub fn map_struct(self, f: impl Fn(usize) -> usize) -> Ty {
        match self {
            Ty::Struct(s) => Ty::Struct(f(s)),
            Ty::Ref(s) => Ty::Ref(f(s)),
            Ty::MutRef(s) => Ty::MutRef(f(s)),
            Ty::Ptr(s) => Ty::Ptr(f(s)),
            Ty::Option(_) => Ty::option(self.inner().expect("an Option").map_struct(f)),
            Ty::I64 | Ty::Bool | Ty::Vector(_) | Ty::Tensor(_) => self,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StructDef {
    pub fields: Vec<Ty>,
}

#[derive(Clone, Debug)]
pub struct FnDef {
    /// The parameters are the variables `0..params.len()` of the function.
    pub params: Vec<Ty>,
    pub ret: Ty,
    /// Parameters that must hold a valid pointer for length 1: `requires valid(vP, 1i64)`.
    pub requires: Vec<usize>,
    pub body: Block,
    pub ret_value: Expr,
    /// When set, the function is a method of this struct, and parameter 0 is `self`. Its type
    /// is the struct (`self` by value) or a reference to it (`&self`).
    pub method_of: Option<usize>,
    /// Parameters `p` with the clause `ensures !reaches(return, *p)`. The generator adds one
    /// only when the result cannot point into `*p`.
    pub not_reaches: Vec<usize>,
    /// The parameters whose references the result may hold. A call's result then points only
    /// where the arguments of these parameters point.
    pub ret_from: Vec<usize>,
    /// The number of variables in the function, parameters included.
    pub var_count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub structs: Vec<StructDef>,
    pub funcs: Vec<FnDef>,
    /// The body of `main`. `main` also declares the hash `h`, and prints it at the end.
    pub main: Block,
    pub main_var_count: usize,
}

impl Program {
    /// Whether a value of `ty` has something to drop: a tensor, or a struct or an `Option` that
    /// holds one. Vx does not let such a field move out of a value with no name (E4013).
    pub fn needs_drop(&self, ty: Ty) -> bool {
        match ty {
            Ty::Tensor(_) => true,
            Ty::Struct(s) => self.structs[s].fields.iter().any(|f| self.needs_drop(*f)),
            Ty::Option(_) => self.needs_drop(ty.inner().expect("an Option")),
            Ty::I64 | Ty::Bool | Ty::Ref(_) | Ty::MutRef(_) | Ty::Ptr(_) | Ty::Vector(_) => false,
        }
    }
}

pub type Block = Vec<Stmt>;

#[derive(Clone, Debug)]
pub enum Stmt {
    Let {
        var: usize,
        ty: Ty,
        mutable: bool,
        /// False when the `let` has no written type.
        write_ty: bool,
        value: Expr,
    },
    Assign {
        var: usize,
        value: Expr,
    },
    If {
        cond: Expr,
        then: Block,
        els: Block,
    },
    /// `v[lane] = value;` on a `let mut` vector or tensor.
    SetLane {
        var: usize,
        lane: u8,
        value: Expr,
    },
    /// Only in `main`: `h = mix(h, value);`. A `bool` adds 1 or 0.
    Mix {
        value: Expr,
        ty: Ty,
    },
    /// `let mut v{counter}: i64 = 0i64; while v{counter} < {limit}i64 { body; ... }`.
    While {
        counter: usize,
        limit: i64,
        body: Block,
    },
    /// `for v{bind} in {lo}i64..{hi}i64 { body }`.
    For {
        bind: usize,
        lo: i64,
        hi: i64,
        body: Block,
    },
    /// `break;` in a loop.
    Break,
    /// `return value;` in a function other than `main`.
    Return {
        value: Expr,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Eq,
    Ne,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Or,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64),
    Bool(bool),
    Var(usize),
    /// `&v`: a shared reference to a struct variable.
    Borrow(usize),
    /// `&mut v`: a mutable reference to a mutable struct variable.
    BorrowMut(usize),
    /// `(&mut v) as *mut S1`: a raw pointer to a mutable struct variable.
    PtrOf {
        var: usize,
        s: usize,
    },
    /// A field of a struct value, or of the struct that a reference points to. The base is a
    /// variable, a call, a struct literal or another field. A field that is not copied (a
    /// struct or an `Option`) is read only from a call or a literal, which no variable owns.
    Field(Box<Expr>, usize),
    /// A call. For a method, argument 0 is the receiver, and the printer writes
    /// `receiver.fnN(..)`.
    Call(usize, Vec<Expr>),
    StructLit(usize, Vec<Expr>),
    /// The printer reduces the result: `((a op b) % 1000003i64)`. So no value overflows.
    Arith(ArithOp, Box<Expr>, Box<Expr>),
    Compare(CmpOp, Box<Expr>, Box<Expr>),
    Logic(LogicOp, Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `Option<T>::Some(value)`, with `T` the given type.
    Some(Box<Expr>, Ty),
    /// `Option<T>::None`, with `T` the given type.
    None(Ty),
    /// `match scrutinee { Option<T>::Some(v) => { some } Option<T>::None => { none } }`. The
    /// variable `bind` holds the value inside, and is in scope only in `some`.
    Match {
        scrutinee: Box<Expr>,
        inner: Ty,
        bind: usize,
        some: Box<Expr>,
        none: Box<Expr>,
    },
    /// `splat(value)`: a vector with this many lanes, each one `value`.
    Splat(Box<Expr>, u8),
    /// `Tensor<i64, [n]>::fill(value)`.
    Fill(Box<Expr>, u8),
    /// `[a, b, c]`: a tensor literal.
    TensorLit(Vec<Expr>),
    /// `(base[lane] % 1000003i64)`: one lane of a vector or one element of a tensor, reduced so
    /// that it stays in the range of the other `i64` values.
    Lane(Box<Expr>, u8),
    /// `+`, `-` or `*` on two vectors or two tensors, lane by lane. Not reduced: the generator
    /// keeps a bound for each value instead.
    VArith(ArithOp, Box<Expr>, Box<Expr>),
    /// `a / splat(k)` or `a / Tensor<i64, [n]>::fill(k)`, of the given type. `k` is not 0 and
    /// not -1, so the division never stops the program.
    VDiv(Box<Expr>, i64, Ty),
    /// `p[0]`: a read through a raw pointer. Only valid inside `unsafe`.
    PtrRead(Box<Expr>),
    /// `unsafe { expr }`.
    Unsafe(Box<Expr>),
}

impl Expr {
    /// Whether the expression has a type of its own, so that a `let` of it needs no written
    /// type. `splat(x)` takes its vector type from where it is used.
    pub fn has_own_type(&self) -> bool {
        match self {
            Expr::Splat(..) => false,
            Expr::VArith(_, a, b) => a.has_own_type() || b.has_own_type(),
            Expr::VDiv(a, ..) => a.has_own_type(),
            Expr::If(_, a, b)
            | Expr::Match {
                some: a, none: b, ..
            } => a.has_own_type() && b.has_own_type(),
            Expr::Unsafe(inner) | Expr::PtrRead(inner) => inner.has_own_type(),
            _ => true,
        }
    }
}
