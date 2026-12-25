//! Writes a program of the model as Vx source.

use crate::ir::*;

/// Every `+`, `-` and `*` result is reduced by this, so no value overflows an `i64`.
pub const MODULUS: &str = "1000003i64";

pub fn print(p: &Program) -> String {
    let mut out = String::new();
    for (s, def) in p.structs.iter().enumerate() {
        out.push_str(&format!("struct S{s} {{\n"));
        for (i, ty) in def.fields.iter().enumerate() {
            out.push_str(&format!("    x{i}: {},\n", ty_name(*ty)));
        }
        out.push_str("}\n\n");
    }
    for s in 0..p.structs.len() {
        let methods: Vec<usize> = (0..p.funcs.len())
            .filter(|f| p.funcs[*f].method_of == Some(s))
            .collect();
        if methods.is_empty() {
            continue;
        }
        out.push_str(&format!("impl S{s} {{\n"));
        for (n, f) in methods.iter().enumerate() {
            if n > 0 {
                out.push('\n');
            }
            function(&mut out, p, *f, 1);
        }
        out.push_str("}\n\n");
    }
    out.push_str(&format!(
        "fn mix(h: i64, x: i64) -> i64 {{\n    return ((h * 31i64) + x) % {MODULUS};\n}}\n\n"
    ));
    for f in 0..p.funcs.len() {
        if p.funcs[f].method_of.is_none() {
            function(&mut out, p, f, 0);
            out.push('\n');
        }
    }
    let main = Printer {
        p,
        self_param: false,
    };
    out.push_str("fn main() -> i32 {\n    let mut h: i64 = 0i64;\n");
    main.block(&mut out, &p.main, 1);
    out.push_str("    print(h);\n    return 0i32;\n}\n");
    if out.contains("Option<") {
        out.insert_str(0, "import core::option;\n\n");
    }
    out
}

pub fn ty_name(ty: Ty) -> String {
    match ty {
        Ty::I64 => "i64".to_string(),
        Ty::Bool => "bool".to_string(),
        Ty::Struct(s) => format!("S{s}"),
        Ty::Ref(s) => format!("&S{s}"),
        Ty::MutRef(s) => format!("&mut S{s}"),
        Ty::Ptr(s) => format!("*mut S{s}"),
        Ty::Option(_) => format!("Option<{}>", ty_name(ty.inner().expect("an Option"))),
        Ty::Vector(n) => format!("<{n} x i64>"),
        Ty::Tensor(n) => format!("Tensor<i64, [{n}]>"),
    }
}

fn function(out: &mut String, p: &Program, f: usize, indent: usize) {
    let def = &p.funcs[f];
    let pr = Printer {
        p,
        self_param: def.method_of.is_some(),
    };
    let pad = "    ".repeat(indent);
    let params: Vec<String> = def
        .params
        .iter()
        .enumerate()
        .map(|(i, ty)| format!("{}: {}", pr.var(i), ty_name(*ty)))
        .collect();
    out.push_str(&format!(
        "{pad}fn fn{f}({}) -> {}",
        params.join(", "),
        ty_name(def.ret)
    ));
    if def.requires.is_empty() && def.not_reaches.is_empty() {
        out.push_str(" {\n");
    } else {
        for i in &def.requires {
            out.push_str(&format!("\n{pad}requires valid({}, 1i64)", pr.var(*i)));
        }
        for v in &def.not_reaches {
            out.push_str(&format!("\n{pad}ensures !reaches(return, *{})", pr.var(*v)));
        }
        out.push_str(&format!("\n{pad}{{\n"));
    }
    pr.block(out, &def.body, indent + 1);
    out.push_str(&format!(
        "{pad}    return {};\n{pad}}}\n",
        pr.expr(&def.ret_value)
    ));
}

struct Printer<'a> {
    p: &'a Program,
    /// Variable 0 is `self`.
    self_param: bool,
}

impl Printer<'_> {
    fn var(&self, v: usize) -> String {
        if self.self_param && v == 0 {
            "self".to_string()
        } else {
            format!("v{v}")
        }
    }

    fn block(&self, out: &mut String, stmts: &[Stmt], indent: usize) {
        for s in stmts {
            self.stmt(out, s, indent);
        }
    }

    fn stmt(&self, out: &mut String, s: &Stmt, indent: usize) {
        let pad = "    ".repeat(indent);
        match s {
            Stmt::Let {
                var,
                ty,
                mutable,
                write_ty,
                value,
            } => {
                let m = if *mutable { "mut " } else { "" };
                let t = if *write_ty {
                    format!(": {}", ty_name(*ty))
                } else {
                    String::new()
                };
                out.push_str(&format!(
                    "{pad}let {m}{}{t} = {};\n",
                    self.var(*var),
                    self.expr(value)
                ));
            }
            Stmt::Assign { var, value } => {
                out.push_str(&format!(
                    "{pad}{} = {};\n",
                    self.var(*var),
                    self.expr(value)
                ));
            }
            Stmt::If { cond, then, els } => {
                out.push_str(&format!("{pad}if {} {{\n", self.expr(cond)));
                self.block(out, then, indent + 1);
                out.push_str(&format!("{pad}}} else {{\n"));
                self.block(out, els, indent + 1);
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::SetLane { var, lane, value } => {
                out.push_str(&format!(
                    "{pad}{}[{lane}] = {};\n",
                    self.var(*var),
                    self.expr(value)
                ));
            }
            Stmt::Mix { value, ty } => {
                let v = match ty {
                    Ty::Bool => format!("(if {} {{ 1i64 }} else {{ 0i64 }})", self.expr(value)),
                    _ => self.expr(value),
                };
                out.push_str(&format!("{pad}h = mix(h, {v});\n"));
            }
            Stmt::While {
                counter,
                limit,
                body,
            } => {
                out.push_str(&format!(
                    "{pad}let mut {}: i64 = 0i64;\n",
                    self.var(*counter)
                ));
                out.push_str(&format!(
                    "{pad}while {} < {limit}i64 {{\n",
                    self.var(*counter)
                ));
                self.block(out, body, indent + 1);
                out.push_str(&format!(
                    "{pad}    {} = {} + 1i64;\n",
                    self.var(*counter),
                    self.var(*counter)
                ));
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::For { bind, lo, hi, body } => {
                out.push_str(&format!(
                    "{pad}for {} in {lo}i64..{hi}i64 {{\n",
                    self.var(*bind)
                ));
                self.block(out, body, indent + 1);
                out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::Break => out.push_str(&format!("{pad}break;\n")),
            Stmt::Return { value } => {
                out.push_str(&format!("{pad}return {};\n", self.expr(value)));
            }
        }
    }

    pub fn expr(&self, e: &Expr) -> String {
        match e {
            Expr::Int(n) if *n < 0 => format!("(-{}i64)", n.unsigned_abs()),
            Expr::Int(n) => format!("{n}i64"),
            Expr::Bool(b) => b.to_string(),
            Expr::Var(v) => self.var(*v),
            Expr::Borrow(v) => format!("&{}", self.var(*v)),
            Expr::BorrowMut(v) => format!("&mut {}", self.var(*v)),
            Expr::PtrOf { var, s } => {
                format!("(&mut {}) as *mut S{s}", self.var(*var))
            }
            Expr::Field(base, i) => format!("{}.x{i}", self.receiver(base)),
            Expr::Call(f, args) => {
                let printed: Vec<String> = args.iter().map(|a| self.expr(a)).collect();
                if self.p.funcs[*f].method_of.is_some() {
                    let receiver = self.receiver(&args[0]);
                    format!("{receiver}.fn{f}({})", printed[1..].join(", "))
                } else {
                    format!("fn{f}({})", printed.join(", "))
                }
            }
            Expr::StructLit(s, values) => {
                let fields: Vec<String> = values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| format!("x{i}: {}", self.expr(v)))
                    .collect();
                format!("S{s} {{ {} }}", fields.join(", "))
            }
            Expr::Arith(op, a, b) => {
                let op = match op {
                    ArithOp::Add => "+",
                    ArithOp::Sub => "-",
                    ArithOp::Mul => "*",
                };
                format!("(({} {op} {}) % {MODULUS})", self.expr(a), self.expr(b))
            }
            Expr::Compare(op, a, b) => {
                let op = match op {
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Eq => "==",
                    CmpOp::Ne => "!=",
                    CmpOp::Gt => ">",
                    CmpOp::Ge => ">=",
                };
                format!("({} {op} {})", self.expr(a), self.expr(b))
            }
            Expr::Logic(op, a, b) => {
                let op = match op {
                    LogicOp::And => "&&",
                    LogicOp::Or => "||",
                };
                format!("({} {op} {})", self.expr(a), self.expr(b))
            }
            Expr::Not(a) => format!("!({})", self.expr(a)),
            Expr::If(c, a, b) => format!(
                "(if {} {{ {} }} else {{ {} }})",
                self.expr(c),
                self.expr(a),
                self.expr(b)
            ),
            Expr::Some(v, inner) => {
                format!("{}::Some({})", ty_name(Ty::option(*inner)), self.expr(v))
            }
            Expr::None(inner) => format!("{}::None", ty_name(Ty::option(*inner))),
            Expr::Splat(v, _) => format!("splat({})", self.expr(v)),
            Expr::Fill(v, n) => format!("{}::fill({})", ty_name(Ty::Tensor(*n)), self.expr(v)),
            Expr::TensorLit(values) => {
                let v: Vec<String> = values.iter().map(|x| self.expr(x)).collect();
                format!("[{}]", v.join(", "))
            }
            Expr::Lane(base, lane) => format!("({}[{lane}] % {MODULUS})", self.receiver(base)),
            Expr::VArith(op, a, b) => {
                let op = match op {
                    ArithOp::Add => "+",
                    ArithOp::Sub => "-",
                    ArithOp::Mul => "*",
                };
                format!("({} {op} {})", self.expr(a), self.expr(b))
            }
            Expr::VDiv(a, k, ty) => {
                let k = self.expr(&Expr::Int(*k));
                let divisor = match ty {
                    Ty::Vector(_) => format!("splat({k})"),
                    _ => format!("{}::fill({k})", ty_name(*ty)),
                };
                format!("({} / {divisor})", self.expr(a))
            }
            Expr::Match {
                scrutinee,
                inner,
                bind,
                some,
                none,
            } => {
                let t = ty_name(Ty::option(*inner));
                format!(
                    "(match {} {{ {t}::Some({}) => {{ {} }} {t}::None => {{ {} }} }})",
                    self.receiver(scrutinee),
                    self.var(*bind),
                    self.expr(some),
                    self.expr(none)
                )
            }
            Expr::PtrRead(base) => format!("{}[0]", self.receiver(base)),
            Expr::Unsafe(inner) => format!("unsafe {{ {} }}", self.expr(inner)),
        }
    }

    /// An expression before `.field` or `.method(..)`. Anything but a name, a call or a field
    /// gets parentheses.
    fn receiver(&self, e: &Expr) -> String {
        match e {
            Expr::Var(_) | Expr::Call(..) | Expr::Field(..) => self.expr(e),
            _ => format!("({})", self.expr(e)),
        }
    }
}
