#!/usr/bin/env python3
"""A differential fuzzer for the borrow checkers of Rust and Vx.

The script writes one small random program twice, once in Rust and once in Vx. It checks
both files with their compilers and compares the results. A difference means that one
compiler accepts a program and the other refuses it, or that the two refuse it for
different rules.

From the root of the repository:

    source config.local                                  # puts rustc on PATH
    python3 scripts/tools/borrow_check_vs_rust/fuzz.py --seed 1 --count 500
    python3 scripts/tools/borrow_check_vs_rust/fuzz.py --seeds 1,2,3,4 --count 600
    python3 scripts/tools/borrow_check_vs_rust/fuzz.py --show --seed 1 --index 7

The first run makes, checks and reduces 500 programs. The last one prints program 7 of seed 1.

Options:
    --jobs N            run at most N compiler jobs at once (default: the cores less two)
    --vxc PATH          the vxc to test (default: target/debug/vxc)
    --out DIR           where to write what a run finds (default: target/borrow_fuzz/)
    --per-kind N        reduce at most N programs of each group of codes (by default 12 for
                        vx-accepts-rust-refuses, 6 for vx-refuses-rust-accepts, fewer for
                        the others)
    --rust-two-lifetimes
                        give the Rust struct R2 one lifetime for each of its two reference
                        fields, and add the helper `put2`. Vx is stricter than Rust on
                        purpose in both cases, so this finds the known differences.

The classes of a result:
    agree                     both accept, or both refuse with codes that the map pairs
    vx-accepts-rust-refuses   a possible hole in the Vx borrow checker
    vx-refuses-rust-accepts   Vx is stricter than Rust
    codes-differ              both refuse, but no Rust code maps to a Vx code
    invalid                   a compiler gave an error that is not about borrows (a bug of
                              this generator)
    crash                     a compiler crashed or reported an internal error
"""
import argparse
import collections
import concurrent.futures
import copy
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DEFAULT_VXC = os.path.join(REPO, "target", "debug", "vxc")
DEFAULT_OUT = os.path.join(REPO, "target", "borrow_fuzz")

# Rust code -> the Vx codes for the same rule. check_pairs.py keeps the one copy.
sys.path.insert(0, HERE)
from check_pairs import CODE_MAP  # noqa: E402

# Codes that name one conflict in two ways, which the map does not join yet. Add a pair here
# while you decide whether the map should join them. Today the map joins all that are known.
NAMING_GAPS = {}

# Rust codes for borrow rules that are not in the map. A program that gets one of them is
# still about borrows, so it is not a bug of the generator.
OTHER_RUST_BORROW_CODES = {"E0716", "E0713", "E0712", "E0501", "E0500", "E0524", "E0508",
                           "E0509"}

# ---------------------------------------------------------------------------------------
# The types that the generator knows.

I, RI, MI = "i64", "&i64", "&mut i64"
S, RS, MS = "S", "&S", "&mut S"
V, RV, MV = "Vec<i64>", "&Vec<i64>", "&mut Vec<i64>"
W = "Vec<&i64>"
R, R2, M = "R", "R2", "M"

# The first letters of the name of a variable of each type.
PREFIX = {I: "x", RI: "r", MI: "m", S: "s", RS: "rs", MS: "ms", V: "v", RV: "rv", MV: "mv",
          W: "w", R: "q", R2: "d", M: "t"}
# How often `let` makes a variable of each type.
LET_WEIGHTS = {I: 3, RI: 3, MI: 2, S: 2, RS: 1, MS: 1, V: 1.2, RV: 0.6, MV: 0.6, W: 1.5,
               R: 1.5, R2: 0.8, M: 1}

# The struct declarations, as (Vx text, Rust text).
STRUCTS = {
    "S": ("struct S {\n  a : i64,\n  b : i64,\n}",
          "struct S {\n    a: i64,\n    b: i64,\n}"),
    "R": ("struct R {\n  p : &i64,\n  n : i64,\n}",
          "struct R<'a> {\n    p: &'a i64,\n    n: i64,\n}"),
    "R2": ("struct R2 {\n  p : &i64,\n  q : &i64,\n}",
           "struct R2<'a> {\n    p: &'a i64,\n    q: &'a i64,\n}"),
    "M": ("struct M {\n  m : &mut i64,\n}",
          "struct M<'a> {\n    m: &'a mut i64,\n}"),
}
R2_TWO_LIFETIMES = "struct R2<'a, 'b> {\n    p: &'a i64,\n    q: &'b i64,\n}"

# The helper functions, as (Vx text, Rust text, what they need). Each Rust signature ties
# the result only to the parameters that the body can return or store.
HELPERS = {
    "id": ("fn id(a : &i64) -> &i64 {\n  return a;\n}",
           "fn id<'a>(a: &'a i64) -> &'a i64 {\n    return a;\n}", ()),
    "first": ("fn first(a : &i64, b : &i64) -> &i64 {\n  return a;\n}",
              "fn first<'a, 'b>(a: &'a i64, b: &'b i64) -> &'a i64 {\n    return a;\n}", ()),
    "pick": ("fn pick(c : bool, a : &i64, b : &i64) -> &i64 {\n  if c {\n    return a;\n  }\n"
             "  return b;\n}",
             "fn pick<'a>(c: bool, a: &'a i64, b: &'a i64) -> &'a i64 {\n    if c {\n"
             "        return a;\n    }\n    return b;\n}", ()),
    "id_mut": ("fn id_mut(a : &mut i64) -> &mut i64 {\n  return a;\n}",
               "fn id_mut<'a>(a: &'a mut i64) -> &'a mut i64 {\n    return a;\n}", ()),
    "field_a": ("fn field_a(s : &S) -> &i64 {\n  return &s.a;\n}",
                "fn field_a<'a>(s: &'a S) -> &'a i64 {\n    return &s.a;\n}", ("S",)),
    "field_b_mut": ("fn field_b_mut(s : &mut S) -> &mut i64 {\n  return &mut s.b;\n}",
                    "fn field_b_mut<'a>(s: &'a mut S) -> &'a mut i64 {\n"
                    "    return &mut s.b;\n}", ("S",)),
    "keep": ("fn keep(out : &mut Vec<&i64>, x : &i64) -> void {\n  out.push(x);\n}",
             "fn keep<'a>(out: &mut Vec<&'a i64>, x: &'a i64) {\n    out.push(x);\n}",
             ("vec",)),
    "bump": ("fn bump(m : &mut i64) -> void {\n  *m = *m + 1i64;\n}",
             "fn bump(m: &mut i64) {\n    *m = *m + 1i64;\n}", ()),
    "sum": ("fn sum(a : &i64, b : &i64) -> i64 {\n  return *a + *b;\n}",
            "fn sum(a: &i64, b: &i64) -> i64 {\n    return *a + *b;\n}", ()),
    "take": ("fn take(s : S) -> i64 {\n  return s.a;\n}",
             "fn take(s: S) -> i64 {\n    return s.a;\n}", ("S",)),
    "make_r": ("fn make_r(x : &i64) -> R {\n  return R { p : x, n : 0i64 };\n}",
               "fn make_r<'a>(x: &'a i64) -> R<'a> {\n    return R { p: x, n: 0i64 };\n}",
               ("R",)),
    "get_p": ("fn get_p(q : &R) -> &i64 {\n  return q.p;\n}",
              "fn get_p<'a>(q: &R<'a>) -> &'a i64 {\n    return q.p;\n}", ("R",)),
    "make_r2": ("fn make_r2(x : &i64, y : &i64) -> R2 {\n  return R2 { p : x, q : y };\n}",
                "fn make_r2<'a>(x: &'a i64, y: &'a i64) -> R2<'a> {\n"
                "    return R2 { p: x, q: y };\n}", ("R2",)),
    "get_m": ("fn get_m(t : &mut M) -> &mut i64 {\n  return t.m;\n}",
              "fn get_m<'a, 'b>(t: &'a mut M<'b>) -> &'a mut i64 {\n    return t.m;\n}",
              ("M",)),
    "set_ref": ("fn set_ref(slot : &mut &i64, x : &i64) -> void {\n  *slot = x;\n}",
                "fn set_ref<'a>(slot: &mut &'a i64, x: &'a i64) {\n    *slot = x;\n}", ()),
    "first_elem": ("fn first_elem(v : &Vec<i64>) -> &i64 {\n  return v.get_ref(0);\n}",
                   "fn first_elem<'a>(v: &'a Vec<i64>) -> &'a i64 {\n    return &v[0];\n}",
                   ("vec",)),
    "put2": ("fn put2(a : &mut Vec<&i64>, b : &mut Vec<&i64>, x : &i64) -> void {\n"
             "  a.push(x);\n  b.len();\n}",
             "fn put2<'a>(a: &mut Vec<&'a i64>, b: &mut Vec<&'a i64>, x: &'a i64) {\n"
             "    a.push(x);\n    let _ = b.len();\n}", ("vec",)),
}
# Methods. A call of a method goes through the typed check of Vx, not the syntax pass.
METHODS = {
    "S": ("impl S {\n  fn a_ref(self : &Self) -> &i64 {\n    return &self.a;\n  }\n\n"
          "  fn b_mut(self : &mut Self) -> &mut i64 {\n    return &mut self.b;\n  }\n}",
          "impl S {\n    fn a_ref(&self) -> &i64 {\n        return &self.a;\n    }\n\n"
          "    fn b_mut(&mut self) -> &mut i64 {\n        return &mut self.b;\n    }\n}"),
    "R": ("impl R {\n  fn set(self : &mut Self, x : &i64) -> void {\n    self.p = x;\n  }\n}",
          "impl<'a> R<'a> {\n    fn set(&mut self, x: &'a i64) {\n        self.p = x;\n"
          "    }\n}"),
}
PUT2_TWO_LIFETIMES = ("fn put2<'a, 'b>(a: &mut Vec<&'a i64>, b: &mut Vec<&'b i64>, x: &'a i64) {\n"
                      "    a.push(x);\n    let _ = b.len();\n}")
R2_HELPER_TWO_LIFETIMES = ("fn make_r2<'a, 'b>(x: &'a i64, y: &'b i64) -> R2<'a, 'b> {\n"
                           "    return R2 { p: x, q: y };\n}")


class E:
    """One expression, written in both languages, and the declarations it needs."""
    __slots__ = ("vx", "rs", "needs")

    def __init__(self, vx, rs=None, needs=()):
        self.vx = vx
        self.rs = vx if rs is None else rs
        self.needs = frozenset(needs)


def mk(vx_fmt, rs_fmt, subs=(), needs=()):
    """Build an expression from two format strings and the expressions that fill them."""
    all_needs = set(needs)
    for s in subs:
        all_needs |= s.needs
    return E(vx_fmt.format(*[s.vx for s in subs]), rs_fmt.format(*[s.rs for s in subs]),
             all_needs)


# ---------------------------------------------------------------------------------------
# Statements. A program is a list of statements, and some statements hold more of them.

class Simple:
    def __init__(self, vx, rs, needs):
        self.vx, self.rs, self.needs = vx, rs, frozenset(needs)


class If:
    def __init__(self, cond, then, els):
        self.cond, self.then, self.els = cond, then, els


class While:
    def __init__(self, counter, body):
        self.counter, self.body = counter, body


class Block:
    """`if true { .. }`: an inner block. Vx has no bare `{ .. }` statement."""
    def __init__(self, body):
        self.body = body


def simple(e_vx, e_rs, exprs=(), needs=()):
    n = set(needs)
    for e in exprs:
        n |= e.needs
    return Simple(e_vx, e_rs, n)


def bodies(st):
    """The lists of statements inside a statement."""
    if isinstance(st, If):
        return [st.then] + ([st.els] if st.els is not None else [])
    if isinstance(st, (While, Block)):
        return [st.body]
    return []


def all_needs(stmts):
    out = set()
    for st in stmts:
        if isinstance(st, Simple):
            out |= st.needs
        elif isinstance(st, If):
            out |= st.cond.needs
        for b in bodies(st):
            out |= all_needs(b)
    return out


def count_stmts(stmts):
    return sum(1 + sum(count_stmts(b) for b in bodies(st)) for st in stmts)


def render_stmts(stmts, lang, depth):
    pad = ("  " if lang == "vx" else "    ") * depth
    out = []
    for st in stmts:
        if isinstance(st, Simple):
            out.append(pad + (st.vx if lang == "vx" else st.rs))
        elif isinstance(st, If):
            out.append(f"{pad}if {st.cond.vx if lang == 'vx' else st.cond.rs} {{")
            out += render_stmts(st.then, lang, depth + 1)
            if st.els is not None:
                out.append(pad + "} else {")
                out += render_stmts(st.els, lang, depth + 1)
            out.append(pad + "}")
        elif isinstance(st, While):
            c = st.counter
            inner = pad + ("  " if lang == "vx" else "    ")
            out.append(f"{pad}let mut {c} = 0i64;")
            out.append(f"{pad}while {c} < 2i64 {{")
            out += render_stmts(st.body, lang, depth + 1)
            out.append(f"{inner}{c} = {c} + 1i64;")
            out.append(pad + "}")
        elif isinstance(st, Block):
            out.append(pad + "if true {")
            out += render_stmts(st.body, lang, depth + 1)
            out.append(pad + "}")
    return out


class Prog:
    def __init__(self, body, two_lifetimes=False):
        self.body = body
        self.two_lifetimes = two_lifetimes

    def render(self, lang):
        needs = all_needs(self.body)
        changed = True
        while changed:  # A helper can need a struct, or the Vec import.
            changed = False
            for n in list(needs):
                deps = HELPERS[n][2] if n in HELPERS else ()
                if n.startswith("method_"):
                    deps = (n[len("method_"):],)
                if deps:
                    for d in deps:
                        if d not in needs:
                            needs.add(d)
                            changed = True
        parts = []
        if lang == "vx" and "vec" in needs:
            parts.append("import std::vec;")
        for name in ("S", "R", "R2", "M"):
            if name in needs:
                text = STRUCTS[name][0 if lang == "vx" else 1]
                if name == "R2" and lang == "rs" and self.two_lifetimes:
                    text = R2_TWO_LIFETIMES
                parts.append(text)
        for name in ("S", "R"):
            if "method_" + name in needs:
                parts.append(METHODS[name][0 if lang == "vx" else 1])
        for name in HELPERS:
            if name in needs:
                text = HELPERS[name][0 if lang == "vx" else 1]
                if name == "make_r2" and lang == "rs" and self.two_lifetimes:
                    text = R2_HELPER_TWO_LIFETIMES
                if name == "put2" and lang == "rs" and self.two_lifetimes:
                    text = PUT2_TWO_LIFETIMES
                parts.append(text)
        lines = render_stmts(self.body, lang, 1)
        if lang == "vx":
            main = "fn main() -> i32 {\n" + "".join(l + "\n" for l in lines) + "  return 0;\n}"
        else:
            main = "fn main() {\n" + "".join(l + "\n" for l in lines) + "}"
        parts.append(main)
        return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# The generator.

class Var:
    def __init__(self, name, ty):
        self.name, self.ty = name, ty
        self.moved = False


class Gen:
    def __init__(self, rng, two_lifetimes=False):
        self.rng = rng
        self.two_lifetimes = two_lifetimes
        self.scopes = [[]]
        self.n = 0

    # Variables ---------------------------------------------------------------------------
    def fresh(self, prefix):
        self.n += 1
        return f"{prefix}{self.n}"

    def live(self, types):
        """The variables of these types in scope. A moved one is left out, except rarely."""
        use_moved = self.rng.random() < 0.04
        return [v for sc in self.scopes for v in sc
                if v.ty in types and (use_moved or not v.moved)]

    def var(self, types):
        vs = self.live(types)
        return self.rng.choice(vs) if vs else None

    def choose(self, options):
        """Try the options in a random order by weight. Return the first that works."""
        opts = [(w, f) for w, f in options if w > 0]
        while opts:
            total = sum(w for w, _ in opts)
            x = self.rng.uniform(0, total)
            i = 0
            for i, (w, _) in enumerate(opts):
                x -= w
                if x <= 0:
                    break
            r = opts[i][1]()
            if r is not None:
                return r
            opts.pop(i)
        return None

    # Places of type i64 ------------------------------------------------------------------
    def int_places(self, writable):
        out = []
        for v in self.live({I}):
            out.append(v.name)
        for v in self.live({S, MS}):
            out += [f"{v.name}.a", f"{v.name}.b"]
        for v in self.live({R}):
            out.append(f"{v.name}.n")
        for v in self.live({MI}):
            out.append(f"*{v.name}")
        for v in self.live({M}):
            out.append(f"*{v.name}.m")
        if not writable:
            for v in self.live({RS}):
                out += [f"{v.name}.a", f"{v.name}.b"]
            for v in self.live({RI}):
                out.append(f"*{v.name}")
            for v in self.live({R}):
                out.append(f"*{v.name}.p")
            for v in self.live({R2}):
                out += [f"*{v.name}.p", f"*{v.name}.q"]
        return out

    def place(self, writable):
        ps = self.int_places(writable)
        return E(self.rng.choice(ps)) if ps else None

    # Expressions of type i64 -------------------------------------------------------------
    def int_expr(self, depth, cond=False):
        g = self
        return self.choose([
            (2, lambda: E(f"{g.rng.randint(0, 9)}i64")),
            (6, lambda: g.place(False)),
            (1, lambda: g.len_read()),
            (1, lambda: g.elem_read()),
            (1 if depth > 0 else 0, lambda: g.deref_call(depth)),
            (1 if depth > 0 else 0,
             lambda: g.call("sum", [g.ref_expr(depth - 1), g.ref_expr(depth - 1)])),
            (0.6 if depth > 0 and not cond else 0, lambda: g.take(depth)),
            (1 if depth > 0 else 0, lambda: g.add(depth)),
        ])

    def len_read(self):
        v = self.var({V, RV, MV, W})
        # Rust reads `a as i64 < b` as the start of generic arguments, so add parentheses.
        return E(f"({v.name}.len() as i64)") if v else None

    def elem_read(self):
        v = self.var({V, RV, MV, W})
        if not v:
            return None
        if v.ty == W:
            return E(f"**{v.name}.get_ref(0)", f"*{v.name}[0]", {"vec"})
        return E(f"*{v.name}.get_ref(0)", f"{v.name}[0]", {"vec"})

    def deref_call(self, depth):
        r = self.ref_call(depth)
        return mk("*{}", "*{}", [r]) if r else None

    def add(self, depth):
        a, b = self.int_expr(depth - 1), self.int_expr(depth - 1)
        return mk("{} + {}", "{} + {}", [a, b]) if a and b else None

    def take(self, depth):
        s = self.owned_s(depth - 1, allow_move=True)
        return mk("take({})", "take({})", [s], {"take"}) if s else None

    def call(self, name, args):
        if any(a is None for a in args):
            return None
        holes = ", ".join("{}" for _ in args)
        return mk(f"{name}({holes})", f"{name}({holes})", args, {name})

    def cond(self, depth):
        a = self.int_expr(depth, cond=True)
        if not a:
            return None
        op = self.rng.choice([">", "<", "=="])
        return mk("{} " + op + " {}", "{} " + op + " {}", [a, E(f"{self.rng.randint(0, 5)}i64")])

    # Expressions of type &i64 ------------------------------------------------------------
    def ref_expr(self, depth):
        g = self
        return self.choose([
            (5, lambda: g.borrow_place(False)),
            (2, lambda: g.copy_var({RI})),
            (3 if g.two_lifetimes else 1, lambda: g.ref_field()),
            (1, lambda: g.elem_ref()),
            (1.5 if depth > 0 else 0, lambda: g.ref_call(depth)),
            (0.8, lambda: g.method_a_ref()),
        ])

    def borrow_place(self, mutable):
        p = self.place(mutable)
        if not p:
            return None
        return mk("&mut {}", "&mut {}", [p]) if mutable else mk("&{}", "&{}", [p])

    def copy_var(self, types):
        v = self.var(types)
        return E(v.name) if v else None

    def ref_field(self):
        v = self.var({R, R2})
        if not v:
            return None
        f = "p" if v.ty == R else self.rng.choice("pq")
        return E(f"{v.name}.{f}")

    def elem_ref(self):
        v = self.var({V, RV, MV, W})
        if not v:
            return None
        if v.ty == W:
            return E(f"*{v.name}.get_ref(0)", f"{v.name}[0]", {"vec"})
        return E(f"{v.name}.get_ref(0)", f"&{v.name}[0]", {"vec"})

    def ref_call(self, depth):
        g, d = self, depth - 1
        return self.choose([
            (2, lambda: g.call("id", [g.ref_expr(d)])),
            (2, lambda: g.call("first", [g.ref_expr(d), g.ref_expr(d)])),
            (2, lambda: g.call("pick", [g.cond(0), g.ref_expr(d), g.ref_expr(d)])),
            (1, lambda: g.call("field_a", [g.s_ref(d)])),
            (1, lambda: g.r_ref("get_p")),
            (1, lambda: g.call("first_elem", [g.v_ref(d)])),
        ])

    def method_a_ref(self):
        v = self.var({S, RS, MS})
        return E(f"{v.name}.a_ref()", f"{v.name}.a_ref()", {"method_S"}) if v else None

    def method_b_mut(self):
        v = self.var({S, MS})
        return E(f"{v.name}.b_mut()", f"{v.name}.b_mut()", {"method_S"}) if v else None

    def r_ref(self, helper):
        v = self.var({R})
        return self.call(helper, [E(f"&{v.name}")]) if v else None

    # Expressions of type &mut i64 --------------------------------------------------------
    def mut_ref_expr(self, depth, allow_move=False):
        g, d = self, depth - 1
        return self.choose([
            (5, lambda: g.borrow_place(True)),
            (1 if allow_move else 0, lambda: g.move_var({MI})),
            (1, lambda: g.copy_var({MI}) if not allow_move else None),
            (1 if depth > 0 else 0, lambda: g.call("id_mut", [g.mut_ref_expr(d)])),
            (1 if depth > 0 else 0, lambda: g.call("field_b_mut", [g.s_mut(d)])),
            (0.7 if depth > 0 else 0, lambda: g.m_mut("get_m")),
            (1, lambda: g.method_b_mut()),
        ])

    def m_mut(self, helper):
        v = self.var({M})
        return self.call(helper, [E(f"&mut {v.name}")]) if v else None

    def move_var(self, types):
        v = self.var(types)
        if not v:
            return None
        v.moved = True
        return E(v.name)

    # References to structs and vectors ---------------------------------------------------
    def s_ref(self, depth):
        g = self
        return self.choose([
            (3, lambda: g.amp_var({S}, "&")),
            (1, lambda: g.copy_var({RS})),
            (1, lambda: g.amp_var({MS}, "&*")),
        ])

    def s_mut(self, depth, allow_move=False):
        g = self
        return self.choose([
            (3, lambda: g.amp_var({S}, "&mut ")),
            (1, lambda: g.amp_var({MS}, "&mut *")),
            (1 if allow_move else 0, lambda: g.move_var({MS})),
        ])

    def v_ref(self, depth):
        g = self
        return self.choose([
            (3, lambda: g.amp_var({V}, "&")),
            (1, lambda: g.copy_var({RV})),
            (1, lambda: g.amp_var({MV}, "&*")),
        ])

    def v_mut(self, depth, allow_move=False):
        g = self
        return self.choose([
            (3, lambda: g.amp_var({V}, "&mut ")),
            (1, lambda: g.amp_var({MV}, "&mut *")),
            (1 if allow_move else 0, lambda: g.move_var({MV})),
        ])

    def amp_var(self, types, op):
        v = self.var(types)
        return E(f"{op}{v.name}") if v else None

    # Owned values ------------------------------------------------------------------------
    def owned_s(self, depth, allow_move):
        g = self
        return self.choose([
            (2, lambda: g.new_s(depth)),
            (2 if allow_move else 0, lambda: g.move_var({S})),
        ])

    def new_s(self, depth):
        a, b = self.int_expr(max(depth - 1, 0)), self.int_expr(max(depth - 1, 0))
        if not (a and b):
            return None
        return mk("S {{ a : {}, b : {} }}", "S {{ a: {}, b: {} }}", [a, b], {"S"})

    def new_r(self, depth):
        p, n = self.ref_expr(depth), self.int_expr(0)
        if not (p and n):
            return None
        return mk("R {{ p : {}, n : {} }}", "R {{ p: {}, n: {} }}", [p, n], {"R"})

    def new_r2(self, depth):
        p, q = self.ref_expr(depth), self.ref_expr(depth)
        if not (p and q):
            return None
        return mk("R2 {{ p : {}, q : {} }}", "R2 {{ p: {}, q: {} }}", [p, q], {"R2"})

    def new_m(self, depth):
        m = self.mut_ref_expr(depth, allow_move=True)
        return mk("M {{ m : {} }}", "M {{ m: {} }}", [m], {"M"}) if m else None

    def expr_of(self, ty, depth):
        """An expression of type `ty` for `let`. It may move a variable."""
        g = self
        if ty == I:
            return self.int_expr(depth)
        if ty == RI:
            return self.ref_expr(depth)
        if ty == MI:
            return self.mut_ref_expr(depth, allow_move=True)
        if ty == S:
            return self.owned_s(depth, allow_move=True)
        if ty == RS:
            return self.s_ref(depth)
        if ty == MS:
            return self.s_mut(depth, allow_move=True)
        if ty == V:
            return self.choose([(2, lambda: E("Vec<i64>::new()", "Vec::<i64>::new()", {"vec"})),
                                (1, lambda: g.move_var({V}))])
        if ty == RV:
            return self.v_ref(depth)
        if ty == MV:
            return self.v_mut(depth, allow_move=True)
        if ty == W:
            return self.choose([(2, lambda: E("Vec<&i64>::new()", "Vec::<&i64>::new()", {"vec"})),
                                (1, lambda: g.move_var({W}))])
        if ty == R:
            return self.choose([(2, lambda: g.new_r(depth)),
                                (1, lambda: g.call("make_r", [g.ref_expr(depth)])),
                                (1, lambda: g.move_var({R}))])
        if ty == R2:
            return self.choose([(2, lambda: g.new_r2(depth)),
                                (1, lambda: g.call("make_r2", [g.ref_expr(depth),
                                                               g.ref_expr(depth)])),
                                (1, lambda: g.move_var({R2}))])
        if ty == M:
            return self.choose([(2, lambda: g.new_m(depth)), (1, lambda: g.move_var({M}))])
        raise AssertionError(ty)

    # Statements --------------------------------------------------------------------------
    def stmt(self, depth):
        g = self
        nested = depth < 2
        return self.choose([
            (7, g.st_let),
            (3, g.st_assign_int),
            (2.5, g.st_reassign_ref),
            (0.8, g.st_reassign_owned),
            (2, g.st_push),
            (2, g.st_call),
            (1.5, g.st_print),
            (1.5 if nested else 0, lambda: g.st_if(depth)),
            (1 if nested else 0, lambda: g.st_while(depth)),
            (1 if nested else 0, lambda: g.st_block(depth)),
            (0.15, g.st_write_through_shared),
        ])

    def st_let(self):
        types = list(LET_WEIGHTS)
        weights = [LET_WEIGHTS[t] * (3 if t in (R2, W) and self.two_lifetimes else 1)
                   for t in types]
        ty = self.rng.choices(types, weights)[0]
        e = self.expr_of(ty, 2)
        if not e:
            return None
        name = self.fresh(PREFIX[ty])
        self.scopes[-1].append(Var(name, ty))
        return simple(f"let mut {name} = {e.vx};", f"let mut {name} = {e.rs};", [e])

    def st_assign_int(self):
        p, e = self.place(True), self.int_expr(2)
        if not (p and e):
            return None
        return simple(f"{p.vx} = {e.vx};", f"{p.rs} = {e.rs};", [e])

    def st_reassign_ref(self):
        g = self
        v = self.var({RI, MI, RS, MS, RV, MV, R, R2, M})
        if not v:
            return None
        if v.ty == RI:
            lhs, e = v.name, self.ref_expr(2)
        elif v.ty == MI:
            lhs, e = v.name, self.mut_ref_expr(2)
        elif v.ty == RS:
            lhs, e = v.name, self.s_ref(1)
        elif v.ty == MS:
            lhs, e = v.name, self.s_mut(1)
        elif v.ty == RV:
            lhs, e = v.name, self.v_ref(1)
        elif v.ty == MV:
            lhs, e = v.name, self.v_mut(1)
        elif v.ty == R:
            lhs, e = f"{v.name}.p", self.ref_expr(2)
        elif v.ty == R2:
            lhs, e = f"{v.name}.{g.rng.choice('pq')}", self.ref_expr(2)
        else:
            lhs, e = f"{v.name}.m", self.mut_ref_expr(1)
        if not e:
            return None
        return simple(f"{lhs} = {e.vx};", f"{lhs} = {e.rs};", [e])

    def st_reassign_owned(self):
        # This may give a new value to a moved variable, so look at moved ones too.
        vs = [v for sc in self.scopes for v in sc if v.ty in (S, V, R)]
        if not vs:
            return None
        v = self.rng.choice(vs)
        if v.ty == S:
            e = self.new_s(1)
        elif v.ty == V:
            e = E("Vec<i64>::new()", "Vec::<i64>::new()", {"vec"})
        else:
            e = self.new_r(1)
        if not e:
            return None
        v.moved = False
        return simple(f"{v.name} = {e.vx};", f"{v.name} = {e.rs};", [e])

    def st_push(self):
        g = self
        v = self.var({V, MV, W})
        if not v:
            return None
        if v.ty in (V, MV):
            e = self.int_expr(2)
            if not e:
                return None
            return simple(f"{v.name}.push({e.vx});", f"{v.name}.push({e.rs});", [e])
        e = self.ref_expr(2)
        if not e:
            return None
        form = self.rng.random()
        if form < 0.5:
            return simple(f"{v.name}.push({e.vx});", f"{v.name}.push({e.rs});", [e])
        if form < 0.6 or not self.two_lifetimes:
            return simple(f"keep(&mut {v.name}, {e.vx});", f"keep(&mut {v.name}, {e.rs});",
                          [e], {"keep"})
        others = [o for o in self.live({W}) if o is not v]
        if not others:
            return None
        o = self.rng.choice(others)
        return simple(f"put2(&mut {v.name}, &mut {o.name}, {e.vx});",
                      f"put2(&mut {v.name}, &mut {o.name}, {e.rs});", [e], {"put2"})

    def st_call(self):
        g = self
        if self.rng.random() < 0.6:
            e = self.mut_ref_expr(2)
            if not e:
                return None
            return simple(f"bump({e.vx});", f"bump({e.rs});", [e], {"bump"})
        if self.rng.random() < 0.4:
            q = self.var({R})
            e = self.ref_expr(2)
            if not (q and e):
                return None
            return simple(f"{q.name}.set({e.vx});", f"{q.name}.set({e.rs});", [e], {"method_R"})
        v = self.var({RI})
        e = self.ref_expr(2)
        if not (v and e):
            return None
        return simple(f"set_ref(&mut {v.name}, {e.vx});", f"set_ref(&mut {v.name}, {e.rs});",
                      [e], {"set_ref"})

    def st_print(self):
        e = self.int_expr(2)
        if not e:
            return None
        return simple(f'println!("{{}}", {e.vx});', f'println!("{{}}", {e.rs});', [e])

    def block(self, depth):
        self.scopes.append([])
        n = self.rng.randint(1, 3)
        out = [s for s in (self.stmt(depth) for _ in range(n)) if s]
        self.scopes.pop()
        return out

    def st_if(self, depth):
        c = self.cond(1)
        if not c:
            return None
        then = self.block(depth + 1)
        els = self.block(depth + 1) if self.rng.random() < 0.5 else None
        return If(c, then, els)

    def st_while(self, depth):
        counter = self.fresh("i")
        return While(counter, self.block(depth + 1))

    def st_block(self, depth):
        return Block(self.block(depth + 1))

    def st_write_through_shared(self):
        v = self.var({RI, RS})
        e = self.int_expr(1)
        if not (v and e):
            return None
        lhs = f"*{v.name}" if v.ty == RI else f"{v.name}.a"
        return simple(f"{lhs} = {e.vx};", f"{lhs} = {e.rs};", [e])

    # A whole program ---------------------------------------------------------------------
    def final_use(self, v):
        n = v.name
        if v.ty == I:
            return n
        if v.ty in (RI, MI):
            return f"*{n}"
        if v.ty in (S, RS, MS):
            return f"{n}.{self.rng.choice('ab')}"
        if v.ty in (V, RV, MV, W):
            return f"{n}.len()"
        if v.ty == R:
            return f"*{n}.p"
        if v.ty == R2:
            return f"*{n}.{self.rng.choice('pq')}"
        return f"*{n}.m"

    def program(self):
        # Start with a few integers, so that there are places to borrow.
        body = []
        for _ in range(self.rng.randint(2, 3)):
            name = self.fresh("x")
            self.scopes[0].append(Var(name, I))
            k = f"{self.rng.randint(0, 9)}i64"
            body.append(Simple(f"let mut {name} = {k};", f"let mut {name} = {k};", ()))
        n = self.rng.randint(3, 12)
        body += [s for s in (self.stmt(0) for _ in range(n)) if s]
        # Print a part of the variables at the end, so their borrows stay in use.
        for v in self.scopes[0]:
            if not v.moved and self.rng.random() < 0.55:
                u = self.final_use(v)
                body.append(Simple(f'println!("{{}}", {u});', f'println!("{{}}", {u});', ()))
        return Prog(body, self.two_lifetimes)


def make_program(seed, index, two_lifetimes):
    rng = random.Random(seed * 1_000_003 + index)
    return Gen(rng, two_lifetimes).program()


# ---------------------------------------------------------------------------------------
# Running the two compilers.

def run_pair(rs_text, vx_text, vxc, tmp_root):
    """Check one pair. Return what each compiler said."""
    with tempfile.TemporaryDirectory(dir=tmp_root) as d:
        rs_path, vx_path = os.path.join(d, "p.rs"), os.path.join(d, "p.vx")
        with open(rs_path, "w") as f:
            f.write(rs_text)
        with open(vx_path, "w") as f:
            f.write(vx_text)
        res = {"crash": None}
        try:
            r = subprocess.run(["rustc", "--edition", "2021", "--crate-type", "lib",
                                "--emit=metadata", "--out-dir", d, "-A", "warnings", rs_path],
                               capture_output=True, text=True, timeout=120)
            rerr = r.stderr
            rcode = r.returncode
        except subprocess.TimeoutExpired:
            rerr, rcode = "rustc timed out", -1
            res["crash"] = "rustc timed out"
        res["r_ok"] = rcode == 0
        res["r_codes"] = sorted(set(re.findall(r"^error\[(E\d{4})\]", rerr, re.M)))
        uncoded = [l for l in rerr.splitlines()
                   if re.match(r"^error(:|\[)", l) and not re.match(r"^error\[E\d{4}\]", l)
                   and not l.startswith("error: aborting")]
        res["r_uncoded"] = uncoded[:3]
        if "internal compiler error" in rerr or "panicked at" in rerr:
            res["crash"] = "rustc: " + rerr.strip().splitlines()[0][:200]
        try:
            v = subprocess.run([vxc, vx_path, "--action", "print-ast"],
                               capture_output=True, text=True, timeout=120)
            vout = v.stdout + v.stderr
            vcode = v.returncode
            verr = v.stderr
        except subprocess.TimeoutExpired:
            vout, vcode, verr = "vxc timed out", -1, "vxc timed out"
            res["crash"] = "vxc timed out after 120 s"
        res["v_codes"] = sorted(set(re.findall(r"^Error\[(E\d{4})\]", vout, re.M)))
        res["v_ok"] = vcode == 0 and not res["v_codes"]
        # Vx reports E3004, a type error code, when a reference would point into a block
        # that ends earlier. That is a borrow error, so it does not make the program invalid.
        lifetime = re.findall(r"^Error\[(E3004)\].*valid in different blocks", vout, re.M)
        # After a use of a moved variable, Vx gives the expression the unknown type `?` and
        # can then report a type error too. The program has no type error of its own.
        cascade = re.findall(r"^Error\[(E3\d{3})\].*(?:`\?`|&\?|&mut \?|got \?)", vout, re.M)
        res["v_borrow_type_codes"] = sorted(set(lifetime) | set(cascade))
        res["v_cascade"] = sorted(set(cascade))
        res["v_msgs"] = [l for l in vout.splitlines() if l.startswith("Error[")][:6]
        res["r_msgs"] = [l for l in rerr.splitlines() if l.startswith("error[")][:6]
        v_uncoded = []
        if vcode != 0 and not res["v_codes"]:
            v_uncoded = [l for l in verr.splitlines() if l.strip()][:3] or [f"exit {vcode}"]
        res["v_uncoded"] = v_uncoded
        if not res["crash"]:
            if vcode < 0:
                res["crash"] = f"vxc was killed by signal {-vcode}"
            elif "panicked at" in verr or re.search(r"internal error", verr, re.I):
                line = next((l for l in verr.splitlines()
                             if "panicked at" in l or re.search(r"internal error", l, re.I)), "")
                res["crash"] = "vxc: " + line.strip()[:200]
            elif re.search(r"\bsrc/[\w/]+\.rs:\d+", verr):
                res["crash"] = "vxc: " + re.search(r".*\bsrc/[\w/]+\.rs:\d+.*", verr).group(0)[:200]
        return res


def classify(res):
    """Return (class, detail). detail names the codes that have no partner, if any."""
    if res["crash"]:
        return "crash", None
    rc, vc = set(res["r_codes"]), set(res["v_codes"])
    if res["r_uncoded"] or res["v_uncoded"]:
        return "invalid", None
    if any(c not in CODE_MAP and c not in OTHER_RUST_BORROW_CODES for c in rc):
        return "invalid", None
    if any(not c.startswith("E40") and c not in res["v_borrow_type_codes"] for c in vc):
        return "invalid", None
    r_acc, v_acc = res["r_ok"], res["v_ok"]
    if r_acc and v_acc:
        return "agree", None
    if not r_acc and v_acc:
        return "vx-accepts-rust-refuses", None
    if r_acc and not v_acc:
        return "vx-refuses-rust-accepts", None
    mapped = set().union(*(CODE_MAP.get(c, set()) for c in rc))
    if not (mapped & vc):
        wide = set().union(*(CODE_MAP.get(c, set()) | NAMING_GAPS.get(c, set()) for c in rc))
        return "codes-differ", {"naming_only": bool(wide & vc)}
    # Both refuse, and at least one pair of codes agrees. Look for a code with no partner:
    # it can hide a second difference behind the first error.
    r_alone = sorted(c for c in rc if not (CODE_MAP.get(c, set()) & vc))
    v_alone = sorted(c for c in vc if c not in mapped)
    if r_alone or v_alone:
        return "agree", {"rust_alone": r_alone, "vx_alone": v_alone}
    return "agree", None


def kind_key(cls, res, detail):
    """The key that groups results that are likely the same difference."""
    if cls == "crash":
        return (cls, re.sub(r"\d+", "N", res["crash"])[:120])
    if cls == "agree" and detail:
        return ("agree-in-part", tuple(detail["rust_alone"]), tuple(detail["vx_alone"]))
    if cls == "codes-differ" and detail["naming_only"]:
        return ("codes-differ-naming", tuple(res["r_codes"]), tuple(res["v_codes"]))
    return (cls, tuple(res["r_codes"]), tuple(res["v_codes"]))


# ---------------------------------------------------------------------------------------
# The reducer.

def paths(stmts, prefix=()):
    """Every place of a statement in the tree, as a path of indexes."""
    for i, st in enumerate(stmts):
        yield prefix + (i,)
        for j, b in enumerate(bodies(st)):
            yield from paths(b, prefix + (i, j))


def get_list(body, path):
    """The list that holds the statement at `path`, and its index there."""
    lst = body
    for k in range(0, len(path) - 1, 2):
        lst = bodies(lst[path[k]])[path[k + 1]]
    return lst, path[-1]


def candidates(prog, path):
    """Smaller programs: delete the statement, or replace it by one of its bodies."""
    lst, i = get_list(prog.body, path)
    st = lst[i]
    out = []
    p = copy.deepcopy(prog)
    l2, _ = get_list(p.body, path)
    del l2[i]
    out.append(p)
    for j, _ in enumerate(bodies(st)):
        p = copy.deepcopy(prog)
        l2, _ = get_list(p.body, path)
        l2[i:i + 1] = bodies(l2[i])[j]
        out.append(p)
    if isinstance(st, If) and st.els is not None:
        p = copy.deepcopy(prog)
        l2, _ = get_list(p.body, path)
        l2[i].els = None
        out.append(p)
    return out


def keeps_difference(cls, res, detail, new_res):
    """Does a smaller program still show the same difference?"""
    new_cls, new_detail = classify(new_res)
    if cls == "crash":
        return new_cls == "crash" and kind_key("crash", new_res, None) == kind_key(cls, res, None)
    if cls == "vx-type-error-cascade":
        return new_cls not in ("invalid", "crash") and bool(set(new_res["v_cascade"])
                                                            & set(res["v_cascade"]))
    if new_cls in ("invalid", "crash"):
        return False
    rc, vc = set(res["r_codes"]), set(res["v_codes"])
    nrc, nvc = set(new_res["r_codes"]), set(new_res["v_codes"])
    if cls == "vx-accepts-rust-refuses":
        return new_cls == cls and nrc <= rc
    if cls == "vx-refuses-rust-accepts":
        return new_cls == cls and nvc <= vc
    if cls == "codes-differ":
        return new_cls == cls and nrc <= rc and nvc <= vc
    # A code with no partner. Keep that code, still with no partner.
    if detail["rust_alone"]:
        c = detail["rust_alone"][0]
        return c in nrc and not (CODE_MAP.get(c, set()) & nvc)
    c = detail["vx_alone"][0]
    mapped = set().union(*(CODE_MAP.get(x, set()) for x in nrc))
    return c in nvc and c not in mapped


def reduce(prog, cls, res, detail, vxc, tmp_root):
    cache = {}

    def check(p):
        key = p.render("vx")
        if key not in cache:
            cache[key] = run_pair(p.render("rs"), key, vxc, tmp_root)
        return cache[key]

    changed = True
    while changed:
        changed = False
        for path in list(paths(prog.body)):
            try:
                cands = candidates(prog, path)
            except (IndexError, AttributeError):
                break  # The tree changed under this path. Start a new pass.
            for c in cands:
                if keeps_difference(cls, res, detail, check(c)):
                    prog = c
                    changed = True
                    break
            if changed:
                break
    return prog, check(prog), len(cache)


def normal_form(prog):
    """The Vx text of main with names and numbers replaced. Equal forms are one kind."""
    text = "\n".join(render_stmts(prog.body, "vx", 1))
    names = {}

    def rename(m):
        w = m.group(0)
        base = re.match(r"[a-z]+", w).group(0)
        if w not in names:
            names[w] = f"{base}{len([k for k in names if k.startswith(base)])}"
        return names[w]
    text = re.sub(r"\b(?:x|r|m|s|rs|ms|v|rv|mv|w|q|d|t|i)\d+\b", rename, text)
    return re.sub(r"\b\d+i64\b", "Ni64", text)


# ---------------------------------------------------------------------------------------
# Writing the pairs that were found.

# How many programs of each group to reduce. The holes matter most.
QUOTA = {"vx-type-error-cascade": 1, "vx-accepts-rust-refuses": 12, "vx-refuses-rust-accepts": 6, "codes-differ": 4,
         "codes-differ-naming": 1, "agree-in-part": 2, "crash": 4}

SHORT = {"vx-accepts-rust-refuses": "vx_accepts", "vx-refuses-rust-accepts": "vx_refuses",
         "codes-differ": "codes_differ"}


def known_kind(prog, tmp_root):
    """Name the known case of a program that Vx refuses and Rust accepts, or return None.

    In the two-lifetime mode, the Rust twin gives `R2` and `put2` one lifetime per reference.
    When Rust refuses the program once they get a single lifetime, the difference comes
    from those lifetimes: one of the known cases where Vx is stricter on purpose.
    """
    if not prog.two_lifetimes:
        return None
    needs = all_needs(prog.body)
    if not ({"R2", "make_r2", "put2"} & needs):
        return None
    one = Prog(prog.body, two_lifetimes=False)
    with tempfile.TemporaryDirectory(dir=tmp_root) as d:
        path = os.path.join(d, "p.rs")
        with open(path, "w") as f:
            f.write(one.render("rs"))
        r = subprocess.run(["rustc", "--edition", "2021", "--crate-type", "lib",
                            "--emit=metadata", "--out-dir", d, "-A", "warnings", path],
                           capture_output=True, text=True, timeout=120)
    if r.returncode == 0:
        return None
    if "put2" in needs:
        return ("Vx is stricter on purpose. The checker assumes that `put2` can store `x` in "
                "either vector. The book chapter \"Borrow checking in Vx\" lists this case.")
    return ("Vx is stricter on purpose. A struct value holds one set of borrows, so each field "
            "of `R2` keeps both borrows. The book chapter \"Borrow checking in Vx\" lists "
            "this case.")


def header_line(cls, res, prog, known=None):
    rc = ", ".join(res["r_codes"])
    vc = ", ".join(res["v_codes"])
    if known:
        return known
    if cls == "codes-differ":
        wide = set().union(*(CODE_MAP.get(c, set()) | NAMING_GAPS.get(c, set())
                             for c in res["r_codes"]))
        if wide & set(res["v_codes"]):
            return (f"the map of codes has no pair for this: Rust names the conflict {rc}, "
                    f"and Vx names it {vc}.")
    if cls == "vx-accepts-rust-refuses":
        return f"possible bug: Vx accepts this program, but Rust refuses it with {rc}."
    if cls == "vx-refuses-rust-accepts":
        return f"possible bug: Vx refuses this program with {vc}, but Rust accepts it."
    return f"possible bug: Rust refuses this program with {rc}, and Vx with {vc}, a code for another rule."


def write_pair(out_dir, name, prog, cls, res, origin, known=None):
    rust = ", ".join(res["r_codes"]) if not res["r_ok"] else "accepts"
    vx = ", ".join(res["v_codes"]) if not res["v_ok"] else "accepts"
    head = [f"// The fuzzer borrow_fuzz.py made this program ({origin}) and cut it down",
            "// to the statements that keep the difference.", "//",
            f"// RUST: {rust}", f"// VX: {vx}"]
    if cls != "agree":
        lines = textwrap.wrap(header_line(cls, res, prog, known), 86)
        head.append("// DIFFERS: " + lines[0])
        head += ["//   " + l for l in lines[1:]]
    with open(os.path.join(out_dir, name + ".vx"), "w") as f:
        f.write("\n".join(head) + "\n" + prog.render("vx"))
    with open(os.path.join(out_dir, name + ".rs"), "w") as f:
        f.write(f"// The Rust twin of {name}.vx.\n" + prog.render("rs"))


# ---------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", help="a comma separated list of seeds; overrides --seed")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--vxc", default=DEFAULT_VXC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--per-kind", type=int, default=0,
                    help="reduce at most N programs of each group (default: by class)")
    ap.add_argument("--rust-two-lifetimes", action="store_true")
    ap.add_argument("--show", action="store_true", help="print one program and stop")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--no-reduce", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]

    if args.show:
        p = make_program(seeds[0], args.index, args.rust_two_lifetimes)
        print(p.render("vx"))
        print("// ---- Rust ----")
        print(p.render("rs"))
        return 0

    found_dir = os.path.join(args.out, "found")
    tmp_root = os.path.join(args.out, "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    os.makedirs(found_dir, exist_ok=True)
    start = time.time()
    work = [(s, i) for s in seeds for i in range(args.count)]

    def check_one(si):
        p = make_program(si[0], si[1], args.rust_two_lifetimes)
        res = run_pair(p.render("rs"), p.render("vx"), args.vxc, tmp_root)
        cls, detail = classify(res)
        return si, p, res, cls, detail

    results = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
        for k, r in enumerate(ex.map(check_one, work)):
            results.append(r)
            if (k + 1) % 250 == 0:
                print(f"  checked {k + 1} of {len(work)} programs", flush=True)
    t_check = time.time() - start

    counts = collections.Counter(r[3] for r in results)
    partial = sum(1 for r in results if r[3] == "agree" and r[4])
    sizes = [count_stmts(r[1].body) for r in results]
    print(f"\n{len(results)} programs ({min(sizes)} to {max(sizes)} statements, "
          f"{sum(sizes) / len(sizes):.1f} on average), checked in {t_check:.0f} s")
    for c in ("agree", "vx-accepts-rust-refuses", "vx-refuses-rust-accepts", "codes-differ",
              "invalid", "crash"):
        print(f"  {c:26} {counts[c]:5}  ({100.0 * counts[c] / len(results):.1f}%)")
    cascade = sum(1 for r in results if r[2].get("v_cascade"))
    print(f"  programs where Vx adds a type error after a use of a moved variable: {cascade}")
    naming = sum(1 for r in results if r[3] == "codes-differ" and r[4]["naming_only"])
    print(f"  of the codes-differ ones, {naming} are only a gap of the map (NAMING_GAPS)")
    print(f"  of the agree ones, both accept: "
          f"{sum(1 for r in results if r[3] == 'agree' and r[2]['r_ok'])}, "
          f"a code with no partner: {partial}")

    invalid = [r for r in results if r[3] == "invalid"]
    if invalid:
        print("\nInvalid programs (bugs of the generator), first messages:")
        msgs = collections.Counter()
        for r in invalid:
            res = r[2]
            m = (res["r_uncoded"] or [c for c in res["r_codes"] if c not in CODE_MAP
                                      and c not in OTHER_RUST_BORROW_CODES]
                 or res["v_uncoded"] or [c for c in res["v_codes"] if not c.startswith("E40")])
            msgs[str(m[0])[:120]] += 1
        for m, n in msgs.most_common(10):
            print(f"  {n:4}  {m}")

    # Group the differences by kind, and reduce a few of each kind.
    groups = collections.defaultdict(list)
    for r in results:
        if r[3] != "agree" or r[4]:
            if r[3] == "invalid":
                continue
            groups[kind_key(r[3], r[2], r[4])].append(r)
        if r[2].get("v_cascade"):
            groups[("vx-type-error-cascade",) + tuple(r[2]["v_cascade"])].append(
                (r[0], r[1], r[2], "vx-type-error-cascade", None))
    print(f"\n{sum(len(g) for g in groups.values())} differences in {len(groups)} groups "
          f"of codes:")
    for k, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(g):4}  {k}")
    if args.no_reduce:
        return 0

    todo = []
    for k, g in groups.items():
        g = sorted(g, key=lambda r: count_stmts(r[1].body))
        quota = args.per_kind or QUOTA.get(k[0], 2)
        todo += g[:quota]

    def reduce_one(r):
        si, p, res, cls, detail = r
        small, sres, n = reduce(p, cls, res, detail, args.vxc, tmp_root)
        return si, cls, detail, p, small, sres, n

    t0 = time.time()
    reduced = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
        for out in ex.map(reduce_one, todo):
            reduced.append(out)
    print(f"\nReduced {len(reduced)} programs in {time.time() - t0:.0f} s")

    # Keep one program for each reduced shape.
    seen = {}
    log = []
    for si, cls, detail, p, small, sres, n in reduced:
        new_cls, new_detail = classify(sres)
        nf = normal_form(small)
        key = (new_cls, tuple(sres["r_codes"]), tuple(sres["v_codes"]), nf)
        entry = {"seed": si[0], "index": si[1], "class": cls, "class_after": new_cls,
                 "before": count_stmts(p.body), "after": count_stmts(small.body),
                 "checks": n, "rust": sres["r_codes"], "vx": sres["v_codes"],
                 "crash": sres["crash"], "rust_msgs": sres["r_msgs"], "vx_msgs": sres["v_msgs"]}
        log.append(entry)
        if key in seen:
            seen[key]["same_as"].append(f"seed {si[0]} program {si[1]}")
            continue
        entry["same_as"] = []
        seen[key] = entry
        origin = f"seed {si[0]}, program {si[1]}"
        if cls == "vx-type-error-cascade":
            d = os.path.join(args.out, "other")
            os.makedirs(d, exist_ok=True)
            name = f"type_error_after_move_s{si[0]}_p{si[1]}"
            write_pair(d, name, small, new_cls, sres, origin)
            entry["file"] = os.path.join(d, name)
            continue
        if new_cls == "crash":
            d = os.path.join(args.out, "crashes")
            os.makedirs(d, exist_ok=True)
            name = f"crash_s{si[0]}_p{si[1]}"
            with open(os.path.join(d, name + ".vx"), "w") as f:
                f.write(f"// {sres['crash']}\n" + small.render("vx"))
            with open(os.path.join(d, name + ".rs"), "w") as f:
                f.write(small.render("rs"))
            entry["file"] = os.path.join(d, name)
            continue
        if new_cls not in SHORT:
            entry["file"] = None  # Still agrees in part only: no clean difference.
            continue
        codes = "_".join(sres["r_codes"] + sres["v_codes"]) or "none"
        known = known_kind(small, tmp_root) if new_cls == "vx-refuses-rust-accepts" else None
        entry["known"] = bool(known)
        name = f"{'known_' if known else ''}{SHORT[new_cls]}_{codes}_s{si[0]}_p{si[1]}"
        write_pair(found_dir, name, small, new_cls, sres, origin, known)
        entry["file"] = os.path.join(found_dir, name)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(os.path.join(args.out, f"run-{stamp}.json"), "w") as f:
        json.dump({"seeds": seeds, "count": args.count, "classes": counts,
                   "agree_in_part": partial, "seconds": time.time() - start,
                   "groups": {str(k): len(g) for k, g in groups.items()},
                   "reduced": list(seen.values())}, f, indent=1)
    print(f"\nDistinct reduced differences: {len(seen)}")
    for e in seen.values():
        print(f"  {e['class_after']:24} rust={e['rust']} vx={e['vx']} "
              f"{e['before']}->{e['after']} statements  {e.get('file')}"
              + (f"  (also {len(e['same_as'])} more)" if e["same_as"] else ""))
    print(f"\nTotal time {time.time() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
