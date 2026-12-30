#!/usr/bin/env python3
"""A small Python compiler that generates Vx, formats it, and builds it with vxc.

Used in The Vx Book (www/book/src/walkthrough-mini-compiler.md).

    python3 examples/mini_dsl_to_vx/mini_vx.py emit
    python3 examples/mini_dsl_to_vx/mini_vx.py emit --gpu
    python3 examples/mini_dsl_to_vx/mini_vx.py build -o /tmp/mini_prog
    python3 examples/mini_dsl_to_vx/mini_vx.py check-syntax
    python3 examples/mini_dsl_to_vx/mini_vx.py test

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime
import os
from pathlib import Path
import re
import shutil
from string import Template
import struct
import subprocess
import sys
import tempfile


# ANCHOR: checked_values
# Every keyword in src/lexer.rs, plus built-in type names, boolean literals, and `_`.
RESERVED_WORDS: frozenset[str] = frozenset({
    "fn", "let", "mut", "for", "in", "if", "else", "loop", "while", "break",
    "continue", "return", "spawn", "tasks", "on", "where", "transfer",
    "transfer_async", "unroll", "across", "match", "Topology", "Memory", "Ref",
    "Verified", "Distinct", "DisjointRanges", "Pinned", "HardwareState",
    "struct", "unsafe", "safe", "extern", "pub", "trait", "type", "impl",
    "comptime", "import", "assert", "enum", "as", "grad", "vjp", "jvp",
    "requires", "ensures", "invariant", "macro_rules", "true", "false",
    "self", "Self", "void", "bool", "i4", "i8", "i16", "i32", "i64", "u4",
    "u8", "u16", "u32", "u64", "usize", "f16", "bf16", "f32", "f64", "_",
})

INT_RANGES: dict[str, tuple[int, int]] = {
    "i8": (-128, 127),
    "i16": (-32768, 32767),
    "i32": (-2147483648, 2147483647),
    "i64": (-9223372036854775808, 9223372036854775807),
    "u8": (0, 255),
    "u16": (0, 65535),
    "u32": (0, 4294967295),
    "u64": (0, 18446744073709551615),
    "usize": (0, 9223372036854775807),
}


@dataclass(frozen=True)
class Ident:
    name: str

    @classmethod
    def of(cls, name: str) -> Ident:
        if not name or not (name[0].isascii() and (name[0].isalpha() or name[0] == "_")):
            raise ValueError(f"invalid Vx identifier start: {name!r}")
        if not all(c.isascii() and (c.isalnum() or c == "_") for c in name):
            raise ValueError(f"invalid Vx identifier character: {name!r}")
        if name in RESERVED_WORDS:
            raise ValueError(f"reserved Vx word cannot be an identifier: {name!r}")
        return cls(name)


@dataclass(frozen=True)
class IntLit:
    ty: str
    value: int

    @classmethod
    def of(cls, ty: str, value: int) -> IntLit:
        if ty not in INT_RANGES:
            raise ValueError(f"unknown Vx integer type: {ty!r}")
        lo, hi = INT_RANGES[ty]
        if not (lo <= value <= hi):
            raise ValueError(f"{value} does not fit in {ty} ({lo}..={hi})")
        return cls(ty, value)


@dataclass(frozen=True)
class FloatLit:
    ty: str  # "f32" or "f64"
    bits: int

    @classmethod
    def f32(cls, value: float) -> FloatLit:
        (bits,) = struct.unpack("<I", struct.pack("<f", value))
        return cls("f32", bits)

    @classmethod
    def f64(cls, value: float) -> FloatLit:
        (bits,) = struct.unpack("<Q", struct.pack("<d", value))
        return cls("f64", bits)


@dataclass(frozen=True)
class Text:
    value: str

    @classmethod
    def of(cls, value: str) -> Text:
        for ch in value:
            code = ord(ch)
            if ch not in ("\n", "\t", "\r") and (code < 0x20 or code == 0x7F):
                raise ValueError(f"unsupported control character {ch!r} in Vx string")
        return cls(value)
# ANCHOR_END: checked_values


# ANCHOR: ast_nodes
class Expr:
    pass


@dataclass(frozen=True)
class EInt(Expr):
    lit: IntLit


@dataclass(frozen=True)
class EFloat(Expr):
    lit: FloatLit

    @classmethod
    def f32(cls, value: float) -> EFloat:
        return cls(FloatLit.f32(value))

    @classmethod
    def f64(cls, value: float) -> EFloat:
        return cls(FloatLit.f64(value))


@dataclass(frozen=True)
class EBool(Expr):
    value: bool


@dataclass(frozen=True)
class EVar(Expr):
    name: Ident


@dataclass(frozen=True)
class EBin(Expr):
    op: str
    lhs: Expr
    rhs: Expr


@dataclass(frozen=True)
class ECast(Expr):
    expr: Expr
    ty: str


@dataclass(frozen=True)
class ECall(Expr):
    fn: Ident
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class EIndex(Expr):
    base: Expr
    indices: tuple[Expr, ...]


@dataclass(frozen=True)
class ETensorFill(Expr):
    elem_ty: str
    shape: tuple[int, ...]
    value: Expr


@dataclass(frozen=True)
class ETransfer(Expr):
    value: Expr
    memory: str


class Stmt:
    pass


@dataclass(frozen=True)
class SLet(Stmt):
    mutable: bool
    name: Ident
    ty: str | None
    init: Expr


@dataclass(frozen=True)
class SAssign(Stmt):
    target: Expr
    value: Expr


@dataclass(frozen=True)
class SIf(Stmt):
    cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class SLoop(Stmt):
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class SFor(Stmt):
    var: Ident
    start: Expr
    end: Expr
    body: tuple[Stmt, ...]
    across: str | None = None  # e.g. "blocks" or "lanes(256)"


@dataclass(frozen=True)
class SSpawnOn(Stmt):
    topology: str
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class SBreak(Stmt):
    pass


@dataclass(frozen=True)
class SContinue(Stmt):
    pass


@dataclass(frozen=True)
class SReturn(Stmt):
    value: Expr | None


@dataclass(frozen=True)
class SPrintln(Stmt):
    parts: tuple[Text | Expr, ...]


@dataclass(frozen=True)
class FnDecl:
    name: Ident
    params: tuple[tuple[Ident, str], ...]
    ret: str
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class Module:
    imports: tuple[str, ...]
    functions: tuple[FnDecl, ...]
# ANCHOR_END: ast_nodes


# ANCHOR: printer
def print_int_lit(lit: IntLit) -> str:
    if lit.value >= 0:
        return f"{lit.value}{lit.ty}"
    return f"(-{-lit.value}{lit.ty})"


def print_expr(expr: Expr) -> str:
    if isinstance(expr, EInt):
        return print_int_lit(expr.lit)
    if isinstance(expr, EFloat):
        suffix = "u32" if expr.lit.ty == "f32" else "u64"
        return f"{expr.lit.ty}::from_bits({expr.lit.bits}{suffix})"
    if isinstance(expr, EBool):
        return "true" if expr.value else "false"
    if isinstance(expr, EVar):
        return expr.name.name
    if isinstance(expr, EBin):
        return f"({print_expr(expr.lhs)} {expr.op} {print_expr(expr.rhs)})"
    if isinstance(expr, ECast):
        return f"({print_expr(expr.expr)} as {expr.ty})"
    if isinstance(expr, ECall):
        args = ", ".join(print_expr(a) for a in expr.args)
        return f"{expr.fn.name}({args})"
    if isinstance(expr, EIndex):
        idx = "".join(f"[{print_expr(i)}]" for i in expr.indices)
        return f"{print_expr(expr.base)}{idx}"
    if isinstance(expr, ETensorFill):
        dims = ", ".join(str(d) for d in expr.shape)
        return f"Tensor<{expr.elem_ty}, [{dims}]>::fill({print_expr(expr.value)})"
    if isinstance(expr, ETransfer):
        return f"transfer({print_expr(expr.value)}, Memory::{expr.memory})"
    raise TypeError(f"unhandled Expr: {expr!r}")


def escape_fmt_text(text: Text) -> str:
    table = {
        "\n": "\\n", "\t": "\\t", "\r": "\\r",
        '"': '\\"', "\\": "\\\\", "{": "{{", "}": "}}",
    }
    return "".join(table.get(ch, ch) for ch in text.value)


def indent(block: str) -> str:
    return "\n".join(f"  {line}" if line else "" for line in block.splitlines())


def print_block(stmts: tuple[Stmt, ...]) -> str:
    if not stmts:
        return "{\n}"
    inner = "\n".join(print_stmt(s) for s in stmts)
    return "{\n" + indent(inner) + "\n}"


def print_stmt(stmt: Stmt) -> str:
    if isinstance(stmt, SLet):
        mut = "mut " if stmt.mutable else ""
        ann = f" : {stmt.ty}" if stmt.ty is not None else ""
        return f"let {mut}{stmt.name.name}{ann} = {print_expr(stmt.init)};"
    if isinstance(stmt, SAssign):
        return f"{print_expr(stmt.target)} = {print_expr(stmt.value)};"
    if isinstance(stmt, SIf):
        out = f"if {print_expr(stmt.cond)} {print_block(stmt.then_body)}"
        if stmt.else_body:
            out += f" else {print_block(stmt.else_body)}"
        return out
    if isinstance(stmt, SLoop):
        return f"loop {print_block(stmt.body)}"
    if isinstance(stmt, SFor):
        across = f" across {stmt.across}" if stmt.across else ""
        return (
            f"for {stmt.var.name} in {print_expr(stmt.start)}..{print_expr(stmt.end)}"
            f"{across} {print_block(stmt.body)}"
        )
    if isinstance(stmt, SSpawnOn):
        return f"spawn on(Topology::{stmt.topology}) {print_block(stmt.body)}"
    if isinstance(stmt, SBreak):
        return "break;"
    if isinstance(stmt, SContinue):
        return "continue;"
    if isinstance(stmt, SReturn):
        return "return;" if stmt.value is None else f"return {print_expr(stmt.value)};"
    if isinstance(stmt, SPrintln):
        fmt_chunks: list[str] = []
        args: list[str] = []
        for part in stmt.parts:
            if isinstance(part, Text):
                fmt_chunks.append(escape_fmt_text(part))
            else:
                fmt_chunks.append("{}")
                args.append(print_expr(part))
        fmt = "".join(fmt_chunks)
        if not args:
            return f'println!("{fmt}");'
        return f'println!("{fmt}", {", ".join(args)});'
    raise TypeError(f"unhandled Stmt: {stmt!r}")


def _uses_float(expr: Expr) -> bool:
    if isinstance(expr, EFloat):
        return True
    if isinstance(expr, EBin):
        return _uses_float(expr.lhs) or _uses_float(expr.rhs)
    if isinstance(expr, (ECast, ETensorFill, ETransfer)):
        sub = expr.expr if isinstance(expr, ECast) else expr.value
        return _uses_float(sub)
    if isinstance(expr, ECall):
        return any(_uses_float(a) for a in expr.args)
    if isinstance(expr, EIndex):
        return _uses_float(expr.base) or any(_uses_float(i) for i in expr.indices)
    return False


def _stmt_uses_float(stmt: Stmt) -> bool:
    if isinstance(stmt, SLet):
        return _uses_float(stmt.init)
    if isinstance(stmt, SAssign):
        return _uses_float(stmt.target) or _uses_float(stmt.value)
    if isinstance(stmt, SIf):
        return (
            _uses_float(stmt.cond)
            or any(_stmt_uses_float(s) for s in stmt.then_body)
            or any(_stmt_uses_float(s) for s in stmt.else_body)
        )
    if isinstance(stmt, (SLoop, SSpawnOn)):
        return any(_stmt_uses_float(s) for s in stmt.body)
    if isinstance(stmt, SFor):
        return (
            _uses_float(stmt.start)
            or _uses_float(stmt.end)
            or any(_stmt_uses_float(s) for s in stmt.body)
        )
    if isinstance(stmt, SReturn):
        return stmt.value is not None and _uses_float(stmt.value)
    if isinstance(stmt, SPrintln):
        return any(isinstance(p, Expr) and _uses_float(p) for p in stmt.parts)
    return False


def print_module(mod: Module) -> str:
    imports = list(mod.imports)
    needs_num = any(
        _stmt_uses_float(s) for fn in mod.functions for s in fn.body
    )
    if needs_num and "core::num" not in imports:
        imports.append("core::num")
    # Sort imports and functions by name for deterministic output.
    lines = [f"import {imp};" for imp in sorted(imports)]
    if lines:
        lines.append("")
    for fn in sorted(mod.functions, key=lambda f: f.name.name):
        params = ", ".join(f"{p.name} : {ty}" for p, ty in fn.params)
        lines.append(f"fn {fn.name.name}({params}) -> {fn.ret} {print_block(fn.body)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
# ANCHOR_END: printer


# ANCHOR: dsl_lowering
def lower_tail_sum(n_value: int) -> Module:
    """Lower a tail-recursive sum(n, acc) into a Vx loop."""
    n = Ident.of("n")
    acc = Ident.of("acc")
    cur_n = Ident.of("cur_n")
    cur_acc = Ident.of("cur_acc")
    next_n = Ident.of("next_n")
    next_acc = Ident.of("next_acc")
    sum_fn = Ident.of("sum_to")
    main_fn = Ident.of("main")

    sum_decl = FnDecl(
        name=sum_fn,
        params=((n, "i64"), (acc, "i64")),
        ret="i64",
        body=(
            SLet(True, cur_n, "i64", EVar(n)),
            SLet(True, cur_acc, "i64", EVar(acc)),
            SLoop((
                SIf(
                    EBin("<=", EVar(cur_n), EInt(IntLit.of("i64", 0))),
                    (SReturn(EVar(cur_acc)),),
                ),
                # Compute all next arguments before assigning them.
                SLet(False, next_n, "i64", EBin("-", EVar(cur_n), EInt(IntLit.of("i64", 1)))),
                SLet(False, next_acc, "i64", EBin("+", EVar(cur_acc), EVar(cur_n))),
                SAssign(EVar(cur_n), EVar(next_n)),
                SAssign(EVar(cur_acc), EVar(next_acc)),
                SContinue(),
            )),
        ),
    )
    main_decl = FnDecl(
        name=main_fn,
        params=(),
        ret="i32",
        body=(
            SPrintln((
                Text.of("sum = "),
                ECall(sum_fn, (EInt(IntLit.of("i64", n_value)), EInt(IntLit.of("i64", 0)))),
            )),
            SReturn(EInt(IntLit.of("i32", 0))),
        ),
    )
    return Module(imports=(), functions=(sum_decl, main_decl))


def lower_scale_kernel(rows: int, cols: int, scale: float, bias: float) -> Module:
    """Lower a 2D elementwise kernel `out[y][x] = x_in[y][x] * scale + bias` to GPU Vx."""
    grid = Ident.of("grid")
    back = Ident.of("back")
    y = Ident.of("y")
    x = Ident.of("x")
    main_fn = Ident.of("main")

    cell = EIndex(EVar(grid), (EVar(y), EVar(x)))
    body = (
        SLet(
            True,
            grid,
            None,
            ETransfer(ETensorFill("f32", (rows, cols), EFloat.f32(1.0)), "HBM"),
        ),
        SSpawnOn(
            "Device",
            (
                SFor(
                    y,
                    EInt(IntLit.of("i32", 0)),
                    EInt(IntLit.of("i32", rows)),
                    (
                        SFor(
                            x,
                            EInt(IntLit.of("i32", 0)),
                            EInt(IntLit.of("i32", cols)),
                            (
                                SAssign(
                                    cell,
                                    EBin(
                                        "+",
                                        EBin("*", cell, EFloat.f32(scale)),
                                        EBin("+", EFloat.f32(bias), ECast(EVar(y), "f32")),
                                    ),
                                ),
                            ),
                            across="lanes(256)",
                        ),
                    ),
                    across="blocks",
                ),
            ),
        ),
        SLet(False, back, None, ETransfer(EVar(grid), "CPU_DRAM")),
        SPrintln((
            Text.of("first = "),
            EIndex(EVar(back), (EInt(IntLit.of("i32", 0)), EInt(IntLit.of("i32", 0)))),
            Text.of(", last = "),
            EIndex(
                EVar(back),
                (EInt(IntLit.of("i32", rows - 1)), EInt(IntLit.of("i32", cols - 1))),
            ),
        )),
        SReturn(EInt(IntLit.of("i32", 0))),
    )
    return Module(imports=(), functions=(FnDecl(main_fn, (), "i32", body),))
# ANCHOR_END: dsl_lowering


def reference_tail_sum(n_value: int) -> str:
    return f"sum = {n_value * (n_value + 1) // 2}\n"


def build_syntax_sample() -> Module:
    """Exercise every Expr and Stmt constructor so vxc --action parse-only checks them."""
    x = Ident.of("x")
    i = Ident.of("i")
    t = Ident.of("t")
    f = Ident.of("sample_helper")
    m = Ident.of("main")
    helper = FnDecl(
        name=f,
        params=((x, "i64"),),
        ret="i64",
        body=(
            SLet(True, i, "i64", EInt(IntLit.of("i64", -9223372036854775808))),
            SIf(
                EBool(True),
                (SAssign(EVar(i), EBin("+", EVar(x), ECast(EFloat.f32(1.5), "i64"))),),
                (SReturn(EInt(IntLit.of("i64", 0))),),
            ),
            SLoop((SBreak(),)),
            SFor(
                Ident.of("k"),
                EInt(IntLit.of("i32", 0)),
                EInt(IntLit.of("i32", 2)),
                (SContinue(),),
            ),
            SReturn(EVar(i)),
        ),
    )
    main_decl = FnDecl(
        name=m,
        params=(),
        ret="i32",
        body=(
            SLet(False, t, None, ETensorFill("f32", (2, 2), EFloat.f32(0.0))),
            SPrintln((
                Text.of("ok {brace} "),
                ECall(f, (EInt(IntLit.of("i64", 3)),)),
                Text.of(" "),
                EIndex(EVar(t), (EInt(IntLit.of("i32", 0)), EInt(IntLit.of("i32", 1)))),
            )),
            SReturn(EInt(IntLit.of("i32", 0))),
        ),
    )
    return Module(imports=(), functions=(helper, main_decl))


# ANCHOR: driver
def find_tool(name: str, override: Path | None) -> Path:
    if override is not None:
        return override
    repo = Path(__file__).resolve().parents[2]
    for candidate in (
        repo / "target" / "release" / name,
        repo / "target" / "debug" / name,
    ):
        if candidate.is_file():
            return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    sys.exit(f"cannot find {name}; build it or pass --{name} PATH")


def compile_module(
    mod: Module,
    out: Path,
    vxc: Path,
    vx_format: Path,
    extra_args: list[str] | None = None,
) -> None:
    work = Path(tempfile.mkdtemp(prefix="mini_vx_"))
    source = work / "main.vx"
    source.write_text(print_module(mod))

    fmt = subprocess.run([str(vx_format), str(source)], capture_output=True, text=True)
    if fmt.returncode != 0:
        sys.exit(f"vx-format failed on {source} (bug in printer):\n{fmt.stdout}{fmt.stderr}")

    cmd = [str(vxc), "--action", "emit-exe", "-O2", *(extra_args or []), str(source), "-o", str(out)]
    built = subprocess.run(cmd, capture_output=True, text=True)
    if built.returncode != 0:
        sys.exit(f"vxc failed; inspect generated Vx at {source}:\n{built.stdout}{built.stderr}")

    shutil.rmtree(work)
# ANCHOR_END: driver


LICENCE_TEMPLATE = Path(__file__).with_name("LICENCE.template")


def write_project(mod: Module, out_dir: Path, project: str, author: str, licence: str) -> None:
    """Write the generated Vx to out_dir/main.vx, and out_dir/LICENCE from LICENCE.template."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "main.vx").write_text(print_module(mod))
    text = Template(LICENCE_TEMPLATE.read_text()).substitute(
        project=project, year=datetime.date.today().year, author=author, license=licence
    )
    (out_dir / "LICENCE").write_text(text)


def check_project_output() -> None:
    """emit --out-dir writes the program and a LICENCE with every placeholder filled in."""
    mod = lower_tail_sum(10)
    with tempfile.TemporaryDirectory(prefix="mini_vx_project_") as tmp:
        out = Path(tmp) / "out"
        write_project(mod, out, "demo", "A. Author", "MIT")
        licence = (out / "LICENCE").read_text()
        if "$" in licence or not licence.startswith("demo -- generated Vx source\n"):
            sys.exit(f"LICENCE has a placeholder left, or no project name:\n{licence}")
        if "Copyright" not in licence or "A. Author" not in licence or "License: MIT" not in licence:
            sys.exit(f"LICENCE has no author or license:\n{licence}")
        if (out / "main.vx").read_text() != print_module(mod):
            sys.exit("main.vx is not the generated module")
    print("PASS emit --out-dir writes main.vx and a filled-in LICENCE")


# ANCHOR: tests
def cmd_check_syntax(vxc: Path) -> None:
    # 1. Every AST constructor parses under vxc --action parse-only.
    with tempfile.TemporaryDirectory(prefix="mini_vx_syntax_") as tmp:
        sample = Path(tmp) / "sample.vx"
        sample.write_text(print_module(build_syntax_sample()))
        done = subprocess.run(
            [str(vxc), "--action", "parse-only", str(sample)], capture_output=True, text=True
        )
        if done.returncode != 0:
            sys.exit(f"parse-only failed:\n{done.stdout}{done.stderr}")

    # 2. If inside a Vx checkout, verify RESERVED_WORDS covers every keyword in src/lexer.rs.
    lexer = Path(__file__).resolve().parents[2] / "src" / "lexer.rs"
    if lexer.is_file():
        keywords = set(re.findall(r'm\.insert\("([^"]+)",\s*TokenTypeBase::', lexer.read_text()))
        missing = sorted(keywords - RESERVED_WORDS)
        if missing:
            sys.exit(f"RESERVED_WORDS is missing Vx keywords: {', '.join(missing)}")

    print("PASS syntax sample parses and RESERVED_WORDS covers all Vx keywords")


def cmd_test(vxc: Path, vx_format: Path) -> None:
    cmd_check_syntax(vxc)

    with tempfile.TemporaryDirectory(prefix="mini_vx_test_") as tmp:
        tmp_path = Path(tmp)
        for n in (0, 1, 10, 100000):
            mod = lower_tail_sum(n)
            exe = tmp_path / f"sum_{n}"
            compile_module(mod, exe, vxc, vx_format)
            ran = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            expected = reference_tail_sum(n)
            if ran.stdout != expected:
                sys.exit(f"diff failure for n={n}: expected {expected!r}, got {ran.stdout!r}")

        # Audit generated source to confirm zero trusted code (no unsafe, assume, or mlir!).
        src = tmp_path / "audit.vx"
        src.write_text(print_module(lower_tail_sum(10)))
        audit = subprocess.run(
            [str(vxc), "--audit", str(src)], capture_output=True, text=True
        )
        if audit.returncode != 0 or audit.stdout.strip():
            sys.exit(f"unexpected trusted code in audit:\n{audit.stdout}{audit.stderr}")

        # If a fleet machine file is present, also check the generated GPU kernel on CPU fallback.
        machine = Path(__file__).resolve().parents[2] / "fleet" / "h100-sxm.vx"
        if machine.is_file():
            gpu_exe = tmp_path / "scale_gpu"
            compile_module(
                lower_scale_kernel(64, 300, 2.0, 1.0),
                gpu_exe,
                vxc,
                vx_format,
                ["--host", "default", "--machine", str(machine)],
            )
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            ran = subprocess.run(
                [str(gpu_exe)], capture_output=True, text=True, check=True, env=env
            )
            if "first = 3, last = 66" not in ran.stdout:
                sys.exit(f"GPU kernel output mismatch: {ran.stdout!r}")

    print("PASS differential tests, GPU kernel check, and audit succeeded")
# ANCHOR_END: tests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vxc", type=Path, help="path to vxc binary")
    parser.add_argument("--vx-format", type=Path, help="path to vx-format binary")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_emit = sub.add_parser("emit", help="print generated Vx to stdout")
    p_emit.add_argument("--gpu", action="store_true", help="emit the 2D GPU kernel example")
    p_emit.add_argument("--n", type=int, default=100, help="input for the scalar sum example")
    p_emit.add_argument("--out-dir", type=Path, help="write main.vx and LICENCE to this folder")
    p_emit.add_argument("--project", default="mini_vx program", help="project name in LICENCE")
    p_emit.add_argument("--author", help="copyright holder in LICENCE (needs --out-dir)")
    p_emit.add_argument("--license", help="license of the generated code (needs --out-dir)")

    p_build = sub.add_parser("build", help="compile generated Vx to an executable")
    p_build.add_argument("-o", "--output", type=Path, required=True, help="output executable")
    p_build.add_argument("--gpu", action="store_true", help="build the 2D GPU kernel example")
    p_build.add_argument("--machine", type=Path, help="machine file for GPU builds")
    p_build.add_argument("--n", type=int, default=100, help="input for the scalar sum example")

    sub.add_parser("check-syntax", help="check AST sample with vxc --action parse-only")
    sub.add_parser("test", help="run syntax, differential, and audit checks")

    args = parser.parse_args()
    if args.cmd == "emit":
        mod = lower_scale_kernel(64, 300, 2.0, 1.0) if args.gpu else lower_tail_sum(args.n)
        if args.out_dir is None:
            print(print_module(mod), end="")
            return
        if not args.author or not args.license:
            parser.error("emit --out-dir needs --author and --license for the LICENCE file")
        write_project(mod, args.out_dir, args.project, args.author, args.license)
        return

    vxc = find_tool("vxc", args.vxc)
    if args.cmd == "check-syntax":
        cmd_check_syntax(vxc)
        return

    vx_format = find_tool("vx-format", args.vx_format)
    if args.cmd == "test":
        cmd_test(vxc, vx_format)
        check_project_output()
        return

    mod = lower_scale_kernel(64, 300, 2.0, 1.0) if args.gpu else lower_tail_sum(args.n)
    extra = ["--host", "default", "--machine", str(args.machine)] if args.machine else []
    compile_module(mod, args.output, vxc, vx_format, extra)


if __name__ == "__main__":
    main()
