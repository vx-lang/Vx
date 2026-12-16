//===- audit.rs - Vx Compiler ----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `vxc --audit`: the facts that the compiler trusts without a proof. Each `assume`, each pointer
// clause that a call in `unsafe` code trusts, each `ensures` of a function in an `extern` block,
// and each `requires` of an `extern fn`, which C code can call with no proof. A1 in
// docs/discussions/contracts_for_extern_and_unsafe_code.md has the design. The audit also lists
// each call of `declassify`, which makes a secret value of `core::ct` public.
//
//===----------------------------------------------------------------------===//

use crate::hir::env::TypeChecker;
use crate::syntax::{Expr, Program, Span, UnaryOp};

/// A fact that the compiler trusts without a proof, and where the program states it. The order
/// is the order of the lines of the audit.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Trusted {
    pub file: String,
    pub line: usize,
    pub column: usize,
    pub what: String,
}

impl std::fmt::Display for Trusted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}:{}: {}",
            self.file, self.line, self.column, self.what
        )
    }
}

/// The clause `e` as the program wrote it, such as `valid(p, n)` or `!frees(s)`.
pub(crate) fn clause_text(e: &Expr) -> String {
    let (not, call) = match e {
        Expr::UnaryOp(u) if u.op == UnaryOp::Not => ("!", &*u.expr),
        e => ("", e),
    };
    if let Expr::FunctionCall(fc) = call {
        let args: Option<Vec<String>> = fc.args.iter().map(crate::hir::prover::to_source).collect();
        if let Some(args) = args {
            return format!("{not}{}({})", fc.name, args.join(", "));
        }
    }
    crate::hir::prover::to_source(e).unwrap_or_else(|| "..".to_string())
}

/// Each `requires` of an `extern fn`, which C code can call with no proof, and the place of the
/// clause with the expansion id of the function. The compiler does not check the clause at the
/// call, and the body relies on it.
fn exported_requires(program: &Program) -> impl Iterator<Item = (&Expr, &str, Span)> {
    let exported = program.functions.iter().filter(|f| f.exported);
    exported.flat_map(|f| {
        let at = |e: &Expr| Span {
            expansion: f.span.expansion,
            ..e.span()
        };
        f.requires.iter().map(move |e| (e, f.name.as_ref(), at(e)))
    })
}

/// The modules of a compile, by module path.
pub type Modules<'p> = std::collections::HashMap<&'p crate::symbol::Symbol, &'p Program>;

/// The modules of `programs`, by module path.
pub fn modules<'p>(programs: impl IntoIterator<Item = &'p Program>) -> Modules<'p> {
    programs.into_iter().map(|p| (&p.module_path, p)).collect()
}

/// The module that wrote the code at `at` in `program`, and the place of the code in the file
/// of that module. A macro of another module can write code into `program`. `at` has the
/// expansion id of the first token of the code.
fn written<'p>(program: &'p Program, at: Span, modules: &Modules<'p>) -> (&'p Program, Span) {
    let Some(i) = at.expansion.checked_sub(1).map(|i| i as usize) else {
        return (program, at);
    };
    let home = program
        .macro_homes
        .get(i)
        .expect("an expansion of this module");
    let writer = match home {
        Some(home) => *modules
            .get(home)
            .expect("a macro of a module of the compile"),
        None => program,
    };
    (writer, program.macro_written_at[i].unwrap_or(at))
}

fn file_name(program: &Program) -> String {
    (program.file.as_ref()).map_or_else(|| "?".to_string(), |f| f.to_string())
}

/// The facts that the declarations of `program` state and the compiler trusts: each `ensures`
/// of a function in an `extern` block, whose body the compiler cannot read, and each `requires`
/// of an `extern fn`, because a call from C proves nothing.
pub fn trusted_declarations(program: &Program, modules: &Modules) -> Vec<Trusted> {
    let at = |span: Span, what: String| {
        let (writer, place) = written(program, span, modules);
        Trusted {
            file: file_name(writer),
            line: place.line,
            column: place.column,
            what,
        }
    };
    let mut found = Vec::new();
    for ext in &program.externs {
        for clause in &ext.ensures {
            let what = format!(
                "the `extern` function `{}` ensures `{}`, and the compiler trusts it",
                ext.name,
                clause_text(clause)
            );
            let span = Span {
                expansion: ext.span.expansion,
                ..clause.span()
            };
            found.push(at(span, what));
        }
    }
    for (clause, name, span) in exported_requires(program) {
        let what = format!(
            "the exported function `{name}` requires `{}`, and a call from C proves nothing",
            clause_text(clause)
        );
        found.push(at(span, what));
    }
    found
}

/// Each clause of a type invariant in `program` that the compiler does not prove, such as the
/// pointer clause `valid(data, capacity)`. The audit counts the ones of `core` and `std`, as it
/// counts their trusted code.
pub fn trusted_invariant_clauses(program: &Program) -> Vec<Trusted> {
    let file = file_name(program);
    let mut found = Vec::new();
    for s in &program.structs {
        let trusted = s
            .invariants
            .iter()
            .filter(|c| !crate::hir::check::invariant_proofs::is_a_proved_clause(c));
        for clause in trusted {
            let span = clause.span();
            found.push(Trusted {
                file: file.clone(),
                line: span.line,
                column: span.column,
                what: format!(
                    "the invariant `{}` of `{}`, which the compiler does not prove",
                    clause_text(clause).replace("self.", ""),
                    s.name
                ),
            });
        }
    }
    found
}

/// A kind of code that a review reads. Each kind but `Declassify` is trusted code: code that the
/// compiler does not check. Code with none of those cannot forge a capability. `InvariantClause`
/// is a clause of a type invariant that the compiler does not prove. The audit counts it, and
/// `--no-trusted-code` does not refuse it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TrustedCode {
    UnsafeBlock,
    UnsafeFn,
    MlirBlock,
    ExternFn,
    ExternImpl,
    UnsafeImpl,
    InvariantClause,
    /// A call of `declassify`, which makes a secret value of `core::ct` public. The compiler
    /// checks it, so `--no-trusted-code` allows it.
    Declassify,
}

impl TrustedCode {
    /// The kind as the count line of the audit names `n` of it.
    fn counted(self, n: usize) -> String {
        let (one, many) = match self {
            TrustedCode::UnsafeBlock => ("`unsafe` block", "`unsafe` blocks"),
            TrustedCode::UnsafeFn => ("`unsafe fn`", "`unsafe fn`"),
            TrustedCode::MlirBlock => ("`mlir!` block", "`mlir!` blocks"),
            TrustedCode::ExternFn => ("`extern` function", "`extern` functions"),
            TrustedCode::ExternImpl => ("`extern impl`", "`extern impl`"),
            TrustedCode::UnsafeImpl => ("`unsafe impl`", "`unsafe impl`"),
            TrustedCode::InvariantClause => ("`invariant` clause", "`invariant` clauses"),
            TrustedCode::Declassify => ("call of `declassify`", "calls of `declassify`"),
        };
        format!("{n} {}", if n == 1 { one } else { many })
    }
}

/// Whether a call of `name` calls `declassify`, as `s.declassify()` or `Secret<u8>::declassify(s)`
/// does. The audit goes by the name, so it also lists a method of another type with this name.
fn is_declassify(name: &str) -> bool {
    name.rsplit("::").next() == Some("declassify")
}

/// Each use of trusted code in `program`: an `unsafe` block or an `unsafe fn` that the program
/// wrote, an `mlir!` block, an `extern` function, an `extern impl` and an `unsafe impl`. Also
/// each call of `declassify`. The span of each has the expansion id of its first token.
fn sites(program: &Program) -> Vec<(TrustedCode, Span, String)> {
    let mut found = Vec::new();
    let mut add = |kind: TrustedCode, span: Span, what: String| found.push((kind, span, what));
    for ext in &program.externs {
        let what = format!("the `extern` function `{}`, which runs C code", ext.name);
        add(TrustedCode::ExternFn, ext.span, what);
    }
    for ib in &program.impls {
        let header = match &ib.trait_name {
            Some(t) if t.as_ref() != "_inherent" => format!("impl {t} for {}", ib.target_type),
            _ => format!("impl {}", ib.target_type),
        };
        let span = ib.place.span;
        match (ib.is_unsafe, ib.is_extern) {
            (true, true) => add(
                TrustedCode::UnsafeImpl,
                span,
                format!("`unsafe extern {header}`, a claim that the compiler does not check"),
            ),
            (true, false) => add(
                TrustedCode::UnsafeImpl,
                span,
                format!("`unsafe {header}`, a claim that the compiler does not check"),
            ),
            (false, true) => add(
                TrustedCode::ExternImpl,
                span,
                format!("`extern {header}`, an impl outside the file of its type"),
            ),
            (false, false) => {}
        }
    }
    // A default method that the compiler copied from a trait into an impl is the trait's code.
    // It counts once, in the trait's file, below.
    let methods = program.impls.iter().flat_map(|ib| {
        ib.methods
            .iter()
            .filter(|m| !ib.copied_defaults.contains(&m.name))
    });
    let mut bodies: Vec<&[crate::syntax::Statement]> = Vec::new();
    for f in program.functions.iter().chain(methods) {
        if f.is_unsafe {
            add(
                TrustedCode::UnsafeFn,
                f.span,
                format!("`unsafe fn {}`", f.name),
            );
        }
        bodies.push(&f.body);
    }
    let defaults = program.traits.iter().flat_map(|t| t.methods.iter());
    bodies.extend(defaults.filter_map(|m| m.default_body.as_deref()));
    for body in bodies {
        crate::syntax::visit_exprs(body, &mut |e| match e {
            // The parser keeps the `{ .. }` of a closure as a block of this kind. The walk still
            // goes into it, so an `unsafe` block that the closure writes counts.
            Expr::UnsafeBlock(b) if !b.generated && b.task.is_none() && !b.closure_body => add(
                TrustedCode::UnsafeBlock,
                b.span,
                "an `unsafe` block".to_string(),
            ),
            // The compiler verified a block outside `unsafe`, so the audit leaves it out.
            Expr::InlineMlir(m) if crate::hir::check::safe_mlir::unverified(m).is_some() => {
                add(TrustedCode::MlirBlock, m.span, "an `mlir!` block".into())
            }
            Expr::MethodCall(m) if is_declassify(&m.method_name) => {
                add(TrustedCode::Declassify, m.span, DECLASSIFY.into())
            }
            Expr::FunctionCall(c) if is_declassify(&c.name) => {
                add(TrustedCode::Declassify, c.span, DECLASSIFY.into())
            }
            _ => {}
        });
    }
    found
}

/// The line of the audit for a call of `declassify`.
const DECLASSIFY: &str = "a call of `declassify` makes a secret value public";

/// Each use of trusted code in `program`, and each call of `declassify`, in the file of the
/// module that wrote it, and that module. See `sites`.
pub fn trusted_code<'p>(
    program: &'p Program,
    modules: &Modules<'p>,
) -> Vec<(TrustedCode, Trusted, &'p Program)> {
    let sites = sites(program).into_iter();
    sites
        .map(|(kind, at, what)| {
            let (writer, place) = written(program, at, modules);
            let what = match kind {
                TrustedCode::Declassify => what,
                _ => format!("trusted code: {what}"),
            };
            let trusted = Trusted {
                file: file_name(writer),
                line: place.line,
                column: place.column,
                what,
            };
            (kind, trusted, writer)
        })
        .collect()
}

/// The line of the audit for the trusted code of `core` and `std`, which it counts and does not
/// list. `None` when there is none.
pub fn library_count_line(
    counts: &std::collections::BTreeMap<TrustedCode, usize>,
) -> Option<String> {
    let parts: Vec<String> = counts.iter().map(|(k, n)| k.counted(*n)).collect();
    let (last, rest) = parts.split_last()?;
    let list = match rest.is_empty() {
        true => last.clone(),
        false => format!("{} and {last}", rest.join(", ")),
    };
    Some(format!(
        "core and std: {list} in the modules that this program uses, not listed. \
         `--audit-library` lists them"
    ))
}

/// E5003 for each use of trusted code, and for each `requires` of an `extern fn`, in a package
/// that `vxc --no-trusted-code` names. The code is in the package when a file of the package
/// wrote its first token, or when it is in a file of the package. Runs after macro expansion, so
/// the code that a macro writes counts too.
pub fn refused_trusted_code(programs: &[Program]) -> Vec<crate::diagnostic::Diagnostic> {
    let modules = modules(programs);
    let mut found = Vec::new();
    for program in programs {
        let mut sites: Vec<(Span, String)> = (sites(program).into_iter())
            .filter(|(kind, _, _)| *kind != TrustedCode::Declassify)
            .map(|(_, at, what)| (at, what))
            .collect();
        for (clause, name, at) in exported_requires(program) {
            let what = format!(
                "the `requires {}` of the exported function `{name}`, which a call from C does \
                 not prove",
                clause_text(clause)
            );
            sites.push((at, what));
        }
        for (at, what) in sites {
            let (writer, place) = written(program, at, &modules);
            // Point at the code in the file of the package. Code that a macro of another
            // package wrote is in the file of the package at the macro call.
            let (package, file, place, note) =
                match (&writer.no_trusted_code, &program.no_trusted_code) {
                    (Some(package), _) => (package, writer, place, None),
                    (None, Some(package)) => {
                        let i = at.expansion.checked_sub(1).map(|i| i as usize);
                        let call = i.and_then(|i| program.macro_call_sites[i]);
                        let note = (!std::ptr::eq(writer, program)).then(|| {
                            let file = file_name(writer);
                            let (line, column) = (place.line, place.column);
                            format!("a macro writes this code at {file}:{line}:{column}")
                        });
                        (package, program, call.unwrap_or(at), note)
                    }
                    (None, None) => continue,
                };
            let trusted = Trusted {
                file: file_name(file),
                line: place.line,
                column: place.column,
                what,
            };
            found.push((trusted, note, package, file));
        }
    }
    // Two calls of one macro write the same code.
    found.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    found.dedup_by(|a, b| (&a.0, &a.1) == (&b.0, &b.1));
    found
        .into_iter()
        .map(|(t, note, package, file)| {
            let mut d = crate::diagnostic::Diagnostic::error(format!(
                "`--no-trusted-code {package}` refuses trusted code in the package `{package}`, \
                 and this is {}",
                t.what
            ));
            d.code = Some(crate::diagnostic::DiagnosticCode::E5003);
            d.file = file.file.clone();
            d.source_span = Some(crate::diagnostic::SourceSpan::new(t.line, t.column, 1));
            match note {
                Some(note) => d.with_note(note),
                None => d,
            }
        })
        .collect()
}

/// Mark each module of a package that `vxc --no-trusted-code` names, by the package that the
/// loader found from the folder of its file. A name that is not a package of the compile is an
/// error.
pub fn mark_refused_packages(
    programs: &mut [Program],
    refused: &[String],
    packages: &[(String, std::path::PathBuf)],
) -> Result<(), String> {
    for name in refused {
        if !packages.iter().any(|(p, _)| p == name) {
            return Err(format!(
                "`--no-trusted-code {name}` names no package. Give the package with \
                 `--package {name}=DIR`"
            ));
        }
    }
    for p in programs {
        let package = (p.package.as_ref()).filter(|n| refused.iter().any(|r| r == n.as_ref()));
        p.no_trusted_code = package.cloned();
    }
    Ok(())
}

/// Whether `program` is a module of `core` or `std`: a file in their folders of the standard
/// library, whatever path imports it.
pub fn is_library(program: &Program) -> bool {
    program.standard_library && matches!(program.package.as_deref(), Some("core" | "std"))
}

impl TypeChecker<'_> {
    /// For `vxc --audit`: the code at `at` trusts a fact, as `what` says.
    pub(crate) fn note_trusted(&mut self, at: Span, what: String) {
        if self.speculating {
            return;
        }
        // Code that a macro of another file wrote is listed in that file.
        let ours = self.errors.file.as_ref();
        let i = at.expansion.checked_sub(1).map(|i| i as usize);
        let home = ours
            .zip(i)
            .and_then(|(f, i)| self.env.macro_homes.get(f)?.get(i)?.as_ref());
        let place = ours
            .zip(i)
            .and_then(|(f, i)| *self.env.macro_written_at.get(f)?.get(i)?);
        let at = place.unwrap_or(at);
        let file = (home.or(ours)).map_or_else(|| "?".to_string(), |f| f.to_string());
        if let Some(trusted) = &mut self.trusted {
            trusted.insert(Trusted {
                file,
                line: at.line,
                column: at.column,
                what,
            });
        }
    }
}

/// E5003 for each `.vxlib` file that vxc reads for a module of a package that
/// `vxc --no-trusted-code` names. The checks for trusted code cannot read the compiled code in a
/// `.vxlib`. A module is in the package when its name starts with the name of the package, or
/// when its file is in the directory of the package.
pub fn refused_interfaces(
    interfaces: &[(crate::symbol::Symbol, std::path::PathBuf)],
    refused: &[String],
    packages: &[(String, std::path::PathBuf)],
) -> Vec<crate::diagnostic::Diagnostic> {
    let canonical = |p: &std::path::Path| std::fs::canonicalize(p).ok();
    let mut found = Vec::new();
    for (module, file) in interfaces {
        let path = module.as_ref();
        let file_canonical = canonical(file);
        let in_directory = |name: &str| {
            let dirs = packages.iter().filter(|(p, _)| p == name);
            dirs.filter_map(|(_, dir)| canonical(dir))
                .any(|dir| file_canonical.as_ref().is_some_and(|f| f.starts_with(&dir)))
        };
        let Some(package) = refused.iter().find(|name| {
            path == name.as_str() || path.starts_with(&format!("{name}::")) || in_directory(name)
        }) else {
            continue;
        };
        let mut d = crate::diagnostic::Diagnostic::error(format!(
            "`--no-trusted-code {package}` refuses trusted code in the package `{package}`, and \
             this is a `.vxlib` file. vxc cannot check the code in a `.vxlib`. To compile \
             `{module}` from its source, remove the file"
        ));
        d.code = Some(crate::diagnostic::DiagnosticCode::E5003);
        d.file = Some(file.to_string_lossy().as_ref().into());
        found.push(d);
    }
    found
}

/// The line of `vxc --audit` for a `.vxlib` file that the program uses. The audit cannot read the
/// compiled code in the file.
pub fn not_audited(file: &std::path::Path) -> String {
    format!(
        "{}: the audit cannot read the code in this `.vxlib`. A `.vxlib` holds compiled function \
         bodies and no source. Compile the module from its source to audit it",
        file.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `.vxlib` file is in the package `pkg` when the name of its module starts with `pkg::`,
    /// or when the file is in the directory of `pkg`. `--no-trusted-code pkg` refuses it then.
    #[rstest::rstest]
    #[case::named_in_the_package("pkg::evil", false, true)]
    #[case::in_the_directory_of_the_package("evil", true, true)]
    #[case::neither("evil", false, false)]
    fn no_trusted_code_refuses_the_vxlib_files_of_its_package(
        #[case] module: &str,
        #[case] in_directory: bool,
        #[case] refused: bool,
    ) {
        let package = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let dir = if in_directory { &package } else { &elsewhere };
        let file = dir.path().join("evil.vxlib");
        std::fs::write(&file, "").unwrap();
        let packages = [("pkg".to_string(), package.path().to_path_buf())];
        let errors = refused_interfaces(&[(module.into(), file)], &["pkg".to_string()], &packages);
        assert_eq!(errors.len(), usize::from(refused), "{errors:?}");
    }
}
