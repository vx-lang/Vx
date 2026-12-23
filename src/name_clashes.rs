//===- name_clashes.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Two modules of one compile declaring the same top-level name. Every declaration lands in one
// global namespace, so each copy but one is renamed, in the module that declares it and in every
// module that sees it.
//
// A module sees its own declaration of a name first. A module that declares none sees the
// declarations of its direct imports next, and only when they declare none, what its direct
// imports see. If it sees more than one declaration, the name is ambiguous there, and an error if
// that module uses it. This is how a local item shadows a glob import in Rust, and how a glob
// import does not bring in the imports of its module. Through an import, a module sees only an
// item that it can name: a `pub` one, or a `pkg` one of its own package.
//
// A C function in an `extern` block cannot be renamed, so a Vx function with its name is renamed
// in every module, and the modules that see only the C function call it. An `extern fn` with the
// name of a C function is an error, because the object file must export it under its own name.
//
//===----------------------------------------------------------------------===//
use crate::gid::Visibility;
use crate::lexer::{Token, TokenTypeBase};
use crate::symbol::Symbol;
use crate::syntax::Program;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// What a name stands for in one module that has to be re-parsed.
#[derive(Debug, Clone, PartialEq)]
pub enum Rename {
    /// A declaration that lost its plain name: every use becomes this.
    To(String),
    /// Two declarations, both seen through imports. Using the name is an error.
    Ambiguous(Vec<Symbol>),
}

/// The renames each module needs, by module name. A module missing here is parsed as written.
pub type Plan = HashMap<Symbol, HashMap<Symbol, Rename>>;

/// C functions that the lowering calls for a heap block or a task. A Vx function with one of
/// these names is renamed, as if an `extern` block declared the name.
const C_FUNCTIONS_THE_COMPILER_CALLS: &[&str] = &["malloc", "realloc", "aligned_alloc", "free"];

/// Names the compiler looks up by spelling, so the stdlib's declaration cannot be renamed.
const NAMES_THE_COMPILER_USES: &[&str] = &[
    "Option", "Result", "Vec", "String", "Copy", "Closure0", "Closure1", "Closure2", "Closure3",
];

fn module_name(path: &[Symbol]) -> Symbol {
    path.iter()
        .map(|s| s.as_ref())
        .collect::<Vec<_>>()
        .join("::")
        .as_str()
        .into()
}

fn declared_names(p: &Program) -> impl Iterator<Item = &Symbol> {
    p.structs
        .iter()
        .map(|s| &s.name)
        .chain(p.enums.iter().map(|e| &e.name))
        .chain(p.traits.iter().map(|t| &t.name))
        .chain(p.functions.iter().map(|f| &f.name))
}

/// The renamed spelling: the declaring module, then the name. It is still one identifier.
/// A program file's module name is its path, so only the file name without its extension is used.
pub(crate) fn renamed(module: &Symbol, name: &Symbol) -> String {
    let module = module.as_ref().replace("::", "_");
    let stem = std::path::Path::new(&module)
        .file_stem()
        .map_or(module.as_str(), |s| s.to_str().unwrap_or(&module));
    let stem: String = stem
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect();
    format!("{stem}__{name}")
}

/// Which modules need re-parsing, and with what. `roots` are the modules nobody imports (the
/// program, `--machine` and `--host` files); one of them keeps its plain name when it declares
/// the clashing name.
pub fn plan(programs: &[Program], roots: &[Symbol]) -> Result<Plan, String> {
    // Sorted, so the copy that keeps its name does not depend on the order modules loaded in.
    let mut declarers: BTreeMap<&Symbol, Vec<&Symbol>> = BTreeMap::new();
    for p in programs {
        for name in declared_names(p).collect::<BTreeSet<_>>() {
            declarers.entry(name).or_default().push(&p.module_path);
        }
    }
    let c_functions: BTreeSet<&Symbol> = programs
        .iter()
        .flat_map(|p| p.externs.iter().map(|e| &e.name))
        .chain(
            programs
                .iter()
                .flat_map(|p| p.functions.iter().map(|f| &f.name))
                .filter(|name| C_FUNCTIONS_THE_COMPILER_CALLS.contains(&name.as_ref())),
        )
        .filter(|name| {
            programs
                .iter()
                .any(|p| p.functions.iter().any(|f| &f.name == *name))
        })
        .collect();
    // A C program calls an exported function by its name, so the compiler cannot rename it.
    for p in programs {
        for f in &p.functions {
            if f.exported && c_functions.contains(&f.name) {
                let file = f.file.as_ref().unwrap_or(&p.module_path);
                return Err(format!(
                    "{file}:{}: the exported function `{name}` cannot keep its name, because the C \
                     function `{name}` has that name. Choose another name",
                    f.span.line,
                    name = f.name
                ));
            }
        }
    }
    let clashes = declarers
        .into_iter()
        .filter(|(name, mods)| mods.len() > 1 || c_functions.contains(name));

    let by_name: HashMap<&Symbol, &Program> =
        programs.iter().map(|p| (&p.module_path, p)).collect();
    let mut plan = Plan::new();
    for (name, mut mods) in clashes {
        mods.sort();
        let root_declarers: Vec<&&Symbol> = mods.iter().filter(|m| roots.contains(m)).collect();
        let keeper = if c_functions.contains(name) {
            None
        } else if root_declarers.len() > 1 {
            // Peer inputs, such as a `--machine` file and the program; the declaration check
            // reports those.
            continue;
        } else {
            Some(root_declarers.first().map_or(mods[0], |m| **m))
        };
        if let Some(lost) = mods.iter().find(|m| Some(**m) != keeper) {
            let keeper = keeper.map_or("an `extern` block".to_string(), |k| format!("`{k}`"));
            if NAMES_THE_COMPILER_USES.contains(&name.as_ref()) {
                return Err(format!(
                    "`{name}` is declared by both {keeper} and `{lost}`; the compiler looks up \
                     the standard library's `{name}` by name, so no other module may declare one"
                ));
            }
        }
        let mut seen: HashMap<&Symbol, BTreeSet<&Symbol>> = HashMap::new();
        for p in programs {
            let declarers = sees(
                &p.module_path,
                name,
                &by_name,
                &mut seen,
                &mut HashSet::new(),
            );
            let rename = match declarers.len() {
                0 => continue,
                1 => {
                    let d = *declarers.iter().next().unwrap();
                    if Some(d) == keeper {
                        continue;
                    }
                    Rename::To(renamed(d, name))
                }
                _ => Rename::Ambiguous(declarers.into_iter().cloned().collect()),
            };
            plan.entry(p.module_path.clone())
                .or_default()
                .insert(name.clone(), rename);
        }
    }
    Ok(plan)
}

/// The declarations of `name` that `module` sees.
fn sees<'p>(
    module: &'p Symbol,
    name: &Symbol,
    by_name: &HashMap<&'p Symbol, &'p Program>,
    memo: &mut HashMap<&'p Symbol, BTreeSet<&'p Symbol>>,
    visiting: &mut HashSet<&'p Symbol>,
) -> BTreeSet<&'p Symbol> {
    if let Some(done) = memo.get(module) {
        return done.clone();
    }
    // An interface-only import, or a cycle back to a module still being worked out.
    let Some(p) = by_name.get(module) else {
        return BTreeSet::new();
    };
    if !visiting.insert(module) {
        return BTreeSet::new();
    }
    let out = if declared_names(p).any(|n| n == name) {
        BTreeSet::from([&p.module_path])
    } else if p.externs.iter().any(|e| &e.name == name) {
        // The C function, which keeps its name.
        BTreeSet::new()
    } else {
        // The declarations of the direct imports, and those that the imports see.
        let mut declared = BTreeSet::new();
        let mut through = BTreeSet::new();
        for import in &p.imports {
            let imported = module_name(&import.path);
            if let Some((key, _)) = by_name.get_key_value(&imported) {
                let seen = sees(key, name, by_name, memo, visiting);
                let to = if seen.contains(key) {
                    &mut declared
                } else {
                    &mut through
                };
                to.extend(seen.into_iter().filter(|d| may_use(by_name[d], name, p)));
            }
        }
        if declared.is_empty() {
            through
        } else {
            declared
        }
    };
    visiting.remove(module);
    memo.insert(module, out.clone());
    out
}

/// Whether `user` may use the declaration of `name` in `declarer`: a function, a type, a trait or
/// a constant that is `pub`, or `pkg` in the package of `user`.
fn may_use(declarer: &Program, name: &Symbol, user: &Program) -> bool {
    let functions = declarer.functions.iter().map(|f| (&f.name, f.visibility));
    let structs = declarer.structs.iter().map(|s| (&s.name, s.visibility));
    let enums = declarer.enums.iter().map(|e| (&e.name, e.visibility));
    let traits = declarer.traits.iter().map(|t| (&t.name, t.visibility));
    let consts = declarer.consts.iter().map(|c| (&c.name, c.visibility));
    let mut items = functions
        .chain(structs)
        .chain(enums)
        .chain(traits)
        .chain(consts);
    let Some((_, level)) = items.find(|(n, _)| *n == name) else {
        return true;
    };
    match level {
        Visibility::Public => true,
        Visibility::Package => declarer.package.is_some() && declarer.package == user.package,
        Visibility::Private => false,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Scope {
    Paren,
    Block,
    /// An `enum` body: a name at this level is a variant.
    EnumBody,
    /// An `impl` or `trait` body: `fn name` here is a method.
    ItemBody,
    /// A `macro_rules` body. An `impl` or `trait` that it writes is an item of the file.
    Macro,
}

fn is_trivia<S, C>(kind: &TokenTypeBase<S, C>) -> bool {
    matches!(
        kind,
        TokenTypeBase::Comment(_) | TokenTypeBase::DocComment(_) | TokenTypeBase::Whitespace(_)
    )
}

/// Apply one module's renames to its tokens. Only a use of a top-level name is renamed: a field
/// or method (after `.` or `::`), a variant, a method declaration, a struct field and an import
/// path keep their spelling.
pub fn rename_tokens<'a>(
    tokens: &mut [Token<'a>],
    renames: &'a HashMap<Symbol, Rename>,
) -> Result<(), String> {
    let mut scopes: Vec<Scope> = Vec::new();
    let mut next_brace: Option<Scope> = None;
    let mut in_import = false;
    let mut prev: Option<usize> = None;
    for i in 0..tokens.len() {
        if is_trivia(&tokens[i].kind) {
            continue;
        }
        let top_level = scopes.is_empty();
        let item_level = top_level || scopes == [Scope::Macro, Scope::Block];
        match &tokens[i].kind {
            TokenTypeBase::Import => in_import = true,
            TokenTypeBase::Semicolon => in_import = false,
            TokenTypeBase::MacroRules if top_level => next_brace = Some(Scope::Macro),
            TokenTypeBase::Enum if top_level => next_brace = Some(Scope::EnumBody),
            TokenTypeBase::Impl | TokenTypeBase::Trait if item_level => {
                next_brace = Some(Scope::ItemBody)
            }
            TokenTypeBase::LeftBrace => scopes.push(next_brace.take().unwrap_or(Scope::Block)),
            TokenTypeBase::LeftParen | TokenTypeBase::LeftBracket => scopes.push(Scope::Paren),
            TokenTypeBase::RightBrace | TokenTypeBase::RightParen | TokenTypeBase::RightBracket => {
                scopes.pop();
            }
            TokenTypeBase::Identifier(text) if !in_import => {
                let Some(rename) = renames.get(*text) else {
                    prev = Some(i);
                    continue;
                };
                let prev_kind = prev.map(|p| &tokens[p].kind);
                let next_kind = tokens[i + 1..]
                    .iter()
                    .map(|t| &t.kind)
                    .find(|k| !is_trivia(k));
                let scope = scopes.last().copied();
                let member = matches!(
                    prev_kind,
                    Some(TokenTypeBase::Dot | TokenTypeBase::DoubleColon)
                );
                let variant = scope == Some(Scope::EnumBody);
                let method =
                    scope == Some(Scope::ItemBody) && matches!(prev_kind, Some(TokenTypeBase::Fn));
                let field = scope == Some(Scope::Block)
                    && matches!(next_kind, Some(TokenTypeBase::Colon))
                    && matches!(
                        prev_kind,
                        Some(TokenTypeBase::LeftBrace | TokenTypeBase::Comma)
                    );
                if !(member || variant || method || field) {
                    match rename {
                        Rename::To(new) => tokens[i].kind = TokenTypeBase::Identifier(new),
                        Rename::Ambiguous(from) => {
                            let mut from: Vec<String> =
                                from.iter().map(|m| format!("`{m}`")).collect();
                            let last = from.pop().unwrap_or_default();
                            let (all, each) = if from.len() == 1 {
                                ("both ", "both")
                            } else {
                                ("", "each of them")
                            };
                            return Err(format!(
                                "line {}: `{text}` is declared by {all}{} and {last}, and this \
                                 module sees {each} through its imports",
                                tokens[i].line,
                                from.join(", ")
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
        prev = Some(i);
    }
    Ok(())
}
