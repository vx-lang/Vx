//===- pipeline.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the end-to-end compilation pipeline architecture.
// It structures the execution order of the lexer, parser, resolver, semantic
// analyzer, borrow checker, and code generator, providing a clean interface for
// invoking the compiler on a project.
//
//===----------------------------------------------------------------------===//
use crate::config::Schedule;
use crate::diagnostic::DiagnosticLevel;
use crate::hir::{GlobalAstEnv, TypeChecker};
use crate::lexer::Lexer;
use crate::metadata::VxMetadata;
#[cfg(debug_assertions)]
use crate::parallel_architecture_verifier::verify_arch::*;
use crate::parser::MacroExpander;
use crate::parser::Parser;
use crate::session::{GlobalSession, LocalWorkerState};
use crate::syntax::VxModule;
use rayon::prelude::*;

/// The central orchestrator for the parallel compiler frontend.
use crate::syntax;

#[derive(Debug)]
pub enum PipelineError {
    IO(String),
    Parse(String),
    Semantic(String),
    Codegen(String),
    /// Checking found `count` errors, which it has printed. `in_declarations` says the check of
    /// the whole program's declarations found them, before any body was checked. The driver
    /// ends a failed compile with the same line whether it ran in parallel or not.
    Failed {
        count: usize,
        in_declarations: bool,
    },
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PipelineError::IO(msg) => write!(f, "IO Error: {}", msg),
            PipelineError::Parse(msg) => write!(f, "Parse Error: {}", msg),
            PipelineError::Semantic(msg) => write!(f, "Semantic Error: {}", msg),
            PipelineError::Codegen(msg) => write!(f, "{msg}"),
            PipelineError::Failed { count, .. } => {
                write!(f, "Semantic check failed: {count} error(s) emitted")
            }
        }
    }
}

/// The pipeline's progress chatter, suppressible with `VX_PIPELINE_QUIET=1`.
///
/// EVAL-ONLY (#295/#296). Some of these `println!`s sit *inside* rayon parallel-fors -- `parse_phase`
/// emits one per module -- and `println!` takes the global stdout mutex, so each is a serialisation
/// point in the region whose scaling the paper measures. Diagnostics (`Error:` / `Warning:`) are
/// deliberately left unguarded: a corpus that stops compiling must stay visible even under a quiet
/// measurement run.
macro_rules! chatter {
    ($($t:tt)*) => {
        if !crate::intern_mode::quiet() {
            println!($($t)*);
        }
    };
}

/// Whose diagnostics reach the user.
///
/// A compile reports what is wrong with the program it was asked to build, not with the libraries
/// that program imports. Those are checked when they are compiled on their own, and a consumer who
/// cannot edit them can do nothing with the report. The sequential driver draws the same line, by
/// throwing away whatever its import pass found, so the parallel frontend has to draw it too --
/// otherwise `-j` refuses programs that build without it.
#[derive(Clone)]
pub enum Reported {
    /// Every module handed over: the file-path entry points, whose caller named each file itself.
    EveryModule,
    /// One module, under the name the loader stored it by, which is the raw file name for an entry
    /// module. This is `vxc -j`, where every other module arrived by following an import.
    OnlyEntry(crate::symbol::Symbol),
}

/// The parallel frontend run to completion — through the reconciliation barrier and the Phase 6
/// SIMD patch — with every artefact codegen needs still in hand.
///
/// One definition, three consumers ([`compile_pipeline`], [`compile_pipeline_type_stream`],
/// [`compile_pipeline_mlir`]), because a frontend that three entry points each spell out
/// separately is a frontend whose entry points measure different compilers.
struct Frontend {
    modules: Vec<VxModule>,
    session: std::sync::Arc<GlobalSession>,
    /// The declared memory sub-spaces, harvested from the env before it goes out of scope.
    ///
    /// `GlobalAstEnv` borrows the signature-only module clones it was built from, so it cannot
    /// outlive them and cannot travel in this struct. Codegen wants exactly one thing from it, so
    /// the answer travels instead of the env.
    subspaces: Vec<crate::codegen::flat::SubspaceInfo>,
    /// Same travel pattern as `subspaces`: the declared-arch table for `vx.spawn` stamping
    /// (Vx#352), extracted from the env because the env cannot leave the frontend.
    topo_archs: Vec<(i64, crate::codegen::flat::DeclaredArch)>,
    /// Same again: `arch::local_device_aliases`, for the `vx.local_devices` module attribute.
    local_devices: Vec<(i32, i32)>,
    checks: Vec<FunctionCheck>,
    /// Warnings the checks found, held rather than printed. See [`report_warnings`].
    warnings: Vec<crate::diagnostic::Diagnostic>,
    /// Per-check patched type streams, index-aligned with `checks`.
    type_streams: Vec<(usize, Vec<crate::gid::TypeId>)>,
    merged_arenas: MergedArenas,
}

/// The reconciled global arenas from the barrier: `(slow path, generics, generics offsets)`.
type MergedArenas = (
    Vec<crate::gid::UnboundedFunctionMetadata>,
    Vec<crate::gid::TypeId>,
    Vec<(usize, usize)>,
);

fn run_frontend(
    file_paths: &[String],
    sched: Schedule,
    intern_mode: crate::intern_mode::InternMode,
) -> Result<Frontend, PipelineError> {
    // Phase timing (#297), so a sweep can attribute wall clock to serial vs parallel work rather
    // than inferring it from a plateau.
    let modules = crate::intern_mode::timed("parse", || parse_phase(file_paths, sched))?;
    // Every file here was named by the caller, so every file's diagnostics are its concern.
    let frontend = run_frontend_on(
        modules,
        sched,
        intern_mode,
        false,
        false,
        Reported::EveryModule,
    )?;
    // Nothing declines on this path, so there is no second compile to print them again.
    report_warnings(&frontend.warnings);
    Ok(frontend)
}

/// The frontend from macro expansion on, for modules a caller has already parsed. The file-path
/// entry above parses exactly the files it is given; `vxc -j` loads modules through
/// `ModuleLoader`, which follows imports. Both then run this.
fn run_frontend_on(
    mut modules: Vec<VxModule>,
    sched: Schedule,
    intern_mode: crate::intern_mode::InternMode,
    auto_schedule_levels: bool,
    bounds_checks: bool,
    reported: Reported,
) -> Result<Frontend, PipelineError> {
    use crate::intern_mode::timed;
    timed("macro_expand", || {
        macro_expansion_phase(&mut modules, sched)
    })?;
    // Trusted code in a package that `--no-trusted-code` names. After expansion, so the code
    // that a macro writes counts too.
    let refused = crate::hir::check::audit::refused_trusted_code(&modules);
    if !refused.is_empty() {
        for d in &refused {
            eprintln!("{d}");
        }
        return Err(PipelineError::Failed {
            count: refused.len(),
            in_declarations: true,
        });
    }
    // Every function names its file, so a diagnostic found while checking it names the file
    // too, wherever the check runs from. A struct names its file, because only that file can
    // change the fields of a type with an invariant. After expansion, which adds functions.
    for m in &mut modules {
        m.name_file_on_items();
    }
    // `name_resolution_phase` hands back the symbol map so the freeze point can reuse it instead of
    // rebuilding it (c4c35e31); the timing wrapper carries the value through.
    let symbol_map = timed("name_resolution", || {
        name_resolution_phase(&mut modules, sched)
    });

    // Sequential global registry build and cycle detection (the freeze point). Builds the frozen
    // nominal-type registry from the resolved modules; an infinite-sized recursive struct (a
    // by-value cycle) fails here.
    let registry = timed("registry_freeze", || {
        build_frozen_registry_with(&modules, &symbol_map)
    })?;
    chatter!(
        "Built Global Immutable Registry ({} types)",
        registry.layouts.len()
    );
    let session = std::sync::Arc::new(
        GlobalSession::with_registry(1, registry)
            .in_intern_mode(intern_mode)
            .auto_schedule_levels(auto_schedule_levels)
            .bounds_checks(bounds_checks),
    );
    #[cfg(debug_assertions)]
    verify_phase_2_registry(&session.registry);

    // Timed separately from `env_build` rather than folded into it: this is a deep clone of every
    // module's signatures, its cost is proportional to the whole program, and it is serial. Left
    // untimed it showed up only as part of the phase table's `unaccounted` remainder, which is where
    // serial work goes to hide from an Amdahl estimate.
    // A deep clone of every module's signatures, and there is nothing sequential about it: each
    // module's clone is independent. It stayed serial only because it was written before the phase
    // had a name, and it did not look like a phase. At 1,000 modules on 48 cores it was 16 ms of a
    // 265 ms compile -- 6%, entirely on the critical path, for a `map`.
    let env_modules: Vec<VxModule> = timed("sig_clone", || {
        if sched.is_seq() {
            modules.iter().map(|m| m.clone_signature()).collect()
        } else {
            modules.par_iter().map(|m| m.clone_signature()).collect()
        }
    });
    let mut env = timed("env_build", || GlobalAstEnv::build(&env_modules));
    // `clone_signature` above strips non-generic function bodies, so `build` could not summarize
    // their return provenance (#243). Refill from the full modules (bodies intact) before the
    // parallel check reads it. The map is frozen after this point — the per-function checkers only
    // read it, preserving the lock-free `type_check_phase`.
    timed("return_prov", || env.annotate_return_provenances(&modules));
    // The bodies compile-time evaluation runs, for the same reason: `clone_signature` above
    // strips them, so an `assert` calling a function in the same module had nothing to walk.
    // Only what a `comptime` block or an `assert` can reach is copied.
    timed("comptime_bodies", || env.annotate_comptime_bodies(&modules));

    // Before any body: a body checked against an ambiguous declaration table has been checked
    // against a coin flip.
    // One file among the modules: a module read from none, such as the native host, does not
    // make the program several files.
    let whole_program_file = {
        let mut files = modules.iter().filter_map(|m| m.file.as_deref());
        match (files.next(), files.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        }
    };
    let warnings = timed("decl_check", || {
        declaration_check_phase(&session, &env, &modules, whole_program_file)
    })?;
    // Found before the checks rename calls to generic instances, and reported after them only if
    // they found no error, as in the driver.
    let mut unused_functions = crate::diagnostic::DiagnosticsVec::new();
    for m in modules.iter().filter(|m| match &reported {
        Reported::EveryModule => true,
        Reported::OnlyEntry(name) => m.module_path == *name,
    }) {
        crate::hir::check::unused_functions::warn_functions_nothing_calls(m, &mut unused_functions);
    }

    let Checked {
        mut checks,
        mut warnings,
    } = timed("type_check", || {
        type_check_phase(&mut modules, &session, &env, sched, &reported, warnings)
    })?;
    warnings.extend(unused_functions.inner);
    let (merged_slow, merged_gen, merged_off, slow_mappings, gen_mappings) =
        timed("dedup_barrier", || deduplication_phase(&checks, &session));

    let mut type_streams = timed("stream_extract", || extract_type_streams(&mut checks));
    timed("simd_patch", || {
        simd_patch_phase(&mut type_streams, &slow_mappings, &gen_mappings, sched)
    });

    Ok(Frontend {
        modules,
        session,
        warnings,
        subspaces: crate::codegen::flat::subspaces_from_env(&env),
        topo_archs: crate::codegen::flat::topo_archs_from_env(&env),
        local_devices: crate::codegen::flat::local_devices_from_env(&env),
        checks,
        type_streams,
        merged_arenas: (merged_slow, merged_gen, merged_off),
    })
}

pub fn compile_pipeline(file_paths: &[String]) -> Result<(), PipelineError> {
    let Frontend {
        mut modules,
        session,
        mut checks,
        type_streams,
        merged_arenas: (merged_slow, merged_gen, merged_off),
        ..
    } = run_frontend(
        file_paths,
        Schedule::Parallel,
        crate::intern_mode::InternMode::Deferred,
    )?;

    let _epoch_2_session = std::sync::Arc::new(crate::session::GlobalSession {
        epoch: 2,
        intern_mode: session.intern_mode,
        auto_schedule_levels: session.auto_schedule_levels,
        bounds_checks: session.bounds_checks,
        registry: session.registry.clone(),
        slow_path_arena: std::sync::Arc::new(merged_slow),
        generics_arena: std::sync::Arc::new(merged_gen),
        generics_offsets: std::sync::Arc::new(merged_off),
    });

    #[cfg(debug_assertions)]
    verify_phase_4_deduplication(
        &_epoch_2_session.generics_arena,
        &_epoch_2_session.generics_offsets,
        &_epoch_2_session.slow_path_arena,
    );

    #[cfg(debug_assertions)]
    {
        let patched_stream: Vec<crate::gid::TypeId> = type_streams
            .iter()
            .flat_map(|(_, stream)| stream.clone())
            .collect();
        verify_phase_6_simd_patch(&patched_stream, &session);
    }

    codegen_and_metadata_phase(&mut modules, &mut checks, type_streams)?;

    #[cfg(debug_assertions)]
    {
        // Every worker holds an `Arc<GlobalSession>` clone, so the epoch-1 session cannot be the last
        // reference until the check results are gone. Dropping them here is what the verification is
        // actually checking: nothing outlives the epoch it was minted in.
        drop(checks);
        let weak_session = std::sync::Arc::downgrade(&session);
        drop(session);
        verify_phase_5_epoch_advance(weak_session);
    }

    Ok(())
}

/// Run the frontend through the Phase 6 SIMD patch and return the flattened, patched flat type
/// stream — the 256-bit GIDs each worker lowered from its functions' type references (via
/// `emit_function_type_gids`), interned and remapped local->global. Exposed for determinism
/// testing: because GIDs are content hashes (module + symbol), not scheduling-dependent counters,
/// the same files must produce the same GID stream regardless of `rayon`'s scheduling.
pub fn compile_pipeline_type_stream(
    file_paths: &[String],
) -> Result<Vec<crate::gid::TypeId>, PipelineError> {
    compile_pipeline_type_stream_with(file_paths, Schedule::Parallel)
}

/// [`compile_pipeline_type_stream`] with the schedule chosen at run time.
pub fn compile_pipeline_type_stream_with(
    file_paths: &[String],
    sched: Schedule,
) -> Result<Vec<crate::gid::TypeId>, PipelineError> {
    compile_pipeline_type_stream_in(file_paths, sched, crate::intern_mode::InternMode::Deferred)
}

/// [`compile_pipeline_type_stream_with`] with the interning strategy chosen too.
///
/// A parameter rather than a process-global (Vx#381): the strategy is a per-compilation fact, and
/// a harness that compares two of them must be able to run both without one leaking into the other.
pub fn compile_pipeline_type_stream_in(
    file_paths: &[String],
    sched: Schedule,
    intern_mode: crate::intern_mode::InternMode,
) -> Result<Vec<crate::gid::TypeId>, PipelineError> {
    Ok(run_frontend(file_paths, sched, intern_mode)?
        .type_streams
        .into_iter()
        .flat_map(|(_, stream)| stream)
        .collect())
}

/// Compile to MLIR text through the parallel frontend and the parallel flat emitter (#311).
///
/// `Ok(None)` is a *decline*, not a failure: the flat subset does not cover every construct, and a
/// program outside it has no MLIR on this path. `vxc` answers a decline by falling back to the AST
/// walk; a measurement harness should answer it by reporting that the corpus was not compiled,
/// rather than by timing a pipeline that quietly emitted nothing.
pub fn compile_pipeline_mlir(file_paths: &[String]) -> Result<Option<String>, PipelineError> {
    compile_pipeline_mlir_with(file_paths, Schedule::Parallel)
}

/// [`compile_pipeline_mlir`] with the schedule chosen at run time.
///
/// The sequential baseline is a *flag*, not a build. Measuring "parallel versus not" by editing the
/// source between runs means the two numbers come from two binaries, and every unrelated change in
/// between silently joins the comparison. One binary, one corpus, one flag.
pub fn compile_pipeline_mlir_with(
    file_paths: &[String],
    sched: Schedule,
) -> Result<Option<String>, PipelineError> {
    compile_pipeline_mlir_in(file_paths, sched, crate::intern_mode::InternMode::Deferred)
}

/// [`compile_pipeline_mlir_with`] with the interning strategy chosen too. See
/// [`compile_pipeline_type_stream_in`] for why it is a parameter.
pub fn compile_pipeline_mlir_in(
    file_paths: &[String],
    sched: Schedule,
    intern_mode: crate::intern_mode::InternMode,
) -> Result<Option<String>, PipelineError> {
    let modules = crate::intern_mode::timed("parse", || parse_phase(file_paths, sched))?;
    compile_modules_mlir_in(
        modules,
        sched,
        intern_mode,
        false,
        false,
        Reported::EveryModule,
    )
}

/// [`compile_pipeline_mlir_in`] for modules a caller has already parsed and not yet expanded:
/// what `vxc -j` hands over once its loader has followed the imports. The parse is the caller's
/// to time under the `parse` phase; everything after it is timed here.
pub fn compile_modules_mlir_in(
    modules: Vec<VxModule>,
    sched: Schedule,
    intern_mode: crate::intern_mode::InternMode,
    auto_schedule_levels: bool,
    bounds_checks: bool,
    reported: Reported,
) -> Result<Option<String>, PipelineError> {
    let Frontend {
        modules,
        session,
        subspaces,
        topo_archs,
        local_devices,
        mut checks,
        warnings,
        type_streams,
        merged_arenas,
    } = run_frontend_on(
        modules,
        sched,
        intern_mode,
        auto_schedule_levels,
        bounds_checks,
        reported,
    )?;
    let text = crate::intern_mode::timed("codegen", || {
        codegen_mlir_phase(
            &modules,
            &mut checks,
            &subspaces,
            &topo_archs,
            &local_devices,
            &session,
            merged_arenas,
            sched,
        )
    })?;
    // Only now, once codegen has answered, are the warnings this frontend found printed. A
    // decline means the driver recompiles the program through the sequential path, which finds
    // them again -- printing here as well would show every one of them twice.
    if text.is_some() {
        report_warnings(&warnings);
    }

    // Freeing a compile is not free, and it is not noise. A compile of this corpus holds ~1,600
    // `LocalWorkerState`s and every module's AST, all allocated across the worker threads and all
    // released here on one. It is charged explicitly rather than left in the phase table's
    // `unaccounted` remainder, because a serial cost proportional to program size is exactly what an
    // Amdahl estimate needs to see, and because it is the one phase that gets *worse* with more
    // threads: memory allocated on one thread and freed on another is the expensive case for an
    // allocator, and more workers means more of it.
    crate::intern_mode::timed("teardown", move || {
        // Free on the threads that allocated, rather than all of it on this one (#315).
        //
        // These three hold essentially the whole compile: ~1,600 `LocalWorkerState`s with their
        // type streams and side tables, every module's AST, and the per-function GID streams. All
        // of it was allocated across the worker threads. Releasing it on a single thread makes
        // almost every free a *remote* free -- the block returns to another thread's list instead
        // of the freeing thread's cache -- which is why teardown was the one phase that got slower
        // as workers were added.
        //
        // `for_each(drop)` hands each element back to a worker to destroy. rayon gives no guarantee
        // that an element lands on the thread that built it, so this is not a proof of locality; it
        // is the cheap experiment that says whether locality is what costs, and it spreads the work
        // regardless.
        if sched.is_seq() {
            drop(checks);
            drop(modules);
            drop(type_streams);
        } else {
            checks.into_par_iter().for_each(drop);
            modules.into_par_iter().for_each(drop);
            type_streams.into_par_iter().for_each(drop);
        }
        drop(subspaces);
        drop(topo_archs);
        drop(session);
    });
    Ok(text)
}

/// The module path a file is known by: its stem, so `.../m0.vx` is the module `m0`.
///
/// This is the name an `import` can write, which is the whole point. `ModuleLoader` — the loader
/// `vxc` actually ships — stores an imported module under its *import path* (`a::b`), reserving the
/// raw filename for the entry module alone, because nothing imports the entry module. The pipeline
/// used to store the full filesystem path for every module, which no `import` statement can ever
/// name and which `resolve_nominal` therefore can never match: a corpus compiled through the
/// pipeline could not make a cross-module type reference at all.
///
/// A flat file list carries no search root, so a nested `a/b.vx -> a::b` cannot be recovered here;
/// the stem is the rule that agrees with the loader for the layout the pipeline is given. Two files
/// with the same stem would be one module with one hash, so [`parse_phase`] rejects that outright
/// rather than silently merging them.
fn module_path_of(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}

fn parse_phase(file_paths: &[String], sched: Schedule) -> Result<Vec<VxModule>, PipelineError> {
    // Distinct files, one module name: `compute_module_hash` would give both the same word 0, so
    // every symbol in one would shadow or collide with the same-named symbol in the other. Refuse
    // before that becomes a miscompile with no diagnostic.
    let mut seen: std::collections::HashMap<String, &String> = std::collections::HashMap::new();
    for path in file_paths {
        let name = module_path_of(path);
        if let Some(first) = seen.insert(name.clone(), path) {
            return Err(PipelineError::IO(format!(
                "two files share the module name '{name}': {first} and {path}. Module identity is \
                 the file stem, so these would compile as one module."
            )));
        }
    }

    // One closure, two iterators: the *work* is defined once so the sequential baseline cannot drift
    // into measuring a different parser. Only the traversal differs, which is the whole point of the
    // comparison.
    let parse_one = |path: &String| -> Result<VxModule, PipelineError> {
        chatter!("Parsing file: {}", path);
        let source = std::fs::read_to_string(path)
            .map_err(|e| PipelineError::IO(format!("Failed to read {}: {}", path, e)))?;
        let mut lexer = Lexer::new(&source);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, &source);
        // The error names the file itself, so nothing is added around it.
        let mut program = parser
            .parse()
            .map_err(|e| PipelineError::Parse(e.format(&source, Some(path))))?;
        program.module_path = module_path_of(path).into();
        program.file = Some(path.as_str().into());
        Ok(program)
    };
    let parsed_modules: Vec<VxModule> = if sched.is_seq() {
        file_paths.iter().map(parse_one).collect::<Result<_, _>>()?
    } else {
        file_paths
            .par_iter()
            .map(parse_one)
            .collect::<Result<_, _>>()?
    };

    #[cfg(debug_assertions)]
    verify_phase_1_parse(file_paths, &parsed_modules);

    Ok(parsed_modules)
}

fn macro_expansion_phase(
    parsed_modules: &mut [VxModule],
    sched: Schedule,
) -> Result<(), PipelineError> {
    // Collecting the macro table stays serial: it is one pass over macro *declarations*, which are
    // few, and it must complete before any expansion since a module can call the macros of the
    // modules it imports.
    let macros = crate::parser::MacroTable::new(parsed_modules.iter());
    // Expansion is per-module and shares nothing. Each module gets its own expander, because
    // an expander counts the expansions it makes.
    // Collected here for the same reason the macro table is: both have to be complete before
    // any module is expanded, because a trait and an impl of it need not share a module.
    let trait_defaults = crate::resolver::collect_trait_defaults(parsed_modules.iter());
    let expand = |m: &mut VxModule| {
        MacroExpander::new(&macros, &trait_defaults)
            .expand_module(m)
            .map_err(PipelineError::Parse)
    };
    if sched.is_seq() {
        parsed_modules.iter_mut().try_for_each(expand)?;
    } else {
        parsed_modules.par_iter_mut().try_for_each(expand)?;
    }
    crate::resolver::fold_const_extents(parsed_modules);
    Ok(())
}

/// Resolve names, and hand back the symbol map so the freeze point does not rebuild it.
///
/// `build_frozen_registry` needs the same map, and used to compute its own — two full passes over
/// every module's declarations per compile, both on the serial spine. They are identical by
/// construction: `build_symbol_map` reads only module paths and the *names* of top-level structs,
/// enums and traits, and `resolve_names` attaches GIDs to type *references*, adding no declarations
/// and renaming none. Returning it is what makes reusing it obviously safe rather than a claim a
/// reader has to check.
fn name_resolution_phase(
    parsed_modules: &mut Vec<VxModule>,
    sched: Schedule,
) -> crate::syntax::SymbolMap {
    let symbol_map = crate::resolver::build_symbol_map(parsed_modules);
    // Program-wide, not per-module: a fleet's topologies are declared in the `--machine` file,
    // which is a separate module from the one whose types name them.
    let topologies = crate::resolver::collect_topologies(parsed_modules);
    let resolve = |m: &mut VxModule| m.resolve_names(&symbol_map, &topologies);
    if sched.is_seq() {
        parsed_modules.iter_mut().for_each(resolve);
    } else {
        parsed_modules.par_iter_mut().for_each(resolve);
    }
    chatter!("Resolved {} modules", parsed_modules.len());
    symbol_map
}

/// One function's outcome from the parallel check phase: its diagnostics, the monomorphs and
/// structs checking it generated, and the worker holding the flat HIR and GIDs it lowered.
///
/// `name`/`lowered` exist for codegen. `name` lets a worker be paired back to the function it came
/// from without that pairing resting on nothing but position, and `lowered` records whether
/// `lower_function_to_hir` accepted the body -- it is atomic, so a declined function leaves an
/// *empty* HIR stream, which is indistinguishable at codegen from a function with nothing to do.
/// Emitting one as the other would produce a silently empty `func.func`, so the flag is what makes
/// the emitter decline instead (#311).
struct FunctionCheck {
    /// The function checked, as declared.
    function: String,
    diagnostics: crate::diagnostic::DiagnosticsVec,
    monomorphs: Vec<(syntax::Function, u64)>,
    worker: LocalWorkerState,
    module_idx: usize,
    generated_structs: Vec<syntax::StructDecl>,
    /// Capacity summaries this worker produced (the function, plus any generic it was first
    /// to instantiate) -- the cross-call fold's input, collected after the parallel phase.
    capacity_summaries: Vec<crate::hir::check::capacity_fold::FnCapacitySummary>,
    /// The types whose invariants the check did not prove, because z3 cannot run.
    invariants_not_proved: std::collections::BTreeSet<String>,
}

// ---- Phase 3: lowering AST types to the flat GID stream ------------------------------------
// As a worker finishes type-checking a function, it lowers the function's *type references* from
// AST `Type`s into 256-bit GIDs pushed onto its `local_type_stream` (docs/parallel_compiler_
// architecture.md §2.5). Nominal types contribute the settled GID `resolve_names` already attached
// to the AST; a generic instantiation contributes a *deferred* GID (Phase 5 interns it, Phase 6
// patches it). This is what makes `LocalWorkerState::local_type_stream` -- and thus the dedup and
// SIMD-patch phases and their verification hooks -- operate on real data rather than an empty Vec.

/// Harvest the GIDs referenced by a function's signature into the worker's flat type stream.
fn emit_function_type_gids(func: &syntax::Function, worker: &mut LocalWorkerState) {
    for (_, ty) in &func.params {
        emit_type_gid(ty, worker);
    }
    emit_type_gid(&func.return_type, worker);
}

/// Push the GID(s) a single type reference lowers to. Recurses through reference/pointer wrappers
/// to the underlying nominal type; a `GenericInstance` becomes a deferred GID.
fn emit_type_gid(ty: &syntax::Type, worker: &mut LocalWorkerState) {
    use syntax::Type;
    match ty {
        Type::Struct(_, Some(id)) | Type::Enum(_, Some(id)) => {
            worker.local_type_stream.push(*id); // settled: no deferred bit
        }
        Type::Tensor(..) => {
            if let Some(id) = crate::hir::flatten::tensor_gid_of(ty) {
                worker.local_type_stream.push(id);
            }
        }
        Type::GenericInstance(base, args) => {
            // `collect::<Option<Vec<_>>>`, not `filter_map`. Dropping an argument the key depends
            // on is what made `Foo<Bar<i32>>` and `Foo<Baz<i32>>` share a GID (#305) and
            // `Grid<i32,2,3>` and `Grid<i32,4,5>` share one (#309): every unresolvable argument
            // collapsed to the same empty argument list. Declining to emit is the conservative
            // failure -- the instantiation contributes no GID rather than a wrong one shared with
            // an unrelated type.
            if let (Some(base_id), Some(arg_ids)) = (
                nominal_gid(base),
                args.iter()
                    .map(nominal_gid)
                    .collect::<Option<Vec<crate::gid::TypeId>>>(),
            ) {
                let deferred = mint_deferred_generic(worker, base_id, arg_ids);
                worker.local_type_stream.push(deferred);
            }
        }
        Type::Ref(inner, _)
        | Type::Borrow { inner, .. }
        | Type::Pointer(inner, _, _)
        | Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Pinned(inner, _) => emit_type_gid(inner, worker),
        Type::Function(args, ret, _) | Type::Closure(args, ret) => {
            for a in args {
                emit_type_gid(a, worker);
            }
            emit_type_gid(ret, worker);
        }
        _ => {}
    }
}

/// The GID a type resolves to when it appears as a generic argument or a wrapped nominal: a
/// resolved nominal's attached GID, or a stable synthetic GID for a primitive scalar (module 0 =
/// builtin) so that e.g. `List<i32>` and `List<f32>` are distinguishable instantiations.
fn nominal_gid(ty: &syntax::Type) -> Option<crate::gid::TypeId> {
    use syntax::Type;
    match ty {
        Type::Struct(_, id) | Type::Enum(_, id) => *id,
        // Single source of truth for the primitive GID scheme, shared with HIR lowering so a scalar
        // has the same identity in a signature and in a lowered body.
        Type::Scalar(elem) => Some(crate::hir::flatten::scalar_gid(elem)),
        Type::Tensor(..) => crate::hir::flatten::tensor_gid_of(ty),
        // A dynamic tensor has no static shape, so it has no shape-derived identity to give.
        Type::Ref(inner, _)
        | Type::Borrow { inner, .. }
        | Type::Pointer(inner, _, _)
        | Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Pinned(inner, _) => nominal_gid(inner),
        // A *nested* instantiation is identified by its base plus a content digest of its own
        // arguments, computed recursively (#305). It cannot be an arena index: the inner
        // instantiation holds only a worker-local index until the barrier, so two workers would
        // key the outer instantiation differently and dedup would never unify them. A digest is
        // the same in every worker the moment it is computed.
        Type::GenericInstance(base, args) => {
            let base_id = nominal_gid(base)?;
            let arg_ids: Vec<crate::gid::TypeId> =
                args.iter().map(nominal_gid).collect::<Option<_>>()?;
            let mut id = base_id;
            id.words[2] = crate::gid::ESCAPE_HATCH_MASK | crate::gid::generic_digest(&arg_ids);
            id.words[3] |= crate::gid::IS_GENERIC_INST_FLAG;
            Some(id)
        }
        // Const generic arguments (#309). Identity is the constant's *structure*, via a
        // span-free rendering -- `Type::Const`'s `Mangle` arm uses `format!("{:?}", expr)`, whose
        // Debug output embeds spans, so the same constant written at two source locations would
        // hash differently.
        Type::Const(expr) => Some(crate::gid::TypeId::new(
            0,
            crate::hash::DefPath::Named(&format!("$const::{}", const_identity_key(expr)))
                .compute_symbol_hash(),
            0,
            0,
        )),
        // A type *parameter* is an identity too: `Foo<T>` and `Foo<U>` are different type
        // expressions, and both differ from `Foo<i32>`. Dropping it is what made every
        // unresolvable argument collapse to the same empty key.
        Type::Generic(name, _) => Some(crate::gid::TypeId::new(
            0,
            crate::hash::DefPath::Named(&format!("$typaram::{name}")).compute_symbol_hash(),
            0,
            0,
        )),
        Type::Simd(elem, lanes) => Some(crate::gid::TypeId::new(
            0,
            crate::hash::DefPath::Named(&format!("$simd::{elem:?}::{lanes}")).compute_symbol_hash(),
            0,
            0,
        )),
        Type::Function(args, ret, _) | Type::Closure(args, ret) => {
            let mut ids: Vec<crate::gid::TypeId> =
                args.iter().map(nominal_gid).collect::<Option<_>>()?;
            ids.push(nominal_gid(ret)?);
            let mut id = crate::gid::TypeId::new(
                0,
                crate::hash::DefPath::Named(if matches!(ty, Type::Function(..)) {
                    "$fnty"
                } else {
                    "$closurety"
                })
                .compute_symbol_hash(),
                0,
                0,
            );
            id.words[2] = crate::gid::ESCAPE_HATCH_MASK | crate::gid::generic_digest(&ids);
            Some(id)
        }
        // `Module` and `Unknown` genuinely have no type identity. They should not reach a generic
        // argument position; `emit_type_gid` now declines the whole instantiation rather than
        // silently interning it with the argument missing.
        Type::Module(..) | Type::Unknown => None,
    }
}

/// A span-free structural rendering of a const-generic argument, for identity only.
///
/// Recurses through the shapes a const argument actually takes -- literals, references to const
/// parameters, and arithmetic over them (`Grid<i32, R, C>`, `Grid<i32, 2, 3>`, `Buf<N*2>`). Anything
/// else falls back to a variant tag, which keeps distinct shapes from colliding without claiming to
/// distinguish them precisely.
fn const_identity_key(expr: &syntax::Expr) -> String {
    use syntax::Expr;
    // `8 / 2` and `4` are one argument.
    if let Some(value) = crate::syntax::types::const_value_text(expr) {
        return value;
    }
    match expr {
        Expr::Number(n) => n.value.to_string(),
        Expr::Identifier(i) => i.name.to_string(),
        Expr::BinaryOp(b) => format!(
            "({} {:?} {})",
            const_identity_key(&b.lhs),
            b.op,
            const_identity_key(&b.rhs)
        ),
        Expr::UnaryOp(u) => format!("({:?} {})", u.op, const_identity_key(&u.expr)),
        other => format!("{:?}", std::mem::discriminant(other)),
    }
}

/// Mint a deferred generic GID: stash the argument GIDs in the worker's local generics arena and
/// return a GID whose word 2 is that local offset index, with `LOCAL_DEFERRED_BIT` +
/// `IS_GENERIC_INST_FLAG` set in word 3. Phase 5 (`deduplication_phase`) interns the arena and
/// Phase 6 (`simd_patch_phase`) remaps word 2 to the global offset index and clears the deferred
/// bit -- the local->global handoff the escape-hatch design exists for.
fn mint_deferred_generic(
    worker: &mut LocalWorkerState,
    base: crate::gid::TypeId,
    args: Vec<crate::gid::TypeId>,
) -> crate::gid::TypeId {
    mint_generic_in_mode(worker.global.intern_mode, worker, base, args)
}

/// The minting rule, with the strategy passed in rather than read from process-global state.
///
/// Tests pick a mode by calling this directly. The caller above now reads the strategy off the
/// frozen session rather than a process-global (Vx#381), so the two agree by construction; before
/// that split, a test that flipped the global could change what a concurrently running test
/// minted, and it produced an intermittent failure.
fn mint_generic_in_mode(
    mode: crate::intern_mode::InternMode,
    worker: &mut LocalWorkerState,
    base: crate::gid::TypeId,
    args: Vec<crate::gid::TypeId>,
) -> crate::gid::TypeId {
    if mode == crate::intern_mode::InternMode::Content {
        let mut id = base;
        id.set_generic_digest(crate::gid::generic_digest(&args));
        return id;
    }

    let start = worker.local_generics_arena.len();
    let len = args.len();
    worker.local_generics_arena.extend(args);
    let offset_index = worker.local_generics_offsets.len() as u64;
    worker.local_generics_offsets.push((start, len));

    let mut id = base; // reuse the base type's module (word 0) + symbol (word 1)
    id.set_arena_index(
        offset_index,
        crate::gid::Word2Arena::Generics,
        crate::gid::Word2Scope::Local,
    );
    id
}

// ---- Phase 2: the freeze point (build + validate the frozen registry) ----------------------
// Collects every module's top-level structs/enums into `TypeDefinition`s -- their GIDs (from the
// symbol map, matching what `resolve_names` attached) plus by-value dependency edges -- and runs
// cycle detection. An infinite-sized recursive struct (a by-value cycle) is a compile error. The
// resulting `ImmutableGlobalRegistry` is frozen into the `GlobalSession` and shared read-only.

/// Build and validate the frozen registry from post-`resolve_names` modules.
pub fn build_frozen_registry(
    modules: &[VxModule],
) -> Result<crate::registry::ImmutableGlobalRegistry, PipelineError> {
    let symbol_map = crate::resolver::build_symbol_map(modules);
    build_frozen_registry_with(modules, &symbol_map)
}

/// The freeze point, reusing a symbol map the caller already built.
///
/// The pipeline resolves names immediately before freezing the registry, and both steps need the
/// same map; computing it twice put a second full pass over every module's declarations on the
/// serial spine for no benefit. Callers outside the pipeline keep the one-argument form above.
pub fn build_frozen_registry_with(
    modules: &[VxModule],
    symbol_map: &crate::syntax::SymbolMap,
) -> Result<crate::registry::ImmutableGlobalRegistry, PipelineError> {
    use crate::registry::TypeDefinition;

    // Index every nominal decl by its GID so nested by-value fields resolve
    // cross-module during layout computation (#199). Name resolution ran in the
    // prior phase, so field `Type::Struct(_, Some(gid))` GIDs are populated.
    let mut gid_structs = rustc_hash::FxHashMap::default();
    let mut gid_enums = rustc_hash::FxHashMap::default();
    for module in modules {
        let Some(mod_syms) = symbol_map.get(&module.module_path) else {
            continue;
        };
        for s in &module.structs {
            if let Some(&id) = mod_syms.get(&s.name) {
                gid_structs.insert(id, s);
            }
        }
        for e in &module.enums {
            if let Some(&id) = mod_syms.get(&e.name) {
                gid_enums.insert(id, e);
            }
        }
    }
    let mut layout = crate::layout::LayoutComputer::new(gid_structs, gid_enums);

    let mut defs: Vec<TypeDefinition> = Vec::new();
    for module in modules {
        let Some(mod_syms) = symbol_map.get(&module.module_path) else {
            continue;
        };
        for s in &module.structs {
            let Some(&id) = mod_syms.get(&s.name) else {
                continue;
            };
            let deps = s
                .fields
                .iter()
                .filter_map(|(_, ty)| by_value_nominal_gid(ty))
                .collect();
            // An incomputable layout (generic, tensor field, by-value cycle) keeps
            // the earlier 0/0 stub; the cycle case is reported by build_and_validate.
            let (size_bytes, align_bytes, fields) = layout
                .layout_of(id)
                .map(|l| (l.size, l.align, l.fields))
                .unwrap_or((0, 0, Vec::new()));
            defs.push(TypeDefinition {
                id,
                name: s.name.to_string(),
                size_bytes,
                align_bytes,
                fields,
                by_value_dependencies: deps,
            });
        }
        for e in &module.enums {
            let Some(&id) = mod_syms.get(&e.name) else {
                continue;
            };
            let deps = e
                .variants
                .iter()
                .flat_map(|(_, payload)| payload.iter().flatten())
                .filter_map(by_value_nominal_gid)
                .collect();
            let (size_bytes, align_bytes) = layout
                .layout_of(id)
                .map(|l| (l.size, l.align))
                .unwrap_or((0, 0));
            defs.push(TypeDefinition {
                id,
                name: e.name.to_string(),
                size_bytes,
                align_bytes,
                fields: Vec::new(),
                by_value_dependencies: deps,
            });
        }
    }

    // The generic struct instances that the layouts above hold by value (`SharedCell<i32>`), so
    // a field naming one resolves like a field naming a plain struct.
    for (id, name, l) in layout.instance_layouts() {
        defs.push(TypeDefinition {
            id,
            name: name.to_string(),
            size_bytes: l.size,
            align_bytes: l.align,
            fields: l.fields.clone(),
            by_value_dependencies: Vec::new(),
        });
    }

    let mut registry = crate::registry::ImmutableGlobalRegistry::build_and_validate(defs)
        .map_err(PipelineError::Semantic)?;

    // Variant ordinals for payload-free (C-like) enums, so the flat lowerer resolves `Color::Green`
    // to its discriminant (`1`) and lowers a `match` over it (#227). A data-carrying (tagged-union)
    // enum is skipped -- constructing/matching it stays on the AST path.
    for module in modules {
        for e in &module.enums {
            let payload_free = e
                .variants
                .iter()
                .all(|(_, payload)| payload.as_ref().is_none_or(|p| p.is_empty()));
            if payload_free {
                let variants = e.variants.iter().map(|(name, _)| name.clone()).collect();
                registry
                    .enum_variants
                    .entry(e.name.clone())
                    .or_insert(variants);
                registry
                    .enum_levels
                    .entry(e.name.clone())
                    .or_insert(crate::registry::TypeLevel {
                        visibility: e.visibility,
                        file: e.place.file.as_ref().map(crate::registry::file_name_only),
                    });
            }
        }
    }

    // `const` tables, which both code generators turn into read-only globals. One the checker
    // refused never reaches here.
    for module in modules {
        for c in &module.consts {
            if let Ok(Some(table)) = crate::registry::ConstTable::from_decl(c) {
                registry.const_tables.push(table);
            }
        }
    }
    registry
        .const_tables
        .sort_by(|a, b| a.name.as_ref().cmp(b.name.as_ref()));

    // Each trait and each `const` with a number or `bool` type, for the interface file. A name
    // that two modules declare differently is left out, as for the functions below.
    let integers = crate::resolver::integer_const_values(modules);
    let (mut ambiguous_traits, mut ambiguous_consts) = (Vec::new(), Vec::new());
    for module in modules {
        for t in &module.traits {
            let sig = trait_sig_of(t);
            if registry
                .traits
                .get(&t.name)
                .is_some_and(|kept| *kept != sig)
            {
                ambiguous_traits.push(t.name.clone());
            }
            registry.traits.entry(t.name.clone()).or_insert(sig);
        }
        for c in &module.consts {
            let crate::syntax::Type::Scalar(elem) = &c.ty else {
                continue;
            };
            let sig = crate::registry::ConstSig {
                level: crate::registry::TypeLevel {
                    visibility: c.visibility,
                    file: c.file.as_ref().map(crate::registry::file_name_only),
                },
                ty: elem.clone(),
                value: const_value_literal(c, elem, &integers),
            };
            if registry
                .consts
                .get(&c.name)
                .is_some_and(|kept| *kept != sig)
            {
                ambiguous_consts.push(c.name.clone());
            }
            registry.consts.entry(c.name.clone()).or_insert(sig);
        }
    }
    for name in ambiguous_traits {
        registry.traits.remove(&name);
    }
    for name in ambiguous_consts {
        registry.consts.remove(&name);
    }

    // Base struct field types, keyed by the struct's GID (#291), so the flat path can substitute a
    // monomorphized instance's type arguments into a generic field type and recover a pointer
    // field's pointee (`Vec<i32>`'s `data : *mut T` -> `*mut i32`) — the field AST types the frozen
    // `layouts` erase to `Opaque`. The GID key keeps two modules' same-named structs distinct;
    // consumers resolve a bare name through `struct_fields_of` (#242).
    for module in modules {
        let mod_syms = symbol_map.get(&module.module_path);
        for s in &module.structs {
            let Some(&gid) = mod_syms.and_then(|m| m.get(&s.name)) else {
                continue;
            };
            registry.structs.insert(
                gid,
                crate::registry::StructFields {
                    generics: s.generics.iter().map(|g| g.name().into()).collect(),
                    level: crate::registry::TypeLevel {
                        visibility: s.visibility,
                        file: s.place.file.as_ref().map(crate::registry::file_name_only),
                    },
                    fields: s.fields.clone(),
                    field_levels: s.field_levels.clone(),
                    elements: s.elements.clone(),
                },
            );
            if !s.invariants.is_empty() {
                registry.structs_with_invariants.insert(gid);
            }
        }
        // Data-carrying enum decls, so the flat path can synthesize a monomorphized instance's
        // `{ tag, payload }` layout by substituting its type args into the variant payload types
        // (`Option<i32>` -> `{ i32, i32 }`). (#242)
        for e in &module.enums {
            registry.enum_data.insert(
                e.name.clone(),
                crate::registry::EnumData {
                    generics: e.generics.iter().map(|g| g.name().into()).collect(),
                    variants: e
                        .variants
                        .iter()
                        .map(|(n, p)| (n.clone(), p.clone().unwrap_or_default()))
                        .collect(),
                },
            );
        }
    }

    // Function signatures for call resolution in the flat HIR (#198): name -> (GID, return
    // type), GID minted with the resolver's formula. A name defined in more than one module with
    // distinct GIDs is ambiguous for the name-keyed map, so it is dropped rather than resolved wrong.
    let mut ambiguous_fns = std::collections::HashSet::new();
    for module in modules {
        let module_hash = crate::hash::compute_module_hash(&module.module_path);
        for f in &module.functions {
            let sig = fn_sig_of(module_hash, f);
            match registry.fn_sigs.get(&f.name) {
                Some(existing) if existing.gid != sig.gid => {
                    ambiguous_fns.insert(f.name.clone());
                }
                _ => {
                    registry.fn_sigs.insert(f.name.clone(), sig);
                }
            }
        }
        // `extern` declarations are callees too (e.g. libm `sqrtf`): register their signatures so the
        // flat HIR resolves a call to one (`flatten::lower_call`) and the emitter can declare + call it.
        // They have no Vx body -- the emitter emits a `func.func private` decl and the JIT links the
        // symbol (libm via `-lm`, `libvx_std_core`, ...).
        //
        // Unlike a Vx function (whose body is module-scoped), an `extern` names a *global* symbol that
        // links by name, so its identity is the name alone — module 0 (the builtin/global namespace),
        // not the declaring module's hash. That way the *same* `extern fn` declared in both a program
        // and an imported stdlib module (e.g. `vx_stdout_write` in a user file and in `std::io`) shares
        // one GID and is not a spurious "ambiguous" pair. A genuine conflict — the same name with a
        // different signature — is still flagged ambiguous (its GID collides but the `FnSig` differs).
        for ext in &module.externs {
            let gid = crate::registry::extern_gid(ext.name.as_ref());
            match registry.fn_sigs.get(&ext.name) {
                Some(existing) if existing.gid != gid || existing.ret_ty != ext.return_type => {
                    ambiguous_fns.insert(ext.name.clone());
                }
                _ => {
                    registry.fn_sigs.insert(
                        ext.name.clone(),
                        crate::registry::FnSig {
                            gid,
                            params: ext.params.iter().map(|(_, t)| t.clone()).collect(),
                            ret_ty: ext.return_type.clone(),
                            // An `extern` is an opaque foreign symbol with no analysable body, so its
                            // return provenance is unknown: the conservative top (any parameter).
                            ret_prov: crate::hir::provenance::encode_return_provenance(
                                &crate::hir::provenance::ReturnProvenance::AnyParam,
                            ),
                            is_unsafe: !ext.is_safe,
                            visibility: ext.visibility,
                            file: ext.file.as_ref().map(crate::registry::file_name_only),
                            ret_valid: crate::hir::check::pointer_clauses::valid_result_length(
                                &ext.params,
                                &ext.return_type,
                                &ext.ensures,
                            ),
                        },
                    );
                }
            }
        }
    }
    for name in ambiguous_fns {
        registry.fn_sigs.remove(&name);
    }

    // Method signatures keyed by (receiver GID, method name), minted from `impl` blocks (#218). This
    // is the GID-keyed method table that lets the frontend resolve `x.exp()` without walking borrowed
    // AST `ImplBlock`s in `GlobalAstEnv`. The method's GID is minted from its mangled name
    // (`f32$exp` for an inherent impl, `i64$From$i32$from` for a trait's); the key stays
    // `(receiver GID, unmangled method name)`, so two impls of one trait for one type land on one
    // key with different GIDs and are dropped as ambiguous rather than overwriting each other.
    let mut ambiguous_methods = std::collections::HashSet::new();
    let trait_levels: std::collections::HashMap<_, _> = modules
        .iter()
        .flat_map(|m| &m.traits)
        .map(|t| (t.name.clone(), t.visibility))
        .collect();
    // A type's own method hides a trait's method of the same name, as in the checker.
    let own_methods: std::collections::HashSet<_> = modules
        .iter()
        .flat_map(|m| &m.impls)
        .filter(|imp| imp.trait_name.is_none())
        .filter_map(|imp| Some((impl_receiver_gid(&imp.target_type, &registry)?, imp)))
        .flat_map(|(recv, imp)| imp.methods.iter().map(move |m| (recv, m.name.clone())))
        .collect();
    for module in modules {
        let module_hash = crate::hash::compute_module_hash(&module.module_path);
        for imp in &module.impls {
            let Some(recv) = impl_receiver_gid(&imp.target_type, &registry) else {
                continue; // generic/tensor/ambiguous receiver -- deferred
            };
            for m in &imp.methods {
                let mangled = crate::syntax::types::mangle_method(
                    &imp.target_type,
                    imp.trait_name.as_ref(),
                    &imp.trait_args,
                    m.name.as_ref(),
                );
                let gid = crate::gid::TypeId::new(
                    module_hash,
                    crate::hash::DefPath::Named(mangled.as_str()).compute_symbol_hash(),
                    0,
                    0,
                );
                let key = (recv, m.name.clone());
                if imp.trait_name.is_some() && own_methods.contains(&key) {
                    continue;
                }
                match registry.methods.get(&key) {
                    // Same method minted in >1 module with distinct GIDs is ambiguous -- drop it,
                    // mirroring the `fn_sigs` policy.
                    Some(existing) if existing.gid != gid => {
                        ambiguous_methods.insert(key);
                    }
                    _ => {
                        registry.methods.insert(
                            key,
                            crate::registry::FnSig {
                                gid,
                                params: m.params.iter().map(|(_, t)| t.clone()).collect(),
                                ret_ty: m.return_type.clone(),
                                ret_prov: crate::hir::provenance::encode_return_provenance(
                                    &crate::hir::provenance::compute_return_provenance(m),
                                ),
                                is_unsafe: m.is_unsafe,
                                ret_valid: crate::hir::check::pointer_clauses::valid_result_length(
                                    &m.params,
                                    &m.return_type,
                                    &m.ensures,
                                ),
                                // A method of a trait impl has the lower level of the trait and
                                // the impl. The checker does not yet refuse an impl of a trait
                                // that no file declares, so such a trait counts as public.
                                visibility: match &imp.trait_name {
                                    Some(t) => trait_levels
                                        .get(t)
                                        .copied()
                                        .unwrap_or(crate::gid::Visibility::Public)
                                        .min(imp.visibility),
                                    None => m.visibility,
                                },
                                file: m.file.as_ref().map(crate::registry::file_name_only),
                            },
                        );
                    }
                }
            }
        }
    }
    for key in ambiguous_methods {
        registry.methods.remove(&key);
    }

    Ok(registry)
}

/// The one formula for a function's registry signature, shared by the freeze point (a module's
/// declared functions, under the module's hash) and the epoch-2 barrier (the monomorphs the check
/// phase produced, under module 0). One formula, so the GID a lowered call stores and the GID the
/// emitter's callee map computes for the same function cannot disagree.
pub fn fn_sig_of(module_hash: u64, f: &syntax::Function) -> crate::registry::FnSig {
    crate::registry::FnSig {
        gid: crate::gid::TypeId::new(
            module_hash,
            crate::hash::DefPath::Named(f.name.as_ref()).compute_symbol_hash(),
            0,
            0,
        ),
        params: f.params.iter().map(|(_, t)| t.clone()).collect(),
        ret_ty: f.return_type.clone(),
        // Precomputed from the AST body while it is present, so a downstream compile that only
        // has this interface can still refine the reborrow decision for a call to `f`.
        ret_prov: crate::hir::provenance::encode_return_provenance(
            &crate::hir::provenance::compute_return_provenance(f),
        ),
        is_unsafe: f.is_unsafe,
        ret_valid: crate::hir::check::pointer_clauses::valid_result_length(
            &f.params,
            &f.return_type,
            &f.ensures,
        ),
        visibility: f.visibility,
        file: f.file.as_ref().map(crate::registry::file_name_only),
    }
}

/// The epoch-2 registry: the frozen epoch-1 tables plus a signature for every monomorph the check
/// phase produced, so a body lowered against it resolves a call to `Holder$i32$bump$i32` the way
/// it resolves a call to a declared function. A monomorph's identity is its mangled name alone
/// (module 0, as for an `extern`): it is deduped by name and emitted once whichever module
/// instantiated it. Two monomorphs sharing a name with different signatures are dropped, never
/// first-wins, the freeze point's own policy.
fn epoch_2_registry(
    base: &crate::registry::ImmutableGlobalRegistry,
    monomorphs: &[syntax::Function],
) -> crate::registry::ImmutableGlobalRegistry {
    let mut registry = base.clone();
    let mut ambiguous = std::collections::HashSet::new();
    for m in monomorphs {
        let sig = fn_sig_of(0, m);
        match registry.fn_sigs.get(&m.name) {
            Some(existing) if *existing != sig => {
                ambiguous.insert(m.name.clone());
            }
            Some(_) => {}
            None => {
                registry.fn_sigs.insert(m.name.clone(), sig);
            }
        }
    }
    for name in ambiguous {
        registry.fn_sigs.remove(&name);
    }
    registry
}

/// The level of `t` and the signature of each of its methods, for the interface file.
fn trait_sig_of(t: &crate::syntax::TraitDecl) -> crate::registry::TraitSig {
    crate::registry::TraitSig {
        level: crate::registry::TypeLevel {
            visibility: t.visibility,
            file: t.place.file.as_ref().map(crate::registry::file_name_only),
        },
        sealed: t.sealed,
        generics: t.generics.iter().map(|g| g.name().into()).collect(),
        assoc_types: t.assoc_types.clone(),
        methods: (t.methods.iter())
            .map(|m| crate::registry::TraitMethodSig {
                name: m.name.clone(),
                params: m.params.iter().map(|(_, ty)| ty.clone()).collect(),
                ret_ty: m.return_type.clone(),
                has_default: m.default_body.is_some(),
            })
            .collect(),
    }
}

/// The value of the `const` `c`, of the type `elem`, as a literal. An integer `const` can be
/// arithmetic on literals and other `const`s. A float or a `bool` must be a literal.
fn const_value_literal(
    c: &crate::syntax::ConstDecl,
    elem: &crate::syntax::ElementType,
    integers: &std::collections::HashMap<crate::symbol::Symbol, i128>,
) -> Result<crate::symbol::Symbol, String> {
    use crate::syntax::{ElementType, Expr, UnaryOp};
    if *elem == ElementType::Bool {
        return match &c.expr {
            Expr::Identifier(id) if matches!(id.name.as_ref(), "true" | "false") => {
                Ok(id.name.clone())
            }
            _ => Err(
                "the interface holds a `bool` `const` only when its value is `true` or `false`"
                    .into(),
            ),
        };
    }
    const FLOAT: &str = "the interface holds a float `const` only when its value is a literal";
    if elem.is_float() {
        return match &c.expr {
            Expr::Number(n) => Ok(n.value.clone()),
            Expr::UnaryOp(u) if u.op == UnaryOp::Neg => match &*u.expr {
                Expr::Number(n) => Ok(format!("-{}", n.value).into()),
                _ => Err(FLOAT.into()),
            },
            _ => Err(FLOAT.into()),
        };
    }
    if elem.int_bits().is_none() {
        return Err(format!("its type `{elem}` is not a number or `bool`"));
    }
    (integers.get(&c.name))
        .map(|v| v.to_string().into())
        .ok_or_else(|| {
            "its value is not arithmetic on whole numbers and other `const`s, or it does not fit \
             its type"
                .into()
        })
}

/// The receiver GID for an `impl` target type, for the registry method table: a scalar's content-hash
/// GID or a resolved nominal's GID. Generic/tensor/unresolved receivers are `None` (deferred).
fn method_receiver_gid(ty: &crate::syntax::Type) -> Option<crate::gid::TypeId> {
    use crate::syntax::{ElementType, Type};
    match ty {
        Type::Scalar(ElementType::Generic(_)) => None,
        Type::Scalar(e) => Some(crate::hir::flatten::scalar_gid(e)),
        Type::Struct(_, Some(id)) | Type::Enum(_, Some(id)) => Some(*id),
        _ => None,
    }
}

/// The receiver GID for an `impl` header. `import std::time;` does not give name resolution the
/// type names of `std::time`, so in `extern impl WaitSource for Interval` the type has no GID yet.
/// The type then gets the GID of the one declaration with its name.
fn impl_receiver_gid(
    target: &crate::syntax::Type,
    registry: &crate::registry::ImmutableGlobalRegistry,
) -> Option<crate::gid::TypeId> {
    use crate::syntax::Type;
    match target {
        Type::Struct(name, None) | Type::Enum(name, None) => registry.resolve_unique_nominal(name),
        _ => method_receiver_gid(target),
    }
}

/// Build a serialized `.vxlib` module interface for `modules`: the frozen registry (types, layouts,
/// signatures) plus the flat-HIR bodies of the non-generic free functions that lower completely and
/// portably. This is the artifact producer -- a downstream compile deserializes it and resolves + links
/// the module with no AST.
pub fn emit_module_interface(modules: &[VxModule]) -> Result<Vec<u8>, PipelineError> {
    emit_module_interface_reporting(modules).map(|(bytes, _)| bytes)
}

/// [`emit_module_interface`] plus the codec's per-table encoded/skipped accounting, so
/// `--emit-interface` can report an incomplete artifact at produce time (#292).
pub fn emit_module_interface_reporting(
    modules: &[VxModule],
) -> Result<(Vec<u8>, crate::metadata::InterfaceEmitReport), PipelineError> {
    let mut registry = build_frozen_registry(modules)?;
    harvest_bodies(&mut registry, modules)?;
    Ok(crate::metadata::serialize_registry_interface_reporting(
        &registry,
    ))
}

/// Lower each non-generic free function to flat HIR and stash a portable `FnBody` in `registry.bodies`,
/// keyed by the function's GID (from `fn_sigs`). A function that declines to lower, or whose type stream
/// still holds a per-compilation deferred GID, is skipped -- fail-closed, so the artifact carries only
/// linkable bodies. (Methods await flat method-call lowering, #217.)
fn harvest_bodies(
    registry: &mut crate::registry::ImmutableGlobalRegistry,
    modules: &[VxModule],
) -> Result<(), PipelineError> {
    // The lowering session reads the same tables the bodies are attached to.
    let session = std::sync::Arc::new(GlobalSession::with_registry(1, registry.clone()));
    for module in modules {
        for func in &module.functions {
            if !func.generics.is_empty() {
                continue;
            }
            let Some(gid) = registry.fn_sigs.get(&func.name).map(|s| s.gid) else {
                continue; // ambiguous across modules -> dropped from fn_sigs
            };
            let mut worker = LocalWorkerState::new(session.clone());
            if crate::hir::flatten::lower_function_to_hir(func, &mut worker).is_err() {
                continue;
            }
            if worker
                .local_type_stream
                .iter()
                .any(|t| t.is_local_deferred())
            {
                continue;
            }
            registry.bodies.insert(
                gid,
                crate::registry::FnBody {
                    name: func.name.clone(),
                    params: func.params.iter().map(|(_, t)| t.clone()).collect(),
                    ret_ty: func.return_type.clone(),
                    exported: func.exported,
                    hir: worker.local_hir_stream,
                    types: worker.local_type_stream,
                },
            );
        }
    }
    Ok(())
}

/// The GID of a type held *by value* (a nominal struct/enum, seen through location wrappers that
/// add no indirection). A `Ref`/`Pointer`/`Borrow` breaks containment (and any cycle), so it is
/// not a by-value dependency and returns `None`. (Generic instantiations are not yet followed for
/// by-value cycle detection.)
fn by_value_nominal_gid(ty: &syntax::Type) -> Option<crate::gid::TypeId> {
    use syntax::Type;
    match ty {
        Type::Struct(_, id) | Type::Enum(_, id) => *id,
        // A closure value is the pair `{ env, func }`, held by value.
        Type::Closure(..) => Some(crate::hir::flatten::closure_pair_gid()),
        Type::Pinned(inner, _)
        | Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner) => by_value_nominal_gid(inner),
        _ => None,
    }
}

/// Check one function and lower its signature's type references — the unit of work the check
/// phase distributes. The body is lowered later, in [`codegen_mlir_phase`], against the epoch-2
/// registry that also knows the monomorphs this check produced.
///
/// Named rather than inlined because it is what must stay identical across four traversals: free
/// functions and impl methods, each in a parallel and a sequential form. It used to be two verbatim
/// copies of the same twenty lines, one per item kind, and the sequential baseline would have made
/// that four.
fn check_one_function(
    func: &mut syntax::Function,
    module_idx: usize,
    global_session: &std::sync::Arc<GlobalSession>,
    global_env: &GlobalAstEnv,
    lowering_edge: Option<(syntax::MemorySpace, syntax::MemorySpace, String)>,
) -> FunctionCheck {
    let function = func.name.to_string();
    let mut worker = LocalWorkerState::new(global_session.clone());
    let mut checker = TypeChecker::new(global_env, &mut worker);
    // Inside an `impl transfer` body the eight `raw::` primitives resolve; everywhere
    // else the edge is `None` and they do not (Vx#353).
    checker.seam.lowering_edge = lowering_edge;
    checker.check_function(func);

    let errors = checker.errors;
    // A comptime lambda's generated body is not emitted: every call to it folded, so
    // nothing refers to it and leaving it in would be the run-time code a `comptime` block
    // must not leave behind.
    let monos: Vec<_> = checker
        .mono
        .functions
        .into_iter()
        .filter(|(f, _)| {
            !crate::hir::TypeChecker::is_comptime_lambda_body(f)
                && !crate::hir::TypeChecker::is_comptime_fn(f)
        })
        .collect();
    let gen_structs = checker.mono.generated_structs;
    let capacity_summaries = std::mem::take(&mut checker.traffic.capacity_summaries);
    let invariants_not_proved = std::mem::take(&mut checker.invariants_not_proved);

    // Lower this function's type references to the flat GID stream (Phase 3).
    emit_function_type_gids(func, &mut worker);

    FunctionCheck {
        function,
        diagnostics: errors,
        monomorphs: monos,
        worker,
        module_idx,
        generated_structs: gen_structs,
        capacity_summaries,
        invariants_not_proved,
    }
}

/// The whole-program declaration checks, once, before any body is checked.
///
/// Most of these read only the frozen env, so there is nothing here to distribute. They are the
/// one part of the frontend this path used to skip entirely: a corpus whose declared spaces
/// collided onto shared dispatch ids compiled here without a diagnostic while the driver refused
/// it. The level check also reads `modules`, because it needs each body as the program wrote it.
///
/// `file` is the one file of a one-file program. These checks look at every module at once, so
/// a position in one of them can only be named when there is only one.
fn declaration_check_phase(
    global_session: &std::sync::Arc<GlobalSession>,
    global_env: &GlobalAstEnv,
    modules: &[VxModule],
    file: Option<&str>,
) -> Result<Vec<crate::diagnostic::Diagnostic>, PipelineError> {
    let mut worker = LocalWorkerState::new(global_session.clone());
    let mut checker = TypeChecker::new(global_env, &mut worker);
    checker.errors.file = file.map(Into::into);
    checker.check_whole_program_declarations();
    // Each type, trait and constant that a file names, from the bodies as written.
    checker.check_names_reach_their_items(modules);

    let warnings: Vec<crate::diagnostic::Diagnostic> = checker
        .errors
        .iter()
        .filter(|d| d.level == DiagnosticLevel::Warning)
        .cloned()
        .collect();
    let errors: Vec<&crate::diagnostic::Diagnostic> = checker
        .errors
        .iter()
        .filter(|d| d.level == DiagnosticLevel::Error)
        .collect();
    if !errors.is_empty() {
        return Err(report_failed_check(&warnings, &errors, true));
    }
    Ok(warnings)
}

/// Prints the diagnostics of a check that found errors, as a normal compile does: the warnings
/// first, then the errors. They go to stderr, so that stdout stays free for the MLIR. The compile
/// stops here, so no second compile prints the warnings again.
fn report_failed_check(
    warnings: &[crate::diagnostic::Diagnostic],
    errors: &[&crate::diagnostic::Diagnostic],
    in_declarations: bool,
) -> PipelineError {
    report_warnings(warnings);
    for diag in errors {
        eprintln!("{diag}");
    }
    PipelineError::Failed {
        count: errors.len(),
        in_declarations,
    }
}

/// Print warnings the frontend held back.
///
/// Held rather than printed where they are found, because a compile that declines the flat subset
/// falls back to the sequential driver, which checks the program again and prints every warning a
/// second time. Whoever ends up using this frontend's output prints them; a frontend whose output
/// is thrown away prints nothing.
pub fn report_warnings(warnings: &[crate::diagnostic::Diagnostic]) {
    for diag in warnings {
        eprintln!("{diag}");
    }
}

/// The errors to report from the imported modules' functions: all of them for a module outside
/// the standard library, and those of the functions the program uses for a module of the
/// standard library. An unused function with an error is removed from `modules`, together with
/// the generic instances checking it created, because the code generator cannot compile it. See
/// `imported_errors`.
fn imported_errors_to_report(
    modules: &mut [VxModule],
    checks: &mut [FunctionCheck],
    entry: usize,
) -> Vec<crate::diagnostic::Diagnostic> {
    let has_error = |c: &FunctionCheck| {
        c.module_idx != entry
            && c.diagnostics
                .iter()
                .any(|d| d.level == DiagnosticLevel::Error)
            && modules[c.module_idx]
                .functions
                .iter()
                .any(|f| f.generics.is_empty() && f.name.as_ref() == c.function)
    };
    let with_errors: std::collections::HashSet<String> = checks
        .iter()
        .filter(|c| has_error(c))
        .map(|c| c.function.clone())
        .collect();
    if with_errors.is_empty() {
        return Vec::new();
    }
    let used = crate::hir::check::imported_errors::used_functions_with_errors(
        checks.iter().flat_map(|c| c.capacity_summaries.iter()),
        &with_errors,
    );
    let mut errors = Vec::new();
    for c in checks
        .iter_mut()
        .filter(|c| with_errors.contains(&c.function))
    {
        let module = &modules[c.module_idx];
        let is_used = used.contains(&c.function);
        let reported = is_used || !module.standard_library;
        let module = module.module_path.to_string();
        if reported {
            errors.extend(crate::hir::check::imported_errors::errors_to_report(
                c.diagnostics.inner.clone(),
                &module,
                &c.function,
                is_used,
            ));
        } else {
            c.monomorphs.clear();
        }
    }
    errors.sort_by(|a, b| a.message.cmp(&b.message));
    for m in modules.iter_mut() {
        m.functions
            .retain(|f| !with_errors.contains(f.name.as_ref()) || used.contains(f.name.as_ref()));
    }
    errors
}

/// Per-function checks. The whole-program declaration checks run once in
/// [`declaration_check_phase`] before this, and `warnings` holds the warnings they found. A failed
/// check prints them with its own.
fn type_check_phase(
    parsed_modules: &mut Vec<VxModule>,
    global_session: &std::sync::Arc<GlobalSession>,
    global_env: &GlobalAstEnv,
    sched: Schedule,
    reported: &Reported,
    mut warnings: Vec<crate::diagnostic::Diagnostic>,
) -> Result<Checked, PipelineError> {
    // Resolved before the checks run, while the modules can still be read by name.
    let reported_module: Option<usize> = match reported {
        Reported::EveryModule => None,
        Reported::OnlyEntry(name) => {
            let found = parsed_modules.iter().position(|m| m.module_path == *name);
            assert!(
                found.is_some(),
                "the entry module '{name}' is not among the modules being checked"
            );
            found
        }
    };
    // The two branches are the same walk in the same order — a module's free functions, then its
    // impl methods, modules outermost — differing only in `iter_mut` versus `par_iter_mut`. They are
    // written out rather than abstracted because rayon's iterators share no trait with std's, and an
    // abstraction that papered over that would hide exactly the thing being measured.
    let check_results: Vec<FunctionCheck> = if sched.is_seq() {
        parsed_modules
            .iter_mut()
            .enumerate()
            .flat_map(|(module_idx, module)| {
                let mut results: Vec<FunctionCheck> = module
                    .functions
                    .iter_mut()
                    .map(|f| check_one_function(f, module_idx, global_session, global_env, None))
                    .collect();
                // A copied default is checked as the instance a call creates, as in the driver.
                let impl_results: Vec<FunctionCheck> = module
                    .impls
                    .iter_mut()
                    .flat_map(|i| {
                        let copied = &i.copied_defaults;
                        i.methods
                            .iter_mut()
                            .filter(move |f| !copied.contains(&f.name))
                    })
                    .map(|f| check_one_function(f, module_idx, global_session, global_env, None))
                    .collect();
                results.extend(impl_results);
                // Transfer lowerings, same walk (#353). Third traversal rather than folded
                // into the impls one so the order stays module -> functions -> impls -> lowerings
                // in both branches.
                let lowering_results: Vec<FunctionCheck> = module
                    .transfer_impls
                    .iter_mut()
                    .flat_map(|t| {
                        let edge = (
                            t.from.clone(),
                            t.to.clone(),
                            t.topology.display_name().to_string(),
                        );
                        t.methods.iter_mut().map(move |f| {
                            check_one_function(
                                f,
                                module_idx,
                                global_session,
                                global_env,
                                Some(edge.clone()),
                            )
                        })
                    })
                    .collect();
                results.extend(lowering_results);
                results
            })
            .collect()
    } else {
        parsed_modules
            .par_iter_mut()
            .enumerate()
            .flat_map(|(module_idx, module)| {
                let mut results: Vec<FunctionCheck> = module
                    .functions
                    .par_iter_mut()
                    .map(|f| check_one_function(f, module_idx, global_session, global_env, None))
                    .collect();
                let impl_results: Vec<FunctionCheck> = module
                    .impls
                    .par_iter_mut()
                    .flat_map(|i| {
                        let copied = &i.copied_defaults;
                        i.methods
                            .par_iter_mut()
                            .filter(move |f| !copied.contains(&f.name))
                            .map(|f| {
                                check_one_function(f, module_idx, global_session, global_env, None)
                            })
                    })
                    .collect();
                results.extend(impl_results);
                let lowering_results: Vec<FunctionCheck> = module
                    .transfer_impls
                    .par_iter_mut()
                    .flat_map(|t| {
                        let edge = (
                            t.from.clone(),
                            t.to.clone(),
                            t.topology.display_name().to_string(),
                        );
                        t.methods.par_iter_mut().map(move |f| {
                            check_one_function(
                                f,
                                module_idx,
                                global_session,
                                global_env,
                                Some(edge.clone()),
                            )
                        })
                    })
                    .collect();
                results.extend(lowering_results);
                results
            })
            .collect()
    };

    // Errors in an imported module's functions are reported only for the functions the program
    // uses; see `imported_errors`. The whole-program fold below is separate -- it is about this
    // program's call graph, so it always reports.
    let mut check_results = check_results;
    let imported_errors = match reported_module {
        None => Vec::new(),
        Some(entry) => imported_errors_to_report(parsed_modules, &mut check_results, entry),
    };
    let reported: Vec<&crate::diagnostic::Diagnostic> = check_results
        .iter()
        .filter(|c| match reported_module {
            None => true,
            Some(entry) => c.module_idx == entry,
        })
        .flat_map(|c| c.diagnostics.iter())
        .chain(imported_errors.iter())
        .collect();
    // Two checks can read one body, such as a method that a call checks again.
    let mut seen = std::collections::HashSet::new();
    let reported: Vec<&crate::diagnostic::Diagnostic> = reported
        .into_iter()
        .filter(|d| d.repeat_key().is_none_or(|key| seen.insert(key)))
        .collect();
    // The cross-call capacity fold: the one whole-program step, after the parallel phase and
    // reading only what it exported. Same core as the sequential driver, so the two frontends
    // cannot drift on what they refuse.
    let summaries: Vec<crate::hir::check::capacity_fold::FnCapacitySummary> = check_results
        .iter()
        .flat_map(|c| c.capacity_summaries.iter().cloned())
        .collect();
    let mut fold_diags = crate::diagnostic::DiagnosticsVec::new();
    crate::hir::check::capacity_fold::fold_cross_call_capacity(
        &summaries,
        global_env,
        &mut fold_diags,
    );
    let found = || reported.iter().copied().chain(fold_diags.iter());
    warnings.extend(
        found()
            .filter(|d| d.level == DiagnosticLevel::Warning)
            .cloned(),
    );
    // One warning for the whole compile when no solver can run.
    let not_proved: std::collections::BTreeSet<String> = check_results
        .iter()
        .flat_map(|c| c.invariants_not_proved.iter().cloned())
        .collect();
    if let Some(warning) =
        crate::hir::check::invariant_proofs::invariants_not_proved_warning(&not_proved)
    {
        warnings.push(crate::diagnostic::Diagnostic::warning(warning));
    }
    let errors: Vec<&crate::diagnostic::Diagnostic> = found()
        .filter(|d| d.level == DiagnosticLevel::Error)
        .collect();

    let total_monomorphized: usize = check_results.iter().map(|c| c.monomorphs.len()).sum();

    chatter!(
        "Type checked bodies in parallel: {} errors, {} monomorphized variants generated",
        errors.len(),
        total_monomorphized
    );

    if !errors.is_empty() {
        return Err(report_failed_check(&warnings, &errors, false));
    }

    #[cfg(debug_assertions)]
    {
        let workers: Vec<&crate::session::LocalWorkerState> =
            check_results.iter().map(|c| &c.worker).collect();
        verify_phase_3_isolation(&workers, global_session);
    }

    Ok(Checked {
        checks: check_results,
        warnings,
    })
}

/// What the per-function checks produced: the checks themselves, and the warnings of all the
/// checks, held rather than printed. See [`report_warnings`].
struct Checked {
    checks: Vec<FunctionCheck>,
    warnings: Vec<crate::diagnostic::Diagnostic>,
}

type DeduplicationResult = (
    Vec<crate::gid::UnboundedFunctionMetadata>,
    Vec<crate::gid::TypeId>,
    Vec<(usize, usize)>,
    Vec<Vec<u64>>,
    Vec<Vec<u64>>,
);

fn deduplication_phase(
    check_results: &[FunctionCheck],
    global_session: &GlobalSession,
) -> DeduplicationResult {
    let mut merged_slow_path_arena = (*global_session.slow_path_arena).clone();
    let mut merged_generics_arena = (*global_session.generics_arena).clone();
    let mut merged_generics_offsets = (*global_session.generics_offsets).clone();

    let mut slow_path_thread_mappings: Vec<Vec<u64>> = Vec::new();
    let mut generics_thread_mappings: Vec<Vec<u64>> = Vec::new();

    let mut dedup_map_slow: std::collections::HashMap<crate::gid::UnboundedFunctionMetadata, u64> =
        std::collections::HashMap::new();
    for (i, meta) in merged_slow_path_arena.iter().enumerate() {
        dedup_map_slow.insert(meta.clone(), i as u64);
    }

    let mut dedup_map_generics: std::collections::HashMap<Vec<crate::gid::TypeId>, u64> =
        std::collections::HashMap::new();
    for (i, &(start, len)) in merged_generics_offsets.iter().enumerate() {
        let gen = merged_generics_arena[start..start + len].to_vec();
        dedup_map_generics.insert(gen, i as u64);
    }

    for FunctionCheck { worker, .. } in check_results {
        let mut local_mapping_slow = Vec::new();
        for meta in &worker.local_slow_path_arena {
            if let Some(&global_idx) = dedup_map_slow.get(meta) {
                local_mapping_slow.push(global_idx);
            } else {
                let global_idx = merged_slow_path_arena.len() as u64;
                merged_slow_path_arena.push(meta.clone());
                dedup_map_slow.insert(meta.clone(), global_idx);
                local_mapping_slow.push(global_idx);
            }
        }
        slow_path_thread_mappings.push(local_mapping_slow);

        let mut local_mapping_generics = Vec::new();
        for &(start, len) in &worker.local_generics_offsets {
            let gen = worker.local_generics_arena[start..start + len].to_vec();
            if let Some(&global_idx) = dedup_map_generics.get(&gen) {
                local_mapping_generics.push(global_idx);
            } else {
                let global_idx = merged_generics_offsets.len() as u64;
                let new_start = merged_generics_arena.len();
                merged_generics_arena.extend_from_slice(&gen);
                merged_generics_offsets.push((new_start, len));
                dedup_map_generics.insert(gen, global_idx);
                local_mapping_generics.push(global_idx);
            }
        }
        generics_thread_mappings.push(local_mapping_generics);
    }

    chatter!(
        "Phase 5: Merged {} local arenas into global. Advancing to Epoch 2.",
        slow_path_thread_mappings.len()
    );

    (
        merged_slow_path_arena,
        merged_generics_arena,
        merged_generics_offsets,
        slow_path_thread_mappings,
        generics_thread_mappings,
    )
}

fn extract_type_streams(
    check_results: &mut [FunctionCheck],
) -> Vec<(usize, Vec<crate::gid::TypeId>)> {
    check_results
        .iter_mut()
        .enumerate()
        .map(|(thread_idx, check)| {
            (
                thread_idx,
                std::mem::take(&mut check.worker.local_type_stream),
            )
        })
        .collect()
}

fn simd_patch_phase(
    all_type_streams: &mut [(usize, Vec<crate::gid::TypeId>)],
    slow_path_thread_mappings: &[Vec<u64>],
    generics_thread_mappings: &[Vec<u64>],
    sched: Schedule,
) {
    // The pass runs in every mode, and the *classification* decides what work exists. An earlier
    // version of this file early-returned for `locked`, which also skipped patching the slow-path
    // (lifetime) arena -- those GIDs are still minted worker-local in every mode, so skipping the
    // scan would have left unresolved local indices in the stream once a corpus exercised them.
    //
    // Charging the modes correctly falls out of the codec rather than from a flag: `locked` mints
    // final global generic indices and `content` mints digests, so neither has a Local-scope
    // generic GID for the loop to rewrite, while `deferred` does. The scan itself is shared work
    // that every mode needs for the slow path.
    chatter!("Executing Phase 6: SIMD Patch Pass over Flat Type Streams");
    use crate::gid::{Word2, Word2Scope};

    let patch = |(thread_idx, stream): &mut (usize, Vec<crate::gid::TypeId>)| {
        {
            let mapping_slow = &slow_path_thread_mappings[*thread_idx];
            let mapping_generics = &generics_thread_mappings[*thread_idx];

            for chunk in stream.chunks_mut(8) {
                for gid in chunk.iter_mut() {
                    // Only worker-local arena indices need patching to their global offset. The
                    // codec (`classify_word2`) is the single decoder: it masks the index and routes
                    // by arena, so the slow-path and generics index spaces (independent) can't be
                    // confused, and a fast-path lifetime bitfield is never touched.
                    if let Word2::Index {
                        index,
                        arena,
                        scope: Word2Scope::Local,
                    } = gid.classify_word2()
                    {
                        let global_index = match arena {
                            crate::gid::Word2Arena::Generics => mapping_generics[index as usize],
                            crate::gid::Word2Arena::SlowMeta => mapping_slow[index as usize],
                        };
                        gid.set_arena_index(global_index, arena, Word2Scope::Global);
                    }
                }
            }
        }
    };
    if sched.is_seq() {
        all_type_streams.iter_mut().for_each(patch);
    } else {
        all_type_streams.par_iter_mut().for_each(patch);
    }

    chatter!("SIMD Patch Pass completed. AST is officially lowered to Flat Array.");
}

/// Route each worker's monomorphized functions and generated structs to the module that owns them,
/// then sort and dedup each bucket by name.
///
/// Drains the results in place rather than consuming them, so codegen still has the workers (and
/// their flat HIR) afterwards. A monomorph goes to the module its generic *originated* in; one whose
/// origin hash names no module in this compile falls back to the module that instantiated it.
/// Sorting before the dedup is what makes the survivor of a duplicate name independent of which
/// worker happened to reach it first.
fn route_monomorphs(
    parsed_modules: &[VxModule],
    check_results: &mut [FunctionCheck],
    sched: Schedule,
) -> (Vec<Vec<syntax::Function>>, Vec<Vec<syntax::StructDecl>>) {
    let num_modules = parsed_modules.len();
    let mut module_buckets: Vec<Vec<syntax::Function>> = vec![Vec::new(); num_modules];
    let mut module_struct_buckets: Vec<Vec<syntax::StructDecl>> = vec![Vec::new(); num_modules];

    let mut module_hash_to_index: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::new();
    for (i, module) in parsed_modules.iter().enumerate() {
        let hash = crate::hash::compute_module_hash(&module.module_path);
        module_hash_to_index.insert(hash, i);
    }

    for check in check_results.iter_mut() {
        let caller_module_idx = check.module_idx;
        module_struct_buckets[caller_module_idx]
            .extend(std::mem::take(&mut check.generated_structs));
        for (func, origin_hash) in std::mem::take(&mut check.monomorphs) {
            let dense_index = *module_hash_to_index
                .get(&origin_hash)
                .unwrap_or(&caller_module_idx);
            module_buckets[dense_index].push(func);
        }
    }

    #[cfg(debug_assertions)]
    verify_phase_7_routing(&module_buckets, &module_hash_to_index);

    let dedup =
        |(bucket, struct_bucket): (&mut Vec<syntax::Function>, &mut Vec<syntax::StructDecl>)| {
            bucket.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            bucket.dedup_by(|a, b| a.name == b.name);

            struct_bucket.sort_unstable_by(|a, b| a.name.cmp(&b.name));
            struct_bucket.dedup_by(|a, b| a.name == b.name);
        };
    if sched.is_seq() {
        module_buckets
            .iter_mut()
            .zip(module_struct_buckets.iter_mut())
            .for_each(dedup);
    } else {
        module_buckets
            .par_iter_mut()
            .zip(module_struct_buckets.par_iter_mut())
            .for_each(dedup);
    }

    (module_buckets, module_struct_buckets)
}

/// The epoch-2 session: the epoch-2 registry over the barrier's reconciled arenas, carrying the
/// compile's interning strategy. Every body is lowered against it.
fn epoch_2_session(
    epoch_1: &std::sync::Arc<GlobalSession>,
    merged_arenas: MergedArenas,
    monomorphs: &[syntax::Function],
) -> std::sync::Arc<GlobalSession> {
    let (merged_slow, merged_gen, merged_off) = merged_arenas;
    std::sync::Arc::new(GlobalSession {
        epoch: 2,
        intern_mode: epoch_1.intern_mode,
        auto_schedule_levels: epoch_1.auto_schedule_levels,
        bounds_checks: epoch_1.bounds_checks,
        registry: std::sync::Arc::new(epoch_2_registry(&epoch_1.registry, monomorphs)),
        slow_path_arena: std::sync::Arc::new(merged_slow),
        generics_arena: std::sync::Arc::new(merged_gen),
        generics_offsets: std::sync::Arc::new(merged_off),
    })
}

/// What codegen emits, with each body's flat HIR.
struct LoweredBodies<'a> {
    /// Each module's free non-generic functions in module order, then the monomorphs, each name
    /// once. A generic function has no code of its own; its monomorphs carry it.
    funcs: Vec<&'a syntax::Function>,
    /// Index-aligned with `funcs`: the worker that lowered each body, and whether it did.
    workers: Vec<(LocalWorkerState, crate::decline::Lowered<()>)>,
    /// Names dropped because an earlier module already defined them.
    shadowed: usize,
}

/// Lower every body codegen will emit, in one parallel pass against the epoch-2 session. Each body
/// gets a fresh worker: the lowerer's GIDs are content hashes, so its type stream needs no pass
/// through the barrier's patch.
fn lower_bodies_phase<'a>(
    parsed_modules: &'a [VxModule],
    monomorphs: &'a [syntax::Function],
    session: &std::sync::Arc<GlobalSession>,
    sched: Schedule,
) -> LoweredBodies<'a> {
    let mut funcs: Vec<&'a syntax::Function> = Vec::new();
    let mut seen_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut shadowed = 0usize;
    for func in parsed_modules
        .iter()
        .flat_map(|m| m.functions.iter())
        .filter(|f| f.generics.is_empty())
        .chain(monomorphs.iter())
    {
        if seen_names.insert(func.name.as_ref()) {
            funcs.push(func);
        } else {
            shadowed += 1;
        }
    }

    let lower = |f: &&'a syntax::Function| {
        let mut worker = LocalWorkerState::new(session.clone());
        let lowered = crate::hir::flatten::lower_function_to_hir(f, &mut worker);
        #[cfg(debug_assertions)]
        crate::hir::flatten::verify_hir_stream(&worker);
        (worker, lowered)
    };
    let workers = if sched.is_seq() {
        funcs.iter().map(lower).collect()
    } else {
        funcs.par_iter().map(lower).collect()
    };
    LoweredBodies {
        funcs,
        workers,
        shadowed,
    }
}

/// Phase 7: generate the compile's MLIR (#311).
///
/// The check phase left every function checked, its signature's type references in the GID
/// stream, and the monomorphs it produced. What this phase adds:
///
/// 1. **Route and dedup the monomorphs**, as `codegen_and_metadata_phase` does.
/// 2. **Mint epoch 2.** A monomorph did not exist when the registry was frozen, so a body lowered
///    against epoch 1 finds no signature for `Holder$i32$bump$i32` and declines, and a monomorph's
///    own body calls other monomorphs. So every body is lowered against the epoch-2 registry --
///    the frozen tables plus one signature per surviving monomorph -- and the emitter receives that
///    same registry, since its callee map is a fold over `fn_sigs`.
/// 3. **Lower every body once**, declared functions and monomorphs in one parallel pass
///    ([`lower_bodies_phase`]).
/// 4. **The decline policy.** `lower_function_to_hir` is atomic, so a function outside the flat
///    subset leaves an empty HIR stream rather than an error; emitting that would produce a
///    silently empty `func.func`. If any function to be emitted was not lowered, the whole compile
///    declines, matching what `vxc`'s `build_flat_module` does before falling back to the AST walk.
/// 5. **Sub-space descriptors**, harvested from the env by the frontend — the frozen registry
///    carries no memory declarations, so without them a `vx.transfer` loses its attributes.
///
/// Only free functions are emitted. An impl method reaches MLIR as the mangled monomorph the
/// checker rewrote its call sites to, which is also how `vxc`'s flat path sees it.
///
/// Known limit: Vx symbols do not carry their module, so two modules defining the same name would
/// emit the same `func.func` twice. First definition in module order wins, deterministically, and
/// the count of shadowed names is reported — the same first-wins rule `build_flat_module` applies
/// across the main module and its imports.
///
/// Epoch 2 lives and dies here: the session holding it and the workers that lowered against it are
/// released before this returns.
#[allow(clippy::too_many_arguments)]
fn codegen_mlir_phase(
    parsed_modules: &[VxModule],
    check_results: &mut [FunctionCheck],
    subspaces: &[crate::codegen::flat::SubspaceInfo],
    topo_archs: &[(i64, crate::codegen::flat::DeclaredArch)],
    local_devices: &[(i32, i32)],
    global_session: &std::sync::Arc<GlobalSession>,
    merged_arenas: MergedArenas,
    sched: Schedule,
) -> Result<Option<String>, PipelineError> {
    let (module_buckets, _struct_buckets) = route_monomorphs(parsed_modules, check_results, sched);
    let monos: Vec<syntax::Function> = module_buckets.into_iter().flatten().collect();
    let session2 = epoch_2_session(global_session, merged_arenas, &monos);
    let LoweredBodies {
        funcs: to_emit,
        workers,
        shadowed,
    } = crate::intern_mode::timed(crate::intern_mode::CODEGEN_LOWER, || {
        lower_bodies_phase(parsed_modules, &monos, &session2, sched)
    });
    for (func, (_, lowered)) in to_emit.iter().zip(&workers) {
        if let Err(why) = lowered {
            if std::env::var("VX_FLAT_DBG").is_ok() {
                eprintln!(
                    "[flat-dbg] pipeline: HIR lowering declined: {} ({why})",
                    func.name
                );
            }
            return Ok(None);
        }
    }

    // Each entry's type table is its own lowering worker's stream: the lowerer's GIDs are content
    // hashes, so nothing in them waits on the barrier's patch.
    let funcs: Vec<(
        &syntax::Function,
        &[crate::bytecode::HirInstruction],
        &[crate::gid::TypeId],
    )> = to_emit
        .iter()
        .zip(&workers)
        .map(|(f, (w, _))| {
            (
                *f,
                w.local_hir_stream.as_slice(),
                w.local_type_stream.as_slice(),
            )
        })
        .collect();
    // Index-aligned with `funcs`: each `PrintStr`'s `imm` indexes its own function's table, and each
    // alias entry's position is relative to its own function's stream.
    let string_tables: Vec<&[String]> = workers
        .iter()
        .map(|(w, _)| w.local_string_table.as_slice())
        .collect();
    let inline_tables: Vec<&[crate::hir::flatten::InlineBlock]> = workers
        .iter()
        .map(|(w, _)| w.local_inline_blocks.as_slice())
        .collect();
    let alias_tables: Vec<&[(usize, usize, Vec<usize>)]> = workers
        .iter()
        .map(|(w, _)| w.local_place_alias_stores.as_slice())
        .collect();
    // Keyed by GID, so these merge rather than align.
    let tensor_types: Vec<_> = workers
        .iter()
        .flat_map(|(w, _)| w.local_tensor_types.iter().cloned())
        .collect();
    let agg_layouts: Vec<crate::layout::GeneratedAggregateLayout> = workers
        .iter()
        .flat_map(|(w, _)| w.local_agg_layouts.iter().cloned())
        .collect();

    let text = match crate::codegen::flat::emit_module_mlir(
        &funcs,
        &session2.registry,
        &tensor_types,
        &string_tables,
        &inline_tables,
        &agg_layouts,
        &alias_tables,
        subspaces,
        topo_archs,
        local_devices,
        sched,
        false,
        session2.bounds_checks,
    ) {
        Ok(text) => text,
        Err(crate::codegen::flat::ModuleEmitError::Declined(_)) => return Ok(None),
        Err(error) => return Err(PipelineError::Codegen(error.to_string())),
    };
    chatter!(
        "Emitted MLIR for {} functions ({} monomorphized, {} shadowed by an earlier definition)",
        funcs.len(),
        monos.len(),
        shadowed
    );
    Ok(Some(text))
}

fn codegen_and_metadata_phase(
    parsed_modules: &mut [VxModule],
    check_results: &mut [FunctionCheck],
    all_type_streams: Vec<(usize, Vec<crate::gid::TypeId>)>,
) -> Result<(), PipelineError> {
    let (module_buckets, module_struct_buckets) =
        route_monomorphs(parsed_modules, check_results, Schedule::Parallel);

    parsed_modules
        .par_iter_mut()
        .zip(module_buckets.into_par_iter())
        .zip(module_struct_buckets.into_par_iter())
        .for_each(|((module, bucket), struct_bucket)| {
            let mut new_functions = bucket;
            new_functions.extend(std::mem::take(&mut module.functions));
            module.functions = new_functions;

            let mut new_structs = struct_bucket;
            new_structs.extend(std::mem::take(&mut module.structs));
            module.structs = new_structs;
        });

    chatter!("Monomorphized generics deduplicated and appended to modules in parallel");

    let mut master_type_dictionary: Vec<crate::gid::TypeId> = all_type_streams
        .into_iter()
        .flat_map(|(_, stream)| stream)
        .collect();

    master_type_dictionary.sort_unstable_by_key(|a| a.words);
    master_type_dictionary.dedup_by(|a, b| a.words == b.words);

    let temp_dir = std::env::temp_dir();
    let test_path = temp_dir.join(format!("output_{}.vxm", std::process::id()));

    VxMetadata::save_to_file(&master_type_dictionary, &test_path)
        .map_err(|e| PipelineError::IO(format!("Failed to save metadata: {}", e)))?;

    chatter!(
        "Saved {} unique TypeIds to {:?}",
        master_type_dictionary.len(),
        test_path
    );

    #[cfg(debug_assertions)]
    {
        let bytes = std::fs::read(test_path).unwrap();
        verify_phase_8_serialization(&bytes, master_type_dictionary.len());
    }

    Ok(())
}

#[cfg(test)]
mod gid_stream_tests {
    use super::*;
    use crate::gid::{TypeId, LOCAL_DEFERRED_BIT};
    use std::sync::Arc;

    /// Deferred and content-addressed identity must describe the *same program*.
    ///
    /// Equality is checked after canonical renumbering rather than on raw bytes: `deferred` carries
    /// arena indices assigned at the barrier, `content` carries digests of the argument list, so the
    /// two never agree word-for-word. What must agree is which positions in the stream denote the
    /// same instantiation, which is what equality of programs actually means here.
    #[test]
    fn deferred_and_content_agree_under_canonical_renumbering() {
        use crate::intern_mode::{canonicalise_stream, InternMode};

        // Two distinct instantiations, the second repeated: exercises a fresh mint and a repeat,
        // and gives the canonical ranks something to disagree about if they can.
        let arg_a = vec![TypeId::new(0, 0x1111, 0, 0)];
        let arg_b = vec![TypeId::new(0, 0x2222, 0, 0)];
        let base = TypeId::new(0xAAAA, 0xBBBB, 0, 0);

        let run = |mode: InternMode| -> (Vec<TypeId>, Vec<TypeId>, Vec<(usize, usize)>) {
            let session = Arc::new(GlobalSession::new(1));
            let mut worker = LocalWorkerState::new(session.clone());
            for args in [&arg_a, &arg_b, &arg_a] {
                let id = mint_generic_in_mode(mode, &mut worker, base, args.clone());
                worker.local_type_stream.push(id);
            }
            let mut results = vec![FunctionCheck {
                function: "main".to_string(),
                diagnostics: crate::diagnostic::DiagnosticsVec::new(),
                monomorphs: Vec::new(),
                worker,
                module_idx: 0,
                generated_structs: Vec::new(),
                capacity_summaries: Vec::new(),
                invariants_not_proved: Default::default(),
            }];
            let (_s, arena, offsets, slow, gen) = deduplication_phase(&results, &session);
            let mut streams = extract_type_streams(&mut results);
            simd_patch_phase(&mut streams, &slow, &gen, Schedule::Parallel);
            (streams.remove(0).1, arena, offsets)
        };

        let (deferred_stream, d_arena, d_offsets) = run(InternMode::Deferred);
        let (content_stream, c_arena, c_offsets) = run(InternMode::Content);

        // Content addressing stages nothing for the barrier -- the claim it exists to make.
        assert!(
            c_arena.is_empty() && c_offsets.is_empty(),
            "content mode must leave the global generics arena empty"
        );

        // Neither leaves a deferred GID: deferred patches them, content never creates them.
        for id in deferred_stream.iter().chain(content_stream.iter()) {
            assert_eq!(
                id.words[3] & LOCAL_DEFERRED_BIT,
                0,
                "no deferred bit should survive either mode"
            );
        }

        let resolve = |arena: &[TypeId], offsets: &[(usize, usize)]| {
            let arena = arena.to_vec();
            let offsets = offsets.to_vec();
            move |i: u64| {
                offsets
                    .get(i as usize)
                    .map(|&(start, len)| arena[start..start + len].to_vec())
            }
        };
        let d_canon = canonicalise_stream(&deferred_stream, resolve(&d_arena, &d_offsets));
        let c_canon = canonicalise_stream(&content_stream, |_| None);
        assert_eq!(
            d_canon, c_canon,
            "content addressing must describe the same program as deferred interning"
        );

        // The canonicalisation must not be vacuous: it has to tell the two distinct instantiations
        // apart, and the repeat must share the first one's rank. Mapping everything to one rank
        // would make the assertion above pass trivially.
        assert_eq!(d_canon.len(), 3);
        assert_eq!(d_canon[0], d_canon[2], "the repeat shares a rank");
        assert_ne!(
            d_canon[0], d_canon[1],
            "distinct instantiations keep distinct ranks"
        );
    }

    /// Two independent workers must agree on a content-addressed instantiation with no barrier
    /// between them -- the property the design turns on. Checked directly rather than inferred from
    /// streams matching, which a shared worker would also satisfy.
    #[test]
    fn content_addressed_workers_agree_without_coordinating() {
        use crate::intern_mode::InternMode;
        let base = TypeId::new(0xAAAA, 0xBBBB, 0, 0);
        let args = vec![TypeId::new(0, 0x1111, 0, 0)];
        let mut w1 = LocalWorkerState::new(Arc::new(GlobalSession::new(1)));
        let mut w2 = LocalWorkerState::new(Arc::new(GlobalSession::new(1)));
        let a = mint_generic_in_mode(InternMode::Content, &mut w1, base, args.clone());
        let b = mint_generic_in_mode(InternMode::Content, &mut w2, base, args);
        assert_eq!(a, b, "two workers must agree without coordinating");
        assert!(
            w1.local_generics_arena.is_empty(),
            "content mode must not stage anything for the barrier"
        );
    }

    fn parse_and_resolve(path: &str, src: &str) -> VxModule {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut prog = parser.parse().expect("parse failed");
        prog.module_path = path.into();
        let mut mods = vec![prog];
        let symbol_map = crate::resolver::build_symbol_map(&mods);
        mods[0].resolve_names(&symbol_map, &[]);
        mods.pop().unwrap()
    }

    /// The Phase 2 freeze runs cycle detection: an infinite-sized recursive struct (a by-value
    /// self-cycle) is a compile error.
    #[test]
    fn frozen_registry_detects_infinite_recursion() {
        let m = parse_and_resolve("crate::m", "struct List { next: List }");
        match build_frozen_registry(std::slice::from_ref(&m)) {
            Err(PipelineError::Semantic(msg)) => {
                assert!(msg.contains("Infinite-sized recursive layout"), "{msg}")
            }
            other => panic!("expected a Semantic cycle error, got {other:?}"),
        }
    }

    /// Indirection (a reference) breaks the by-value cycle; the registry then builds with the
    /// nominal types registered.
    #[test]
    fn frozen_registry_accepts_indirection_and_registers_types() {
        let m = parse_and_resolve(
            "crate::m",
            "struct Node { next: &Node, val: i32 }\nstruct Pair { a: i32, b: i32 }",
        );
        let reg = build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        assert_eq!(reg.layouts.len(), 2);
    }

    /// The GID-keyed method table (#218) resolves `(receiver GID, method) -> FnSig` for every `impl`
    /// method -- struct and scalar receivers -- the registry-backed replacement for walking borrowed
    /// AST `ImplBlock`s in `GlobalAstEnv`.
    #[test]
    fn registry_method_table_captures_impl_methods() {
        use crate::syntax::{ElementType, Type};
        let m = parse_and_resolve(
            "crate::m",
            "struct Point { x: i32, y: i32 }\n\
             impl Point { fn sum(self: Point) -> i32 { return self.x + self.y; } }\n\
             trait Sq { fn sq(self: Self) -> f32; }\n\
             impl Sq for f32 { fn sq(self: f32) -> f32 { return self * self; } }\n",
        );
        let reg = build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let hash = crate::hash::compute_module_hash("crate::m");

        // Struct receiver: Point::sum -> i32.
        let point_gid = reg
            .resolve_in_module(hash, &crate::symbol::Symbol::from("Point"))
            .unwrap();
        let sig = reg
            .resolve_method(point_gid, &crate::symbol::Symbol::from("sum"))
            .expect("Point::sum in the method table");
        assert!(matches!(sig.ret_ty, Type::Scalar(ElementType::I32)));

        // Scalar receiver: f32::sq -> f32.
        let f32_gid = crate::hir::flatten::scalar_gid(&ElementType::F32);
        let sig = reg
            .resolve_method(f32_gid, &crate::symbol::Symbol::from("sq"))
            .expect("f32::sq in the method table");
        assert!(matches!(sig.ret_ty, Type::Scalar(ElementType::F32)));

        // No false positives: an absent method resolves to None.
        assert!(reg
            .resolve_method(f32_gid, &crate::symbol::Symbol::from("cube"))
            .is_none());

        // Dual-run parity: every impl method in the module is in the table with a matching return
        // type -- exactly the set an AST `impls` walk (what `GlobalAstEnv` stores) would find.
        for imp in &m.impls {
            let recv = method_receiver_gid(&imp.target_type).expect("a concrete impl receiver");
            for meth in &imp.methods {
                let sig = reg
                    .resolve_method(recv, &meth.name)
                    .expect("impl method present in the table");
                assert_eq!(
                    format!("{:?}", sig.ret_ty),
                    format!("{:?}", meth.return_type),
                    "return type parity for {}",
                    meth.name
                );
            }
        }
    }

    /// An `extern impl` in another module puts its methods in the method table, although the import
    /// of the module gives name resolution no GID for the type. A type's own method wins over a
    /// trait's method of the same name, in either order of the modules.
    #[rstest::rstest]
    fn registry_method_table_has_the_methods_of_an_extern_impl(
        #[values(false, true)] reverse: bool,
    ) {
        let timer = parse_and_resolve(
            "crate::timer",
            "pub struct Timer { at: i64 }\n\
             impl Timer { pub fn due(self: &Timer) -> i64 { return self.at; } }\n",
        );
        let select = parse_and_resolve(
            "crate::select",
            "import crate::timer;\n\
             trait Source { fn is_ready(self: &Self) -> bool; fn due(self: &Self) -> i32; }\n\
             extern impl Source for Timer {\n\
               fn is_ready(self: &Timer) -> bool { return true; }\n\
               fn due(self: &Timer) -> i32 { return 1; }\n\
             }\n",
        );
        assert_eq!(method_receiver_gid(&select.impls[0].target_type), None);
        let mut modules = vec![timer, select];
        if reverse {
            modules.reverse();
        }
        let reg = build_frozen_registry(&modules).expect("acyclic");
        let timer_gid = reg.resolve_unique_nominal(&"Timer".into()).unwrap();
        let returned = |method: &str| {
            let sig = reg.resolve_method(timer_gid, &method.into());
            sig.map(|sig| sig.ret_ty.to_string())
        };
        assert_eq!(returned("is_ready").as_deref(), Some("bool"));
        assert_eq!(returned("due").as_deref(), Some("i64"));
    }

    /// The `ModuleInterface` query surface (#219) resolves types, layouts, free functions and methods
    /// entirely from the frozen registry -- the AST-free import oracle the type checker will consult
    /// in place of `GlobalAstEnv`'s borrowed AST. Exercised through `&dyn ModuleInterface` so the trait
    /// dispatch itself is covered, not just the inherent accessors it delegates to.
    #[test]
    fn module_interface_serves_registry_backed_resolution() {
        use crate::registry::ModuleInterface;
        use crate::syntax::{ElementType, Type};
        let m = parse_and_resolve(
            "crate::m",
            "struct Point { x: i32, y: i32 }\n\
             fn origin() -> Point { return Point { x: 0i32, y: 0i32 }; }\n\
             impl Point { fn sum(self: Point) -> i32 { return self.x + self.y; } }\n\
             trait Sq { fn sq(self: Self) -> f32; }\n\
             impl Sq for f32 { fn sq(self: f32) -> f32 { return self * self; } }\n",
        );
        let reg = build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let mi: &dyn ModuleInterface = &reg;
        let hash = crate::hash::compute_module_hash("crate::m");

        // resolve_type + layout_of: a nominal by (module, name) -> GID -> its structural layout.
        let point_gid = mi
            .resolve_type(hash, &crate::symbol::Symbol::from("Point"))
            .expect("Point resolves via the interface");
        let layout = mi.layout_of(point_gid).expect("Point has a layout");
        assert_eq!(layout.name, "Point");

        // resolve_fn: a free function's return type.
        let sig = mi
            .resolve_fn(&crate::symbol::Symbol::from("origin"))
            .expect("origin resolves via the interface");
        assert!(matches!(sig.ret_ty, Type::Struct(_, _)));

        // resolve_method: struct and scalar receivers, and a clean miss.
        let sum = mi
            .resolve_method(point_gid, &crate::symbol::Symbol::from("sum"))
            .expect("Point::sum via the interface");
        assert!(matches!(sum.ret_ty, Type::Scalar(ElementType::I32)));
        let f32_gid = crate::hir::flatten::scalar_gid(&ElementType::F32);
        assert!(mi
            .resolve_method(f32_gid, &crate::symbol::Symbol::from("sq"))
            .is_some());
        assert!(mi
            .resolve_method(point_gid, &crate::symbol::Symbol::from("nope"))
            .is_none());

        // resolve_unique_nominal: a name defined in exactly one module resolves to its GID.
        assert_eq!(
            mi.resolve_unique_nominal(&crate::symbol::Symbol::from("Point")),
            Some(point_gid)
        );
        assert!(mi
            .resolve_unique_nominal(&crate::symbol::Symbol::from("Absent"))
            .is_none());
    }

    /// `resolve_unique_nominal` (the registry-backed replacement for `GlobalAstEnv::struct_gids`,
    /// #219) declines a bare name two modules define with *distinct* GIDs -- the caller can't tell
    /// which is meant, so a `StructInit` gets no GID rather than the wrong one, exactly as the old
    /// side map did.
    #[test]
    fn resolve_unique_nominal_declines_cross_module_ambiguity() {
        use crate::registry::ModuleInterface;
        let a = parse_and_resolve("crate::a", "struct Point { x: i32 }");
        let b = parse_and_resolve(
            "crate::b",
            "struct Point { y: i32, z: i32 }\nstruct Only { w: i32 }",
        );
        let reg = build_frozen_registry(&[a, b]).expect("acyclic");
        let mi: &dyn ModuleInterface = &reg;

        // `Point` is defined in both modules with distinct GIDs -> ambiguous -> None.
        assert!(mi
            .resolve_unique_nominal(&crate::symbol::Symbol::from("Point"))
            .is_none());
        // `Only` is defined in exactly one module -> resolves.
        let only = mi
            .resolve_unique_nominal(&crate::symbol::Symbol::from("Only"))
            .expect("Only is unambiguous");
        assert_eq!(mi.layout_of(only).unwrap().name, "Only");
    }

    #[rstest::rstest]
    fn generic_struct_layouts_keep_module_identity(
        #[values(false, true)] reverse: bool,
        #[values(false, true)] attached: bool,
    ) {
        use crate::syntax::Type;
        let first = parse_and_resolve(
            "crate::first",
            "struct Shared<T> { value: T } struct First { nested: Shared<i32> }",
        );
        let second = parse_and_resolve(
            "crate::second",
            "struct Shared<T> { value: T, tail: i64 } struct Second { nested: Shared<i32> }",
        );
        let mut modules = vec![first, second];
        if !attached {
            for module in &mut modules {
                let Type::GenericInstance(base, _) = &mut module.structs[1].fields[0].1 else {
                    panic!("generic field");
                };
                let Type::Struct(_, id) = base.as_mut() else {
                    panic!("nominal base");
                };
                *id = None;
            }
        }
        if reverse {
            modules.reverse();
        }
        let registry = build_frozen_registry(&modules).unwrap();
        let layout = |name: &str| {
            let definition = registry
                .layouts
                .values()
                .find(|definition| definition.name == name)
                .unwrap();
            (definition.size_bytes, definition.align_bytes)
        };
        assert_eq!(
            (layout("First"), layout("Second")),
            if attached {
                ((4, 4), (16, 8))
            } else {
                ((0, 0), (0, 0))
            },
            "module order must not choose a same-named generic declaration"
        );
    }

    /// End-to-end for the #219 dual-run gate: freeze the registry over a module with a concrete scalar
    /// `impl` method (the shape of `impl Math for f32 { fn exp(..) }` in the stdlib), then type-check a
    /// caller *against that registry*. The in-situ parity gate in `check_methodcall_expr` fires at the
    /// `x.exp()` site -- the registry-backed `ModuleInterface` must resolve `(f32, "exp")` that the AST
    /// impl-walk resolves. Passing (no debug-assert panic) proves the interface is a sufficient method
    /// oracle at a real resolution site, not just in isolation.
    #[test]
    fn type_checker_method_resolution_agrees_with_registry() {
        let mut m = parse_and_resolve(
            "crate::m",
            "trait Math { fn exp(self: Self) -> Self; }\n\
             impl Math for f32 { fn exp(self: f32) -> f32 { return self; } }\n\
             fn use_it(x: f32) -> f32 { return x.exp(); }\n",
        );
        let reg = build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        assert!(
            !reg.methods.is_empty(),
            "the registry must capture the concrete impl method for the gate to run"
        );
        let session = Arc::new(GlobalSession::with_registry(1, reg));

        // The env borrows a *clone*, leaving `m` free to be mutated by `check_function`.
        let env_mods = vec![m.clone()];
        let env = GlobalAstEnv::build(&env_mods);
        let mut worker = LocalWorkerState::new(session);
        let mut checker = TypeChecker::new(&env, &mut worker);
        for f in &mut m.functions {
            checker.check_function(f);
        }
        // Reaching here means the dual-run gate held: the registry resolved `f32.exp` exactly where
        // the AST walk did. Guard against silent resolution failure too (warnings are fine).
        let hard_errors: Vec<_> = checker
            .errors
            .iter()
            .filter(|d| d.level == DiagnosticLevel::Error)
            .collect();
        assert!(
            hard_errors.is_empty(),
            "type check reported errors: {:?}",
            hard_errors
        );
    }

    /// Cross-module return provenance (#265 step 7): the borrow checker refines a reborrow through an
    /// *imported* callee using the provenance code carried in the `.vxlib` interface, not the AST
    /// summary (empty for an import). `pick(a, b) -> &b.slot` derives from `b` only, so a caller that
    /// keeps the result live may mutate `a`'s storage but not `b`'s — and that precision must survive
    /// the compile boundary. Contrast with the conservative default (no interface), which assumes the
    /// result aliases *both* arguments.
    #[test]
    fn borrow_check_reads_return_provenance_from_a_vxlib_interface() {
        use crate::metadata::{deserialize_registry_interface, serialize_registry_interface};

        // The "library": Map + a per-parameter-provenance reference return + a mutator. Freeze its
        // registry and round-trip it through the interface codec, exactly as a `.vxlib` would.
        let lib = parse_and_resolve(
            "crate::lib",
            "struct Map { slot: i32, present: i32 }\n\
             fn insert(m: &mut Map, v: i32) -> void { m.slot = v; m.present = 1i32; }\n\
             fn pick(a: &Map, b: &Map) -> &i32 { return &b.slot; }\n",
        );
        let lib_reg = build_frozen_registry(std::slice::from_ref(&lib)).expect("acyclic");
        let imported = deserialize_registry_interface(&serialize_registry_interface(&lib_reg))
            .expect("round-trip");
        assert_eq!(
            imported
                .fn_sigs
                .get(&crate::symbol::Symbol::from("pick"))
                .unwrap()
                .ret_prov,
            2,
            "pick's return derives from parameter slot 1 (b), carried across the boundary"
        );

        // The consumer calls the imported `pick`/`insert`. It is checked with the *signatures*
        // visible (so the calls resolve) but no *bodies* — modeling what a `.vxlib` provides — so
        // `return_provenances` misses `pick` and the checker must read the registry's `ret_prov`.
        // (The redeclared signatures are a scaffold to feed the env; their bodies are stripped by
        // `clone_signature` and never consulted — the provenance comes only from the merged registry.)
        let consumer = parse_and_resolve(
            "crate::app",
            "struct Map { slot: i32, present: i32 }\n\
             fn insert(m: &mut Map, v: i32) -> void { m.slot = v; m.present = 1i32; }\n\
             fn pick(a: &Map, b: &Map) -> &i32 { return &b.slot; }\n\
             fn main() -> i32 {\n\
               let mut x = Map { slot: 1i32, present: 1i32 };\n\
               let mut y = Map { slot: 2i32, present: 1i32 };\n\
               let r = pick(&x, &y);\n\
               insert(&mut y, 99i32);\n\
               insert(&mut x, 99i32);\n\
               return *r;\n\
             }\n",
        );

        // Check `main` against a session whose registry is `reg`; count hard borrow errors. The env
        // is the signature-only clone (bodies stripped → `pick` absent from `return_provenances`),
        // and we deliberately do not annotate provenances — modeling a summary that lives only in the
        // interface.
        let run = |reg: crate::registry::ImmutableGlobalRegistry| -> usize {
            let session = Arc::new(GlobalSession::with_registry(1, reg));
            let env_mods = vec![consumer.clone_signature()];
            let env = GlobalAstEnv::build(&env_mods);
            let mut worker = LocalWorkerState::new(session);
            let mut checker = TypeChecker::new(&env, &mut worker);
            let mut main_fn = consumer
                .functions
                .iter()
                .find(|f| f.name.as_ref() == "main")
                .unwrap()
                .clone();
            checker.check_function(&mut main_fn);
            checker
                .errors
                .iter()
                .filter(|d| d.level == DiagnosticLevel::Error)
                .count()
        };

        // With the interface merged, `r` aliases only `y` (slot 1): mutating `y` conflicts, mutating
        // `x` is accepted — exactly one borrow error.
        assert_eq!(
            run(imported),
            1,
            "cross-module provenance: only the mutation of `y` (which `r` aliases) is rejected"
        );

        // Baseline: no interface (empty registry). The summary misses AND the registry misses, so the
        // checker falls to the conservative `AnyParam` — `r` is assumed to alias *both* args, so both
        // mutations are rejected. That delta is exactly what the `.vxlib` provenance buys.
        assert_eq!(
            run(build_frozen_registry(&[]).expect("empty registry")),
            2,
            "without the interface, the conservative default rejects both mutations"
        );
    }

    /// Phase 2 (#219 flip): a consumer resolves an imported call *entirely* from the merged registry —
    /// the callee is absent from the AST env — for both the type-check (the `E2002`-site `fn_sigs`
    /// fallback) and the borrow reborrow-tracking (`resolve_callee_ref_signature`'s registry fallback),
    /// then applies its `ret_prov`. `pick(a, b) -> b` (scalar refs, no struct GID) derives from slot 1,
    /// so a caller may mutably reborrow `x` but not `y` — resolved with no imported AST at all.
    #[test]
    fn borrow_check_resolves_imported_call_from_registry_only() {
        use crate::metadata::{deserialize_registry_interface, serialize_registry_interface};

        // Library: a scalar-reference per-parameter-provenance return. Freeze + round-trip its
        // interface. `pick` exists ONLY here and in the resulting registry — never in the consumer.
        let lib = parse_and_resolve(
            "crate::lib",
            "pub fn pick(a: &i32, b: &i32) -> &i32 { return b; }",
        );
        let lib_reg = build_frozen_registry(std::slice::from_ref(&lib)).expect("acyclic");
        let imported = deserialize_registry_interface(&serialize_registry_interface(&lib_reg))
            .expect("round-trip");
        assert_eq!(
            imported
                .fn_sigs
                .get(&crate::symbol::Symbol::from("pick"))
                .unwrap()
                .ret_prov,
            2
        );

        // Check a consumer that calls the registry-only `pick` and mutably reborrows one local. The
        // consumer declares only `bump`/`main` — `pick` is resolved purely from the registry.
        let check = |mutate: &str| -> usize {
            let src = format!(
                "fn bump(n: &mut i32) -> void {{ }}\n\
                 fn main() -> i32 {{\n\
                   let mut x = 10i32;\n\
                   let mut y = 20i32;\n\
                   let r = pick(&x, &y);\n\
                   bump(&mut {mutate});\n\
                   return *r;\n\
                 }}\n"
            );
            let consumer = parse_and_resolve("crate::app", &src);
            // Sanity: the consumer genuinely does NOT define `pick` — resolution must use the registry.
            assert!(consumer.functions.iter().all(|f| f.name.as_ref() != "pick"));
            let mut reg = build_frozen_registry(std::slice::from_ref(&consumer)).expect("app reg");
            reg.merge_from(
                deserialize_registry_interface(&serialize_registry_interface(&lib_reg)).unwrap(),
            );
            let session = Arc::new(GlobalSession::with_registry(1, reg));
            let env_mods = vec![consumer.clone_signature()];
            let env = GlobalAstEnv::build(&env_mods);
            let mut worker = LocalWorkerState::new(session);
            let mut checker = TypeChecker::new(&env, &mut worker);
            let mut main_fn = consumer
                .functions
                .iter()
                .find(|f| f.name.as_ref() == "main")
                .unwrap()
                .clone();
            checker.check_function(&mut main_fn);
            checker
                .errors
                .iter()
                .filter(|d| d.level == DiagnosticLevel::Error)
                .count()
        };

        // `r` derives from `b` (= `y`): reborrowing `x` is fine, reborrowing `y` conflicts — all with
        // `pick` resolved from the interface, no imported AST.
        assert_eq!(
            check("x"),
            0,
            "mutably reborrowing the non-aliased `x` is accepted"
        );
        assert_eq!(
            check("y"),
            1,
            "mutably reborrowing the aliased `y` is rejected"
        );
    }

    /// The freeze computes real layouts (#199), not the earlier 0/0 stub: field offsets honour
    /// natural alignment, nested nominals recurse by GID, and a C-like enum is an i32 discriminant.
    #[test]
    fn frozen_registry_computes_real_layouts() {
        let m = parse_and_resolve(
            "crate::m",
            "struct Pair { a: i8, b: i32 }\n\
             struct Wrap { flag: i8, inner: Pair }\n\
             enum Color { Red, Green, Blue }",
        );
        let reg = build_frozen_registry(std::slice::from_ref(&m)).expect("acyclic");
        let hash = crate::hash::compute_module_hash("crate::m");
        let lookup = |name: &str| {
            let id = reg
                .resolve_in_module(hash, &crate::symbol::Symbol::from(name))
                .unwrap();
            reg.layouts[&id].clone()
        };

        // Pair { a: i8 @0, b: i32 @4 } -> size 8, align 4 (3 bytes of padding after `a`).
        let pair = lookup("Pair");
        assert_eq!((pair.size_bytes, pair.align_bytes), (8, 4));
        assert_eq!(pair.fields[0].offset, 0);
        assert_eq!(pair.fields[1].offset, 4);

        // Wrap { flag: i8 @0, inner: Pair @4 } -> size 12, align 4 (nested nominal recurses).
        let wrap = lookup("Wrap");
        assert_eq!((wrap.size_bytes, wrap.align_bytes), (12, 4));
        assert_eq!(wrap.fields[1].offset, 4);
        assert_eq!(wrap.fields[1].size, 8);

        // A payload-free enum is a bare i32 discriminant.
        let color = lookup("Color");
        assert_eq!((color.size_bytes, color.align_bytes), (4, 4));
    }

    fn parse_only(path: &str, src: &str) -> VxModule {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut prog = parser.parse().expect("parse failed");
        prog.module_path = path.into();
        prog
    }

    /// End-to-end cross-module identity through the flat pipeline (#194): module A defines `Foo`,
    /// module B holds it *by value* as `struct Bar { f: A::Foo }`. After name resolution attaches
    /// A's GID to the qualified reference, `build_frozen_registry` (Phase 2 freeze) must both index
    /// `Foo` under A's module hash and resolve Bar's by-value edge to A's `Foo` node -- proving the
    /// registry carries cross-module identity and the `module_indices` read path works end to end.
    #[test]
    fn frozen_registry_carries_cross_module_by_value_identity() {
        let mut modules = vec![
            parse_only("A", "struct Foo { x: i32 }"),
            parse_only("B", "struct Bar { f: A::Foo }"),
        ];
        // Resolve names across *both* modules (the parallel phase builds one symbol map for all).
        name_resolution_phase(&mut modules, Schedule::Parallel);

        // Builds only if Bar's by-value dependency on A::Foo resolved to a registered node.
        let reg = build_frozen_registry(&modules).expect("cross-module by-value dep resolves");

        let a_hash = crate::hash::compute_module_hash("A");
        let foo = reg
            .resolve_in_module(a_hash, &crate::symbol::Symbol::from("Foo"))
            .expect("A::Foo indexed under A's module hash");
        assert_eq!(foo.module_id(), a_hash, "word 0 is A's module hash");

        let bar = reg
            .resolve_in_module(
                crate::hash::compute_module_hash("B"),
                &crate::symbol::Symbol::from("Bar"),
            )
            .expect("Bar indexed under B's module hash");
        assert!(
            reg.layouts[&bar].by_value_dependencies.contains(&foo),
            "Bar carries A::Foo (cross-module) as a by-value dependency"
        );
    }

    /// Cross-module *by-value* recursion is still an infinite-sized layout: A::Node holds B::Other
    /// by value and B::Other holds A::Node by value. The Phase-2 freeze must detect the cycle across
    /// the module boundary — the cross-module GIDs from #194 make both edges resolvable, so
    /// `toposort` sees the loop.
    #[test]
    fn frozen_registry_detects_cross_module_by_value_recursion() {
        let mut modules = vec![
            parse_only("A", "struct Node { o: B::Other }"),
            parse_only("B", "struct Other { n: A::Node }"),
        ];
        name_resolution_phase(&mut modules, Schedule::Parallel);
        match build_frozen_registry(&modules) {
            Err(PipelineError::Semantic(msg)) => {
                assert!(msg.contains("Infinite-sized recursive layout"), "{msg}")
            }
            other => panic!("expected a cross-module cycle error, got {other:?}"),
        }
    }

    /// The barrier and the lowering pass as codegen runs them, for a program the check phase has
    /// already checked: the workers that lowered each emitted body, in emission order.
    fn lower_checked(
        modules: &[VxModule],
        results: &mut [FunctionCheck],
        session: &Arc<GlobalSession>,
    ) -> Vec<(LocalWorkerState, crate::decline::Lowered<()>)> {
        let (slow, gen, off, _, _) = deduplication_phase(results, session);
        let (buckets, _) = route_monomorphs(modules, results, Schedule::Parallel);
        let monos: Vec<syntax::Function> = buckets.into_iter().flatten().collect();
        let session2 = epoch_2_session(session, (slow, gen, off), &monos);
        lower_bodies_phase(modules, &monos, &session2, Schedule::Parallel).workers
    }

    /// The real lowering pass lowers a scalar function body into its worker's `local_hir_stream`
    /// (not just the direct unit-test path). Proves the wiring end-to-end, with the debug
    /// `verify_hir_stream` hook active.
    #[test]
    fn lower_bodies_phase_lowers_scalar_body_to_hir() {
        use crate::bytecode::Opcode;
        let mut modules = vec![parse_only(
            "m",
            "fn add(a: i32, b: i32) -> i32 { return a + b; }",
        )];
        name_resolution_phase(&mut modules, Schedule::Parallel);
        let registry = build_frozen_registry(&modules).expect("registry");
        let session = Arc::new(GlobalSession::with_registry(1, registry));
        let env_mods: Vec<VxModule> = modules.iter().map(|m| m.clone_signature()).collect();
        let env = GlobalAstEnv::build(&env_mods);

        let mut results = type_check_phase(
            &mut modules,
            &session,
            &env,
            Schedule::Parallel,
            &Reported::EveryModule,
            Vec::new(),
        )
        .expect("type check ok")
        .checks;
        let lowered = lower_checked(&modules, &mut results, &session);
        let ops: Vec<Opcode> = lowered[0]
            .0
            .local_hir_stream
            .iter()
            .map(|i| i.opcode)
            .collect();
        assert_eq!(
            ops,
            vec![Opcode::Load, Opcode::Load, Opcode::Add, Opcode::Ret],
            "scalar body lowered through the parallel phase"
        );
    }

    /// Transfer-lowering bodies flow through BOTH schedules of `type_check_phase` (#353).
    /// The driver path has a FileCheck test asserting the E3002 itself; this is the only coverage
    /// the pipeline branches have, because no vxc flag reaches them. The phase fails fast on a
    /// semantic error rather than returning diagnostics, so the assertion is Err-vs-Ok -- with a
    /// control (same module, lowering removed) so the failure is attributable to the lowering
    /// body and nothing else.
    #[test]
    fn type_check_phase_checks_transfer_lowering_bodies() {
        let broken_lowering = r#"
impl Transfer<Memory::L2, Memory::SMEM> for Topology::Dev {
    fn bad(n: i32) -> i32 { let s = "hello"; return s; }
}
fn main() -> i32 { return 0; }
"#;
        let control = "fn main() -> i32 { return 0; }";
        for sched in [Schedule::Sequential, Schedule::Parallel] {
            for (src, should_pass) in [(control, true), (broken_lowering, false)] {
                let mut modules = vec![parse_only("m", src)];
                name_resolution_phase(&mut modules, Schedule::Parallel);
                let registry = build_frozen_registry(&modules).expect("registry");
                let session = Arc::new(GlobalSession::with_registry(1, registry));
                let env_mods: Vec<VxModule> = modules.iter().map(|m| m.clone_signature()).collect();
                let env = GlobalAstEnv::build(&env_mods);
                let result = type_check_phase(
                    &mut modules,
                    &session,
                    &env,
                    sched,
                    &Reported::EveryModule,
                    Vec::new(),
                );
                let outcome = match &result {
                    Ok(_) => "Ok".to_string(),
                    Err(e) => format!("{e:?}"),
                };
                assert_eq!(
                    result.is_ok(),
                    should_pass,
                    "under {sched:?}: a type-broken lowering body must fail the phase and the \
                     control must pass; got {outcome}"
                );
            }
        }
    }

    /// A tensor-typed signature contributes the tensor's GID (element + shape) to the flat type
    /// stream, matching what the HIR body path (`flatten::tensor_gid_of`) emits — one identity for a
    /// tensor whether it appears in a signature or a lowered body (#199).
    #[test]
    fn tensor_signature_emits_the_tensor_gid() {
        let m = parse_only("m", "fn f(q: Tensor<f32, [2, 4]>) -> i32 { return 0; }");
        let mut worker = LocalWorkerState::new(Arc::new(GlobalSession::new(1)));
        emit_function_type_gids(&m.functions[0], &mut worker);
        let expected = crate::hir::flatten::tensor_gid(
            &crate::syntax::ElementType::F32,
            &["2".to_string(), "4".to_string()],
        );
        assert!(
            worker.local_type_stream.contains(&expected),
            "signature emits the tensor GID matching the body path"
        );
    }

    /// A recursive *enum* held by value is infinite-sized too: `enum Tree { Leaf, Node(Tree) }`.
    /// With variant payloads now resolved, the registry sees the `Tree -> Tree` by-value edge and
    /// detects the cycle. (Regression guard for enum payload resolution.)
    #[test]
    fn frozen_registry_detects_recursive_enum_by_value() {
        let mut modules = vec![parse_only("m", "enum Tree { Leaf, Node(Tree) }")];
        name_resolution_phase(&mut modules, Schedule::Parallel);
        match build_frozen_registry(&modules) {
            Err(PipelineError::Semantic(msg)) => {
                assert!(msg.contains("Infinite-sized recursive layout"), "{msg}")
            }
            other => panic!("expected an enum cycle error, got {other:?}"),
        }
    }

    /// Indirection across the module boundary breaks the cycle: `n: &A::Node` is a reference, not a
    /// by-value dependency, so the registry builds with both types registered.
    #[test]
    fn frozen_registry_cross_module_cycle_broken_by_indirection() {
        let mut modules = vec![
            parse_only("A", "struct Node { o: B::Other }"),
            parse_only("B", "struct Other { n: &A::Node }"),
        ];
        name_resolution_phase(&mut modules, Schedule::Parallel);
        let reg =
            build_frozen_registry(&modules).expect("indirection breaks the cross-module cycle");
        assert_eq!(reg.layouts.len(), 2);
    }

    /// Order-sensitive determinism (#196): the flat GID stream must be byte-identical **in order**,
    /// and identical **across thread counts** — the barrier's patch and the metadata dictionary
    /// read it by position, so a scheduling-dependent race or an order-dependent phase is a
    /// correctness bug even when the *set* of GIDs matches. Running the whole pipeline under a
    /// 1-thread and an 8-thread rayon pool catches races the earlier same-pool set-comparison
    /// could not. A nominal in a signature is what puts a GID in this stream: bodies are lowered
    /// after the barrier, so scalar signatures alone contribute nothing here.
    #[test]
    fn flat_type_stream_order_is_deterministic_across_thread_counts() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vx_det_types_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srcs = [
            (
                "a.vx",
                "struct Pair { a: i32, b: i32 }\n\
                 fn mk(a: i32, b: i32) -> Pair { return Pair { a: a, b: b }; }\n\
                 fn mul(a: i32, b: i32) -> i32 { return a * b; }",
            ),
            (
                "b.vx",
                "fn clamp(n: i32) -> i32 { let mut s = 0; for i in 0..n { s = s + i; } return s; }",
            ),
        ];
        let mut paths = Vec::new();
        for (name, src) in srcs {
            let p = dir.join(name);
            std::fs::File::create(&p)
                .unwrap()
                .write_all(src.as_bytes())
                .unwrap();
            paths.push(p.to_string_lossy().to_string());
        }

        let run = |threads: usize| -> Vec<[u64; 4]> {
            let pool = crate::config::compiler_thread_pool(threads).unwrap();
            pool.install(|| {
                compile_pipeline_type_stream(&paths)
                    .expect("pipeline")
                    .into_iter()
                    .map(|id| id.words)
                    .collect()
            })
        };

        let single = run(1);
        let many = run(8);
        assert!(!single.is_empty(), "expected a non-empty stream");
        assert_eq!(
            single, many,
            "flat type stream order differs across thread counts (non-deterministic)"
        );
        assert_eq!(many, run(8), "flat type stream order differs across reruns");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The argument list a generic-instance parameter type keys its identity on, as
    /// `emit_type_gid` would compute it.
    fn instantiation_key(src: &str, fn_name: &str) -> Vec<crate::gid::TypeId> {
        // Resolution first, as the pipeline does it. `nominal_gid` reads the GID `resolve_names`
        // attaches, and answers `None` for a nominal that has none -- which is the right answer
        // (an unresolvable argument list must fail rather than silently shrink, which is the whole
        // point of #305) but means a parse-only module would test the wrong thing.
        let mut mods = vec![parse_only("m", src)];
        name_resolution_phase(&mut mods, Schedule::Sequential);
        let m = &mods[0];
        let ty = &m
            .functions
            .iter()
            .find(|f| f.name.as_ref() == fn_name)
            .unwrap_or_else(|| panic!("no fn {fn_name}"))
            .params[0]
            .1;
        let syntax::Type::GenericInstance(_, args) = ty else {
            panic!("expected a generic instance parameter, got {ty:?}");
        };
        args.iter()
            .map(|a| {
                nominal_gid(a).unwrap_or_else(|| {
                    panic!(
                        "argument {a:?} has no identity -- nominal_gid is \
                                               supposed to be total for anything that can appear \
                                               in an argument list"
                    )
                })
            })
            .collect()
    }

    /// #305: a *nested* generic argument is part of the instantiation's identity.
    ///
    /// `nominal_gid` used to answer `None` for a `GenericInstance` argument, and the call site
    /// dropped it with `filter_map` — so `Foo<Bar<i32>>` and `Foo<Baz<i32>>` both interned the
    /// **empty** argument list and shared one arena entry. Two different types with one identity is
    /// a miscompile waiting for a program that stores through one and loads through the other, and
    /// nothing downstream could have caught it: by then they are the same GID.
    ///
    /// Asserting on the argument list rather than on the final GID is deliberate. That list *is*
    /// the interner's key (`intern_generic` and `deduplication_phase` both key on `Vec<TypeId>`),
    /// so this is the equality that decides whether two instantiations collide, before any mode's
    /// choice of arena index or digest enters into it.
    #[test]
    fn nested_generic_arguments_are_part_of_instantiation_identity() {
        let src = "struct Bar<T> { p: *mut T }\n\
                   struct Baz<T> { p: *mut T }\n\
                   struct Foo<T> { p: *mut T }\n\
                   fn f(a: Foo<Bar<i32>>) -> i32 { return 0; }\n\
                   fn g(a: Foo<Baz<i32>>) -> i32 { return 0; }\n";
        let f = instantiation_key(src, "f");
        let g = instantiation_key(src, "g");
        assert_eq!(f.len(), 1, "one argument each");
        assert_ne!(
            f, g,
            "Foo<Bar<i32>> and Foo<Baz<i32>> produced the same interner key"
        );
    }

    /// #309: a *const* generic argument is part of the instantiation's identity.
    ///
    /// Same failure as #305 by a different route: `Type::Const` had no `nominal_gid` arm, so
    /// `Grid<i32, 2, 3>` and `Grid<i32, 4, 5>` keyed on `[i32]` alone. Two differently-sized grids
    /// sharing one identity is the shape of bug that reads past the end of an allocation.
    ///
    /// The rendering is span-free on purpose: `Type::Const`'s `Mangle` arm uses
    /// `format!("{:?}", expr)`, whose `Debug` output embeds source spans, so the *same* constant
    /// written at two source locations would otherwise hash differently — the opposite error, and a
    /// far more confusing one.
    #[test]
    fn const_generic_arguments_are_part_of_instantiation_identity() {
        let src = "struct Grid<T, const R : i32, const C : i32> { p: *mut T }\n\
                   fn f(a: Grid<i32, 2, 3>) -> i32 { return 0; }\n\
                   fn g(a: Grid<i32, 4, 5>) -> i32 { return 0; }\n\
                   fn h(a: Grid<i32, 2, 3>) -> i32 { return 0; }\n\
                   fn k(a: Grid<i32, 1 + 1, 3>) -> i32 { return 0; }\n";
        let f = instantiation_key(src, "f");
        let g = instantiation_key(src, "g");
        let h = instantiation_key(src, "h");
        let k = instantiation_key(src, "k");
        assert_ne!(
            f, g,
            "Grid<i32,2,3> and Grid<i32,4,5> produced the same interner key"
        );
        assert_eq!(
            f, h,
            "the same instantiation written twice must produce the same key -- if this fails the \
             const rendering is not span-free"
        );
        assert_eq!(
            f, k,
            "Grid<i32, 1 + 1, 3> and Grid<i32, 2, 3> are one type, so they need one key"
        );
    }

    /// The determinism claim that actually matters: the **compiler's output**.
    ///
    /// The GID and HIR stream checks either side of this one assert that internal state is
    /// scheduling-independent, which is necessary but is not a statement about what the compiler
    /// produces. This one runs the whole pipeline through codegen at 1 and 8 threads and compares
    /// the emitted MLIR text byte for byte — every symbol, every SSA number, every `distinct[]` id
    /// and string-global index, which are precisely the things a parallel emitter could number by
    /// arrival order if it were written carelessly (#311).
    /// Write `srcs` into a fresh directory and return their paths, for a test that needs a
    /// multi-module compilation on disk.
    fn scratch_modules(tag: &str, srcs: &[(&str, &str)]) -> Vec<String> {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vx_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        srcs.iter()
            .map(|(name, src)| {
                let path = dir.join(name);
                std::fs::File::create(&path)
                    .unwrap()
                    .write_all(src.as_bytes())
                    .unwrap();
                path.to_string_lossy().to_string()
            })
            .collect()
    }

    /// A parse error names its file once, in the `Error[E1001] at FILE:LINE:COL:` header.
    #[test]
    fn a_parse_error_names_its_file_once() {
        let bad = scratch_modules(
            "parse_error_once",
            &[("bad.vx", "fn main() -> i32 { let x = 10 return x; }\n")],
        );
        let err = compile_pipeline_mlir(&bad).expect_err("a missing `;` must be refused");
        let text = err.to_string();
        assert!(
            text.contains("Error[E1001] at ") && text.contains("bad.vx:1:"),
            "{text}"
        );
        assert_eq!(text.matches("bad.vx").count(), 1, "{text}");
    }

    /// The pipeline refuses a machine model whose declarations contradict each other.
    ///
    /// The point is that it refuses at all. These checks read the whole program rather than one
    /// function, and this path ran none of them -- so the parallel frontend accepted models the
    /// sequential one rejected, and the corpus the scaling benchmark runs on was one of them.
    #[test]
    fn the_pipeline_refuses_a_declaration_model_the_driver_would_refuse() {
        // Two modules, one name, two different declarations: which one is in force would be the
        // order the modules happened to merge in.
        let conflict = scratch_modules(
            "decl_conflict",
            &[
                (
                    "a.vx",
                    "Memory CPU_DRAM {}\n                     Memory SMEM { within: Memory::CPU_DRAM, capacity: 1 GiB }\n                     fn one() -> i32 { return 1; }\n",
                ),
                (
                    "b.vx",
                    "Memory CPU_DRAM {}\n                     Memory SMEM { within: Memory::CPU_DRAM, capacity: 99 GiB }\n                     fn two() -> i32 { return 2; }\n",
                ),
            ],
        );
        let err = compile_pipeline_mlir(&conflict)
            .expect_err("two modules declaring SMEM differently must be refused");
        // On the message, not just on the variant: any error would satisfy `expect_err`, including
        // one from a phase that never reached these checks.
        assert!(
            matches!(
                &err,
                PipelineError::Failed {
                    in_declarations: true,
                    ..
                }
            ),
            "expected a declaration error, got {err:?}"
        );

        // Two names, one dispatch id. DO2TX and DSC0A both hash to 117023822, so everything keyed
        // by the id would silently treat them as one space.
        let collision = scratch_modules(
            "decl_collision",
            &[(
                "a.vx",
                "Memory CPU_DRAM {}\n                 Memory DO2TX { within: Memory::CPU_DRAM, capacity: 60 MiB }\n                 Memory DSC0A { within: Memory::CPU_DRAM, capacity: 24 GiB }\n                 fn one() -> i32 { return 1; }\n",
            )],
        );
        let err = compile_pipeline_mlir(&collision)
            .expect_err("two spaces sharing a dispatch id must be refused");
        assert!(
            matches!(
                &err,
                PipelineError::Failed {
                    in_declarations: true,
                    ..
                }
            ),
            "expected a declaration error, got {err:?}"
        );

        // And a model with nothing wrong with it still compiles, so the check is not simply
        // refusing every program that declares a memory space.
        let clean = scratch_modules(
            "decl_clean",
            &[(
                "a.vx",
                "Memory CPU_DRAM {}\n                 Memory SMEM { within: Memory::CPU_DRAM, capacity: 1 GiB }\n                 fn one() -> i32 { return 1; }\n",
            )],
        );
        assert!(
            compile_pipeline_mlir(&clean).is_ok(),
            "a coherent machine model must still compile"
        );
    }

    #[test]
    fn pipeline_emits_byte_identical_mlir_across_thread_counts() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vx_det_mlir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srcs = [
            (
                "a.vx",
                "fn add(a: i32, b: i32) -> i32 { return a + b; }\n\
                 fn mul(a: i32, b: i32) -> i32 { return a * b; }",
            ),
            (
                "b.vx",
                "fn tri(n: i32) -> i32 { let mut s = 0; for i in 0..n { s = s + i; } return s; }\n\
                 fn pick(n: i32) -> i32 { if n < 0 { return 0; } return n; }",
            ),
        ];
        let mut paths = Vec::new();
        for (name, src) in srcs {
            let p = dir.join(name);
            std::fs::File::create(&p)
                .unwrap()
                .write_all(src.as_bytes())
                .unwrap();
            paths.push(p.to_string_lossy().to_string());
        }

        let run = |threads: usize| -> String {
            let pool = crate::config::compiler_thread_pool(threads).unwrap();
            pool.install(|| {
                compile_pipeline_mlir(&paths)
                    .expect("pipeline")
                    .expect("the flat emitter should cover this corpus")
            })
        };

        let single = run(1);
        // Every function in the corpus reached MLIR: a decline is a `None`, but a *silent* drop
        // would not be, and an emitter that lost a function would still look deterministic.
        for name in ["add", "mul", "tri", "pick"] {
            assert!(
                single.contains(&format!("func.func @{name}(")),
                "missing @{name} in emitted MLIR:\n{single}"
            );
        }
        assert_eq!(single, run(8), "emitted MLIR differs across thread counts");
        assert_eq!(single, run(8), "emitted MLIR differs across reruns");

        // The sequential arm has to be the *same compiler*, or the baseline it provides measures
        // something else and every ratio taken against it is meaningless. Same text, byte for byte.
        let seq = compile_pipeline_mlir_with(&paths, Schedule::Sequential)
            .expect("pipeline")
            .expect("the flat emitter should cover this corpus");
        assert_eq!(
            single, seq,
            "the sequential schedule emits different MLIR than the parallel one"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The memory-algebra constructs are deterministic across thread counts too.
    ///
    /// Every other determinism test in this file compiles plain arithmetic. So does the corpus
    /// generator the ladder and `intern_bench` share -- it emits no `Memory`, no `Topology`, no
    /// `transfer`, no `spawn`, and no lowering. Two weeks of Vx#353 work therefore ran entirely
    /// outside what the parallel pipeline is measured on, and "the pipeline is still deterministic"
    /// was a claim about code none of it touched.
    ///
    /// These constructs are the ones most likely to break it, because they are the ones that carry
    /// state ACROSS functions: a topology declaration is per-compilation rather than per-function,
    /// a transfer resolves a route against it, and a lowering is selected by (edge, machine).
    ///
    /// The topologies are named apart on purpose. Declarations are per-COMPILATION, not per-module
    /// (docs/parallel_compiler_architecture.md 2.7), so three modules spelling `Topology Dev`
    /// differently in one compile is a collision by design and not a race -- the first draft did
    /// exactly that and the transfer resolved against whichever `Dev` won. Cross-compilation
    /// isolation is a separate guarantee, and architecture_test.rs already pins it.
    #[test]
    fn memalg_constructs_are_deterministic_across_thread_counts() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vx_det_memalg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // A placement, a transfer and a spawn, per module, with the topology name shared and the
        // memory different. `impl Transfer` lives in its own module: the third traversal in
        // `type_check_phase` walks lowerings separately from functions and impl methods, and this
        // is what puts anything in it.
        let module = |top: &str, mem: &str, edge_cost: &str, entry: &str| {
            format!(
                "Memory CPU_DRAM {{}}\n\
                 Memory {mem} {{ within: Memory::CPU_DRAM, capacity: 40 GiB, bandwidth: 3 TB/s }}\n\
                 Topology {top} {{\n\
                 \x20 arch: nvptx64,\n\
                 \x20 memory: Memory::{mem},\n\
                 \x20 visible: [Memory::CPU_DRAM, Memory::{mem}],\n\
                 \x20 transfer Memory::CPU_DRAM -> Memory::{mem} : {edge_cost}\n\
                 }}\n\
                 fn {entry}() -> i32 {{\n\
                 \x20 let mut a = Tensor<f32>([ 2, 2 ]);\n\
                 \x20 a[0][0] = 1.0;\n\
                 \x20 let mut ad = transfer(a, Memory::{mem});\n\
                 \x20 spawn on(Topology::{top}) {{\n\
                 \x20   ad[0][0] = 2.0;\n\
                 \x20 }}\n\
                 \x20 return 0;\n\
                 }}\n"
            )
        };
        let with_lowering = "Memory CPU_DRAM {}\n\
             Memory GPU_HBM { within: Memory::CPU_DRAM, capacity: 40 GiB, bandwidth: 3 TB/s }\n\
             Memory SMEM {\n\
               within: Memory::GPU_HBM, capacity: 228 KiB, bandwidth: 128 B/cyc,\n\
               granule: 1 KiB, managed: explicit, scope: sm\n\
             }\n\
             Topology Acc {\n\
               arch: nvptx64,\n\
               memory: Memory::GPU_HBM,\n\
               visible: [Memory::GPU_HBM, Memory::SMEM],\n\
               transfer Memory::CPU_DRAM -> Memory::GPU_HBM : 63 GB/s,\n\
               transfer Memory::GPU_HBM -> Memory::SMEM\n\
             }\n\
             impl Transfer<Memory::GPU_HBM, Memory::SMEM> for Topology::Acc {\n\
               fn move_tile(src: &Tensor<f32, [2, 2]>, dst: &mut Tensor<f32, [2, 2]>) -> i32 {\n\
                 for i in 0..raw::extent(src) {\n\
                   raw::store(dst, i, raw::load(src, i));\n\
                 }\n\
                 raw::barrier();\n\
                 return 0;\n\
               }\n\
             }\n\
             fn drive() -> i32 { return 0; }\n";

        let srcs = [
            ("m0.vx", module("DevA", "GPU_HBM", "63 GB/s", "main")),
            ("m1.vx", module("DevB", "NPU_HBM", "40 GB/s", "run_b")),
            ("m2.vx", module("DevC", "Local_SRAM", "128 GB/s", "run_c")),
            ("m3.vx", with_lowering.to_string()),
        ];
        let mut paths = Vec::new();
        for (name, src) in &srcs {
            let p = dir.join(name);
            std::fs::File::create(&p)
                .unwrap()
                .write_all(src.as_bytes())
                .unwrap();
            paths.push(p.to_string_lossy().to_string());
        }

        let run = |threads: usize| -> Vec<[u64; 4]> {
            let pool = crate::config::compiler_thread_pool(threads).unwrap();
            pool.install(|| {
                compile_pipeline_type_stream(&paths)
                    .expect("pipeline")
                    .into_iter()
                    .map(|id| id.words)
                    .collect()
            })
        };

        let single = run(1);
        assert!(
            !single.is_empty(),
            "expected a non-empty stream from a memory-algebra corpus"
        );
        assert_eq!(
            single,
            run(8),
            "the type stream differs across thread counts on a corpus with topologies, \
             transfers, spawns and a lowering"
        );
        assert_eq!(single, run(4), "the type stream differs across reruns");

        // Same compiler on both schedules, as the arithmetic corpus already demands.
        let seq =
            compile_pipeline_type_stream_with(&paths, Schedule::Sequential).expect("pipeline");
        let seq: Vec<[u64; 4]> = seq.into_iter().map(|id| id.words).collect();
        assert_eq!(
            single, seq,
            "the sequential schedule produces a different type stream than the parallel one"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A module `const` in a parameter's tensor type is the number it stands for here as well as
    /// in `vxc`: this entry point expands macros itself, so it folds the `const`s itself.
    #[test]
    fn pipeline_folds_a_module_const_in_a_signature() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vx_const_extent_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("extent.vx");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(
                b"const N : i32 = 4;\n\
                  fn first(t : &Tensor<f32, [N]>) -> f32 { return t[0]; }\n\
                  fn main() -> i32 { return 0; }\n",
            )
            .unwrap();
        let text = compile_pipeline_mlir(&[path.to_string_lossy().to_string()])
            .expect("pipeline")
            .expect("the program is inside the flat subset");
        assert!(
            text.contains("func.func @first(%arg0: memref<4xf32>"),
            "`[N]` did not become `[4]`:\n{text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A module can name another module's type, and the pipeline compiles the result to MLIR.
    ///
    /// This did not work before the module path became the file stem. `resolve_nominal` looks a
    /// qualified reference up in the symbol map, which is keyed on `module_path`, and the pipeline
    /// stored the full filesystem path there — a key no `import` statement can spell. So an imported
    /// struct silently stayed unresolved, and the only reason no test caught it is that no test
    /// crossed a module boundary with a *type*. Both spellings are checked: the unqualified name via
    /// the import's leaf, and the explicit `mod::Name` form.
    #[test]
    fn pipeline_resolves_a_type_imported_from_another_module() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vx_xmod_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srcs = [
            ("shapes.vx", "pub struct Point { pub x: i32, pub y: i32 }\n"),
            (
                "user.vx",
                "import shapes::Point;\n\
                 fn ux(p: Point) -> i32 { return p.x; }\n\
                 fn uy(q: shapes::Point) -> i32 { return q.y; }\n\
                 fn main() -> i32 { return 0; }\n",
            ),
        ];
        let mut paths = Vec::new();
        for (name, src) in srcs {
            let p = dir.join(name);
            std::fs::File::create(&p)
                .unwrap()
                .write_all(src.as_bytes())
                .unwrap();
            paths.push(p.to_string_lossy().to_string());
        }

        let text = compile_pipeline_mlir(&paths)
            .expect("pipeline")
            .expect("an imported struct parameter is inside the flat subset");
        // An unresolved `Point` would leave the parameter's GID unset and the function would drop
        // out of the flat subset, declining the whole compile — so reaching a `func.func` for each
        // is the assertion. Both take an aggregate by value.
        for name in ["ux", "uy"] {
            assert!(
                text.contains(&format!("func.func @{name}(")),
                "missing @{name}; the imported type did not resolve:\n{text}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Module identity is the file stem, so two files with the same stem would be one module with
    /// one hash — every symbol in one colliding with the same-named symbol in the other. That has
    /// to be an error at the door, not a miscompile with no diagnostic.
    #[test]
    fn pipeline_rejects_two_files_with_the_same_module_name() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("vx_dup_mod_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::create_dir_all(dir.join("b")).unwrap();
        let mut paths = Vec::new();
        for sub in ["a", "b"] {
            let p = dir.join(sub).join("m.vx");
            std::fs::File::create(&p)
                .unwrap()
                .write_all(b"fn f() -> i32 { return 0; }\n")
                .unwrap();
            paths.push(p.to_string_lossy().to_string());
        }

        match compile_pipeline_type_stream(&paths) {
            Err(PipelineError::IO(msg)) => assert!(
                msg.contains("share the module name 'm'"),
                "wrong diagnostic: {msg}"
            ),
            other => panic!("expected a duplicate-module-name error, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The HIR stream is new parallel-produced state whose order is contractual (codegen indexes
    /// it by register). Assert the concatenated stream is byte-identical across thread counts.
    #[test]
    fn hir_stream_is_deterministic_across_thread_counts() {
        use crate::bytecode::Opcode;
        let build =
            || -> Vec<VxModule> {
                vec![
                parse_only("m", "fn f(a: i32, b: i32) -> i32 { let x = a * b; return x + a; }"),
                parse_only(
                    "n",
                    "fn g(n: i32) -> i32 { let mut s = 0; for i in 0..n { s = s + i; } return s; }",
                ),
            ]
            };
        let run = |threads: usize| -> Vec<(Opcode, u32, u32, u64)> {
            let pool = crate::config::compiler_thread_pool(threads).unwrap();
            pool.install(|| {
                let mut modules = build();
                name_resolution_phase(&mut modules, Schedule::Parallel);
                let registry = build_frozen_registry(&modules).expect("registry");
                let session = Arc::new(GlobalSession::with_registry(1, registry));
                let env_mods: Vec<VxModule> = modules.iter().map(|m| m.clone_signature()).collect();
                let env = GlobalAstEnv::build(&env_mods);
                let mut results = type_check_phase(
                    &mut modules,
                    &session,
                    &env,
                    Schedule::Parallel,
                    &Reported::EveryModule,
                    Vec::new(),
                )
                .expect("type check")
                .checks;
                lower_checked(&modules, &mut results, &session)
                    .iter()
                    .flat_map(|(w, _)| {
                        w.local_hir_stream
                            .iter()
                            .map(|i| (i.opcode, i.operand1.0, i.operand2.0, i.imm))
                    })
                    .collect()
            })
        };
        let single = run(1);
        let many = run(8);
        assert!(!single.is_empty(), "expected lowered HIR");
        assert_eq!(
            single, many,
            "HIR stream differs across thread counts (non-deterministic)"
        );
    }
}
