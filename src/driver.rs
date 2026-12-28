//===- driver.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compiler driver orchestrating file I/O, parsing, semantic analysis, and code generation.
//
//===----------------------------------------------------------------------===//

use crate::diagnostic::DiagnosticLevel;
use crate::parser::MacroExpander;
use crate::syntax_printer::AstPrinter;
use clap::{Parser, ValueEnum};
use codegen::MeliorGenerator;
use melior::ir::attribute::StringAttribute;
use melior::ir::operation::OperationLike;
use melior::ir::operation::OperationMutLike;
use melior::ir::BlockLike;
use std::path::{Path, PathBuf};

use crate::config::Schedule;

/// The module `--host default` is synthesised into. Nothing on disk can be called this, so it
/// cannot collide with a module a program actually imports.
const NATIVE_HOST_MODULE: &str = "<native-host>";
use crate::hir::{GlobalAstEnv, TypeChecker};
use crate::intern_mode::InternMode;
use crate::module_loader::ModuleLoader;
use crate::session::{GlobalSession, LocalWorkerState};

use crate::codegen;
#[derive(Clone, Debug, ValueEnum, PartialEq, Eq)]
pub enum Action {
    /// Only run the lexer and parser
    ParseOnly,
    /// Parse and typecheck the program, then print the AST
    PrintAst,
    /// Parse, typecheck, and emit the MLIR representation
    EmitMlir,
    /// Parse, typecheck, emit MLIR, and execute via the JIT Engine
    RunJit,
    /// Compile to an object file
    EmitObj,
    /// Compile and link a program that runs on this machine: the program that run-jit runs
    EmitExe,
    /// Parse, typecheck, emit MLIR, lower to LLVM dialect, and translate to LLVM IR
    EmitLlvm,
    /// Serialize this module's import interface (frozen registry + flat-HIR bodies) to a `.vxlib`
    /// artifact, so a downstream compile can import it without re-parsing the source (#220).
    EmitInterface,
    /// Write the program's GPU kernels as one PTX file, and a `.json` file beside it that
    /// gives each kernel's parameters (docs/lang/abi.md, section 3.5)
    EmitPtx,
    /// Write the program's Apple GPU kernels as one Metal Shading Language file, and a `.json`
    /// file beside it that gives each kernel's parameters
    EmitMsl,
    /// Parse and typecheck the program, then print each fact that the compiler trusts without a
    /// proof: each `assume`, each pointer clause that a call in `unsafe` code trusts, each
    /// `ensures` of a function in an `extern` block, and each pointer `requires` of an `extern fn`
    Audit,
}

/// What `vxc --version` prints after the name: the package version, then the commit the
/// compiler was built from when the build set `VX_VERSION_WITH_COMMIT=1`, as `0.0.3 (f1fb0333)`.
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), vx_build_commit::commit_suffix!());

#[derive(Parser, Debug, Clone)]
#[command(author, version = VERSION, about, long_about = None)]
pub struct DriverOptions {
    /// Action to perform
    #[arg(short = 'a', long = "action", value_enum, default_value_t = Action::RunJit)]
    #[arg(overrides_with_all = ["compile", "parse_only", "print_ast", "emit_mlir", "emit_llvm", "run_jit", "emit_interface", "emit_ptx", "emit_msl", "audit"])]
    pub action: Action,

    /// Output file. With several inputs, a directory that receives one output per input
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Compile to object file (alias for --action emit-obj)
    #[arg(short = 'c', overrides_with = "action")]
    pub compile: bool,

    /// Parse only (alias for --action parse-only)
    #[arg(short = 'p', long = "parse-only", overrides_with = "action")]
    pub parse_only: bool,

    /// Print AST (alias for --action print-ast)
    #[arg(long = "print-ast", overrides_with = "action")]
    pub print_ast: bool,

    /// Emit MLIR (alias for --action emit-mlir)
    #[arg(long = "emit-mlir", overrides_with = "action")]
    pub emit_mlir: bool,

    /// Emit LLVM IR (alias for --action emit-llvm)
    #[arg(long = "emit-llvm", overrides_with = "action")]
    pub emit_llvm: bool,

    /// Run JIT (alias for --action run-jit)
    #[arg(long = "run", overrides_with = "action")]
    pub run_jit: bool,

    /// Emit a serialized module interface (alias for --action emit-interface): the frozen registry +
    /// flat-HIR bodies as a `.vxlib`, for a downstream compile to import without re-parsing (#220).
    #[arg(long = "emit-interface", overrides_with = "action")]
    pub emit_interface: bool,

    /// Write the GPU kernels as PTX (alias for --action emit-ptx)
    #[arg(long = "emit-ptx", overrides_with = "action")]
    pub emit_ptx: bool,

    /// Write the Apple GPU kernels as Metal Shading Language (alias for --action emit-msl)
    #[arg(long = "emit-msl", overrides_with = "action")]
    pub emit_msl: bool,

    /// Print the facts that the compiler trusts without a proof (alias for --action audit)
    #[arg(long = "audit", overrides_with = "action")]
    pub audit: bool,

    /// With the audit, also list each use of trusted code in `core` and `std`
    #[arg(long = "audit-library")]
    pub audit_library: bool,

    /// Also prove the invariants of the types of `core` and `std`, such as
    /// `0 <= len && len <= capacity` of `Vec`. Without it, the compiler proves only the
    /// invariants of the types of the program and its packages.
    #[arg(long = "prove-library-invariants")]
    pub prove_library_invariants: bool,

    /// Link a precompiled `.vxlib` module interface: its function signatures resolve imported calls in
    /// the frontend (type + borrow check, incl. cross-module return provenance) and its portable
    /// flat-HIR bodies link in the flat codegen — all without parsing the library's source (#265 step
    /// 7 / #219). The consumer side of `--emit-interface`.
    #[arg(long = "link-interface", value_name = "FILE")]
    pub link_interface: Option<PathBuf>,

    /// Prepend a machine-model file (`Memory` / `Topology` declarations) to the compilation unit,
    /// so the same program can be admitted against a different SKU without editing it:
    /// `vxc --machine fleet/h100-sxm.vx program.vx`. Its declarations are visible to the program's
    /// capacity and placement checks exactly as if they were written inline. A name the machine
    /// file and the program both declare is an error (E6012), never a silent shadow (#281).
    #[arg(long = "machine", value_name = "FILE")]
    pub machine: Option<PathBuf>,

    /// Import a package by name: with `--package textkit=../textkit`, `import textkit::runs`
    /// reads `../textkit/runs.vx`. The stdlib paths stay as they are, and only `dir` is read for
    /// imports that start with `name`. Can be given more than once.
    #[arg(long = "package", value_name = "NAME=DIR", value_parser = parse_package)]
    pub packages: Vec<(String, PathBuf)>,

    /// Refuse trusted code in the package NAME: each `unsafe` block or `unsafe fn`, `mlir!`
    /// block, `extern` function, `extern impl` and `unsafe impl` in it is an error. Can be given
    /// more than once.
    #[arg(long = "no-trusted-code", value_name = "NAME")]
    pub no_trusted_code: Vec<String>,

    /// Read the standard library from DIR instead of from beside the compiler. Can be given more
    /// than once; the directories are searched in order.
    #[arg(long = "std-path", value_name = "DIR")]
    pub std_paths: Vec<PathBuf>,

    /// The host the program runs on: a file declaring `Memory::CPU_DRAM`, or
    /// `default` for the machine compiling it.
    ///
    /// No host is assumed. `--machine` describes an accelerator and says nothing
    /// about the machine it hangs off, so a program that stages through host
    /// memory was reasoning about a host nobody declared -- `Memory::CPU_DRAM`
    /// appeared out of the built-ins with no properties at all, and the seam
    /// into it was costed against a source that did not exist as a declaration.
    ///
    /// A host declares no `capacity`, deliberately. Host memory is virtual: a
    /// tensor larger than physical RAM does not fail, it pages. A hard limit
    /// would reject programs that run, which is worse than declining to answer,
    /// so what a host file states is that it *exists* and how fast it is, not
    /// how much of it there is.
    ///
    /// Not required for a program that never touches host memory: a kernel whose
    /// tensors are already device-resident reasons about no host and needs
    /// none. Not required without `--machine` either, which is an ordinary
    /// native build rather than a fleet-level question.
    #[arg(long = "host", value_name = "FILE|default")]
    pub host: Option<String>,

    /// Write the compile's admission verdict as one JSON record: every diagnostic with its code
    /// and structured fields (capacity rejects carry space / required / available / margin), plus
    /// the staging routes and per-edge costs an *admitted* program resolved. The schema is
    /// versioned (`vx-diagnostics-v1`); see `src/diagnostics_json.rs` (#282).
    ///
    /// Takes an optional path; bare `--diagnostics-json` writes to stdout. Prefer a path when the
    /// action also prints to stdout (`--action emit-mlir` does), so the record stays parseable —
    /// which is also what a campaign harness wants: one file per (config, SKU) cell.
    #[arg(long = "diagnostics-json", num_args = 0..=1, default_missing_value = "-")]
    pub diagnostics_json: Option<PathBuf>,

    /// Select how a generic instantiation gets its identity.
    ///
    /// `deferred` (default) is the shipped path: a worker-local arena index, reconciled at the
    /// `deduplication_phase` barrier and rewritten by the SIMD patch pass. `content` derives
    /// identity from a digest of the argument GIDs, so there is no arena entry, no barrier and no
    /// patch at all -- determinism becomes structural rather than earned by a canonical-order walk,
    /// and therefore holds across any scheduling, partitioning or worker count (#307).
    ///
    /// The two are equivalent under canonical renumbering, not byte-identical: they assign word 2
    /// differently by construction. See `src/intern_mode.rs`.
    #[arg(long = "intern-mode", value_name = "MODE", default_value = "deferred")]
    pub intern_mode: String,

    /// Compile through the parallel frontend on N threads. `-j 1` runs its phases with the
    /// parallel machinery off. Without `-j` the sequential driver runs; the two differ in that
    /// the driver lowers only what the entry module reaches, where the parallel frontend lowers
    /// every loaded module whole. Applies to the actions that compile: parse-only, print-ast and
    /// emit-interface run as without it.
    #[arg(short = 'j', long = "jobs", value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    pub jobs: Option<u64>,

    /// Emit MLIR/LLVM backend diagnostics
    #[arg(long = "emit-backend-diagnostics")]
    pub emit_backend_diagnostics: bool,

    /// Use the legacy AST-walk `MeliorGenerator` codegen instead of the default flat-array path
    /// (`local_hir_stream` → `flat::emit_module_mlir`). The flat path is the default (#201) and falls
    /// back to this AST path per-program for anything outside the flat subset, so output never changes;
    /// `--legacy-codegen` forces the AST path for the whole compile.
    #[arg(long = "legacy-codegen")]
    pub legacy_codegen: bool,

    /// Discharge per-seam boundary obligations at cross-device transfers (assert
    /// pre-scan + z3 checks). Off by default; requires z3 on PATH. With no solver the
    /// obligations are undischarged and the compilation fails with E6024 rather than
    /// certifying every seam in silence; `VX_ALLOW_UNVERIFIED=1` downgrades that to W1031.
    #[arg(long = "verify-seams")]
    pub verify_seams: bool,

    /// Print, for each function of the file, the borrow clauses that the checker can prove from
    /// its body, such as `ensures !reaches(return, *key)`. A clause can be copied into the
    /// signature to make it part of the contract.
    #[arg(long = "print-borrow-clauses")]
    pub print_borrow_clauses: bool,

    /// Transport host-proven `assert` facts across a host->device `spawn` seam as
    /// `llvm.intr.assume` certificates at the kernel entry, so the device backend's
    /// `-O3` can fold on a relation that would otherwise be opaque past the launch
    /// boundary. Off by default. See `crate::codegen::lower::seam_cert`.
    #[arg(long = "emit-seam-certs")]
    pub emit_seam_certs: bool,

    /// Disable Vx optimizations
    #[arg(long = "disable-vx-optimizations")]
    pub disable_vx_optimizations: bool,

    /// Disable MLIR optimizations
    #[arg(long = "disable-mlir-optimizations")]
    pub disable_mlir_optimizations: bool,

    /// Disable LLVM optimizations
    #[arg(long = "disable-llvm-optimizations")]
    pub disable_llvm_optimizations: bool,

    /// `--sanitize=thread`: build the program with LLVM's ThreadSanitizer, which reports each
    /// data race when the program runs. Only when `vxc` runs the program (`run-jit`).
    #[arg(long = "sanitize", value_name = "SANITIZER", value_parser = ["thread"])]
    pub sanitize: Option<String>,

    /// `--profile-generate`: build the program with counters for profile-guided optimization.
    /// The program writes them to `default_<n>.profraw` when it ends. `LLVM_PROFILE_FILE` gives
    /// another name, and `llvm-profdata merge` makes the file for `--profile-use`.
    #[arg(long = "profile-generate", conflicts_with = "profile_use")]
    pub profile_generate: bool,

    /// `--profile-use=FILE`: optimize with the counts in FILE, a `.profdata` file that
    /// `llvm-profdata merge` made. When the code changed after the profile was made, vxc warns,
    /// and the functions that changed get no counts.
    #[arg(long = "profile-use", value_name = "FILE")]
    pub profile_use: Option<PathBuf>,

    /// `-fauto-schedule-levels`: an `across` loop on an arch that cannot launch its levels runs
    /// as a plain `for` that carries its level as metadata for MLIR and LLVM. The default,
    /// `-fno-auto-schedule-levels`, makes such a loop an error.
    ///
    /// `-fweak-relaxed-atomics`: a relaxed atomic read stays relaxed, so a program may see load
    /// buffering, which the memory model otherwise forbids. The default,
    /// `-fno-weak-relaxed-atomics`, makes each relaxed read an acquire read.
    ///
    /// `-fbounds-checks`, the default: an index outside the shape of a tensor stops the program
    /// with an error. The check is in CPU code, not in a GPU kernel. `-fno-bounds-checks` does not
    /// check indices.
    ///
    /// For each feature, the last one wins
    #[arg(short = 'f', value_name = "FEATURE", value_parser = ["auto-schedule-levels", "no-auto-schedule-levels", "weak-relaxed-atomics", "no-weak-relaxed-atomics", "bounds-checks", "no-bounds-checks"])]
    pub features: Vec<String>,

    /// Optimization level (-O0 to -O3)
    #[arg(short = 'O', num_args = 0..=1, default_missing_value = "3", default_value_t = 0)]
    pub opt_level: u8,

    /// Input source files
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,

    /// Specify the language of the input file (e.g. mlir, vx)
    #[arg(short = 'x', long = "language")]
    pub language: Option<String>,

    /// Pass an argument to a specific backend tool (e.g., -X mlir=--pass-pipeline=...)
    #[arg(short = 'X')]
    pub tool_args: Vec<String>,

    /// Arguments to pass to the running program
    #[arg(last = true)]
    pub program_args: Vec<std::ffi::OsString>,
}

/// What a host declares, reduced from its `TopologyDescriptor`: the arch, the
/// CPU and the extensions, in the shape `TargetSpec::from_declared` consumes.
#[derive(Debug, PartialEq, Eq)]
struct HostDecl {
    arch: String,
    isa: Option<String>,
    features: Vec<String>,
    /// The host is the one `--host default` synthesises: the machine that runs vxc.
    native: bool,
}

/// The feature flags of `spec` as MLIR text, in their declared order: `["+a", "-b"]`.
fn feature_text(spec: &crate::arch::TargetSpec) -> Option<String> {
    let flags = spec.features.as_ref()?.split(',').map(|f| format!("{f:?}"));
    Some(format!("[{}]", flags.collect::<Vec<_>>().join(", ")))
}

/// Set the target attributes that dialect lowering reads. `native` is `--host default`.
fn set_lowering_target<'c>(
    context: &'c melior::Context,
    module: &mut melior::ir::Module<'c>,
    spec: &crate::arch::TargetSpec,
    native: bool,
) {
    let cpu = native.then_some("native").or(spec.cpu.as_deref());
    let mut op = module.as_operation_mut();
    for (name, value) in [
        ("llvm.target_triple", Some(spec.triple)),
        ("llvm.data_layout", Some(spec.data_layout)),
        ("vx.cpu", cpu),
    ] {
        if let Some(value) = value {
            op.set_attribute(name, StringAttribute::new(context, value).into());
        }
    }
    if let Some(flags) = feature_text(spec) {
        let flags = melior::ir::Attribute::parse(context, &flags).expect("feature flags parse");
        op.set_attribute("vx.cpu_features", flags);
    }
}

impl DriverOptions {
    /// Whether `-f<name>` is on: the last of it and `-fno-<name>`, or `default` when the command
    /// line has neither.
    fn feature(&self, name: &str, default: bool) -> bool {
        self.features
            .iter()
            .rev()
            .find(|f| f.strip_prefix("no-").unwrap_or(f) == name)
            .map_or(default, |f| f == name)
    }

    /// Whether `-fauto-schedule-levels` is on.
    pub fn auto_schedule_levels(&self) -> bool {
        self.feature("auto-schedule-levels", false)
    }

    /// Whether `-fweak-relaxed-atomics` is on.
    pub fn weak_relaxed_atomics(&self) -> bool {
        self.feature("weak-relaxed-atomics", false)
    }

    /// Whether `-fbounds-checks` is on. It is the default.
    pub fn bounds_checks(&self) -> bool {
        self.feature("bounds-checks", true)
    }

    /// Whether `--sanitize=thread` is on.
    pub fn thread_sanitizer(&self) -> bool {
        self.sanitize.as_deref() == Some("thread")
    }

    /// The profile of `--profile-generate` or `--profile-use`.
    pub fn profile(&self) -> Option<crate::jit::Profile> {
        match &self.profile_use {
            Some(file) => Some(crate::jit::Profile::Use(file.clone())),
            None => self
                .profile_generate
                .then_some(crate::jit::Profile::Generate),
        }
    }
}

/// `name=dir` for `--package`.
fn parse_package(arg: &str) -> Result<(String, PathBuf), String> {
    let Some((name, dir)) = arg.split_once('=') else {
        return Err(format!("expected NAME=DIR, got `{arg}`"));
    };
    let is_name = name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !is_name {
        return Err(format!("`{name}` is not a package name"));
    }
    if name == "std" || name == "core" {
        return Err(format!(
            "`{name}` is part of the standard library and cannot be a package"
        ));
    }
    if !Path::new(dir).is_dir() {
        return Err(format!("`{dir}` is not a directory"));
    }
    Ok((name.to_string(), PathBuf::from(dir)))
}

pub struct CompilerDriver {
    pub options: DriverOptions,
}

impl CompilerDriver {
    pub fn new(mut options: DriverOptions) -> Self {
        // Validate the interning strategy. It used to be installed into a process-global here,
        // which is how a per-compilation choice became state every worker thread reached into
        // (Vx#381); the strategy now travels as a parameter to the pipeline entry points and is
        // frozen on the session.
        //
        // Used by `-j`, which runs the pipeline frontend; the sequential path never mints a
        // deferred generic. Rejected when misspelled rather than defaulted, because a benchmark
        // that silently measured `deferred` while its command line said otherwise would produce a
        // wrong number that looks right.
        match options.intern_mode.as_str() {
            "deferred" | "content" => {}
            other => {
                eprintln!("error: unknown --intern-mode '{other}' (expected deferred|content)");
                std::process::exit(2);
            }
        }

        // Handle alias flags
        if options.parse_only {
            options.action = Action::ParseOnly;
        } else if options.print_ast {
            options.action = Action::PrintAst;
        } else if options.emit_mlir {
            options.action = Action::EmitMlir;
        } else if options.emit_llvm {
            options.action = Action::EmitLlvm;
        } else if options.run_jit {
            options.action = Action::RunJit;
        } else if options.emit_interface {
            options.action = Action::EmitInterface;
        } else if options.emit_ptx {
            options.action = Action::EmitPtx;
        } else if options.emit_msl {
            options.action = Action::EmitMsl;
        } else if options.audit || options.audit_library {
            options.action = Action::Audit;
        } else if options.compile {
            options.action = Action::EmitObj;
        }

        Self { options }
    }

    /// A profile needs an action that makes native code, and `--profile-use` needs its file.
    fn check_profile(&self) -> Result<(), String> {
        let Some(profile) = self.options.profile() else {
            return Ok(());
        };
        let flag = match &profile {
            crate::jit::Profile::Generate => "--profile-generate",
            crate::jit::Profile::Use(_) => "--profile-use",
        };
        if !matches!(
            self.options.action,
            Action::RunJit | Action::EmitObj | Action::EmitExe
        ) {
            return Err(format!(
                "{flag} works only when vxc makes native code: with run-jit, emit-obj (-c) or \
                 emit-exe"
            ));
        }
        if let crate::jit::Profile::Use(file) = &profile {
            if !file.is_file() {
                return Err(format!(
                    "the profile '{}' does not exist. A program that --profile-generate built \
                     writes default_*.profraw files when it runs. `{}` makes the profile of them.",
                    file.display(),
                    crate::jit::merge_command(file)
                ));
            }
        }
        Ok(())
    }

    pub fn execute(&self) -> Result<(), String> {
        if self.options.inputs.is_empty() {
            return Err("No input files provided".to_string());
        }
        if self.options.thread_sanitizer() && self.options.action != Action::RunJit {
            return Err(
                "--sanitize=thread works only when vxc runs the program. Remove --action, or \
                 use --action run-jit"
                    .to_string(),
            );
        }
        self.check_profile()?;
        // run-jit builds and runs in one step. It never writes `-o`. Saying nothing
        // made readers think `vxc prog.vx -o out` produced an executable.
        if self.options.action == Action::RunJit {
            if let Some(out) = &self.options.output {
                return Err(format!(
                    "-o '{}' has no effect with run-jit, the default action. \
                     run-jit runs the program and writes no file. \
                     To write the program, use --action emit-exe. \
                     To write an object file, use --action emit-obj. \
                     To run the program, remove -o.",
                    out.display()
                ));
            }
        }
        let output = if self.options.inputs.len() == 1 {
            None
        } else {
            self.output_dir_for_several_inputs()?
        };
        if self.options.action == Action::EmitExe {
            self.refuse_a_program_that_replaces_an_input(&output)?;
        }
        if self.options.inputs.len() == 1 {
            return self.execute_one();
        }

        // Several inputs: each is its own translation unit, compiled in turn exactly as it would
        // be alone, the way `cc a.c b.c` works. Inputs are not composed; modules compose with
        // `import`, so a module that is both given here and imported by another input is
        // compiled twice, once as each unit. Every input is compiled even when an earlier one
        // fails: one run reports every error, and the exit status says how many inputs failed.
        let mut failed: Vec<String> = Vec::new();
        for input in &self.options.inputs {
            let mut options = self.options.clone();
            options.inputs = vec![input.clone()];
            options.output = Self::output_in_dir(input, &output);
            if let Err(e) = (CompilerDriver { options }).execute_one() {
                eprintln!("{e}");
                failed.push(input.to_string_lossy().into_owned());
            }
        }
        if failed.is_empty() {
            return Ok(());
        }
        Err(format!(
            "{} of {} inputs failed to compile: {}",
            failed.len(),
            self.options.inputs.len(),
            failed.join(", ")
        ))
    }

    /// Where `--action emit-exe` writes the program: `-o`, or else the input without its
    /// extension, so `hello.vx` gives `hello`.
    fn program_path(&self, main_file: &std::path::Path) -> PathBuf {
        match &self.options.output {
            Some(out) => out.clone(),
            None => main_file.with_extension(""),
        }
    }

    /// With several inputs and `-o <dir>`, the output of `input`: its own name in `dir`, with
    /// the extension of the action.
    fn output_in_dir(input: &std::path::Path, dir: &Option<(PathBuf, &str)>) -> Option<PathBuf> {
        dir.as_ref().map(|(dir, extension)| {
            dir.join(input.file_name().unwrap_or_default())
                .with_extension(extension)
        })
    }

    /// `--action emit-exe` must not write a program over an input. An input with no extension,
    /// `-o` that names an input, or `-o .` with an input `prog` would each replace a source.
    /// `./prog` and `prog` name the same file, so the check compares canonical paths.
    fn refuse_a_program_that_replaces_an_input(
        &self,
        several: &Option<(PathBuf, &str)>,
    ) -> Result<(), String> {
        let sources: Vec<PathBuf> = self
            .options
            .inputs
            .iter()
            .filter_map(|input| input.canonicalize().ok())
            .collect();
        for input in &self.options.inputs {
            let program = match Self::output_in_dir(input, several) {
                Some(path) => path,
                None => self.program_path(input),
            };
            // A path that does not exist yet is not an input.
            let Ok(canonical) = program.canonicalize() else {
                continue;
            };
            if sources.contains(&canonical) {
                return Err(format!(
                    "the program of '{}' would replace the input '{}'. \
                     Give the program another name with -o.",
                    input.display(),
                    program.display()
                ));
            }
        }
        Ok(())
    }

    /// With several inputs, `-o` names a directory for the actions that write a file, and each
    /// input's output goes there under the input's own name with the action's extension. One
    /// file path cannot hold two outputs, so it is refused. The actions that print ignore `-o`,
    /// as they do with one input.
    fn output_dir_for_several_inputs(&self) -> Result<Option<(PathBuf, &'static str)>, String> {
        let Some(out) = &self.options.output else {
            return Ok(None);
        };
        // A program has no extension: `hello.vx` gives `hello`.
        let extension = match self.options.action {
            Action::EmitObj => "o",
            Action::EmitExe => "",
            Action::EmitInterface => "vxlib",
            Action::EmitPtx => "ptx",
            Action::EmitMsl => "metal",
            _ => return Ok(None),
        };
        if !out.is_dir() {
            let output = if extension.is_empty() {
                "program".to_string()
            } else {
                format!(".{extension}")
            };
            return Err(format!(
                "-o '{}' names one file, but {} inputs were given and each writes its own {}; \
                 give a directory and each input's output is written there under its own name",
                out.display(),
                self.options.inputs.len(),
                output
            ));
        }
        Ok(Some((out.clone(), extension)))
    }

    /// Compile the one input in `options`: the path every run ends in, once per input.
    fn execute_one(&self) -> Result<(), String> {
        let main_file = &self.options.inputs[0];
        let filename = main_file.to_string_lossy().to_string();

        let language = self
            .options
            .language
            .clone()
            .unwrap_or_else(|| "vx".to_string());

        let mut mlir_args: Vec<String> = Vec::new();
        for arg in &self.options.tool_args {
            if let Some(mlir_arg) = arg.strip_prefix("mlir=") {
                mlir_args.push(mlir_arg.to_string());
            }
        }

        if language == "mlir" {
            return self.execute_mlir_pipeline(main_file, &mlir_args);
        }

        // `-j` applies to the actions that compile. The parallel frontend hands back `None` for a
        // program it cannot take, having said why, and the sequential driver takes over.
        if let Some(jobs) = self.options.jobs {
            let jobs = jobs as usize;
            let compiles = matches!(
                self.options.action,
                Action::EmitMlir
                    | Action::EmitLlvm
                    | Action::EmitObj
                    | Action::EmitExe
                    | Action::RunJit
            );
            if compiles {
                if self
                    .execute_parallel(main_file, &filename, &mlir_args, jobs)?
                    .is_some()
                {
                    Self::report_phases();
                    return Ok(());
                }
                // The parallel frontend declined. Its phases stay in the counters and the table
                // is drained after the sequential compile instead, so what it reports is the
                // whole invocation rather than the half that was thrown away.
                let emitted = self.execute_vx_pipeline(main_file, &filename, &mlir_args);
                Self::report_phases();
                return emitted;
            }
        }

        self.execute_vx_pipeline(main_file, &filename, &mlir_args)
    }

    /// `-j N`: the parallel frontend, then the same backend as the sequential path.
    ///
    /// Returns `Ok(None)` when the parallel frontend cannot take the program, after saying why on
    /// stderr; the caller then runs the sequential driver, which takes everything. A flag whose
    /// meaning the parallel frontend does not implement is refused instead: a compile that
    /// silently dropped `--diagnostics-json` would report success and write nothing.
    fn execute_parallel(
        &self,
        main_file: &std::path::Path,
        filename: &str,
        mlir_args: &[String],
        jobs: usize,
    ) -> Result<Option<()>, String> {
        let unsupported = [
            (self.options.legacy_codegen, "--legacy-codegen"),
            (self.options.link_interface.is_some(), "--link-interface"),
            (
                self.options.diagnostics_json.is_some(),
                "--diagnostics-json",
            ),
            (self.options.verify_seams, "--verify-seams"),
            (self.options.emit_seam_certs, "--emit-seam-certs"),
            (self.options.print_borrow_clauses, "--print-borrow-clauses"),
            (
                self.options.prove_library_invariants,
                "--prove-library-invariants",
            ),
        ];
        if let Some((_, flag)) = unsupported.iter().find(|(given, _)| *given) {
            return Err(format!(
                "-j does not support {flag} yet; drop one of the two"
            ));
        }

        // `-j 1` is the same phases with rayon off the path entirely, not a pool of one: the
        // difference between the two is the parallel machinery's own cost, which a ladder
        // starting at `-j 1` is meant to show rather than hide.
        let sched = if jobs == 1 {
            Schedule::Sequential
        } else {
            Schedule::Parallel
        };
        let intern_mode = match self.options.intern_mode.as_str() {
            "content" => InternMode::Content,
            _ => InternMode::Deferred,
        };
        // The pipeline's progress chatter goes to stdout, where this action prints MLIR. The
        // guard lives to the end of this function, so the gate goes back to what it was before
        // anything else in this process compiles.
        let _quiet_gate = crate::intern_mode::quiet_during_compile(true);
        if jobs > 1 {
            Self::widen_heap_growth();
        }

        let compile = || -> Result<Option<(String, Option<HostDecl>)>, String> {
            let (mut programs, interfaces) = self.load_modules(filename, sched)?;
            crate::hir::check::audit::mark_refused_packages(
                &mut programs,
                &self.options.no_trusted_code,
                &self.options.packages,
            )?;
            if !interfaces.is_empty() {
                eprintln!(
                    "[parallel-frontend] an import resolved to a .vxlib interface, which the \
                     parallel frontend does not link yet; using the sequential driver"
                );
                return Ok(None);
            }
            let host_decl = Self::host_decl_of(programs.iter());
            // Only the file the user named reports its diagnostics, matching what the
            // sequential driver keeps from its own import pass.
            let reported =
                crate::pipeline::Reported::OnlyEntry(self.module_loader().root_name(filename));
            // A failed check ends with the line the sequential driver prints, with the file.
            let text = crate::pipeline::compile_modules_mlir_in(
                programs,
                sched,
                intern_mode,
                self.options.auto_schedule_levels(),
                self.options.bounds_checks(),
                reported,
            )
            .map_err(|e| match e {
                crate::pipeline::PipelineError::Failed { count, .. } => format!(
                    "Semantic check failed on '{}': {} error(s) emitted",
                    filename, count
                ),
                other => other.to_string(),
            })?;
            let Some(text) = text else {
                // Worded so it cannot be mistaken for the flat emitter's own decline, which
                // `flat_corpus_sweep` classifies a program by: the two say different things
                // about which path a program took, and a sweep that ran with `-j` would read
                // this line as the other one and report the wrong set of declines.
                eprintln!(
                    "[parallel-frontend] the flat emitter did not take this program; using the \
                     sequential driver"
                );
                return Ok(None);
            };
            Ok(Some((text, host_decl)))
        };
        let compiled = if jobs == 1 {
            compile()
        } else {
            let pool = crate::config::compiler_thread_pool(jobs)
                .map_err(|e| format!("could not start {jobs} compiler threads: {e}"))?;
            pool.install(compile)
        };
        let Some((text, host_decl)) = compiled? else {
            return Ok(None);
        };
        eprintln!("[parallel-frontend] emitted module with -j {jobs}");
        self.emit_from_mlir_text(&text, host_decl.as_ref(), filename, main_file, mlir_args)
    }

    /// Under `VX_PIPELINE_PHASES`, the per-phase wall clock of this compile, one line per phase
    /// on stderr, frontend and backend both, so a measurement reads the shipping binary rather
    /// than a harness.
    ///
    /// Called once, after whatever produced the output. Draining resets the counters, so a call
    /// between the two frontends of a fallback compile reported the one that was thrown away and
    /// left the one that emitted the program with nothing to report. A fallback compile really
    /// does run both, and the table says so by counting both.
    fn report_phases() {
        if std::env::var_os("VX_PIPELINE_PHASES").is_some() {
            eprint!("{}", crate::intern_mode::phases_csv());
        }
    }

    /// Let each thread's heap grow in large steps.
    ///
    /// glibc grows a thread's arena 128 KB at a time, and every step is an `mprotect` taken
    /// under the process-wide memory-map lock. Forty-eight workers parsing a thousand files
    /// into a cold heap made 100,000 of them, one after another: the first parse of a `vxc`
    /// process took 185 ms where the same parse in a warm harness took 10, and no phase timer
    /// could see why. A 64 MB step makes it 154 calls and the parse 13 ms. Untouched pages
    /// cost nothing, so the step is address space, not memory.
    fn widen_heap_growth() {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            use std::os::raw::c_int;
            extern "C" {
                fn mallopt(param: c_int, value: c_int) -> c_int;
            }
            const M_TOP_PAD: c_int = -2;
            // SAFETY: `mallopt` takes two integers and changes only the allocator's own
            // tunables; it is called before any worker thread exists.
            unsafe {
                mallopt(M_TOP_PAD, 64 << 20);
            }
        }
    }

    /// Load the entry module and everything it imports, `--machine` and `--host` first as peer
    /// modules, with each wave of imports parsed in parallel under `sched`. The `-j` twin of
    /// `load_and_expand`, without the macro expansion, which the parallel frontend does itself.
    /// The parse is timed under the pipeline's `parse` phase so its phase table stays complete.
    fn load_modules(
        &self,
        filename: &str,
        sched: Schedule,
    ) -> Result<(Vec<crate::syntax::Program>, Vec<Vec<u8>>), String> {
        let mut roots: Vec<String> = Vec::new();
        if let Some(machine) = &self.options.machine {
            roots.push(machine.to_string_lossy().to_string());
        }
        if let Some(host) = &self.options.host {
            if host != "default" {
                roots.push(host.clone());
            }
        }
        roots.push(filename.to_string());

        let mut loader = self.module_loader();
        // The error names the file it happened in -- an import deep in a wave, or the --machine
        // or --host file, none of which is the entry module. Naming the entry file here pointed
        // at a file that parsed cleanly, and left the real one to be read out of the nested
        // message.
        let mut programs = crate::intern_mode::timed("parse", || loader.load_all(&roots, sched))
            .map_err(|e| format!("Frontend failed to load '{}': {}", filename, e))?;
        let mut auto: Vec<_> = std::mem::take(&mut loader.loaded_interfaces)
            .into_iter()
            .collect();
        auto.sort_by(|a, b| a.0.cmp(&b.0));
        let auto_interfaces: Vec<Vec<u8>> = auto.into_iter().map(|(_, i)| i.bytes).collect();
        if self.options.host.as_deref() == Some("default") {
            programs.push(Self::native_host_program());
        }
        Ok((programs, auto_interfaces))
    }

    fn execute_mlir_pipeline(
        &self,
        main_file: &std::path::Path,
        mlir_args: &[String],
    ) -> Result<(), String> {
        let mlir_src = std::fs::read_to_string(main_file).map_err(|e| e.to_string())?;

        if self.options.action == Action::EmitMlir || self.options.action == Action::EmitLlvm {
            let optimized_mlir = apply_mlir_opt(&mlir_src, mlir_args, main_file)?;
            if self.options.action == Action::EmitLlvm {
                let llvm_ir = translate_to_llvm_ir(&optimized_mlir, main_file)?;
                println!("{}", llvm_ir);
            } else {
                println!("{}", optimized_mlir);
            }
            return Ok(());
        }

        if self.options.action == Action::RunJit {
            // An MLIR input names no host, so this path runs on the machine vxc is on.
            let out = crate::jit::execute_mlir_streams(
                &mlir_src,
                self.options.program_args.clone(),
                self.options.opt_level,
                self.options.disable_llvm_optimizations,
                self.options.thread_sanitizer(),
                self.options.profile().as_ref(),
                std::process::Stdio::inherit(),
                None,
            )
            .map_err(|e| e.to_string())?;
            print_program_output(&out);
            return Ok(());
        }

        if self.options.action == Action::EmitExe {
            return crate::jit::build_program(
                &mlir_src,
                &self.program_path(main_file),
                self.options.opt_level,
                self.options.disable_llvm_optimizations,
                self.options.profile().as_ref(),
                None,
            );
        }

        Err(format!(
            "Action {:?} is not supported for MLIR inputs",
            self.options.action
        ))
    }

    fn execute_vx_pipeline(
        &self,
        main_file: &std::path::Path,
        filename: &str,
        mlir_args: &[String],
    ) -> Result<(), String> {
        // Topology declarations are carried on the AST (`Program.topologies`) and indexed
        // per-compilation by `GlobalAstEnv`, so there is no process-global state to reset --
        // declarations cannot leak between compilations by construction.
        let (mut program_arr, auto_interfaces) = self.load_and_expand(filename)?;
        let interface_files: Vec<_> = (auto_interfaces.iter())
            .map(|(module, i)| (module.clone(), i.path.clone()))
            .collect();
        crate::hir::check::audit::mark_refused_packages(
            &mut program_arr,
            &self.options.no_trusted_code,
            &self.options.packages,
        )?;
        let mut refused = crate::hir::check::audit::refused_trusted_code(&program_arr);
        refused.extend(crate::hir::check::audit::refused_interfaces(
            &interface_files,
            &self.options.no_trusted_code,
            &self.options.packages,
        ));
        if !refused.is_empty() {
            for d in &refused {
                eprintln!("{d}");
            }
            return Err(format!(
                "Semantic check failed on '{}': {} error(s) emitted",
                filename,
                refused.len()
            ));
        }

        if self.options.action == Action::ParseOnly {
            return self.handle_parse_only(&program_arr, filename);
        }

        // Interfaces to merge into the registry: `.vxlib` imports auto-loaded above, plus an explicit
        // `--link-interface`. Both the frontend session and the flat codegen consume this set (#219).
        let interfaces =
            self.all_interface_bytes(auto_interfaces.into_iter().map(|(_, i)| i.bytes).collect())?;

        let (mut main_ast, mut other_asts) =
            self.prepare_semantic_analysis(&mut program_arr, filename)?;
        let spawn_pure =
            self.run_semantic_analysis(&mut main_ast, &mut other_asts, filename, &interfaces)?;

        // A library is type-checked before it is saved: a number literal takes its type from
        // the checker, and a library with a type error is refused rather than written.
        if self.options.action == Action::EmitInterface {
            let mut others: Vec<_> = other_asts.into_values().collect();
            others.sort_by(|a, b| a.module_path.cmp(&b.module_path));
            let mut mods = vec![main_ast];
            mods.extend(others);
            return self.handle_emit_interface(&mut mods, filename);
        }

        if self.options.action == Action::PrintAst {
            AstPrinter::print_program(&main_ast, &mut std::io::stdout()).unwrap();
            return Ok(());
        }
        if self.options.action == Action::Audit {
            let linked = self.options.link_interface.iter().cloned();
            for file in interface_files.into_iter().map(|(_, f)| f).chain(linked) {
                println!("{}", crate::hir::check::audit::not_audited(&file));
            }
            return Ok(());
        }

        self.run_codegen(
            main_ast,
            other_asts,
            filename,
            main_file,
            mlir_args,
            &interfaces,
            &spawn_pure,
        )
    }

    /// A loader that reads the `--std-path` and `--package` directories.
    fn module_loader(&self) -> ModuleLoader {
        let mut loader = if self.options.std_paths.is_empty() {
            ModuleLoader::new()
        } else {
            ModuleLoader::with_std_paths(self.options.std_paths.clone())
        };
        for (name, dir) in &self.options.packages {
            loader.add_package(name, dir);
        }
        loader
    }

    /// Load + macro-expand the entry module and its imports. Returns the parsed modules plus each
    /// import that resolved to a precompiled `.vxlib`, with its module name. The loader never
    /// parses those modules. The driver merges their interfaces into the registry.
    fn load_and_expand(
        &self,
        filename: &str,
    ) -> Result<
        (
            Vec<crate::syntax::Program>,
            crate::module_loader::InterfaceFiles,
        ),
        String,
    > {
        let mut loader = self.module_loader();
        // The machine model loads first, so its declarations are in the unit before the program's
        // own module. It is a peer module, not an import: the program never names it, which is the
        // point -- the same program text is admitted against a different SKU by swapping the flag
        // (#281).
        if let Some(machine) = &self.options.machine {
            let path = machine.to_string_lossy().to_string();
            if let Err(e) = loader.load_main(&path) {
                return Err(format!(
                    "Frontend failed to parse --machine file '{}': {}",
                    path, e
                ));
            }
        }
        // The host model, on the same terms as the machine model: a peer module
        // whose declarations the program never names. `default` describes the
        // machine compiling the program instead of a file (see `native_host`).
        if let Some(host) = &self.options.host {
            if host != "default" {
                if let Err(e) = loader.load_main(host) {
                    return Err(format!(
                        "Frontend failed to parse --host file '{}': {}",
                        host, e
                    ));
                }
            }
        }
        if let Err(e) = loader.load_main(filename) {
            return Err(format!("Frontend failed to parse '{}': {}", filename, e));
        }
        // Sorted by module name: `merge_from` is order-independent since #291, but a deterministic
        // merge order additionally keeps diagnostics and artifacts byte-stable across runs (the
        // `HashMap` iteration order here used to decide name collisions by coin flip).
        let mut auto_interfaces: Vec<_> = std::mem::take(&mut loader.loaded_interfaces)
            .into_iter()
            .collect();
        auto_interfaces.sort_by(|a, b| a.0.cmp(&b.0));
        let mut program_arr = loader
            .into_programs()
            .map_err(|e| format!("Frontend failed to parse '{}': {}", filename, e))?;

        if self.options.host.as_deref() == Some("default") {
            program_arr.push(Self::native_host_program());
        }

        let macros = crate::parser::MacroTable::new(&program_arr);
        let trait_defaults = crate::resolver::collect_trait_defaults(program_arr.iter());
        let expander = MacroExpander::new(&macros, &trait_defaults);
        for m in &mut program_arr {
            if let Err(e) = expander.expand_module(m) {
                return Err(format!("Macro expansion failed: {}", e));
            }
        }
        crate::resolver::fold_const_extents(&mut program_arr);
        Ok((program_arr, auto_interfaces))
    }

    /// `--host default`: the machine compiling the program, declared rather
    /// than assumed. Synthesised instead of read from a file because there is
    /// no file to read -- the point is that the host is *stated*, and for a
    /// native build the statement is "this one".
    ///
    /// No capacity, for the reason the flag documents: host memory is virtual
    /// and a hard limit would reject programs that page rather than fail. It
    /// declares that a host exists and that its memory is `Memory::CPU_DRAM`,
    /// which is what a program staging through it needs there to be.
    fn native_host_program() -> crate::syntax::Program {
        crate::syntax::Program {
            module_path: crate::symbol::Symbol::from(NATIVE_HOST_MODULE),
            package: None,
            standard_library: false,
            file: None,
            item_macros: Vec::new(),
            memories: vec![crate::syntax::MemoryDecl {
                name: crate::symbol::Symbol::from("CPU_DRAM"),
                parent: None,
                capacity: None,
                bandwidth: None,
                // Neither is knowable for "the machine this was compiled
                // on", and both are absent for the same reason the capacity
                // is: an invented figure would be indistinguishable from a
                // declared one. Absent means a path through here is refused
                // rather than priced, which is the honest answer -- and no
                // bandwidth is declared either, so it was already refused.
                clock_hz: None,
                replicas: None,
                managed: crate::syntax::Management::Explicit,
                granule: None,
                alignment: None,
                scope: None,
                overcommit: false,
                crossing: crate::syntax::Crossing::default(),
                // `--host default` describes the machine compiling this, and which NUMA
                // node its DRAM sits on is not a property of that machine -- it is a
                // property of an allocation nobody has made yet. A host file that wants
                // to name its domains declares them itself.
                numa_node: None,
                place: Default::default(),
                doc_comment: Some("the machine this was compiled on (--host default)".to_string()),
            }],
            // The compiling machine's own architecture, so `--host default`
            // is a declaration like any other and the triple is derived the
            // same way for it as for a host file (#342).
            transfer_impls: Vec::new(),
            macro_call_sites: Vec::new(),
            macro_homes: Vec::new(),
            macro_written_at: Vec::new(),
            no_trusted_code: None,
            topologies: vec![crate::arch::TopologyDecl {
                name: crate::symbol::Symbol::from("Host"),
                descriptor: crate::arch::TopologyDescriptor {
                    arch: Some(crate::symbol::Symbol::from(std::env::consts::ARCH)),
                    default_space: crate::syntax::MemorySpace::CPUDRAM,
                    visibility: vec![crate::syntax::MemorySpace::CPUDRAM],
                    transfers: Vec::new(),
                    dtypes: None,
                    chip: None,
                    levels: None,
                    offload: false,
                    count: None,
                    isa: None,
                    features: None,
                },
                place: Default::default(),
            }],
            imports: Vec::new(),
            macros: Vec::new(),
            externs: Vec::new(),
            structs: Vec::new(),
            enums: Vec::new(),
            traits: Vec::new(),
            impls: Vec::new(),
            functions: Vec::new(),
            consts: Vec::new(),
        }
    }

    /// Every module interface to merge into this compile's registry: those auto-loaded from imports
    /// resolved to a `.vxlib` (#219), plus an explicit `--link-interface` artifact if given.
    fn all_interface_bytes(&self, auto: Vec<Vec<u8>>) -> Result<Vec<Vec<u8>>, String> {
        let mut out = auto;
        if let Some(flag) = self.linked_interface_bytes()? {
            out.push(flag);
        }
        Ok(out)
    }

    /// Build the compile session, deserializing + merging every module interface into its frozen
    /// registry (own entries would win, but a fresh registry starts empty so imports simply fill it).
    /// With no interfaces, an empty registry — the AST env resolves everything, as before.
    fn session_with_interfaces(
        interfaces: &[Vec<u8>],
        auto_schedule_levels: bool,
        bounds_checks: bool,
    ) -> Result<std::sync::Arc<GlobalSession>, String> {
        if interfaces.is_empty() {
            return Ok(std::sync::Arc::new(
                GlobalSession::new(1)
                    .auto_schedule_levels(auto_schedule_levels)
                    .bounds_checks(bounds_checks),
            ));
        }
        let load = |b: &[u8]| {
            crate::metadata::deserialize_registry_interface(b)
                .map_err(|e| format!("Failed to load module interface: {}", e))
        };
        // Start empty and merge *every* interface as an import: seeding the registry with the
        // first artifact would privilege its entries as "own" in `merge_from`'s conflict policy,
        // silently first-winning name collisions instead of poisoning them (#291).
        let mut reg = crate::registry::ImmutableGlobalRegistry::build_and_validate(Vec::new())
            .map_err(|e| format!("Failed to build registry: {}", e))?;
        for bytes in interfaces {
            reg.merge_from(load(bytes)?);
        }
        Ok(std::sync::Arc::new(
            GlobalSession::with_registry(1, reg)
                .auto_schedule_levels(auto_schedule_levels)
                .bounds_checks(bounds_checks),
        ))
    }

    fn handle_parse_only(
        &self,
        program_arr: &[crate::syntax::Program],
        filename: &str,
    ) -> Result<(), String> {
        let ast = program_arr
            .iter()
            .find(|p| p.module_path == self.module_loader().root_name(filename))
            .unwrap();
        println!("{:#?}", ast);
        Ok(())
    }

    /// `--emit-interface`: resolve the loaded modules and serialize their import interface (frozen
    /// registry + portable flat-HIR bodies) to a `.vxlib` artifact -- the producer side of the
    /// stdlib<->compiler decoupling (#220). No semantic analysis / codegen of the module is run.
    fn handle_emit_interface(
        &self,
        program_arr: &mut [crate::syntax::Program],
        filename: &str,
    ) -> Result<(), String> {
        let symbol_map = crate::resolver::build_symbol_map(program_arr);
        let topologies = crate::resolver::collect_topologies(program_arr);
        for m in program_arr.iter_mut() {
            m.resolve_names(&symbol_map, &topologies);
        }
        let (bytes, report) = crate::pipeline::emit_module_interface_reporting(program_arr)
            .map_err(|e| format!("Failed to build module interface: {}", e))?;

        let out = self
            .options
            .output
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from(filename).with_extension("vxlib"));
        // The interface section carries everything; the type dictionary is left empty.
        crate::metadata::VxMetadata::save_with_interface(&[], &bytes, &out)
            .map_err(|e| format!("Failed to write {}: {}", out.display(), e))?;
        println!(
            "Wrote module interface ({} bytes) to {}",
            bytes.len(),
            out.display()
        );
        // Per-table encoded/skipped accounting (#292): a fail-closed skip is correct, but silent it
        // surfaces much later, in a *different* compile, as an unrelated-looking "not found". Naming
        // every dropped symbol here turns that into a one-line answer at produce time.
        println!("{}", report);
        Ok(())
    }

    /// Read the `--link-interface` artifact and return its serialized module-interface bytes (the
    /// `interface_data` section of the `.vxlib`), or `None` when the flag is absent.
    /// [`crate::metadata::deserialize_registry_interface`] turns these back into a queryable registry
    /// that a downstream compile merges — resolving imported symbols with no parse of the library.
    fn linked_interface_bytes(&self) -> Result<Option<Vec<u8>>, String> {
        let Some(path) = &self.options.link_interface else {
            return Ok(None);
        };
        crate::metadata::read_interface_file(path)
            .map(Some)
            .map_err(|e| format!("--link-interface: {e}"))
    }

    fn prepare_semantic_analysis(
        &self,
        program_arr: &mut Vec<crate::syntax::Program>,
        filename: &str,
    ) -> Result<
        (
            crate::syntax::Program,
            std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Program>,
        ),
        String,
    > {
        let syntax_idx = program_arr
            .iter()
            .position(|p| p.module_path == self.module_loader().root_name(filename))
            .unwrap();
        let ast = program_arr.remove(syntax_idx);

        // Keep imported modules whole — including their *generic* free functions — so the resolution
        // env can index them (`GlobalAstEnv.generic_functions`) and instantiate cross-module generic
        // calls (e.g. `googletest::expect_eq`). Codegen skips the generic templates; only their
        // concrete instances (collected as monomorphizations) are emitted. See #204.
        let mut module_syntaxes = std::collections::HashMap::new();
        for p in program_arr.drain(..) {
            module_syntaxes.insert(p.module_path.clone(), p);
        }
        Ok((ast, module_syntaxes))
    }

    /// The enums of the loaded `.vxlib` files, as declarations the type checker can look up. A
    /// `.vxlib` is never parsed, so without these `Color::Green` is an unknown enum. A `.vxlib`
    /// saves only enums whose variants hold no data. The level of each enum stays in the
    /// registry's `enum_levels`, where the check of names reads it.
    fn interface_enums(
        registry: &crate::registry::ImmutableGlobalRegistry,
        programs: &[crate::syntax::Program],
    ) -> Option<crate::syntax::Program> {
        let defined: std::collections::HashSet<&crate::symbol::Symbol> = programs
            .iter()
            .flat_map(|p| p.enums.iter().map(|e| &e.name))
            .collect();
        let mut enums: Vec<crate::syntax::EnumDecl> = registry
            .enum_variants
            .iter()
            .filter(|(name, _)| !defined.contains(name))
            .map(|(name, variants)| crate::syntax::EnumDecl {
                name: name.clone(),
                generics: Vec::new(),
                variants: variants.iter().map(|v| (v.clone(), None)).collect(),
                visibility: crate::gid::Visibility::Public,
                place: Default::default(),
                doc_comment: None,
            })
            .collect();
        if enums.is_empty() {
            return None;
        }
        enums.sort_by(|a, b| a.name.as_ref().cmp(b.name.as_ref()));
        Some(crate::syntax::Program {
            item_macros: Vec::new(),
            module_path: "<interfaces>".into(),
            package: None,
            standard_library: false,
            file: None,
            imports: Vec::new(),
            macros: Vec::new(),
            externs: Vec::new(),
            structs: Vec::new(),
            enums,
            traits: Vec::new(),
            impls: Vec::new(),
            functions: Vec::new(),
            consts: Vec::new(),
            topologies: Vec::new(),
            memories: Vec::new(),
            transfer_impls: Vec::new(),
            macro_call_sites: Vec::new(),
            macro_homes: Vec::new(),
            macro_written_at: Vec::new(),
            no_trusted_code: None,
        })
    }

    fn run_semantic_analysis(
        &self,
        ast: &mut crate::syntax::Program,
        other_asts: &mut std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Program>,
        filename: &str,
        interfaces: &[Vec<u8>],
    ) -> Result<
        std::collections::HashMap<crate::symbol::Symbol, Option<crate::symbol::Symbol>>,
        String,
    > {
        // Imported calls whose module resolved to a `.vxlib` (auto-loaded or `--link-interface`) are
        // never parsed; the session carries the merged interface registry so those calls resolve
        // against it. With no interfaces, an empty registry — the AST env resolves everything (#219).
        let global_session = Self::session_with_interfaces(
            interfaces,
            self.options.auto_schedule_levels(),
            self.options.bounds_checks(),
        )?;

        // Every function names its file, so a diagnostic found while checking it names the
        // file too, wherever the check runs from. A struct names its file, because only that
        // file can change the fields of a type with an invariant. Before the env takes its
        // clones, since a generic instance is built from the env's copy of the function. After
        // macro expansion, which adds functions.
        ast.name_file_on_items();
        for p in other_asts.values_mut() {
            p.name_file_on_items();
        }

        // Build the resolution env from *owned* clones: full bodies for the imported modules (so
        // their methods/generics can be instantiated) plus the entry module's signature. Owning the
        // clones leaves `ast` and `other_asts` free to be type-checked *in place* below — which #203
        // needs, so codegen emits those bodies with method/generic calls rewritten to the
        // monomorphized instance names.
        let mut env_progs: Vec<crate::syntax::Program> = other_asts.values().cloned().collect();
        env_progs.push(ast.clone_signature());
        if let Some(p) = Self::interface_enums(&global_session.registry, &env_progs) {
            env_progs.push(p);
        }
        let mut env = GlobalAstEnv::build(&env_progs);
        // The entry module was pushed signature-stripped; refill its return-provenance summaries
        // from the full module so intra-module calls get per-parameter precision (#243). The
        // imported `other_asts` were pushed with bodies, so `build` already summarized them.
        env.annotate_return_provenances(std::slice::from_ref(ast));
        // Same reason, for the bodies compile-time evaluation runs: a function defined in the
        // entry module has no body in the env, so an `assert` calling one was left unevaluated
        // and quietly became a run-time check.
        env.annotate_comptime_bodies(std::slice::from_ref(ast));

        // The functions that write only their own frame, read from the source bodies before any
        // body was checked. Every later environment must use this set instead of walking the
        // checked bodies again: a check rewrites a call such as `(0.0 - x).exp()` to its
        // instance name, and a walk of the rewritten body can reach a different answer.
        let spawn_pure = env.spawn_pure.clone();

        let mut worker = LocalWorkerState::new(global_session.clone());
        let mut checker = TypeChecker::new(&env, &mut worker);
        checker.seam.verify = self.options.verify_seams;
        checker.prove_library_invariants = self.options.prove_library_invariants;
        if self.options.print_borrow_clauses {
            checker.print_borrow_clauses = ast.file.clone();
        }
        if self.options.action == Action::Audit {
            checker.trusted = Some(std::collections::BTreeSet::new());
        }
        // The trusted code of each module, read before the check moves the body of each closure
        // into a function of its own. `--no-trusted-code` reads the modules at this point too.
        let trusted_code: Vec<_> = match self.options.action {
            Action::Audit => {
                use crate::hir::check::audit;
                let programs = || std::iter::once(&*ast).chain(other_asts.values());
                let modules = audit::modules(programs());
                // Code is the library's when a module of the library wrote it.
                programs()
                    .flat_map(|p| audit::trusted_code(p, &modules))
                    .map(|(kind, item, writer)| (audit::is_library(writer), kind, item))
                    .collect()
            }
            _ => Vec::new(),
        };

        // The checks that look at the whole program's declarations at once can only name a
        // file when the program is one file; a `--host default` module was read from none.
        let whole_program_file = if other_asts.values().all(|p| p.file.is_none()) {
            ast.file.clone()
        } else {
            None
        };

        // Everything that is about the program as a whole rather than one function, before any
        // body is checked. Shared with the parallel pipeline so the two frontends cannot drift.
        checker.errors.file = whole_program_file;
        checker.traffic.build_program_graphs = self.options.diagnostics_json.is_some();
        checker.check_whole_program_declarations();
        // Each type, trait and constant that a file names, from the bodies as written.
        checker.check_names_reach_their_items(std::iter::once(&*ast).chain(other_asts.values()));
        // Found before the checks rename calls to generic instances, reported after them.
        let mut unused_functions = crate::diagnostic::DiagnosticsVec::new();
        crate::hir::check::unused_functions::warn_functions_nothing_calls(
            ast,
            &mut unused_functions,
        );

        // Taken before checking: a comptime function without parameters has its block folded
        // in place, after which its body no longer looks like one.
        let comptime_fns: std::collections::HashSet<crate::symbol::Symbol> = ast
            .functions
            .iter()
            .filter(|f| crate::hir::TypeChecker::is_comptime_fn(f))
            .map(|f| f.name.clone())
            .collect();
        for f in &mut ast.functions {
            checker.check_function(f);
        }
        for i in &mut ast.impls {
            // A copied default is checked as the instance a call creates, if anything calls it.
            let copied = &i.copied_defaults;
            for f in i.methods.iter_mut().filter(|f| !copied.contains(&f.name)) {
                checker.check_function(f);
            }
        }
        // Transfer lowerings carry ordinary function bodies (#353): check them exactly like
        // impl methods. Before this, a body that errors with E3002 at top level parsed clean
        // inside a lowering -- the review on 0c791d17 reproduced it -- and a lowering whose body
        // is wrong is a lowering that will move bytes wrongly on the day it is emitted.
        // The edge is set around each lowering's bodies so the eight `raw::` primitives
        // resolve inside them and nowhere else (Vx#353).
        for t in &mut ast.transfer_impls {
            checker.seam.lowering_edge = Some((
                t.from.clone(),
                t.to.clone(),
                t.topology.display_name().to_string(),
            ));
            for f in &mut t.methods {
                checker.check_function(f);
            }
            checker.seam.lowering_edge = None;
        }
        // The per-body contract obligations that need the whole body, not one call site:
        // barrier placement, async-copy discipline, the trailing synchronization grade,
        // and the edge's space visibility (Vx#353).
        checker.check_transfer_impl_bodies(&ast.transfer_impls);

        // Imported modules' lowerings get the same treatment, and their diagnostics are
        // KEPT -- unlike the #203 pass below, which drops what it finds. The difference
        // is what the checks are against: a library's ordinary functions were validated
        // when the library was compiled on its own, but a lowering's edge, capability,
        // and space obligations resolve against THIS compilation's machine file, which
        // the library never saw. Reviewed and reproduced: an imported lowering that
        // fails every lowering check compiled clean before this loop.
        // The modules in the order of their paths, not the hash order of `other_asts`: the order of
        // the checks is the order of the generic instances, and so of the generated functions.
        let mut modules: Vec<&mut crate::syntax::Program> = other_asts.values_mut().collect();
        modules.sort_by(|a, b| a.module_path.cmp(&b.module_path));
        for p in modules.iter_mut() {
            for t in &mut p.transfer_impls {
                checker.seam.lowering_edge = Some((
                    t.from.clone(),
                    t.to.clone(),
                    t.topology.display_name().to_string(),
                ));
                for f in &mut t.methods {
                    checker.check_function(f);
                }
                checker.seam.lowering_edge = None;
            }
        }
        for p in &modules {
            checker.check_transfer_impl_bodies(&p.transfer_impls);
        }

        // #203: codegen emits the imported modules' (non-generic) functions too, but above only the
        // entry module's bodies were checked — so any method or generic those bodies reach *only
        // transitively* (e.g. `dijkstra` calling `Graph::node_count` / `Vec<i32>::with_capacity`)
        // was never instantiated, and codegen would fail with "Function ... not found". Check them
        // *in place* (the env borrows the clones above, so `other_asts` is free to mutate): the
        // instantiations land in `monomorphized_functions`, and the method/generic calls in the
        // emitted bodies are rewritten to those instance names. Generic functions were already
        // dropped from `other_asts`; generic *methods* are instantiated on demand by these calls.
        // Keep each imported function's errors apart. Report all of them for a module outside
        // the standard library, and only those of the functions the program uses for a module
        // of the standard library. See `imported_errors`.
        let mut errors_by_function: std::collections::BTreeMap<
            String,
            (String, bool, Vec<crate::diagnostic::Diagnostic>),
        > = std::collections::BTreeMap::new();
        for p in modules.iter_mut() {
            for f in &mut p.functions {
                if f.generics.is_empty() {
                    let before = checker.errors.len();
                    checker.check_function(f);
                    let found: Vec<_> = checker.errors.inner.drain(before..).collect();
                    if found.iter().any(|d| d.level == DiagnosticLevel::Error) {
                        errors_by_function.insert(
                            f.name.to_string(),
                            (p.module_path.to_string(), p.standard_library, found),
                        );
                    }
                }
            }
        }
        let with_errors: std::collections::HashSet<String> =
            errors_by_function.keys().cloned().collect();
        let used = crate::hir::check::imported_errors::used_functions_with_errors(
            &checker.traffic.capacity_summaries,
            &with_errors,
        );
        for (name, (module, standard_library, found)) in errors_by_function {
            let is_used = used.contains(&name);
            if is_used || !standard_library {
                checker
                    .errors
                    .inner
                    .extend(crate::hir::check::imported_errors::errors_to_report(
                        found, &module, &name, is_used,
                    ));
            }
        }
        // Do not compile the unused ones: the code generator cannot compile a type error.
        for p in other_asts.values_mut() {
            p.functions.retain(|f| {
                !with_errors.contains(f.name.as_ref()) || used.contains(f.name.as_ref())
            });
        }

        // The cross-call half of the capacity check: fold every function's summary over the
        // monomorphized call graph. Reads only the summaries the per-function checks exported,
        // never a body, and only ever adds refusals.
        {
            let summaries = std::mem::take(&mut checker.traffic.capacity_summaries);
            crate::hir::check::capacity_fold::fold_cross_call_capacity(
                &summaries,
                checker.env,
                &mut checker.errors,
            );
            checker.traffic.capacity_summaries = summaries;
        }

        let has_errors = checker
            .errors
            .iter()
            .any(|d| d.level == DiagnosticLevel::Error);
        // A program with a type error is unfinished, and the error is what it needs to hear.
        if !has_errors {
            checker.errors.inner.extend(unused_functions.inner);
        }
        let not_proved = std::mem::take(&mut checker.invariants_not_proved);
        if let Some(warning) =
            crate::hir::check::invariant_proofs::invariants_not_proved_warning(&not_proved)
        {
            checker.errors.file = None;
            checker.errors.push_warning(warning);
        }
        checker.errors.drop_repeats();

        // The machine-readable verdict, before the human-readable rendering below: one record on
        // stdout carrying every diagnostic plus the resolved staging routes, so an admission
        // campaign harvests numbers instead of parsing prose (#282). Emitted whether the compile
        // was admitted or rejected -- a reject is a result, not a failure to report.
        if let Some(dest) = &self.options.diagnostics_json {
            let record = crate::diagnostics_json::render(
                &checker.errors,
                &checker.traffic.staging_routes,
                &checker.traffic.resident_sets,
                &checker.traffic.spawn_regions,
                &checker.traffic.program_graphs,
                filename,
                self.options
                    .machine
                    .as_ref()
                    .map(|p| p.to_string_lossy())
                    .as_deref(),
            );
            if dest == std::path::Path::new("-") {
                println!("{}", record);
            } else {
                std::fs::write(dest, format!("{}\n", record)).map_err(|e| {
                    format!(
                        "Failed to write --diagnostics-json '{}': {}",
                        dest.display(),
                        e
                    )
                })?;
            }
        }

        // Print warnings first (so they appear before errors)
        for diag in checker.errors.iter() {
            if diag.level == DiagnosticLevel::Warning {
                eprintln!("{}", diag);
            }
        }

        // Per-seam proof cost discharged during this compile. The
        // one-time solver startup is reported separately from the marginal per-seam
        // solving time (the persistent solver is spawned once and reused).
        if checker.seam.checks > 0 {
            eprintln!(
                "[seam] {} obligation(s): solver init {:.3} ms (once) + {:.3} ms solving \
                 total = {:.4} ms/seam marginal",
                checker.seam.checks,
                checker.seam.init_time.as_secs_f64() * 1e3,
                checker.seam.check_time.as_secs_f64() * 1e3,
                checker.seam.check_time.as_secs_f64() * 1e3 / checker.seam.checks as f64,
            );
        }

        if has_errors {
            let error_count = checker.errors.error_count();
            for diag in checker.errors.iter() {
                if diag.level == DiagnosticLevel::Error {
                    eprintln!("{}", diag);
                }
            }
            return Err(format!(
                "Semantic check failed on '{}': {} error(s) emitted",
                filename, error_count
            ));
        }

        if let Some(mut trusted) = checker.trusted.take() {
            use crate::hir::check::audit;
            let mut library = std::collections::BTreeMap::new();
            let programs = || std::iter::once(&*ast).chain(other_asts.values());
            let modules = audit::modules(programs());
            let mut clauses = Vec::new();
            for p in programs() {
                trusted.extend(audit::trusted_declarations(p, &modules));
                clauses.extend(audit::trusted_invariant_clauses(p).into_iter().map(|item| {
                    (
                        audit::is_library(p),
                        audit::TrustedCode::InvariantClause,
                        item,
                    )
                }));
            }
            for (in_library, kind, item) in trusted_code.into_iter().chain(clauses) {
                if in_library && !self.options.audit_library {
                    *library.entry(kind).or_insert(0) += 1;
                } else {
                    trusted.insert(item);
                }
            }
            for item in &trusted {
                println!("{item}");
            }
            if let Some(line) = audit::library_count_line(&library) {
                println!("{line}");
            }
        }

        let mut orig_functions = ast.functions.clone();
        orig_functions.retain(|f| f.generics.is_empty());

        let mut new_functions: Vec<_> = checker
            .mono
            .functions
            .into_iter()
            .map(|(f, _)| f)
            .filter(|f| !crate::hir::TypeChecker::is_comptime_lambda_body(f))
            .collect();
        new_functions.extend(orig_functions);
        // Every call to a comptime function has folded, so it is never emitted.
        new_functions.retain(|f| {
            !comptime_fns.contains(&f.name) && !crate::hir::TypeChecker::is_comptime_fn(f)
        });
        ast.functions = new_functions;
        ast.structs.extend(checker.mono.generated_structs);

        Ok(spawn_pure)
    }

    /// The architecture the module's code is for, taken from the host's declaration.
    ///
    /// Identified by what it *is* rather than by which file it came from: the host is the
    /// topology whose memory is host memory. That holds for a `--host` file and for the
    /// `--host default` declaration synthesised from the compiling machine, so there is
    /// one rule and no special case.
    ///
    /// More than one module can declare such a topology -- `--machine fleet/h100.vx --host
    /// default` gives two -- so the candidates are put in a defined order before one is picked,
    /// and the order is a property of the modules rather than of how the caller collected them.
    /// One caller walks a `HashMap` and the other a `Vec`, and reading the first match out of
    /// either used to stamp a different target triple on the same program from one run to the
    /// next, and a different one again under `-j`.
    /// The target the lowering, run and object paths build for: what a `--host` file declares.
    ///
    /// `host_decl` can also name a topology the *program* declares -- `host_decl_of`
    /// prefers a declared host over the synthesised native one, and a program that
    /// declares a `spirv64` device answers it. That derivation exists for the triple
    /// `emit-llvm` stamps, not for machine code: without a `--host` file naming
    /// one, there is no declaration to build for, so run and object build for the
    /// machine vxc runs on, as they always have. `--host default` is not a declaration
    /// either: the native path in jit.rs keeps today's behavior for it.
    fn declared_build_target(
        &self,
        host_decl: Option<&HostDecl>,
    ) -> Result<Option<crate::arch::TargetSpec>, String> {
        let named = self.options.host.as_deref().is_some_and(|h| h != "default");
        match self.options.action {
            Action::EmitLlvm => (),
            Action::RunJit | Action::EmitObj | Action::EmitExe if named => (),
            _ => return Ok(None),
        }
        let Some(d) = host_decl else {
            return Ok(None);
        };
        let spec = crate::arch::TargetSpec::from_declared(&d.arch, d.isa.as_deref(), &d.features)?;
        let backend = crate::arch::llvm_backend_for_arch(&d.arch)
            .expect("an arch that has a triple has an LLVM backend");
        if !env!("VX_LLVM_TARGETS_BUILT")
            .split_whitespace()
            .any(|t| t == backend)
        {
            return Err(format!(
                "the LLVM that vxc uses has no {backend} backend, so vxc cannot build for \
                 architecture '{}', declared by the host model. Build LLVM again with \
                 scripts/provision/build_llvm.sh.",
                d.arch
            ));
        }
        Ok(Some(spec))
    }

    /// The architecture the module's code is for, taken from the host's declaration.
    ///
    /// Identified by what it *is* rather than by which file it came from: the host is the
    /// topology whose memory is host memory. That holds for a `--host` file and for the
    /// `--host default` declaration synthesised from the compiling machine, so there is
    /// one rule and no special case.
    ///
    /// More than one module can declare such a topology -- `--machine fleet/h100.vx --host
    /// default` gives two -- so the candidates are put in a defined order before one is picked,
    /// and the order is a property of the modules rather than of how the caller collected them.
    /// One caller walks a `HashMap` and the other a `Vec`, and reading the first match out of
    /// either used to stamp a different target triple on the same program from one run to the
    /// next, and a different one again under `-j`.
    fn host_decl_of<'a>(
        programs: impl Iterator<Item = &'a crate::syntax::Program>,
    ) -> Option<HostDecl> {
        let mut hosts: Vec<(&str, &crate::arch::TopologyDecl)> = programs
            .flat_map(|p| {
                let module = p.module_path.as_ref();
                p.topologies.iter().map(move |t| (module, t))
            })
            .filter(|(_, t)| {
                matches!(
                    crate::syntax::TopologyKind::from_name(&t.name),
                    crate::syntax::TopologyKind::Custom(_)
                ) && t.descriptor.default_space == crate::syntax::MemorySpace::CPUDRAM
            })
            .collect();
        // A declared host wins over the one `--host default` synthesises: the synthesised module
        // says only "this machine", which is the answer when nothing else was stated. Among
        // declared hosts the module name decides, so the answer never depends on iteration order.
        hosts.sort_by_key(|(module, _)| (*module == NATIVE_HOST_MODULE, *module));
        hosts.first().and_then(|(module, t)| {
            t.descriptor.arch.as_ref().map(|a| HostDecl {
                native: *module == NATIVE_HOST_MODULE,
                arch: a.to_string(),
                isa: t.descriptor.isa.as_ref().map(|s| s.to_string()),
                features: t
                    .descriptor
                    .features
                    .iter()
                    .flatten()
                    .map(|s| s.to_string())
                    .collect(),
            })
        })
    }

    /// An MLIR context with every dialect, every pass and the Vx dialect registered, and a
    /// diagnostic handler attached. Shared by the sequential driver and `-j`.
    fn backend_context(&self) -> melior::Context {
        codegen::init_codegen_globals();
        let registry = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&registry);
        let context = melior::Context::new();
        let emit_diagnostics = self.options.emit_backend_diagnostics;
        context.attach_diagnostic_handler(move |diagnostic| {
            // Errors and warnings always. Notes and remarks only when asked
            // for.
            //
            // This dropped everything unless `--emit-backend-diagnostics` was
            // passed, which is right for the notes and remarks a pass pipeline
            // produces in bulk and wrong for the one thing a user has to see. A
            // pass that rejects a program then reported only "MLIR passes
            // failed: failed to run pass" -- the diagnostic saying *which*
            // program and *why* was written, handed to this closure, and
            // discarded. A backend error is a compile error and belongs on
            // stderr on the same terms as any other.
            // A warning too: the lowering warns when a GPU region falls back to the CPU.
            if emit_diagnostics
                || matches!(
                    diagnostic.severity(),
                    melior::diagnostic::DiagnosticSeverity::Error
                        | melior::diagnostic::DiagnosticSeverity::Warning
                )
            {
                // MLIR's C printer writes the message alone -- no location, no
                // severity -- so a warning would arrive looking exactly like an
                // error. Say which it is. Errors keep the text they had.
                if matches!(
                    diagnostic.severity(),
                    melior::diagnostic::DiagnosticSeverity::Warning
                ) {
                    eprintln!("Warning: {}", diagnostic);
                } else {
                    eprintln!("{}", diagnostic);
                }
            }
            true
        });
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        codegen::register_vx_dialect(&context);
        context
    }

    /// The backend, from the MLIR text the parallel frontend emitted.
    ///
    /// `Ok(None)` when that text does not parse, so the caller falls back to the sequential
    /// driver. The emitter claimed this module by returning text at all, so unparseable text is
    /// an emitter bug rather than a construct outside the subset -- the same bug the AST path
    /// answers by falling back to its own walk. Answering it here by failing the compile made
    /// `-j` refuse a program the default driver still builds, which is the one thing the fallback
    /// exists to prevent.
    fn emit_from_mlir_text(
        &self,
        text: &str,
        host_decl: Option<&HostDecl>,
        filename: &str,
        main_file: &std::path::Path,
        mlir_args: &[String],
    ) -> Result<Option<()>, String> {
        let context = self.backend_context();
        let parsed = crate::intern_mode::timed("mlir_parse", || {
            crate::codegen::flat::parse_emitted_module(&context, text)
        })?;
        let Some(module) = parsed else {
            // Loud in a debug build, where the corpus and the fallback both exist, so the gap is
            // found here rather than by whoever consumes a `.vxlib` built from this module.
            if std::env::var("VX_FLAT_DBG").is_ok() {
                eprintln!(
                    "[flat-dbg] the parallel frontend emitted MLIR that does not parse:\n{text}"
                );
            }
            debug_assert!(
                false,
                "the parallel frontend emitted MLIR for '{filename}' that does not parse: a \
                 construct emitted unparseable text instead of declining before it emitted.\n{text}"
            );
            eprintln!(
                "[parallel-frontend] the MLIR it emitted does not parse; using the sequential \
                 driver"
            );
            return Ok(None);
        };
        self.lower_and_emit(&context, module, filename, main_file, mlir_args, host_decl)
            .map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_codegen(
        &self,
        mut monomorphized_ast: crate::syntax::Program,
        mut module_syntaxes: std::collections::HashMap<
            crate::symbol::Symbol,
            crate::syntax::Program,
        >,
        filename: &str,
        main_file: &std::path::Path,
        mlir_args: &[String],
        interfaces: &[Vec<u8>],
        spawn_pure: &std::collections::HashMap<
            crate::symbol::Symbol,
            Option<crate::symbol::Symbol>,
        >,
    ) -> Result<(), String> {
        let host_decl = Self::host_decl_of(
            module_syntaxes
                .values()
                .chain(std::iter::once(&monomorphized_ast)),
        );
        let context = self.backend_context();

        // The flat-array codegen path is the default: produce the module from `local_hir_stream` via
        // `flat::emit_module_mlir` instead of the AST walk. It declines (falls back) for anything
        // outside the flat subset, so it never regresses against the AST oracle; `--legacy-codegen`
        // forces the AST path (#201).
        let flat_module = if self.options.legacy_codegen {
            Err(NoFlatModule::NotTried)
        } else {
            Self::build_flat_module(
                &context,
                &monomorphized_ast,
                &module_syntaxes,
                interfaces,
                matches!(self.options.action, Action::EmitPtx | Action::EmitMsl),
                self.options.auto_schedule_levels(),
                self.options.bounds_checks(),
                spawn_pure,
            )?
        };

        let module = match flat_module {
            Ok(m) => {
                // Quiet by default: the flat path is the usual one. VX_FLAT_DBG asks for the line.
                if std::env::var("VX_FLAT_DBG").is_ok() {
                    eprintln!("[flat-codegen] emitted module via the flat path");
                }
                m
            }
            Err(why) if !interfaces.is_empty() => {
                // The AST codegen path cannot link an interface import: only the flat path reads
                // `body_of` (the imported function has no AST in this compile). So a flat decline here
                // is a hard, clean error — never an AST-fallback ICE ("Function … not found"). The
                // frontend type/borrow check (incl. cross-module provenance) already succeeded; only
                // codegen is blocked, by the flat subset's current coverage.
                if self.options.legacy_codegen {
                    return Err(format!(
                        "Cannot compile '{filename}' with `--legacy-codegen`, because it imports a \
                         `.vxlib`. Only the default code generator can link the functions of a \
                         `.vxlib`. Compile it without `--legacy-codegen`."
                    ));
                }
                if why == NoFlatModule::DoesNotParse {
                    return Err(format!(
                        "Cannot compile '{filename}': it imports a `.vxlib`, and the default code \
                         generator generated MLIR that does not parse. Only that code generator can \
                         link the functions of a `.vxlib`. The `[flat-codegen]` line above names \
                         the function. This is a bug in the compiler."
                    ));
                }
                return Err(format!(
                    "Cannot compile '{filename}': it imports a `.vxlib`, and it uses a construct \
                     that the default code generator does not support yet. Only that code \
                     generator can link the functions of a `.vxlib`. The `[flat-codegen]` line above \
                     names the construct."
                ));
            }
            Err(why) => {
                // The test runner sets this, so that a RUN line without `--legacy-codegen`
                // never tests the AST code generator by accident.
                if why != NoFlatModule::NotTried && std::env::var("VX_NO_AST_FALLBACK").is_ok() {
                    let cause = if why == NoFlatModule::DoesNotParse {
                        "names the function whose MLIR does not parse"
                    } else {
                        "names the construct it does not support yet"
                    };
                    return Err(format!(
                        "Cannot compile '{filename}' with the default code generator. The \
                         `[flat-codegen]` line above {cause}. VX_NO_AST_FALLBACK is set, so the \
                         AST code generator is not used in its place. Add `--legacy-codegen` to \
                         use the AST code generator."
                    ));
                }
                // `parse_emitted_module` already printed a line for MLIR that does not parse.
                if why == NoFlatModule::Declined {
                    eprintln!("[flat-codegen] program outside the flat subset; using the AST path");
                }
                Self::check_again(
                    &mut monomorphized_ast,
                    &mut module_syntaxes,
                    spawn_pure,
                    self.options.auto_schedule_levels(),
                );
                let mut codegen =
                    MeliorGenerator::new(&context, monomorphized_ast.module_path.to_string());
                codegen.emit_seam_certs = self.options.emit_seam_certs;
                codegen.bounds_checks = self.options.bounds_checks();
                codegen.describe_params =
                    matches!(self.options.action, Action::EmitPtx | Action::EmitMsl);
                codegen
                    .generate(&monomorphized_ast, &module_syntaxes)
                    .map_err(|e| format!("Codegen Error: {:?}", e))?;
                codegen.into_module()
            }
        };

        self.lower_and_emit(
            &context,
            module,
            filename,
            main_file,
            mlir_args,
            host_decl.as_ref(),
        )
    }

    /// The backend from an MLIR module to the action's output: verification, the pass pipeline,
    /// then print, JIT or object file. Shared by the sequential driver and `-j`.
    fn lower_and_emit<'c>(
        &self,
        context: &'c melior::Context,
        mut module: melior::ir::Module<'c>,
        filename: &str,
        main_file: &std::path::Path,
        mlir_args: &[String],
        host_decl: Option<&HostDecl>,
    ) -> Result<(), String> {
        let verified = crate::intern_mode::timed("mlir_verify", || module.as_operation().verify());
        if !verified {
            return Err(format!("MLIR verification failed for {}", filename));
        }
        crate::codegen::mark_libm_for_enzyme(context, &mut module);

        let llvm_lower = matches!(
            self.options.action,
            Action::EmitLlvm
                | Action::RunJit
                | Action::EmitObj
                | Action::EmitExe
                | Action::EmitPtx
                | Action::EmitMsl
        );
        // The target of the module is what the host model answers: the `--host`
        // file, or a host the program itself declares. An arch no target has
        // (`applegpu`, `spirv64`) is refused rather than defaulted to the
        // native one, with the same message every action that builds for a
        // declared host gives.
        let target = self.declared_build_target(host_decl)?;
        if let Some(spec) = &target {
            let native = host_decl.is_some_and(|d| d.native);
            set_lowering_target(context, &mut module, spec, native);
        }
        let pipeline_str = get_optimization_pipeline(
            self.options.opt_level,
            llvm_lower,
            self.options.disable_mlir_optimizations,
            self.options.bounds_checks(),
        );

        let pass_manager = melior::pass::PassManager::new(context);
        pass_manager.enable_verifier(true);
        if let Err(e) = melior::utility::parse_pass_pipeline(
            pass_manager.as_operation_pass_manager(),
            &pipeline_str,
        ) {
            return Err(format!("Failed to parse MLIR pass pipeline: {}", e));
        }

        // Apply custom CLI MLIR args if provided
        for arg in mlir_args {
            if let Some(custom_pipeline) = arg.strip_prefix("--pass-pipeline=") {
                if let Err(e) = melior::utility::parse_pass_pipeline(
                    pass_manager.as_operation_pass_manager(),
                    custom_pipeline,
                ) {
                    return Err(format!("Failed to parse custom pass pipeline: {}", e));
                }
            }
        }

        if matches!(self.options.action, Action::EmitPtx | Action::EmitMsl) {
            use melior::ir::operation::OperationMutLike;
            module
                .as_operation_mut()
                .set_attribute("vx.export_kernels", melior::ir::Attribute::unit(context));
        }
        if llvm_lower {
            // The file that a `spawn` is in, for the line that an abort in a task prints. Only the
            // lowering to LLVM reads it, so the MLIR that `--emit-mlir` prints does not show it.
            use melior::ir::operation::OperationMutLike;
            module.as_operation_mut().set_attribute(
                "vx.source",
                melior::ir::attribute::StringAttribute::new(context, filename).into(),
            );
        }
        if self.options.weak_relaxed_atomics() {
            use melior::ir::operation::OperationMutLike;
            module.as_operation_mut().set_attribute(
                "vx.weak_relaxed_atomics",
                melior::ir::Attribute::unit(context),
            );
        }
        let ran = crate::intern_mode::timed("mlir_passes", || pass_manager.run(&mut module));
        if let Err(e) = ran {
            return Err(format!("MLIR passes failed for {}: {}", filename, e));
        }

        match self.options.action {
            Action::EmitMlir | Action::EmitLlvm => {
                // `--emit-llvm` alone prints the portable, target-independent LLVM-dialect
                // MLIR. Asking for a concrete backend (`--target`) means you want real IR for
                // it: set that target's triple / data layout as real module attributes (which
                // `mlir-translate` propagates to the `.ll`) and translate to actual `.ll`.
                // The module's triple and data layout come from the *host*: `main`, the
                // dispatch calls and the outlined kernels' C interfaces are all code for the
                // machine the program runs on. A device's `arch:` describes an offload
                // target and belongs on a `gpu.module`, not here (#251).
                //
                // There is no `--target` to disagree with this. The one there used to be
                // tagged the whole module with whatever it was given -- `--target nvptx64`
                // stamped `nvptx64-nvidia-cuda` onto a module containing `main`, which NVPTX
                // has no notion of.
                // Write the CPU and features on each `llvm.func`, so `llc` builds for them
                // without extra flags. An intrinsic that the lowering picked for this CPU
                // needs them. With `--host default`, the lowering uses the features of this
                // machine and no function gets them, so `llc` needs `-mcpu=native`.
                if let Some(spec) = target {
                    let cpu = spec
                        .cpu
                        .as_deref()
                        .map(|cpu| StringAttribute::new(context, cpu));
                    // melior cannot build this attribute, so it goes through its text.
                    let features = feature_text(&spec).map(|flags| {
                        let attr = format!("#llvm.target_features<{flags}>");
                        melior::ir::Attribute::parse(context, &attr).expect("feature flags parse")
                    });
                    let mut next = module.body().first_operation_mut();
                    while let Some(mut op) = next {
                        next = op.next_in_block_mut();
                        if op.name().as_string_ref().as_str() != Ok("llvm.func") {
                            continue;
                        }
                        if let Some(cpu) = cpu {
                            op.set_attribute("target_cpu", cpu.into());
                        }
                        if let Some(features) = features {
                            op.set_attribute("target_features", features);
                        }
                    }
                }
                // melior prints the module in many small pieces. Stdout is line-buffered, so
                // without this buffer each line of the module was its own system call.
                crate::intern_mode::timed("mlir_print", || {
                    use std::io::Write;
                    let mut out =
                        std::io::BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
                    writeln!(out, "{}", module.as_operation()).and_then(|()| out.flush())
                })
                .map_err(|e| format!("vxc could not write the module to stdout: {e}"))?;
            }
            Action::RunJit => {
                let out = crate::jit::execute_mlir_module_streams(
                    context,
                    &mut module,
                    self.options.program_args.clone(),
                    self.options.opt_level,
                    self.options.disable_llvm_optimizations,
                    self.options.thread_sanitizer(),
                    self.options.profile().as_ref(),
                    std::process::Stdio::inherit(),
                    target.as_ref(),
                )
                .map_err(|e| e.to_string())?;
                print_program_output(&out);
            }
            Action::EmitPtx | Action::EmitMsl => {
                let msl = self.options.action == Action::EmitMsl;
                let ptx_path = self.options.output.clone().unwrap_or_else(|| {
                    let mut p = main_file.to_path_buf();
                    p.set_extension(if msl { "metal" } else { "ptx" });
                    p
                });
                let read = |name: &str| {
                    let attr = module.as_operation().attribute(name).ok()?;
                    melior::ir::attribute::StringAttribute::try_from(attr)
                        .ok()
                        .map(|s| s.value().to_string())
                };
                let image = if msl {
                    "vx.exported_msl"
                } else {
                    "vx.exported_ptx"
                };
                let (Some(ptx), Some(manifest)) = (read(image), read("vx.exported_kernels")) else {
                    return Err(format!(
                        "{filename} has no GPU kernel to write. A GPU kernel is a `spawn on` \
                         region whose topology has `arch: {}`, and that can run on the GPU",
                        if msl { "applegpu" } else { "nvptx64" }
                    ));
                };
                let json_path = ptx_path.with_extension("json");
                std::fs::write(&ptx_path, ptx)
                    .map_err(|e| format!("could not write '{}': {e}", ptx_path.display()))?;
                std::fs::write(&json_path, manifest + "\n")
                    .map_err(|e| format!("could not write '{}': {e}", json_path.display()))?;
            }
            Action::EmitObj => {
                let output_path = self.options.output.clone().unwrap_or_else(|| {
                    let mut p = main_file.to_path_buf();
                    p.set_extension("o");
                    p
                });

                // Built as `run-jit` builds a program. MLIR's execution engine, used before, gave
                // each function an exported wrapper `_mlir_<name>`, after the program's symbols
                // were hidden. The engine's machine code shared stack slots also at `-O0`, as
                // `llc` does only from `-O1` up, so `llc` runs at `-O2` or higher.
                let temp_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
                let obj = crate::jit::compile_mlir_module_to_object_with_codegen_level(
                    context,
                    &mut module,
                    temp_dir.path(),
                    self.options.opt_level,
                    Some(self.options.opt_level.max(2)),
                    self.options.disable_llvm_optimizations,
                    false,
                    self.options.profile().as_ref(),
                    true,
                    target.as_ref(),
                )?;
                std::fs::copy(&obj, &output_path)
                    .map_err(|e| format!("could not write '{}': {e}", output_path.display()))?;
                crate::jit::set_macos_minimum_version(output_path.to_str().unwrap())?;
                if self.options.profile() == Some(crate::jit::Profile::Generate) {
                    let args = crate::jit::profile_runtime_link_args(&output_path)?;
                    eprintln!(
                        "note: '{}' has the counters of --profile-generate. Link the program with \
                         `clang -fprofile-generate`, or add `{}` to the link.",
                        output_path.display(),
                        args.join(" ")
                    );
                }
            }
            Action::EmitExe => {
                crate::jit::build_program_from_module(
                    context,
                    &mut module,
                    &self.program_path(main_file),
                    self.options.opt_level,
                    self.options.disable_llvm_optimizations,
                    self.options.profile().as_ref(),
                    target.as_ref(),
                )?;
            }
            _ => {}
        }

        Ok(())
    }

    /// Check every function again before the AST code generator lowers it, as
    /// `build_flat_module` does for the default one. The first check makes a function of the
    /// body of each closure, and only this check adds the drops of that function. The
    /// diagnostics of this check are discarded: the first check reported them.
    fn check_again(
        main_ast: &mut crate::syntax::Program,
        module_syntaxes: &mut std::collections::HashMap<
            crate::symbol::Symbol,
            crate::syntax::Program,
        >,
        spawn_pure: &std::collections::HashMap<
            crate::symbol::Symbol,
            Option<crate::symbol::Symbol>,
        >,
        auto_schedule_levels: bool,
    ) {
        let mut env_mods: Vec<crate::syntax::Program> = vec![main_ast.clone()];
        env_mods.extend(module_syntaxes.values().cloned());
        let mut env = GlobalAstEnv::build(&env_mods);
        // The same set as the first check: see `build_flat_module`.
        env.spawn_pure = spawn_pure.clone();
        let session =
            std::sync::Arc::new(GlobalSession::new(1).auto_schedule_levels(auto_schedule_levels));
        for m in std::iter::once(main_ast).chain(module_syntaxes.values_mut()) {
            let mut scratch = LocalWorkerState::new(session.clone());
            let mut checker = TypeChecker::new(&env, &mut scratch);
            for f in &mut m.functions {
                checker.check_function(f);
            }
        }
    }

    /// Build the MLIR module, or return `Ok(Err(why))` if the program needs the AST path.
    /// Conflicting generated layouts return an error and stop compilation.
    /// Resolves names, freezes the registry,
    /// lowers every non-generic function across all modules to flat HIR, and emits one module via
    /// `flat::emit_module_mlir` — mirroring the differential harness (#201). Programs whose structs need
    /// a registry-backed `StructInit` GID annotation (the driver type-checks against an empty registry)
    /// simply decline here and fall back to the AST path — never a wrong result.
    #[allow(clippy::too_many_arguments)]
    fn build_flat_module<'c>(
        context: &'c melior::Context,
        main_ast: &crate::syntax::Program,
        module_syntaxes: &std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Program>,
        interfaces: &[Vec<u8>],
        describe_params: bool,
        auto_schedule_levels: bool,
        bounds_checks: bool,
        spawn_pure: &std::collections::HashMap<
            crate::symbol::Symbol,
            Option<crate::symbol::Symbol>,
        >,
    ) -> Result<Result<melior::ir::Module<'c>, NoFlatModule>, String> {
        // The main module first (its monomorphs win any name collision), then the imports; resolve
        // names so the registry freeze sees settled struct/enum GIDs.
        let mut mods: Vec<crate::syntax::Program> = vec![main_ast.clone()];
        mods.extend(module_syntaxes.values().cloned());
        let symbol_map = crate::resolver::build_symbol_map(&mods);
        let topologies = crate::resolver::collect_topologies(&mods);
        for m in &mut mods {
            m.resolve_names(&symbol_map, &topologies);
        }
        let Ok(mut registry) = crate::pipeline::build_frozen_registry(&mods) else {
            return Ok(Err(NoFlatModule::Declined));
        };
        // Fold each precompiled interface's signatures + portable flat-HIR bodies into this compile's
        // registry (a `.vxlib` import auto-loaded from `import`, or an explicit `--link-interface`), so
        // an imported call resolves (`fn_sigs`) and its body links (`body_of`) with no parse of the
        // library (#219 / #265 step 7 / #220). Own entries win on collision.
        for bytes in interfaces {
            let Ok(imported) = crate::metadata::deserialize_registry_interface(bytes) else {
                return Ok(Err(NoFlatModule::Declined));
            };
            registry.merge_from(imported);
        }
        let session = std::sync::Arc::new(
            GlobalSession::with_registry(1, registry)
                .auto_schedule_levels(auto_schedule_levels)
                .bounds_checks(bounds_checks),
        );

        // Re-run the type checker against the *frozen registry* purely to annotate each `StructInit`
        // with its struct GID (the driver's own semantic analysis ran against an empty registry, so
        // those GIDs are `None` and the flat lowerer would decline every struct). The bodies were
        // already checked + monomorphized, so this pass only settles the annotation; its diagnostics
        // and any re-collected monomorphs are discarded. (#215)
        // Sub-space descriptors for the flat emitter: the frozen registry carries no memory
        // decls, so build them here from the per-compilation env — keyed by each space's dispatch id,
        // the same identity an `Opcode::Transfer` carries in its `imm`. Lets the flat path re-attach the
        // `space`/`within`/`granule`/`capacity`/`scope` + bump-allocated `offset`/`slots` attrs the AST
        // path emits (otherwise dropped on the default path).
        let subspaces: Vec<crate::codegen::flat::SubspaceInfo>;
        let topo_archs: Vec<(i64, crate::codegen::flat::DeclaredArch)>;
        let local_devices: Vec<(i32, i32)>;
        {
            let env_mods = mods.clone();
            let mut env = GlobalAstEnv::build(&env_mods);
            // These bodies were checked before they reached this function, so a call in them may
            // already be rewritten to its instance name (`f32$exp` for `x.exp()`). Walking them
            // can then reach a different answer than the source walk did. The decision about
            // which functions write only their own frame was frozen once, from the source, by
            // `run_semantic_analysis`; reuse it so this pass and the checker cannot disagree.
            env.spawn_pure = spawn_pure.clone();
            for m in &mut mods {
                let mut scratch = LocalWorkerState::new(session.clone());
                let mut checker = TypeChecker::new(&env, &mut scratch);
                for f in &mut m.functions {
                    checker.check_function(f);
                }
            }
            subspaces = crate::codegen::flat::subspaces_from_env(&env);
            topo_archs = crate::codegen::flat::topo_archs_from_env(&env);
            local_devices = crate::codegen::flat::local_devices_from_env(&env);
        }

        // Index every non-generic function by name (the main-module version wins any collision).
        let mut fn_map: std::collections::HashMap<crate::symbol::Symbol, &crate::syntax::Function> =
            std::collections::HashMap::new();
        for m in &mods {
            for f in &m.functions {
                if f.generics.is_empty() {
                    fn_map.entry(f.name.clone()).or_insert(f);
                }
            }
        }

        // Lower everything reachable from the main module (its own functions + the monomorphs
        // type-checking appended are the roots; a BFS over each body's called names pulls in
        // transitively-called *imported* functions on demand — not the whole imported module). An
        // extern is not a function (not in `fn_map`), so it is skipped here and declared
        // `func.func private` at emit; the JIT links it. Decline (→ AST fallback) if any reachable
        // function is outside the flat subset — never a wrong result.
        // An imported module's `extern fn` is a root too: C code linked into the program can call
        // it when no Vx function does.
        let mut worklist: Vec<crate::symbol::Symbol> = mods[1..]
            .iter()
            .flat_map(|m| m.functions.iter().filter(|f| f.exported))
            .chain(&mods[0].functions)
            .filter(|f| f.generics.is_empty())
            .map(|f| f.name.clone())
            .collect();
        // A BTreeSet, not a HashSet: this drives the order imported bodies are appended in
        // below, and a HashSet iterates in whatever order the process's random hash seed gives.
        // The `impl Transfer` bodies, keyed as the checker keys a transfer site's lowering.
        let mut transfer_lowerings = crate::session::TransferLowerings::new();
        for m in &mods {
            for li in &m.transfer_impls {
                if let [body] = li.methods.as_slice() {
                    transfer_lowerings.insert(
                        (
                            li.from.name(),
                            li.to.name(),
                            li.topology.display_name().to_string(),
                        ),
                        body.clone(),
                    );
                }
            }
        }
        let transfer_lowerings = std::sync::Arc::new(transfer_lowerings);
        let mut lowered_names = std::collections::BTreeSet::new();
        let mut entries: Vec<(crate::syntax::Function, LocalWorkerState)> = Vec::new();
        while let Some(name) = worklist.pop() {
            if !lowered_names.insert(name.clone()) {
                continue;
            }
            let Some(f) = fn_map.get(&name).copied() else {
                continue; // an extern or a non-function name use -> not lowered here
            };
            let mut worker = LocalWorkerState::new(session.clone());
            worker.transfer_lowerings = transfer_lowerings.clone();
            if let Err(why) = crate::hir::flatten::lower_function_to_hir(f, &mut worker) {
                // The reason is printed unconditionally, not behind VX_FLAT_DBG: "which construct
                // is the flat path missing" is the number that steers the backend work, and a
                // number nobody can read without setting an environment variable is not one.
                eprintln!(
                    "[flat-codegen] declined {}: {} [{}]",
                    f.name,
                    why,
                    why.detail_key()
                );
                if std::env::var("VX_FLAT_DBG").is_ok() {
                    eprintln!("[flat-dbg] HIR lowering declined: {}", f.name);
                }
                return Ok(Err(NoFlatModule::Declined));
            }
            let mut uses = std::collections::HashSet::new();
            for s in &f.body {
                TypeChecker::extract_use_names_stmt(s, &mut uses);
            }
            // Sorted before pushing: the worklist decides the order functions are lowered and
            // emitted in, so taking them straight out of the HashSet made the emitted MLIR depend
            // on the hash seed and differ between runs of the same compiler on the same program.
            let mut uses: Vec<_> = uses.into_iter().collect();
            uses.sort();
            for u in uses {
                worklist.push(crate::symbol::Symbol::from(u.as_str()));
            }
            entries.push((f.clone(), worker));
        }
        // Append any *imported* function bodies the lowering referenced but did not lower locally
        // (absent from `fn_map` — their AST was never parsed). Their portable flat-HIR body comes from
        // the merged `.vxlib` interface via `body_of`; give each a signature-only `Function` to emit
        // against (the emitter reads only its `params`/`ret_ty` header). An import with no portable
        // body (an extern, or a generic) is skipped here — an extern is declared `private` at emit and
        // linked by the JIT (#265 step 7 / #220).
        let mut imported_entries: Vec<(
            crate::syntax::Function,
            Vec<crate::bytecode::HirInstruction>,
            Vec<crate::gid::TypeId>,
        )> = Vec::new();
        // A library function's own calls are followed too: their bodies are in the interface as
        // well, and nothing in this compile names them. So is each `extern fn` of the library,
        // which C code linked into the program can call.
        let mut exported: Vec<crate::gid::TypeId> = session
            .registry
            .bodies
            .iter()
            .filter(|(_, body)| body.exported)
            .map(|(gid, _)| *gid)
            .collect();
        exported.sort_by_key(|gid| gid.words);
        let mut pending: std::collections::VecDeque<crate::gid::TypeId> = lowered_names
            .iter()
            .filter(|name| !fn_map.contains_key(*name))
            .filter_map(|name| session.registry.fn_sigs.get(name).map(|sig| sig.gid))
            .chain(exported)
            .collect();
        let mut linked = std::collections::HashSet::new();
        while let Some(gid) = pending.pop_front() {
            if !linked.insert(gid) {
                continue;
            }
            let Some(body) = session.registry.body_of(gid) else {
                continue;
            };
            if fn_map.contains_key(&body.name) {
                continue;
            }
            for ins in &body.hir {
                if matches!(
                    ins.opcode,
                    crate::bytecode::Opcode::Call | crate::bytecode::Opcode::FuncConst
                ) {
                    if let Some(callee) = body.types.get(ins.type_idx.0 as usize) {
                        pending.push_back(*callee);
                    }
                }
            }
            let synth = crate::syntax::Function {
                locals: Vec::new(),
                is_unsafe: false,
                // The level the library gave the function, so that a private one gets internal
                // linkage and the others stay hidden.
                visibility: session
                    .registry
                    .fn_sigs
                    .get(&body.name)
                    .map_or(crate::gid::Visibility::Private, |sig| sig.visibility),
                exported: body.exported,
                without_invariant: false,
                name: body.name.clone(),
                generics: vec![],
                params: body
                    .params
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        (
                            crate::symbol::Symbol::from(format!("a{i}").as_str()),
                            t.clone(),
                        )
                    })
                    .collect(),
                mut_params: Vec::new(),
                topology: crate::syntax::Topology::CPU,
                return_type: body.ret_ty.clone(),
                requires: vec![],
                ensures: vec![],
                where_transfers: vec![],
                body: vec![],
                doc_comment: None,
                span: crate::syntax::Span::default(),
                file: None,
                package: None,
            };
            imported_entries.push((synth, body.hir.clone(), body.types.clone()));
        }
        let mut funcs: Vec<(&crate::syntax::Function, &[_], &[_])> = entries
            .iter()
            .map(|(f, w)| {
                (
                    f,
                    w.local_hir_stream.as_slice(),
                    w.local_type_stream.as_slice(),
                )
            })
            .collect();
        funcs.extend(
            imported_entries
                .iter()
                .map(|(f, hir, types)| (f, hir.as_slice(), types.as_slice())),
        );
        let tensor_types: Vec<_> = entries
            .iter()
            .flat_map(|(_, w)| w.local_tensor_types.iter().cloned())
            .collect();
        // Per-function string tables, index-aligned with `funcs` (each `PrintStr`'s `imm` indexes into
        // its own function's table; the module emitter numbers them from a running base).
        let string_tables: Vec<&[String]> = entries
            .iter()
            .map(|(_, w)| w.local_string_table.as_slice())
            .collect();
        let inline_tables: Vec<&[crate::hir::flatten::InlineBlock]> = entries
            .iter()
            .map(|(_, w)| w.local_inline_blocks.as_slice())
            .collect();
        let agg_layouts: Vec<crate::layout::GeneratedAggregateLayout> = entries
            .iter()
            .flat_map(|(_, w)| w.local_agg_layouts.iter().cloned())
            .collect();
        // Per-function place-write alias tables, index-aligned with `funcs` (imported entries have none,
        // so the emitter defaults them empty — like the string tables). (#275, §5.4)
        let alias_tables: Vec<&[(usize, usize, Vec<usize>)]> = entries
            .iter()
            .map(|(_, w)| w.local_place_alias_stores.as_slice())
            .collect();
        let text = match crate::codegen::flat::emit_module_mlir(
            &funcs,
            &session.registry,
            &tensor_types,
            &string_tables,
            &inline_tables,
            &agg_layouts,
            &alias_tables,
            &subspaces,
            &topo_archs,
            &local_devices,
            crate::config::Schedule::Parallel,
            describe_params,
            bounds_checks,
        ) {
            Ok(t) => t,
            Err(crate::codegen::flat::ModuleEmitError::Declined(why)) => {
                // Same reasoning as the flattener's decline: printed unconditionally, because the
                // emitter's gaps are a different backlog from the flattener's and a histogram that
                // shows only one of them under-reports.
                eprintln!(
                    "[flat-codegen] emit declined: {} [{}]",
                    why,
                    why.detail_key()
                );
                if std::env::var("VX_FLAT_DBG").is_ok() {
                    eprintln!("[flat-dbg] emit declined (a function outside the emitter subset)");
                }
                return Ok(Err(NoFlatModule::Declined));
            }
            Err(error) => return Err(error.to_string()),
        };

        // `emit_module_mlir` returns a complete `module { … }`; wrapping it here would copy the
        // whole body again (#311).
        let parsed = crate::codegen::flat::parse_emitted_module(context, &text)?;
        if parsed.is_none() {
            // `emit_module_mlir` returned `Some(text)` — it *claimed* to handle this module — yet the
            // text does not parse. That is an emitter **bug** (a construct emitted invalid MLIR, e.g.
            // #277), distinct from the designed decline: an unsupported construct must make
            // `emit_module_mlir` return `None` *before* emitting, an enumerable "outside the subset".
            // Both degrade to the same AST fallback intra-module, but a parse failure is not something
            // the decline predicate can enumerate ahead of time — and cross-module there is no fallback
            // to degrade to (§7.1), so a `.vxlib` built from this HIR would fail at the consumer's link
            // step. Fail hard in debug/test builds so the gap surfaces here (where a fallback and the
            // corpus exist) rather than at a consumer; release still falls back gracefully.
            if std::env::var("VX_FLAT_DBG").is_ok() {
                eprintln!("[flat-dbg] emitted flat MLIR failed to parse:\n{text}");
            }
            debug_assert!(
                parsed.is_some(),
                "flat emitter produced invalid MLIR (emit returned Some, parse failed): a construct \
                 emitted unparseable text instead of declining in emit_module_mlir.\n{text}"
            );
        }
        Ok(parsed.ok_or(NoFlatModule::DoesNotParse))
    }
}

/// Why the driver has no flat module, and uses the AST code generator instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoFlatModule {
    /// `--legacy-codegen` asked for the AST code generator.
    NotTried,
    /// The program uses a construct that the flat code generator does not support yet.
    Declined,
    /// The flat code generator generated MLIR that does not parse. This is a bug in it.
    DoesNotParse,
}

/// `vx-linalg-to-loops` and `convert-vector-to-llvm` run only on the functions that have a
/// linalg or a vector op. `convert-vector-to-llvm` merges blocks, and the other functions keep
/// their blocks. Shared with src/codegen/mod.rs.
pub(crate) const LINALG_TO_LOOPS: &str =
    "vx-on-functions-using{dialect=linalg pipeline=vx-linalg-to-loops}";
pub(crate) const VECTOR_TO_LLVM: &str =
    "vx-on-functions-using{dialect=vector pipeline=convert-vector-to-llvm}";

fn get_optimization_pipeline(
    opt_level: u8,
    llvm_lower: bool,
    disable_mlir_optimizations: bool,
    bounds_checks: bool,
) -> String {
    let mut passes = vec![];

    if opt_level > 0 || llvm_lower {
        // Before any pass can remove a view or a load that nothing reads, so that each one is
        // checked. It runs again below for the ops that the lowering to standard dialects makes.
        if bounds_checks {
            passes.push("vx-check-tensor-indices".to_string());
        }
        // Next, because a pass that rewrites with patterns folds every op that it visits. MLIR
        // would fold a conversion of a constant to an fp8 or fp4 type with rules of its own:
        // it rounds `100 as f8e8m0` to the nearest value, 128, where `as f8e8m0` rounds down.
        passes.push("vx-expand-narrow-floats".to_string());
        // Before the task lowering takes the address of each task body. See the pass.
        passes.push("vx-count-callbacks".to_string());
        // Before the lowerings, so that they reuse a program's own `malloc` and `free` rather
        // than declare a second one. See the pass.
        passes.push("vx-libc-externs-to-llvm".to_string());
        // Before `convert-vx-to-standard`, so pattern folding does not truncate a wide
        // `index_cast` into a constant before the pass checks it.
        passes.push("vx-check-tensor-allocs".to_string());
        // Before `convert-vx-to-standard`, so pattern folding does not fold `MIN % -1`
        // to 0 or drop an unused division before the pass checks it.
        passes.push("vx-check-integer-division".to_string());
        passes.push("convert-vx-to-standard".to_string());
        // After the heap ops become calls of `malloc` and `free`, and before inlining, while each
        // `drop` is still a call between `vx_cancel_off` and `vx_cancel_on`. See the pass.
        passes.push("vx-remove-unseen-drop-scopes".to_string());
        // While `a @ b` is still one `linalg` op, and after the kernels got their labels.
        passes.push("vx-check-tensor-sizes".to_string());
        // Before inlining, while each row of a tensor is still its own view. It checks only the
        // ops that the first run did not see.
        if bounds_checks {
            passes.push("vx-check-tensor-indices".to_string());
        }
        // Before linalg is lowered, while each reduce is still one `linalg.generic`.
        passes.push("vx-reorderable-reductions".to_string());
    }

    if opt_level > 0 && !disable_mlir_optimizations {
        // Inlining puts each `mlir!` block in its caller, and lowering linalg to affine loops
        // lets the affine passes below fuse the library's linalg code with what is around it.
        // The frontend writes counted loops as affine loops too, and `vx-raise-loop-accesses`
        // makes their loads and stores affine.
        // Fusion and tiling run only where no two buffers can alias; see the pass. Only small
        // functions are inlined, so deeply nested calls do not multiply the code.
        // `vx-unroll-loops` unrolls only the loops with a constant trip count.
        // `vx-inline-recursion` copies a small function into its calls to itself, as GCC does.
        passes.push("vx-inline".to_string());
        passes.push("vx-inline-recursion".to_string());
        passes.push("canonicalize".to_string());
        passes.push("cse".to_string());
        passes.push(
            "func.func(vx-linalg-to-affine-loops,vx-raise-loop-accesses,vx-fuse-and-tile-loops,vx-unroll-loops,affine-scalrep)"
                .to_string(),
        );
        passes.push("lower-affine".to_string());
        // A remainder by a constant that a loop feeds back to its own variable, as in a random
        // number generator, becomes two multiplications in a row in place of three.
        passes.push("func.func(vx-remainder-by-multiply)".to_string());
        passes.push("canonicalize".to_string());
        passes.push("cse".to_string());
    }

    if llvm_lower {
        // LLVM has no fp8 or fp4 type, so their conversions become integer operations first.
        passes.push("vx-expand-narrow-floats".to_string());
        passes.push("arith-expand{include-f8e8m0=true}".to_string());
        // `vx-to-llvm` compiles each NVIDIA GPU kernel, which converts to bf16 with one
        // `cvt.rn.bf16.f32`. After it, a conversion to bf16 on the CPU becomes integer operations
        // that round exactly. Left to LLVM, an x86 CPU with AVX512-BF16 converts with
        // `vcvtneps2bf16`, which flushes a subnormal to zero.
        passes.push("vx-to-llvm".to_string());
        // `vx-to-llvm` expands a lane matmul on the CPU, which converts fp8 tiles to f32.
        passes.push("vx-expand-narrow-floats".to_string());
        passes.push("arith-expand{include-bf16=true}".to_string());
        // No pass from here on merges blocks, except in a function with a vector op. See
        // `ExpandStridedMetadataPass` in src/dialect/VxLowering.cpp.
        passes.push(LINALG_TO_LOOPS.to_string());
        passes.push("func.func(lower-affine)".to_string());
        passes.push("convert-scf-to-cf".to_string());
        passes.push("vx-expand-strided-metadata".to_string());
        // A buffer that does not escape its function and is small enough belongs on the stack,
        // not in a `malloc` nothing frees (#641). The limit is per buffer: a program's tensors
        // run to megabytes and the default stack is 8 MiB, so only the small ones -- array
        // literals, rank-0 buffers, little tiles -- are worth moving.
        //
        // The hoist that follows is not optional. `promote-buffers-to-stack` rewrites an
        // allocation where it stands, so one inside a loop becomes an `alloca` inside a loop,
        // which LLVM treats as a dynamic stack adjustment rather than a frame slot. Without the
        // hoist, a loop running a million times segfaulted -- strictly worse than the leak.
        // Both must precede finalize-memref-to-llvm, which is what turns what is left into
        // `malloc`. Keep in sync with the pipeline in src/codegen/mod.rs.
        // The wrapper keeps upstream's promotion out of a function where a buffer can leave
        // through a cast or a store, which its escape analysis cannot see.
        passes.push("func.func(vx-promote-buffers-to-stack)".to_string());
        passes.push("func.func(vx-normalize-stack-buffers)".to_string());
        // `expand-strided-metadata` writes some offsets as `affine.apply`, so `lower-affine`
        // runs again. After the buffer passes, so they see the module as they always have.
        passes.push("func.func(lower-affine)".to_string());
        // Drops the declarations that nothing calls. `vx-libc-externs-to-llvm` already made a
        // program's `malloc` and `free` the `llvm.func` that finalize-memref-to-llvm reuses.
        // Keep in sync with the pipeline in src/codegen/mod.rs.
        passes.push("symbol-dce".to_string());
        // Stops the program when a tensor's `malloc` gives null. After the buffer passes, so
        // only what stays on the heap gets the check.
        passes.push("vx-check-heap-allocs".to_string());
        passes.push("finalize-memref-to-llvm".to_string());
        passes.push(VECTOR_TO_LLVM.to_string());
        // A math op with no LLVM intrinsic becomes a libm call, declared as a `func.func`, so
        // both math conversions run before `convert-func-to-llvm`.
        passes.push("convert-func-to-llvm".to_string());
        passes.push("convert-index-to-llvm".to_string());
        passes.push("convert-math-to-llvm".to_string());
        passes.push("convert-math-to-libm".to_string());
        // A math op with no LLVM intrinsic became a libm call just now, declared as a
        // `func.func`, so `convert-func-to-llvm` runs again for those declarations. Moving the
        // math passes ahead of the first one instead changed how the deallocation helper's
        // arguments were lowered, and a program freed a buffer twice.
        passes.push("convert-func-to-llvm".to_string());
        // Before `convert-cf-to-llvm`, which would print a failed assert to standard output.
        passes.push("vx-lower-host-asserts".to_string());
        passes.push("convert-cf-to-llvm".to_string());
        passes.push("convert-arith-to-llvm".to_string());
        // `lift-cf-to-scf` leaves `ub.poison` placeholders behind; nothing else lowers them.
        passes.push("convert-ub-to-llvm".to_string());
        passes.push("reconcile-unrealized-casts".to_string());
        // A struct passed to or from a C function follows the C ABI of the target. See the pass.
        // Keep in sync with the pipeline in src/codegen/mod.rs.
        passes.push("vx-c-abi".to_string());
        // After the memref descriptors are LLVM values. See the pass.
        passes.push("vx-lifetime-markers-on-allocas".to_string());
        // A function the program defines is not exported, so a `fn write` cannot replace
        // libc's `write` for the runtime library. See the pass.
        passes.push("vx-hide-program-symbols".to_string());
        // A frame larger than a page cannot reach past the guard page of a stack.
        passes.push("vx-probe-stack".to_string());
        // Without the width of its widest vector, a function may get 512-bit code on any CPU.
        passes.push("vx-min-legal-vector-width".to_string());
        // Each relaxed atomic read becomes an acquire read, unless `-fweak-relaxed-atomics`.
        passes.push("vx-order-relaxed-reads".to_string());
    }

    format!("builtin.module({})", passes.join(","))
}

extern "C" {
    fn run_vx_opt(
        argc: std::os::raw::c_int,
        argv: *const *const std::os::raw::c_char,
        version: *const std::os::raw::c_char,
    ) -> std::os::raw::c_int;
}

pub fn apply_mlir_opt(
    mlir_src: &str,
    mlir_args: &[String],
    _main_file: &std::path::Path,
) -> Result<String, String> {
    if mlir_args.is_empty() {
        return Ok(mlir_src.to_string());
    }

    let mut temp_in = tempfile::Builder::new()
        .prefix("vx_opt_in_")
        .suffix(".mlir")
        .tempfile()
        .map_err(|e| e.to_string())?;

    let temp_out = tempfile::Builder::new()
        .prefix("vx_opt_out_")
        .suffix(".mlir")
        .tempfile()
        .map_err(|e| e.to_string())?;

    std::io::Write::write_all(temp_in.as_file_mut(), mlir_src.as_bytes())
        .map_err(|e| e.to_string())?;

    let mut args = vec![
        "vx-opt".to_string(),
        temp_in.path().to_string_lossy().into_owned(),
        "-o".to_string(),
        temp_out.path().to_string_lossy().into_owned(),
    ];
    args.extend_from_slice(mlir_args);

    let c_args: Vec<std::ffi::CString> = args
        .into_iter()
        .map(|a| std::ffi::CString::new(a).unwrap())
        .collect();
    let c_ptrs: Vec<*const std::os::raw::c_char> = c_args.iter().map(|a| a.as_ptr()).collect();

    let version = std::ffi::CString::new(VERSION).unwrap();
    let status = unsafe {
        run_vx_opt(
            c_ptrs.len() as std::os::raw::c_int,
            c_ptrs.as_ptr(),
            version.as_ptr(),
        )
    };

    if status != 0 {
        return Err("vx-opt failed. Check stderr for details.".to_string());
    }

    let out_str = std::fs::read_to_string(temp_out.path()).unwrap_or_default();
    Ok(out_str)
}

/// Print what the program wrote, each of its streams on the matching one of ours.
///
/// The two used to be concatenated and printed together on stdout, which put a diagnostic the
/// program sent to stderr after everything it sent to stdout. Anything reading the last line of
/// `vxc --run` then got the diagnostic rather than the program's answer -- the failure two
/// `remote_client_test` cases hit on a Linux box whose CUDA backend finds no device and says so.
fn print_program_output(out: &crate::jit::ProgramOutput) {
    if !out.stdout.is_empty() {
        println!("{}", out.stdout);
    }
    if !out.stderr.is_empty() {
        eprint!("{}", out.stderr);
    }
}

/// Run `mlir-translate --mlir-to-llvmir` over LLVM-dialect MLIR to get real `.ll`.
///
/// No caller reaches this from the CLI now: it was only ever invoked when `--target`
/// named a backend, and that flag is gone (#342). Kept because translating to `.ll`
/// is a thing the compiler should be able to do -- it wants to be its own action
/// rather than a side effect of naming a target.
pub fn translate_to_llvm_ir(
    mlir_src: &str,
    _main_file: &std::path::Path,
) -> Result<String, String> {
    use std::io::Write;
    let mut child = std::process::Command::new("mlir-translate")
        .arg("--mlir-to-llvmir")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn mlir-translate: {}", e))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(mlir_src.as_bytes())
            .map_err(|e| e.to_string())?;
    }

    let output = child.wait_with_output().map_err(|e| e.to_string())?;

    if !output.status.success() {
        return Err(format!(
            "mlir-translate failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

#[cfg(test)]
mod flat_codegen_tests {
    use super::*;

    fn ctx() -> melior::Context {
        let registry = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&registry);
        let context = melior::Context::new();
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        melior::utility::register_all_llvm_translations(&context);
        codegen::register_vx_dialect(&context);
        context
    }

    fn parse(src: &str) -> crate::syntax::Program {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut p = parser.parse().expect("parse");
        p.module_path = "crate::t".into();
        p
    }

    /// The functions a source program writes only in their own frame. The driver freezes this set
    /// once in `run_semantic_analysis`; a test that calls `build_flat_module` has only source, so
    /// it builds the same set the same way.
    fn spawn_pure_of_source(
        program: &crate::syntax::Program,
    ) -> std::collections::HashMap<crate::symbol::Symbol, Option<crate::symbol::Symbol>> {
        GlobalAstEnv::build(std::slice::from_ref(program)).spawn_pure
    }

    /// `--flat-codegen` produces a module for an in-subset program (scalar arithmetic, a scalar helper
    /// call, an extern call) and declines for one outside it, so the driver falls back to the AST path
    /// — never a wrong result (#201).
    #[test]
    fn flat_module_built_for_in_subset_declined_otherwise() {
        let context = ctx();
        let empty = std::collections::HashMap::new();

        // In subset: scalar arithmetic + a scalar helper call (both functions emit; the call resolves).
        let prog = parse(
            "fn add(a: i32, b: i32) -> i32 { return a + b; }\n\
             fn main() -> i32 { return add(3, 4) * 5; }",
        );
        assert!(CompilerDriver::build_flat_module(
            &context,
            &prog,
            &empty,
            &[],
            false,
            false,
            false,
            &spawn_pure_of_source(&prog),
        )
        .expect("no compiler error")
        .is_ok());

        // In subset: a libm extern call (declared `func.func private`, linked by the JIT).
        let ext = parse(
            "extern { safe fn sqrtf(x: f32) -> f32; }\n\
             fn main() -> i32 { print(sqrtf(16.0)); return 0; }",
        );
        assert!(CompilerDriver::build_flat_module(
            &context,
            &ext,
            &empty,
            &[],
            false,
            false,
            false,
            &spawn_pure_of_source(&ext),
        )
        .expect("no compiler error")
        .is_ok());

        // In subset: structs (including a struct return) now build through the flat path -- the flat
        // build runs a registry-backed type-check to annotate `StructInit` GIDs (#215).
        let strukt = parse(
            "struct P { x: i32, y: i32 }\n\
             fn mk() -> P { return P { x: 1, y: 2 }; }\n\
             fn main() -> i32 { let p = mk(); return p.x + p.y; }",
        );
        assert!(CompilerDriver::build_flat_module(
            &context,
            &strukt,
            &empty,
            &[],
            false,
            false,
            false,
            &spawn_pure_of_source(&strukt),
        )
        .expect("no compiler error")
        .is_ok());

        // Outside the subset: a bare call to an *undefined* Vx function has no body to lower -> the
        // whole program declines -> AST fallback (never a wrong result).
        let unknown = parse("fn main() -> i32 { return mystery(1); }");
        assert!(matches!(
            CompilerDriver::build_flat_module(
                &context,
                &unknown,
                &empty,
                &[],
                false,
                false,
                false,
                &spawn_pure_of_source(&unknown),
            )
            .expect("no compiler error"),
            Err(NoFlatModule::Declined)
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each `-f` feature takes the last of its own two spellings. Giving another feature after
    /// it does not turn it off.
    #[test]
    fn each_feature_takes_the_last_of_its_own_flags() {
        let parse = |args: &[&str]| {
            let mut all = vec!["vxc", "a.vx"];
            all.extend_from_slice(args);
            DriverOptions::try_parse_from(all).expect("the flags parse")
        };
        let o = parse(&["-fweak-relaxed-atomics", "-fauto-schedule-levels"]);
        assert!(o.weak_relaxed_atomics() && o.auto_schedule_levels());
        let o = parse(&["-fweak-relaxed-atomics", "-fno-weak-relaxed-atomics"]);
        assert!(!o.weak_relaxed_atomics());
        let o = parse(&[
            "-fno-auto-schedule-levels",
            "-fauto-schedule-levels",
            "-fno-weak-relaxed-atomics",
        ]);
        assert!(o.auto_schedule_levels() && !o.weak_relaxed_atomics());
        assert!(!parse(&[]).weak_relaxed_atomics());
        let o = parse(&["-fbounds-checks", "-fno-weak-relaxed-atomics"]);
        assert!(o.bounds_checks());
        assert!(!parse(&["-fbounds-checks", "-fno-bounds-checks"]).bounds_checks());
        assert!(parse(&["-fno-bounds-checks", "-fbounds-checks"]).bounds_checks());
        assert!(parse(&[]).bounds_checks());
    }

    /// Two modules can declare a host topology at once -- `--machine fleet/h100.vx --host default`
    /// gives exactly that -- so which one answers must not depend on the order the caller happened
    /// to collect them in. One caller walks a `HashMap`, so that order is not even stable between
    /// two runs of the same command.
    #[test]
    fn the_host_arch_does_not_depend_on_the_order_the_modules_arrive_in() {
        let native = CompilerDriver::native_host_program();
        let mut machine = native.clone();
        machine.module_path = crate::symbol::Symbol::from("fleet::h100");
        machine.topologies[0].descriptor.arch = Some(crate::symbol::Symbol::from("declared-arch"));

        let forwards = CompilerDriver::host_decl_of([&machine, &native].into_iter());
        let backwards = CompilerDriver::host_decl_of([&native, &machine].into_iter());
        assert_eq!(
            forwards, backwards,
            "the order the modules arrived in changed the host architecture"
        );
        assert_eq!(
            forwards.as_ref().map(|d| d.arch.as_str()),
            Some("declared-arch"),
            "a declared host lost to the one --host default synthesises"
        );
    }

    fn driver_for(args: &[&str]) -> CompilerDriver {
        CompilerDriver::new(DriverOptions::parse_from(args))
    }

    /// Text the frontend claimed to emit but that MLIR cannot parse is an emitter bug, not a
    /// construct outside the subset. A debug build says so where the corpus and the fallback both
    /// are, rather than leaving it for whoever consumes the artifact.
    ///
    /// The other half of the contract -- a release build falling back instead of failing -- is the
    /// test below, which only runs under `cargo test --release`, because a `debug_assert` cannot
    /// be observed both ways in one build.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "does not parse")]
    fn unparseable_frontend_mlir_is_loud_in_a_debug_build() {
        let driver = driver_for(&["vxc", "--emit-mlir", "prog.vx"]);
        let _ = driver.emit_from_mlir_text(
            "this is not MLIR",
            None,
            "prog.vx",
            std::path::Path::new("prog.vx"),
            &[],
        );
    }

    /// A release build falls back to the sequential driver, which still compiles the program. It
    /// used to return an error, so `-j` failed a compile that succeeds without the flag.
    #[cfg(not(debug_assertions))]
    #[test]
    fn unparseable_frontend_mlir_falls_back_in_a_release_build() {
        let driver = driver_for(&["vxc", "--emit-mlir", "prog.vx"]);
        let declined = driver.emit_from_mlir_text(
            "this is not MLIR",
            None,
            "prog.vx",
            std::path::Path::new("prog.vx"),
            &[],
        );
        assert_eq!(
            declined,
            Ok(None),
            "unparseable MLIR did not hand the compile back to the sequential driver"
        );
    }

    /// `run-jit` (the default) never writes `-o`. Refusing it beats silently
    /// ignoring the flag.
    #[test]
    fn run_jit_refuses_minus_o() {
        // Use a path the message cannot contain by chance ("out" sits inside "without").
        let driver = driver_for(&["vxc", "prog.vx", "-o", "not_written.bin"]);
        let err = driver.execute().expect_err("run-jit must refuse -o");
        assert!(
            err.contains("has no effect with run-jit"),
            "unexpected error: {err}"
        );
        assert!(
            err.contains("not_written.bin"),
            "error should name the path: {err}"
        );
        // A reader who wanted a program learns which action writes one.
        assert!(
            err.contains("--action emit-exe"),
            "error should name the action that writes a program: {err}"
        );
    }

    /// With several inputs, `-o` must still be refused before each unit runs.
    #[test]
    fn run_jit_refuses_minus_o_with_two_inputs() {
        let driver = driver_for(&["vxc", "one.vx", "two.vx", "-o", "not_written.bin"]);
        let err = driver
            .execute()
            .expect_err("run-jit must refuse -o with two inputs");
        assert!(
            err.contains("has no effect with run-jit"),
            "unexpected error: {err}"
        );
        assert!(
            err.contains("not_written.bin"),
            "error should name the path: {err}"
        );
    }
}
