//===- intern_mode.rs - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// How a generic instantiation gets its identity, plus the two measurement hooks the parallel
// frontend needs to be studied at all: per-phase timing (#297) and a gate on the pipeline's
// progress chatter (#306).
//
// Everything here is lock-free by construction. The frontend's design rule is that no lock
// primitive appears on the compilation path, and CI greps `src/` to enforce it -- so the phase
// timer is a fixed array of atomics rather than the obvious lock-guarded vector, and the quiet
// gate is a tri-state atomic rather than a one-shot lazy cell. A measurement hook that violated the
// property it exists to measure would be self-defeating.
//
// (The lint greps text, not code, so it also matches prose -- see #272. Naming those primitives in
// a comment here would fail CI, which is why this paragraph describes them instead.)
//
//===----------------------------------------------------------------------===//

// WHY THIS FILE HOLDS ATOMICS AND NO OTHER DOES.
//
// The compiler bans process-global atomics for the same reason it bans locks: a compilation must
// be isolated, and a static a worker can write is shared mutable state either way. CI enforces it.
//
// QUIET and PHASE_NANOS are EVAL-ONLY measurement scaffolding -- whether phase logging is on, and
// where the wall time went. Nothing reads them to decide what to emit, so neither can make one
// compilation's output depend on another's.
//
// MODE IS NOT, and an earlier version of this note claimed it was. It is set from `vxc`'s own
// `--intern-mode` flag in driver.rs, not only from the benchmarks, and `mint_deferred_generic`
// reads it from inside the parallel type-check to choose how a generic GID is minted. The two
// strategies are built to converge on the same GIDs, so it changes the path and not the result --
// but that is a property being relied on, not an absence of influence, and a process global read
// by every worker is what 2.7 exists to forbid. Its home is the frozen `GlobalSession`, and
// `mint_generic_in_mode` already takes the strategy as a parameter for exactly that reason; only
// the wrapper still reaches for the global. Tracked on Vx#381.
//
// The exempt lines are marked individually with `vx-lint: allow-atomic` rather than the file being
// excluded, so a new one has to justify itself in the diff.

use crate::gid::TypeId;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering}; // vx-lint: allow-atomic (eval-only, see below)

/// How a generic instantiation's identity is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InternMode {
    /// The default: mint a GID carrying a *local* arena index plus `LOCAL_DEFERRED_BIT`, then
    /// reconcile local arenas into the global one at a barrier (`deduplication_phase`) and rewrite
    /// the indices (`simd_patch_phase`).
    Deferred,
    /// Content-addressed: word 2 carries a digest of the argument GIDs, computed locally. Identity
    /// is final at mint time, so there is no arena entry, no deferred bit, nothing to reconcile and
    /// nothing to patch -- the barrier is *absent* rather than cheap.
    ///
    /// Opt-in (`--intern-mode=content`). Determinism becomes structural rather than earned by a
    /// canonical-order walk at a barrier, so it holds across any scheduling, partitioning, worker
    /// count, or process boundary -- which a compilation-local arena index cannot. See #307.
    Content,
}

/// Rewrite a type stream into a canonical form so two interning strategies can be compared for
/// *semantic* equality despite assigning different arena indices.
///
/// Each generic-instantiation GID's word 2 is replaced by its rank in first-appearance order
/// within the stream, and the deferred bit is cleared. Two streams are equivalent iff their
/// canonical forms are equal: same GIDs in the same order, with instantiations referring to the
/// same argument lists under a consistent renaming.
///
/// `resolve` maps an arena index to its argument list in whichever arena the mode used.
pub fn canonicalise_stream<F>(stream: &[TypeId], resolve: F) -> Vec<TypeId>
where
    F: Fn(u64) -> Option<Vec<TypeId>>,
{
    use crate::gid::{Word2, Word2Arena, Word2Scope};
    // Both modes rank into one space: `deferred` resolves an arena index to its argument list,
    // `content` has no arena and ranks the digest itself via a synthetic key. Either way the
    // equivalence classes are the same -- which positions in the stream denote the same
    // instantiation -- which is what equality of programs actually means here.
    let mut rank: HashMap<Vec<TypeId>, u64> = HashMap::new();
    let mut out = Vec::with_capacity(stream.len());
    for id in stream {
        let mut c = *id;
        // Decode through `classify_word2`, the single word-2 decoder, rather than masking the
        // words here -- a second decoder is how the two index spaces re-diverge.
        let key = match id.classify_word2() {
            Word2::Index {
                index,
                arena: Word2Arena::Generics,
                ..
            } => resolve(index),
            // A digest is already a function of the argument list, so it is its own key. Wrapped in
            // a distinctive GID rather than used raw so it cannot alias a real argument vector.
            Word2::GenericDigest(d) => Some(vec![TypeId::new(u64::MAX, d, 0, 0)]),
            _ => None,
        };
        if let Some(k) = key {
            let next = rank.len() as u64;
            let r = *rank.entry(k).or_insert(next);
            // Rewrite to the canonical rank, always as a `Global` index: the deferred bit and the
            // digest-vs-index choice record *how* identity was assigned, not what the program
            // means, so neither may participate in an equivalence comparison.
            c.set_arena_index(r, Word2Arena::Generics, Word2Scope::Global);
        }
        out.push(c);
    }
    out
}

// ---- Progress chatter (#306) ------------------------------------------------------------------

/// Tri-state rather than a one-shot lazy cell: 0 = not yet read, 1 = quiet, 2 = loud. A benign
/// race on the first read just re-reads the environment and stores the same answer.
/// `quiet_during_compile` is the only writer whose value does not come from the environment, and
/// it puts back what it found.
static QUIET: AtomicU8 = AtomicU8::new(0); // vx-lint: allow-atomic (eval-only log gate)

/// Suppress the pipeline's progress output, via `VX_PIPELINE_QUIET=1`.
///
/// `parse_phase` opens its per-module closure with a `println!`, *inside* a rayon parallel-for.
/// `println!` takes the global stdout mutex, so every worker serialises on it once per module. For
/// a measurement that is fatal twice over: it puts a lock in the middle of the region whose scaling
/// is being measured, and a lock profile then reports contention on stdout rather than on anything
/// in the compiler. At a 512-module corpus it is 512 lock acquisitions per run.
pub fn quiet() -> bool {
    match QUIET.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let q = std::env::var("VX_PIPELINE_QUIET").is_ok_and(|v| v != "0");
            QUIET.store(if q { 1 } else { 2 }, Ordering::Relaxed);
            q
        }
    }
}

/// Set the gate for one compile, putting back what it was when the guard drops.
///
/// `vxc -j` runs the pipeline as a compiler, where progress chatter on stdout would land in the
/// middle of the MLIR it prints. The restore is what keeps that decision inside the compile that
/// made it. A plain store would leave the gate set for every later compile in the same process,
/// so a `-j` compile would silence a compile after it that asked for chatter.
///
/// This holds for compiles that run one at a time, which is how the driver runs them. Two
/// compiles at once in one process still share the one static, and the first to finish would put
/// back a value the other is still relying on.
#[must_use = "the gate is restored as soon as the guard drops"]
pub fn quiet_during_compile(quiet: bool) -> QuietGuard {
    QuietGuard(QUIET.swap(if quiet { 1 } else { 2 }, Ordering::Relaxed))
}

/// Restores the gate that [`quiet_during_compile`] replaced.
pub struct QuietGuard(u8);

impl Drop for QuietGuard {
    fn drop(&mut self) {
        QUIET.store(self.0, Ordering::Relaxed);
    }
}

// ---- Per-phase timing (#297) ------------------------------------------------------------------

/// The pipeline's phases, in the order they run. Fixed at compile time so the timer can be a plain
/// array of atomics indexed by position -- no map, no allocation, no lock.
/// `codegen` is split into the lowering of every body, its serial prologue and its parallel emit,
/// because a phase that is 59% of a compile deserves to be attributed at finer grain than
/// "codegen". The prologue builds the emit context from the frozen registry and then walks every
/// function's signature -- work proportional to the whole program, on the critical path, inside
/// what the phase table otherwise presents as a parallel-for. `codegen:lower` is where every
/// function body becomes flat HIR; it used to sit inside `type_check`, fused with the check that
/// produced it, and moved here when bodies started being lowered against the epoch-2 registry that
/// knows the monomorphs (Vx#578). Their costs are included in `codegen`, so the four do not sum
/// independently.
/// The three sub-phases of `codegen`, named once and shared with the sites that instrument them.
/// `record` drops a name it does not recognise, so a literal spelled with one space too few at an
/// instrumentation site reports 0.0 for the phase and attributes its time to nothing, silently.
/// These make that a compile error instead.
pub const CODEGEN_LOWER: &str = "  codegen:lower";
pub const CODEGEN_SETUP: &str = "  codegen:setup";
pub const CODEGEN_EMIT: &str = "  codegen:emit";

pub const PHASES: [&str; 22] = [
    "parse",
    "macro_expand",
    "name_resolution",
    "registry_freeze",
    "sig_clone",
    "env_build",
    "return_prov",
    "comptime_bodies",
    "decl_check",
    "type_check",
    "dedup_barrier",
    "stream_extract",
    "simd_patch",
    "codegen",
    CODEGEN_LOWER,
    CODEGEN_SETUP,
    CODEGEN_EMIT,
    "teardown",
    // The driver's backend, once the frontend has produced MLIR text: parsing that text back
    // into a module, verifying it, running the pass pipeline, and printing. Recorded by `vxc`
    // alone, so a `-j` ladder shows what the frontend's speed-up is worth in a whole compile.
    "mlir_parse",
    "mlir_verify",
    "mlir_passes",
    "mlir_print",
];

// Accumulated FROM inside the parallel regions being timed, so there is no per-worker place to
// put it; the alternative is per-worker counters merged at the barrier.
static PHASE_NANOS: [AtomicU64; PHASES.len()] = [const { AtomicU64::new(0) }; PHASES.len()]; // vx-lint: allow-atomic

// The process's peak resident memory, in bytes, when each phase last ended. 0 for a phase that
// did not run.
static PHASE_PEAK_BYTES: [AtomicU64; PHASES.len()] = [const { AtomicU64::new(0) }; PHASES.len()]; // vx-lint: allow-atomic

/// The most resident memory this process used so far, in bytes. The OS keeps this value, and it
/// never goes down.
pub fn peak_resident_bytes() -> u64 {
    // SAFETY: `rusage` holds only integers, so all zeros is a valid value. `getrusage` only
    // writes the struct it is given.
    let (status, usage) = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        (libc::getrusage(libc::RUSAGE_SELF, &mut usage), usage)
    };
    assert_eq!(status, 0, "getrusage failed");
    let max_rss = usage.ru_maxrss as u64;
    // macOS gives `ru_maxrss` in bytes. Linux gives it in kilobytes.
    if cfg!(target_os = "macos") {
        max_rss
    } else {
        max_rss * 1024
    }
}

fn phase_index(name: &str) -> Option<usize> {
    PHASES.iter().position(|p| *p == name)
}

/// Time `f`, accumulating it under `name`.
///
/// Phases inside the parallel region record wall time for the whole region, not per-thread CPU
/// time: the question these numbers answer is how much of the *critical path* each phase owns.
/// An unknown name is timed into nothing rather than panicking -- a typo in an instrumentation
/// call should not take down a compile.
pub fn timed<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    let t = std::time::Instant::now();
    let out = f();
    record(name, t.elapsed());
    out
}

/// Accumulate an already-measured duration under `name`, for a region that does not fit a closure
/// — a stretch between two points inside a function whose value is produced later.
pub fn record(name: &str, elapsed: std::time::Duration) {
    if let Some(i) = phase_index(name) {
        PHASE_NANOS[i].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        PHASE_PEAK_BYTES[i].fetch_max(peak_resident_bytes(), Ordering::Relaxed);
    }
}

/// Drain the time and the peak memory of each phase, in pipeline order, and reset both.
fn drain_phases() -> Vec<(&'static str, std::time::Duration, u64)> {
    PHASES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let nanos = PHASE_NANOS[i].swap(0, Ordering::Relaxed);
            let peak = PHASE_PEAK_BYTES[i].swap(0, Ordering::Relaxed);
            (*name, std::time::Duration::from_nanos(nanos), peak)
        })
        .collect()
}

/// Drain the accumulated per-phase times, in pipeline order. Resets the counters, so successive
/// calls report successive runs -- which is what a repetition-based harness wants.
pub fn take_phases() -> Vec<(&'static str, std::time::Duration)> {
    drain_phases()
        .into_iter()
        .map(|(name, time, _)| (name, time))
        .collect()
}

/// One machine-readable line per phase: `phase,<name>,<milliseconds>,<peak MiB>`, so a harness
/// can parse a run without scraping the human report.
///
/// The peak is the process's peak resident memory when the phase ended.
/// It never decreases between unindented phases, so the phase where it increases is the phase that raised it.
/// A sub-phase, such as `codegen:lower`, ends before `codegen` ends, but its row comes after the `codegen` row.
/// A sub-phase can therefore report a lower peak than `codegen`.
///
/// Its caller writes these to stderr, keeping stdout for the MLIR a compile prints.
pub fn phases_csv() -> String {
    drain_phases()
        .into_iter()
        .map(|(n, d, peak)| {
            format!(
                "phase,{n},{:.4},{:.1}\n",
                d.as_secs_f64() * 1e3,
                peak as f64 / (1024.0 * 1024.0)
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `timed` passes the closure's value through, and only names in [`PHASES`] are recorded --
    /// a typo in an instrumentation call must not panic a compile, but it must also not be
    /// silently attributed to the wrong phase.
    ///
    /// Deliberately asserts nothing about the accumulated counters: they are process-global, and
    /// `cargo test` runs tests in parallel, so any assertion on their value races every other test
    /// that compiles anything.
    #[test]
    fn timed_passes_values_through_and_only_knows_declared_phases() {
        assert_eq!(timed("parse", || 41 + 1), 42);
        assert_eq!(timed("not_a_phase", || "ok"), "ok");
        assert_eq!(phase_index("type_check"), Some(9));
        assert_eq!(phase_index("not_a_phase"), None);
        // Every name the pipeline instruments must be declared, or its time vanishes.
        assert_eq!(PHASES.len(), 22);
        // The sub-phase constants are the names their instrumentation sites pass, so a lookup
        // that misses here is a row that would have read 0.0 in every report.
        for name in [CODEGEN_LOWER, CODEGEN_SETUP, CODEGEN_EMIT] {
            assert!(
                phase_index(name).is_some(),
                "{name} is not a declared phase"
            );
        }
    }

    /// `ru_maxrss` is in bytes on macOS and in kilobytes on Linux. A wrong unit is off by 1024
    /// and lands outside these bounds on either system.
    #[test]
    fn peak_resident_bytes_is_in_bytes() {
        const BUFFER: usize = 256 << 20;
        // Writing every byte makes the OS map the whole buffer, so it counts as resident.
        let buffer = std::hint::black_box(vec![1u8; BUFFER]);
        let peak = peak_resident_bytes();
        drop(buffer);
        assert!(
            peak >= BUFFER as u64,
            "peak {peak} is below the 256 MiB buffer"
        );
        assert!(peak < 64 << 30, "peak {peak} is above 64 GiB");
    }

    /// Every phase name the compiler hands to `timed` has to be declared here, or `record` drops
    /// it: the phase's wall clock then lands in the report's `unaccounted` remainder rather than
    /// under a name, and nothing says so.
    ///
    /// Checked against the source rather than against a list kept by hand, because a list kept by
    /// hand is the thing that was already wrong. `comptime_bodies` was instrumented one line above
    /// phases that were declared, and went unreported for exactly as long as nobody compared the
    /// two by eye.
    #[test]
    fn every_phase_the_compiler_times_is_declared() {
        let mut missing: Vec<(&str, &str)> = Vec::new();
        for (file, src) in [
            ("pipeline.rs", include_str!("pipeline.rs")),
            ("driver.rs", include_str!("driver.rs")),
        ] {
            for (at, marker) in src.match_indices("timed(\"") {
                let rest = &src[at + marker.len()..];
                let name = rest.split('"').next().unwrap_or("");
                if phase_index(name).is_none() {
                    missing.push((file, name));
                }
            }
        }
        assert!(
            missing.is_empty(),
            "these phases are timed but not declared in PHASES, so their time is dropped: {missing:?}"
        );
    }

    /// The gate a compile sets must not outlive it, or a `-j` compile silences a later compile in
    /// the same process that asked for chatter.
    ///
    /// Reads the gate first so the tri-state is already resolved, then flips it to whatever it is
    /// not. That way the test asserts the guard's own behaviour and never depends on whether
    /// `VX_PIPELINE_QUIET` is set in the environment running it.
    #[test]
    fn the_quiet_gate_goes_back_when_the_compile_ends() {
        let before = quiet();
        {
            let _gate = quiet_during_compile(!before);
            assert_eq!(quiet(), !before, "the guard did not set the gate");
        }
        assert_eq!(quiet(), before, "the guard did not put the gate back");
    }
}
