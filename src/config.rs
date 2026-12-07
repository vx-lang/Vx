//===- config.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Settings that describe *how* a compile runs, as opposed to what it compiles.
//
// This module has no imports on purpose. Both the orchestrator and the backend need to agree on
// these, so anything that lives here must be reachable from either without one of them having to
// depend on the other.
//
//===----------------------------------------------------------------------===//

/// How a compile iterates: with rayon, or without it at all.
///
/// [`Schedule::Sequential`] is **not** "rayon with one thread". It takes rayon off the path
/// entirely — plain `iter()` where the parallel form uses `par_iter()` — because otherwise the
/// ladder's 1-thread column is both the baseline *and* a rayon run, so whatever the parallel
/// machinery costs is charged to both sides and cancels out of every ratio. A speedup measured that
/// way answers "does more threads help this design", never "is this design faster than not doing it
/// at all", and only the second is a claim about compilers.
///
/// Everything else is identical: same phases, same order, same per-item work, same output. The only
/// difference is the iterator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Schedule {
    Parallel,
    Sequential,
}

impl Schedule {
    pub fn is_seq(self) -> bool {
        self == Schedule::Sequential
    }
}

/// The stack size of each thread that runs a compile: the thread that `vxc` starts in `main`, each
/// worker of `-j`, and each worker of rayon's global pool in `vxc`. A walk of the syntax tree calls itself once for each level of the tree. In a
/// debug build, a compile used about 280 KB of stack for each level of nested parentheses. The 8 MB
/// main thread of macOS overflowed at 29 levels, and a 2 MB rayon worker at fewer. With 256 MB, a
/// debug build compiles 949 levels. A thread takes memory only for the stack pages that it uses.
pub const COMPILER_STACK_SIZE: usize = 256 * 1024 * 1024;

/// A rayon pool of `threads` workers, each with a stack of [`COMPILER_STACK_SIZE`].
pub fn compiler_thread_pool(
    threads: usize,
) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(COMPILER_STACK_SIZE)
        .build()
}
