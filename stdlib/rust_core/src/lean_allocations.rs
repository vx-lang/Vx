//===- lean_allocations.rs - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A count of the blocks that `Shared` of the Lean frontend allocates and frees
// (`frontends/lean/runtime/lean_trusted/shared.vx`). Vx has no global variables, so the counts
// live here. The tests of vxlc read them to check that a function reuses its cells, and frees
// each cell when Lean does.
//
// The counts start only after `vx_lean_start_counting`. Before that, a count reads one flag that
// no task writes. So a program that does not count does not make the cores share a written
// cache line at each cell.
//
//===----------------------------------------------------------------------===//

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static FREES: AtomicU64 = AtomicU64::new(0);

/// Starts the counts. Call it before the program allocates its first block, or a block freed
/// later makes the count of freed blocks larger than the count of allocated blocks.
#[no_mangle]
pub extern "C" fn vx_lean_start_counting() {
    COUNTING.store(true, Ordering::Relaxed);
}

/// Adds 1 to the count of allocated blocks, when the counts started. `Relaxed` is enough: the
/// counts order no other memory.
#[no_mangle]
pub extern "C" fn vx_lean_count_allocation() {
    if COUNTING.load(Ordering::Relaxed) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// The number of blocks allocated since the program started.
#[no_mangle]
pub extern "C" fn vx_lean_allocation_count() -> u64 {
    ALLOCATIONS.load(Ordering::Relaxed)
}

/// Adds 1 to the count of freed blocks, when the counts started.
#[no_mangle]
pub extern "C" fn vx_lean_count_free() {
    if COUNTING.load(Ordering::Relaxed) {
        FREES.fetch_add(1, Ordering::Relaxed);
    }
}

/// The number of blocks freed since the program started.
#[no_mangle]
pub extern "C" fn vx_lean_free_count() -> u64 {
    FREES.load(Ordering::Relaxed)
}
