//===- lean_allocations.rs - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A count of the blocks that `Shared` of the Lean frontend allocates
// (`frontends/lean/runtime/lean_trusted/shared.vx`). Vx has no global variables, so the count
// lives here. The tests of vxlc read it to check that a function reuses its cells.
//
//===----------------------------------------------------------------------===//

use std::sync::atomic::{AtomicU64, Ordering};

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

/// Adds 1 to the count. `Relaxed` is enough: the count orders no other memory.
#[no_mangle]
pub extern "C" fn vx_lean_count_allocation() {
    ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
}

/// The number of blocks allocated since the program started.
#[no_mangle]
pub extern "C" fn vx_lean_allocation_count() -> u64 {
    ALLOCATIONS.load(Ordering::Relaxed)
}
