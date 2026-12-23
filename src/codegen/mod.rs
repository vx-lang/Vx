pub mod element_op;
pub mod flat;
pub mod generator;
pub mod lower;
pub use generator::*;
pub use lower::*;

//===- melior_codegen.rs - Vx Compiler -------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the primary MLIR lowering pipeline using the Melior crate.
// It translates the type-checked Vx Abstract Syntax Tree into specific MLIR dialects
// (such as arith, scf, func, and linalg), performing the heavy lifting required
// for optimization and hardware targeting.
//
//===----------------------------------------------------------------------===//
use std::collections::HashMap;

use melior::{
    dialect::DialectRegistry,
    ir::{Block, BlockLike, Location, Module, Region, RegionLike, Type, Value, ValueLike},
    Context,
};

use crate::syntax::*;

/// The name of the Enzyme wrapper a differentiated call goes through.
///
/// Enzyme recognizes the call by this name, so both backends have to spell it the same way:
/// `__enzyme_fwddiff_jvp_f` for forward mode, `__enzyme_autodiff_grad_f` for reverse.
/// The largest tensor that goes on the stack, in bytes. A larger one goes on the heap. It is the
/// limit that `promoteOwnedBuffers` in `src/dialect/VxLowering.cpp` uses for a local tensor.
pub const STACK_TENSOR_BYTES: u64 = 4096;

/// What `-fbounds-checks` prints for an index outside a tensor. The pass `vx-check-tensor-indices`
/// prints the same.
pub(crate) const INDEX_OUT_OF_BOUNDS: &str =
    "index out of bounds: an index is outside the shape of the tensor";

/// What a program prints when a view that repeats elements gets where the elements of a tensor
/// must be in one block of memory. The checker refuses each case it can see (E4018).
pub(crate) const VIEW_NOT_IN_ONE_BLOCK: &str = "a view that repeats elements, such as a \
    broadcast, went where the elements of a tensor must be in one block of memory. Pass a copy, \
    made with .clone()";

/// Whether a buffer with the extents `dims`, each element `elem_bytes` bytes, is at most
/// `STACK_TENSOR_BYTES`. An extent known only when the program runs does not fit.
pub fn fits_on_the_stack(dims: &[Option<i64>], elem_bytes: u64) -> bool {
    let mut total = elem_bytes;
    for d in dims {
        let Some(n) = d.and_then(|n| u64::try_from(n).ok()) else {
            return false;
        };
        total = total.saturating_mul(n);
    }
    total <= STACK_TENSOR_BYTES
}

pub fn enzyme_wrapper_name(forward: bool, target: &str) -> String {
    if forward {
        format!("__enzyme_fwddiff_jvp_{target}")
    } else {
        format!("__enzyme_autodiff_grad_{target}")
    }
}

/// `core::libm` functions whose derivative Enzyme already knows under their C name. They read
/// a float's bits, which Enzyme cannot differentiate, so each is marked to be differentiated as
/// the C function instead.
const ENZYME_KNOWN_LIBM: &[(&str, &str)] = &[
    ("libm_sinf", "sinf"),
    ("libm_cosf", "cosf"),
    ("libm_tanf", "tanf"),
    ("libm_asinf", "asinf"),
    ("libm_acosf", "acosf"),
    ("libm_atanf", "atanf"),
    ("libm_atan2f", "atan2f"),
    ("libm_sinhf", "sinhf"),
    ("libm_coshf", "coshf"),
    ("libm_tanhf", "tanhf"),
    ("libm_asinhf", "asinhf"),
    ("libm_acoshf", "acoshf"),
    ("libm_atanhf", "atanhf"),
    ("libm_expf", "expf"),
    ("libm_exp2f", "exp2f"),
    ("libm_exp10f", "exp10f"),
    ("libm_expm1f", "expm1f"),
    ("libm_logf", "logf"),
    ("libm_log2f", "log2f"),
    ("libm_log10f", "log10f"),
    ("libm_log1pf", "log1pf"),
    ("libm_log", "log"),
    ("libm_log2", "log2"),
    ("libm_log10", "log10"),
    ("libm_log1p", "log1p"),
    ("libm_exp", "exp"),
    ("libm_exp2", "exp2"),
    ("libm_expm1", "expm1"),
    ("libm_sin", "sin"),
    ("libm_cos", "cos"),
    ("libm_tan", "tan"),
    ("libm_asin", "asin"),
    ("libm_acos", "acos"),
    ("libm_atan", "atan"),
    ("libm_atan2", "atan2"),
    ("libm_hypot", "hypot"),
    ("libm_pow", "pow"),
    ("libm_sinh", "sinh"),
    ("libm_cosh", "cosh"),
    ("libm_tanh", "tanh"),
    ("libm_asinh", "asinh"),
    ("libm_acosh", "acosh"),
    ("libm_atanh", "atanh"),
    ("libm_cbrt", "cbrt"),
    ("libm_cbrtf", "cbrtf"),
    ("libm_erff", "erff"),
    ("libm_hypotf", "hypotf"),
    ("libm_powf", "powf"),
];

/// Gives each function in `ENZYME_KNOWN_LIBM` the `enzyme_math` attribute naming its C function.
pub fn mark_libm_for_enzyme<'c>(context: &'c Context, module: &mut Module<'c>) {
    use melior::ir::attribute::{Attribute, StringAttribute};
    use melior::ir::operation::{OperationLike, OperationMutLike};
    let mut next = module.body().first_operation_mut();
    while let Some(mut op) = next {
        next = op.next_in_block_mut();
        if op.name().as_string_ref().as_str() != Ok("func.func") {
            continue;
        }
        let Some(name) = op
            .attribute("sym_name")
            .ok()
            .and_then(|a| StringAttribute::try_from(a).ok())
        else {
            continue;
        };
        let Some((_, c_name)) = ENZYME_KNOWN_LIBM.iter().find(|(n, _)| *n == name.value()) else {
            continue;
        };
        assert!(
            op.attribute("llvm.passthrough").is_err(),
            "{} already has LLVM attributes",
            name.value()
        );
        let attr = format!("[[\"enzyme_math\", \"{c_name}\"]]");
        op.set_attribute(
            "llvm.passthrough",
            Attribute::parse(context, &attr).unwrap(),
        );
    }
}

extern "C" {
    fn registerVxDialect(ctx: mlir_sys::MlirContext);
    fn registerVxPassesC();
    fn mlirEnableOptimizationRemarks(ctx: mlir_sys::MlirContext);
}

use std::sync::Once;

static INIT: Once = Once::new();

/// Registers every MLIR pass, the upstream ones and the Vx ones, once in the process. MLIR keeps
/// the passes in a global map with no lock, so two threads that register at the same time can
/// corrupt the heap. Call this, and not the MLIR registration functions.
pub fn init_codegen_globals() {
    INIT.call_once(|| {
        // register_vx_passes also registers the upstream passes. Calling
        // melior's register_all_passes too would register the pipelines twice,
        // which LLVM 24 aborts on in a debug build.
        register_vx_passes();
    });
}

pub fn register_vx_dialect(context: &Context) {
    unsafe {
        registerVxDialect(context.to_raw());
    }
}

pub fn enable_optimization_remarks(context: &Context) {
    unsafe {
        mlirEnableOptimizationRemarks(context.to_raw());
    }
}

fn register_vx_passes() {
    unsafe {
        registerVxPassesC();
    }
}

pub fn lower_to_llvm<'c>(context: &'c Context, module: &mut Module<'c>) -> Result<(), String> {
    // Register the custom `vx` dialect before loading dialects
    register_vx_dialect(context);

    // Ensure all passes (built-in and custom) are registered exactly once globally
    init_codegen_globals();
    mark_libm_for_enzyme(context, module);

    let pass_manager = melior::pass::PassManager::new(context);
    // Verify after each pass. NOTE: this only checks IR validity; it does not
    // catch the NPU dispatch ABI limitation (by-value floats), which is a
    // runtime concern. See docs/lang/abi.md and runtime/npu_dispatch.mm.
    pass_manager.enable_verifier(true);

    // Run unified pipeline. Custom Vx lowering passes run first, followed by standard lowering.
    // `vx-expand-narrow-floats` and `arith-expand` turn conversions to and from fp8, fp4 and bf16
    // into integer operations, bf16 only after `vx-to-llvm` compiles the NVIDIA GPU kernels; see
    // the note on the copy of this pipeline in src/driver.rs. `vx-expand-narrow-floats` also runs
    // first, before a pass folds a conversion of a constant with MLIR's own rounding.
    let mut pipeline =
        "builtin.module(vx-expand-narrow-floats,vx-count-callbacks,vx-libc-externs-to-llvm,vx-check-tensor-allocs,vx-check-integer-division,convert-vx-to-standard,vx-remove-unseen-drop-scopes,vx-check-tensor-sizes,vx-reorderable-reductions,vx-expand-narrow-floats,arith-expand{include-f8e8m0=true},vx-to-llvm,arith-expand{include-bf16=true},".to_string();
    // `vx-libc-externs-to-llvm` makes a program's `malloc` and `free` the `llvm.func` that
    // the task lowering and finalize-memref-to-llvm reuse, so neither declares a second one.
    // symbol-dce drops the declarations that nothing calls.
    // `vx-promote-buffers-to-stack` + `vx-normalize-stack-buffers`: a small buffer that does not escape
    // belongs on the stack rather than in a `malloc` nothing frees, and the hoist is what makes
    // the promoted allocation a frame slot instead of per-iteration stack growth (#641). What
    // stays on the heap is freed at its drop, by convert-vx-to-standard.
    // See the fuller note on the copy of this pipeline in src/driver.rs.
    pipeline.push_str("symbol-dce,");
    pipeline.push_str(crate::driver::LINALG_TO_LOOPS);
    pipeline.push_str(",func.func(lower-affine),convert-scf-to-cf,vx-expand-strided-metadata,func.func(vx-promote-buffers-to-stack),func.func(vx-normalize-stack-buffers),func.func(lower-affine),");
    pipeline.push_str(crate::driver::VECTOR_TO_LLVM);
    pipeline.push_str(",vx-check-heap-allocs,finalize-memref-to-llvm,convert-func-to-llvm,convert-index-to-llvm,convert-math-to-llvm,convert-math-to-libm,convert-func-to-llvm,vx-lower-host-asserts,convert-cf-to-llvm,convert-arith-to-llvm,convert-ub-to-llvm,reconcile-unrealized-casts,vx-c-abi,vx-lifetime-markers-on-allocas,vx-hide-program-symbols,vx-probe-stack,vx-order-relaxed-reads)");

    melior::utility::parse_pass_pipeline(pass_manager.as_operation_pass_manager(), &pipeline)
        .map_err(|e| format!("Failed to parse pass pipeline: {}", e))?;

    pass_manager
        .run(module)
        .map_err(|e| format!("Failed to lower MLIR module to LLVM: {}", e))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use melior::dialect::DialectRegistry;
    use melior::utility::register_all_dialects;

    #[test]
    fn lower_to_llvm_checks_dynamic_tensor_allocs() {
        let context = Context::new();
        let registry = DialectRegistry::new();
        register_all_dialects(&registry);
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        register_vx_dialect(&context);

        let src = r#"
module {
  func.func @make(%n: i64) -> memref<?xi64> {
    %i = arith.index_cast %n : i64 to index
    %a = memref.alloc(%i) : memref<?xi64>
    return %a : memref<?xi64>
  }
}
"#;
        let mut module = Module::parse(&context, src).expect("parse MLIR");
        lower_to_llvm(&context, &mut module).expect("lower_to_llvm");
        let ir = module.as_operation().to_string();
        assert!(
            ir.contains("tensor allocation failed: an extent is negative"),
            "missing negative-extent check in lowered IR:\n{ir}"
        );
        assert!(
            ir.contains("tensor allocation failed: the size is more than 2^63 - 1 bytes"),
            "missing overflow check in lowered IR:\n{ir}"
        );
    }

    /// The text of one `llvm.func` in `ir`, up to the next function.
    fn function_text<'a>(ir: &'a str, name: &str) -> &'a str {
        let start = ir
            .find(&format!("@{name}("))
            .unwrap_or_else(|| panic!("no function @{name} in lowered IR:\n{ir}"));
        let rest = &ir[start..];
        let end = rest[1..].find("llvm.func ").map_or(rest.len(), |i| i + 1);
        &rest[..end]
    }

    #[test]
    fn lower_to_llvm_skips_fill_loops_when_an_inner_extent_is_zero() {
        let context = Context::new();
        let registry = DialectRegistry::new();
        register_all_dialects(&registry);
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        register_vx_dialect(&context);

        let src = r#"
module {
  func.func @fill_2d(%m: memref<?x?xi64>, %v: i64) {
    linalg.fill ins(%v : i64) outs(%m : memref<?x?xi64>)
    return
  }
  func.func @fill_no_columns(%m: memref<?x0xi64>, %v: i64) {
    linalg.fill ins(%v : i64) outs(%m : memref<?x0xi64>)
    return
  }
}
"#;
        let mut module = Module::parse(&context, src).expect("parse MLIR");
        lower_to_llvm(&context, &mut module).expect("lower_to_llvm");
        let ir = module.as_operation().to_string();
        // The loops compare the counter with the bound by `slt`. Only the check
        // that the column count is above zero uses `sgt`. The select picks the
        // row count or zero as the bound of the outer loop.
        let fill_2d = function_text(&ir, "fill_2d");
        assert!(
            fill_2d.contains("llvm.icmp \"sgt\"")
                && fill_2d.contains("llvm.select")
                && fill_2d.contains("llvm.store"),
            "fill_2d does not check its column count before its loops:\n{fill_2d}"
        );
        let fill_no_columns = function_text(&ir, "fill_no_columns");
        assert!(
            !fill_no_columns.contains("llvm.store") && !fill_no_columns.contains("llvm.cond_br"),
            "fill_no_columns has loops, but its buffer has no elements:\n{fill_no_columns}"
        );
    }
}
