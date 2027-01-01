//! Printing values and strings, and aborting with a message.
//!
//! One `impl` block on the per-function emitter; the dispatch that reaches these
//! lives in `step`, next to the struct.

use super::super::*;

impl FnEmit<'_> {
    // Print a value (no result). A tensor is `memref.cast`'d to an unranked memref and passed
    // to the `printMemref*` runtime helper; a scalar goes to `vx_print_*`. These are the same
    // helpers the AST path calls; `emit_module_mlir` prepends their `private` declarations.
    pub(crate) fn op_print(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let arg = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        if let Some(memty) = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
        {
            let et = memty.elem();
            // MLIR integers carry no sign, so the tensor's own element type says whether an
            // `i8` memref holds `u8`s.
            let unsigned = self
                .types
                .get(ins.type_idx.0 as usize)
                .and_then(|gid| self.ctx.tensors.get(gid))
                .is_some_and(|(elem, _)| {
                    matches!(
                        elem,
                        ElementType::U8
                            | ElementType::U16
                            | ElementType::U32
                            | ElementType::U64
                            | ElementType::U128
                            | ElementType::U256
                    )
                });
            let helper = match (et, unsigned) {
                (ScalarTy::F32, _) => "printMemrefF32",
                (ScalarTy::F64, _) => "printMemrefF64",
                (ScalarTy::Int(32), true) => "printMemrefU32",
                (ScalarTy::Int(64), true) => "printMemrefU64",
                (ScalarTy::Int(128), true) => "printMemrefU128",
                (ScalarTy::Int(256), true) => "printMemrefU256",
                (ScalarTy::Int(32), false) => "printMemrefI32",
                (ScalarTy::Int(64), false) => "printMemrefI64",
                (ScalarTy::Int(128), false) => "printMemrefI128",
                (ScalarTy::Int(256), false) => "printMemrefI256",
                (ScalarTy::BF16, _) => "printMemrefBF16",
                (ScalarTy::Int(8), true) => "printMemrefU8",
                (ScalarTy::Int(16), true) => "printMemrefU16",
                (ScalarTy::Int(8), false) => "printMemrefI8",
                (ScalarTy::Int(16), false) => "printMemrefI16",
                _ => return Err(crate::emitter_gap!()),
            };
            let c = format!("%pc{idx}");
            self.body += &format!("  {c} = memref.cast {arg} : {memty} to memref<*x{et}>\n");
            self.body += &format!("  func.call @{helper}({c}) : (memref<*x{et}>) -> ()\n");
        } else if let Some(e) = self.elem_at(ins.operand1.0) {
            let et = ScalarTy::of(&e).ok_or(crate::emitter_gap!())?;
            if ins.imm > 0 {
                // `{:.N}`: the runtime prints the float with `imm - 1` decimals. An `f32` widens
                // to `f64` with no change of value, so one helper prints both.
                let wide = match et {
                    ScalarTy::F64 => arg,
                    ScalarTy::F32 => {
                        let w = format!("%pw{idx}");
                        self.body += &format!("  {w} = arith.extf {arg} : f32 to f64\n");
                        w
                    }
                    _ => return Err(crate::emitter_gap!()),
                };
                let d = format!("%pd{idx}");
                self.body += &format!("  {d} = arith.constant {} : i32\n", ins.imm - 1);
                self.body += &format!(
                    "  %v{idx} = func.call @vx_print_f64_fixed({wide}, {d}) : (f64, i32) -> i32\n"
                );
                return Ok(());
            }
            // Each unsigned width has a helper of its own, so the element type alone decides
            // which one, and nothing has to reason about where a value still fits.
            let unsigned_helper = match e {
                ElementType::U8 => Some("vx_print_u8"),
                ElementType::U16 => Some("vx_print_u16"),
                ElementType::U32 => Some("vx_print_u32"),
                ElementType::U64 => Some("vx_print_u64"),
                ElementType::U128 => Some("vx_print_u128"),
                ElementType::U256 => Some("vx_print_u256"),
                _ => None,
            };
            // The narrow *signed* scalars have none, so they widen to one that does -- the same
            // widening the AST path applies, so a program prints the same text either way.
            let (arg, et) = match et {
                // A `bool` goes to `vx_print_bool` as an `i32`, the width C passes reliably.
                ScalarTy::Int(1) => {
                    let w = format!("%pw{idx}");
                    self.body += &format!("  {w} = arith.extui {arg} : i1 to i32\n");
                    let n = format!("%v{idx}");
                    self.body += &format!("  {n} = func.call @vx_print_bool({w}) : (i32) -> i32\n");
                    return Ok(());
                }
                ScalarTy::F4E2M1FN
                | ScalarTy::F8E4M3FN
                | ScalarTy::F8E5M2
                | ScalarTy::F8E8M0FNU
                | ScalarTy::F16
                | ScalarTy::BF16 => {
                    let w = format!("%pw{idx}");
                    self.body += &format!("  {w} = arith.extf {arg} : {et} to f32\n");
                    (w, ScalarTy::F32)
                }
                ScalarTy::Int(8 | 16) if unsigned_helper.is_none() => {
                    let w = format!("%pw{idx}");
                    self.body += &format!("  {w} = arith.extsi {arg} : {et} to i32\n");
                    (w, ScalarTy::Int(32))
                }
                _ => (arg, et),
            };
            let helper = match unsigned_helper {
                Some(h) => h,
                None => match et {
                    ScalarTy::F32 => "vx_print_f32",
                    ScalarTy::F64 => "vx_print_f64",
                    ScalarTy::Int(32) => "vx_print_i32",
                    ScalarTy::Int(64) => "vx_print_i64",
                    ScalarTy::Int(128) => "vx_print_i128",
                    ScalarTy::Int(256) => "vx_print_i256",
                    _ => {
                        return Err(Decline::TypeNotModelled {
                            what: "a print of an element type with no helper",
                        })
                    }
                },
            };
            let n = format!("%v{idx}");
            if let ScalarTy::Int(bits @ (128 | 256)) = et {
                // The helper takes the value as 64-bit parts, lowest first, each an `i64`.
                let parts: Vec<String> = (0..bits / 64)
                    .map(|k| {
                        let part = format!("%ppart{idx}_{k}");
                        let shifted = format!("%pshift{idx}_{k}");
                        self.body +=
                            &format!("  {shifted}_by = arith.constant {} : {et}\n", 64 * k);
                        self.body +=
                            &format!("  {shifted} = arith.shrui {arg}, {shifted}_by : {et}\n");
                        self.body += &format!("  {part} = arith.trunci {shifted} : {et} to i64\n");
                        part
                    })
                    .collect();
                let types = vec!["i64"; parts.len()].join(", ");
                self.body += &format!(
                    "  {n} = func.call @{helper}({}) : ({types}) -> i32\n",
                    parts.join(", ")
                );
                return Ok(());
            }
            self.body += &format!("  {n} = func.call @{helper}({arg}) : ({et}) -> i32\n");
        } else if self
            .ptr_of
            .get(ins.operand1.0 as usize)
            .copied()
            .unwrap_or(false)
        {
            // A pointer value is a C string: the `vx_print_str` helper, as for a literal.
            let n = format!("%v{idx}");
            self.body += &format!("  {n} = func.call @vx_print_str({arg}) : (!llvm.ptr) -> i32\n");
        } else {
            return Err(crate::emitter_gap!());
        }
        Ok(())
    }

    pub(crate) fn op_abort(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let cond = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let msg = self
            .strings
            .get(ins.imm as usize)
            .map(|s| s.as_str())
            .unwrap_or("assertion failed");
        let escaped = msg
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\0A");
        self.body += &format!("  cf.assert {cond}, \"{escaped}\"\n");
        Ok(())
    }

    /// `$vx_panic_at(msg, file, line)`. The checker gave the arguments the types C strings and `i32`.
    pub(crate) fn op_panic(&mut self, ins: &HirInstruction) -> Lowered<()> {
        let name = |r: usize| self.names.get(r).cloned().ok_or(crate::emitter_gap!());
        let msg = name(ins.operand1.0 as usize)?;
        let file = name(ins.operand2.0 as usize)?;
        let line = name(ins.imm as usize)?;
        let callee = crate::syntax::PANIC_AT;
        self.body += &format!(
            "  func.call @\"{callee}\"({msg}, {file}, {line}) : (!llvm.ptr, !llvm.ptr, i32) -> ()\n"
        );
        Ok(())
    }

    /// The prints that follow go to standard error (`imm` 1) or back to standard output (0).
    pub(crate) fn op_print_stream(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let on = format!("%pstreamc{idx}");
        let r = format!("%pstream{idx}");
        self.body += &format!("  {on} = arith.constant {} : i32\n", ins.imm);
        self.body += &format!("  {r} = func.call @vx_print_to_stderr({on}) : (i32) -> i32\n");
        Ok(())
    }

    pub(crate) fn op_print_str(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let n = self.str_base + ins.imm as usize;
        let p = format!("%pstrp{idx}");
        let r = format!("%pstr{idx}");
        self.body += &format!("  {p} = llvm.mlir.addressof @\".str.{n}\" : !llvm.ptr\n");
        self.body += &format!("  {r} = func.call @vx_print_str({p}) : (!llvm.ptr) -> i32\n");
        Ok(())
    }

    // A string literal in value position (#231): take the address of the module-level global
    // (`@".str.<n>"`, `n = str_base + imm`, the same numbering as `PrintStr`) as a first-class
    // `!llvm.ptr` value — what a `let s = "…"` binds or a string argument passes. The global's
    // bytes are emitted by `emit_module_mlir` from the string side table.
    pub(crate) fn op_string_const(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let n = self.str_base + ins.imm as usize;
        let p = format!("%v{idx}");
        self.body += &format!("  {p} = llvm.mlir.addressof @\".str.{n}\" : !llvm.ptr\n");
        self.names[idx] = p;
        self.ptr_of[idx] = true;
        Ok(())
    }

    // A `const` table: its read-only global, as a memref that indexing reads like any tensor's.
    // `emit_module_mlir` writes the global itself.
    pub(crate) fn op_const_table(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let (symbol, memty) = self
            .ctx
            .const_tables
            .get(ins.imm as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let n = format!("%v{idx}");
        self.body += &format!("  {n} = memref.get_global @{symbol} : {memty}\n");
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }
}
