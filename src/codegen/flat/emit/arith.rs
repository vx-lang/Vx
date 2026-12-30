//! Constants and the scalar operators: arithmetic, comparison, negation and casts.
//!
//! One `impl` block on the per-function emitter; the dispatch that reaches these
//! lives in `step`, next to the struct.

use super::super::*;

/// The ops that tell whether `a op b` on `usize` fits in the range of `usize`, for `+`, `-`, `*`
/// and `<<`, with the message of a failure. The last op names its result `{p}ok`: an `i1`, or
/// one bit for each lane when `lanes` is a vector. `None` for any other operator.
fn usize_fits(
    p: &str,
    op: Opcode,
    a: &str,
    b: &str,
    lanes: Option<&VectorTy>,
) -> Option<(String, &'static str)> {
    let (ty, bit) = match lanes {
        Some(v) => (v.to_string(), format!("vector<{}xi1>", v.lanes())),
        None => ("i64".to_string(), "i1".to_string()),
    };
    let constant = |name: &str, v: i64| match lanes {
        Some(_) => format!("  {p}{name} = arith.constant dense<{v}> : {ty}\n"),
        None => format!("  {p}{name} = arith.constant {v} : {ty}\n"),
    };
    Some(match op {
        // a + b fits when a <= MAX - b.
        Opcode::Add => (
            format!(
                "{}  {p}room = arith.subi {p}max, {b} : {ty}\n  \
                 {p}ok = arith.cmpi ule, {a}, {p}room : {ty}\n",
                constant("max", i64::MAX)
            ),
            "usize addition overflowed",
        ),
        Opcode::Sub => (
            format!("  {p}ok = arith.cmpi uge, {a}, {b} : {ty}\n"),
            "usize subtraction went below zero",
        ),
        // The full product has no high word, and its low word has the top bit clear.
        Opcode::Mul => (
            format!(
                "  {p}lo, {p}hi = arith.mului_extended {a}, {b} : {ty}\n{}  \
                 {p}nohi = arith.cmpi eq, {p}hi, {p}zero : {ty}\n  \
                 {p}lofits = arith.cmpi sge, {p}lo, {p}zero : {ty}\n  \
                 {p}ok = arith.andi {p}nohi, {p}lofits : {bit}\n",
                constant("zero", 0)
            ),
            "usize multiplication overflowed",
        ),
        // a << b fits when b < 63 and a >> (63 - b) is 0. The shift used for the check is
        // clamped to 63, so the check itself never shifts by the width or more.
        Opcode::Shl => (
            format!(
                "{}{}  {p}shiftfits = arith.cmpi ult, {b}, {p}width : {ty}\n  \
                 {p}clamped = arith.minui {b}, {p}width : {ty}\n  \
                 {p}back = arith.subi {p}width, {p}clamped : {ty}\n  \
                 {p}lost = arith.shrui {a}, {p}back : {ty}\n  \
                 {p}nolost = arith.cmpi eq, {p}lost, {p}zero : {ty}\n  \
                 {p}ok = arith.andi {p}shiftfits, {p}nolost : {bit}\n",
                constant("width", 63),
                constant("zero", 0)
            ),
            "usize left shift overflowed",
        ),
        _ => return None,
    })
}

/// The ops that mask a shift count `n` modulo the bit width of `e`, for the body of a
/// `linalg.generic`. Returns the masked value's name and the MLIR lines.
fn mask_shift_count(prefix: &str, e: &ElementType, n: &str) -> (String, String) {
    let width = int_bits(e).expect("a shift of integers");
    assert!(
        width.is_power_of_two(),
        "a shift of `{e}`: the amount needs `arith.remui` by {width}, not an `and`"
    );
    let et = mlir_scalar(e).expect("a shift of an integer with an MLIR form");
    let count = format!("{prefix}k");
    let ops = format!(
        "    {prefix}m = arith.constant {} : {et}\n    \
         {count} = arith.andi {n}, {prefix}m : {et}\n",
        width - 1
    );
    (count, ops)
}

impl FnEmit<'_> {
    /// `v[i] = x` on a vector: a `vector.insert` of the scalar `operand2` at lane `imm`.
    pub(crate) fn op_vector_insert(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let v = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let vecty = self
            .vec_of
            .get(ins.operand1.0 as usize)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let x = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let et = mlir_scalar(vecty.elem()).ok_or(crate::emitter_gap!())?;
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {n} = vector.insert {x}, {v} [{}] : {et} into {vecty}\n",
            ins.imm
        );
        self.names[idx] = n;
        self.vec_of[idx] = Some(vecty);
        Ok(())
    }

    /// `splat(x)`: a `vector.broadcast` of the scalar into each lane. `imm` is the count of
    /// lanes.
    pub(crate) fn op_vector_splat(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let x = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let e = self.elem_at(ins.operand1.0).ok_or(crate::emitter_gap!())?;
        let vecty = VectorTy::new(&e, ins.imm as usize).ok_or(crate::emitter_gap!())?;
        let et = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
        let n = format!("%v{idx}");
        self.body += &format!("  {n} = vector.broadcast {x} : {et} to {vecty}\n");
        self.names[idx] = n;
        self.vec_of[idx] = Some(vecty);
        Ok(())
    }

    pub(crate) fn op_const(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let e = self.ty_at(ins.type_idx.0).ok_or(crate::emitter_gap!())?;
        let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
        let lit = if e.is_float() {
            let v = f64::from_bits(ins.imm);
            mlir_float_literal(e.nearest_narrow_value(v).unwrap_or(v), &e)
        } else if !is_signed(&e) && int_bits(&e).is_some_and(|b| b > 64) {
            // The literal holds 64 bits. A wider unsigned type fills the rest with zeroes, so
            // `2^64 - 1` stays positive in a `u128`.
            ins.imm.to_string()
        } else {
            self.int_consts.insert(idx, ins.imm as i64);
            (ins.imm as i64).to_string()
        };
        let n = format!("%v{idx}");
        self.body += &format!("  {n} = arith.constant {lit} : {mt}\n");
        self.names[idx] = n;
        self.etypes[idx] = Some(e);
        Ok(())
    }

    // Arithmetic: scalar (a scalar-GID result) or *elementwise* over a rank-1 float slice (a
    // tensor-GID result). The scalar form is `arith.{addi,mulf,…}`; the elementwise form
    // coerces each operand to a vector of the result's element type (`vector.load`/`broadcast`),
    // applies `arith.{addf,subf,mulf,divf}`, and yields a vector that a row `TensorStore` writes
    // back.
    pub(crate) fn op_binary(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let result_gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        if let Some(e) = elem_of_gid(result_gid) {
            let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
            let op = arith_op(ins.opcode, &e).ok_or(crate::emitter_gap!())?;
            let a = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let b = self
                .names
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}");
            // The latch increment of a stridable loop -- the marker the device clone
            // widens to a stride (#251 flat; Vx#379 block/thread). Only an `Add` can
            // carry it: `lower_for` is the sole tagger.
            let attr = if ins.opcode == Opcode::Add {
                match ins.imm {
                    crate::bytecode::IMM_PARALLEL_STEP => " {vx.parallel_step}",
                    crate::bytecode::IMM_BLOCK_STEP => " {vx.parallel_bstep}",
                    crate::bytecode::IMM_THREAD_STEP => " {vx.parallel_tstep}",
                    _ => "",
                }
            } else {
                ""
            };
            let (a, mut b) = (a.clone(), b.clone());
            if matches!(ins.opcode, Opcode::Shl | Opcode::Shr) {
                b = self.shift_amount_modulo_width(idx, &e, &b, None);
            }
            if e == ElementType::USize && self.check_usize_operands(idx, ins.opcode, &a, &b, None) {
                self.body += &format!("  {n} = {op} {a}, {b} overflow<nsw, nuw>{attr} : {mt}\n");
            } else {
                self.body += &format!("  {n} = {op} {a}, {b}{attr} : {mt}\n");
            }
            self.names[idx] = n;
            self.etypes[idx] = Some(e);
        } else if let Some(vecty) = match (
            self.vec_of.get(ins.operand1.0 as usize),
            self.vec_of.get(ins.operand2.0 as usize),
        ) {
            // `a + b` on two `<N x T>` values of one type: the same op on each lane. Two
            // types take the path below, which widens the half one.
            (Some(Some(va)), Some(Some(vb))) if va == vb => Some(va.clone()),
            _ => None,
        } {
            let op = arith_op(ins.opcode, vecty.elem()).ok_or(crate::emitter_gap!())?;
            let a = self.names[ins.operand1.0 as usize].clone();
            let mut b = self.names[ins.operand2.0 as usize].clone();
            if matches!(ins.opcode, Opcode::Shl | Opcode::Shr) {
                let e = vecty.elem().clone();
                b = self.shift_amount_modulo_width(idx, &e, &b, Some(&vecty));
            }
            let n = format!("%v{idx}");
            if *vecty.elem() == ElementType::USize
                && self.check_usize_operands(idx, ins.opcode, &a, &b, Some(&vecty))
            {
                self.body += &format!("  {n} = {op} {a}, {b} overflow<nsw, nuw> : {vecty}\n");
            } else {
                self.body += &format!("  {n} = {op} {a}, {b} : {vecty}\n");
            }
            self.names[idx] = n;
            self.vec_of[idx] = Some(vecty);
        } else {
            let (elem, shape) = self
                .ctx
                .tensors
                .get(&result_gid)
                .ok_or(crate::emitter_gap!())?;
            let not_modelled = Decline::TypeNotModelled {
                what: "an elementwise op on non-float elements",
            };
            // Integer and bool elements take only a loop over two whole tensors. The checker
            // lets bool elements reach only `&`, `|` and `^`.
            let integer =
                elem.is_signed_int() || elem.is_unsigned_int() || *elem == ElementType::Bool;
            if !elem.is_float() && !integer {
                return Err(not_modelled);
            }
            // A row of a larger tensor (a strided view) or a vector operand takes the vector
            // path below, as in the AST generator. A whole tensor is a linalg op, a loop over
            // its elements: one vector of a whole large tensor makes llc crash.
            let row = |r: u32| {
                matches!(self.vec_of.get(r as usize), Some(Some(_)))
                    || matches!(self.mem_of.get(r as usize), Some(Some(m)) if m.layout().is_some())
            };
            // A view whose last axis does not have a stride of 1, such as a broadcast, has no
            // vector load, so it takes the loop.
            let unit_stride = |r: u32| match self.mem_of.get(r as usize) {
                Some(Some(m)) => m
                    .layout()
                    .is_none_or(|l| l.strides.last() == Some(&Some(1))),
                _ => true,
            };
            if shape.len() != 1
                || !(row(ins.operand1.0) || row(ins.operand2.0))
                || !(unit_stride(ins.operand1.0) && unit_stride(ins.operand2.0))
            {
                let (elem, shape) = (elem.clone(), shape.clone());
                return self.elementwise_linalg(idx, ins, &elem, &shape, None);
            }
            // The vector form below has only float operations, so a row of integers takes the
            // loop too. The loop reads the row through its strides.
            if integer {
                let vector = |r: u32| matches!(self.vec_of.get(r as usize), Some(Some(_)));
                if vector(ins.operand1.0) || vector(ins.operand2.0) {
                    return Err(not_modelled);
                }
                let (elem, shape) = (elem.clone(), shape.clone());
                return self.elementwise_linalg(idx, ins, &elem, &shape, None);
            }
            let d = shape[0]
                .parse::<usize>()
                .map_err(|_| crate::emitter_gap!())?;
            let vecty = VectorTy::new(elem, d).ok_or(crate::emitter_gap!())?;
            let va = coerce_vector(
                &mut self.body,
                &format!("{idx}a"),
                ins.operand1.0,
                &vecty,
                &self.names,
                &self.mem_of,
                &self.off_grid,
                &self.vec_of,
                &self.etypes,
            )?;
            let vb = coerce_vector(
                &mut self.body,
                &format!("{idx}b"),
                ins.operand2.0,
                &vecty,
                &self.names,
                &self.mem_of,
                &self.off_grid,
                &self.vec_of,
                &self.etypes,
            )?;
            // A row of floats: `+`, `-`, `*` or `/` on the vector of its elements.
            if !matches!(
                ins.opcode,
                Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div
            ) {
                return Err(crate::emitter_gap!());
            }
            let op = arith_op(ins.opcode, vecty.elem()).ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}");
            self.body += &format!("  {n} = {op} {va}, {vb} : {vecty}\n");
            self.names[idx] = n;
            self.vec_of[idx] = Some(vecty);
        }
        Ok(())
    }

    /// The amount `n` of a shift of an `e` value, modulo the width of `e`, as Rust's release
    /// builds do. LLVM gives poison for an amount at or past the width. Each integer width is a
    /// power of two, so an `and` with `width - 1` is the remainder, also for a negative amount.
    /// `lanes` is the vector type when `n` is a vector of amounts, one for each lane.
    fn shift_amount_modulo_width(
        &mut self,
        idx: usize,
        e: &ElementType,
        n: &str,
        lanes: Option<&VectorTy>,
    ) -> String {
        let width = int_bits(e).expect("a shift of an integer");
        assert!(
            width.is_power_of_two(),
            "a shift of `{e}`: the amount needs `arith.remui` by {width}, not an `and`"
        );
        let p = format!("%sh{idx}");
        let (mask, ty) =
            self.constant_like(&format!("{p}mask"), e, &(width - 1).to_string(), lanes);
        self.body += &format!("  {p}amount = arith.andi {n}, {mask} : {ty}\n");
        format!("{p}amount")
    }

    /// The constant `value` of type `e` named `name`, in every lane when `lanes` is a vector
    /// type. Returns the name of the value and its MLIR type.
    fn constant_like(
        &mut self,
        name: &str,
        e: &ElementType,
        value: &str,
        lanes: Option<&VectorTy>,
    ) -> (String, String) {
        let mt = mlir_scalar(e).expect("a constant of a type with an MLIR form");
        self.body += &format!("  {name} = arith.constant {value} : {mt}\n");
        match lanes {
            None => (name.to_string(), mt.to_string()),
            Some(v) => {
                self.body += &format!("  {name}s = vector.broadcast {name} : {mt} to {v}\n");
                (format!("{name}s"), v.to_string())
            }
        }
    }

    /// `-v` or `!v` on a vector, lane by lane: `arith.negf` on lanes of floats, `0 - v` on
    /// lanes of integers, and `v ^ all-ones` for `!`.
    fn op_vector_unary(
        &mut self,
        idx: usize,
        ins: &HirInstruction,
        vecty: &VectorTy,
    ) -> Lowered<()> {
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let e = vecty.elem().clone();
        let n = format!("%v{idx}");
        if ins.opcode == Opcode::Neg && e.is_float() {
            self.body += &format!("  {n} = arith.negf {a} : {vecty}\n");
        } else if ins.opcode == Opcode::Neg {
            let (zero, _) = self.constant_like(&format!("%z{idx}"), &e, "0", Some(vecty));
            self.body += &format!("  {n} = arith.subi {zero}, {a} : {vecty}\n");
        } else {
            let ones = if e == ElementType::Bool { "1" } else { "-1" };
            let (ones, _) = self.constant_like(&format!("%ones{idx}"), &e, ones, Some(vecty));
            self.body += &format!("  {n} = arith.xori {a}, {ones} : {vecty}\n");
        }
        self.names[idx] = n;
        self.vec_of[idx] = Some(vecty.clone());
        Ok(())
    }

    /// Before a `usize` `+`, `-`, `*` or `<<`, trap through `cf.assert` unless the result fits,
    /// so the operation that follows never wraps and can carry `overflow<nsw, nuw>`. The check
    /// reads the operands: an overflowing flagged operation gives poison, and LLVM may delete
    /// a branch on it. On a vector, each lane is checked, and one `cf.assert` stops the program
    /// when any lane does not fit. False for any other operator, which cannot leave the range.
    fn check_usize_operands(
        &mut self,
        idx: usize,
        op: Opcode,
        a: &str,
        b: &str,
        lanes: Option<&VectorTy>,
    ) -> bool {
        let p = format!("%u{idx}");
        let Some((check, failure)) = usize_fits(&p, op, a, b, lanes) else {
            return false;
        };
        self.body += &check;
        let ok = match lanes {
            Some(v) => {
                self.body += &format!(
                    "  {p}all = vector.reduction <and>, {p}ok : vector<{}xi1> into i1\n",
                    v.lanes()
                );
                format!("{p}all")
            }
            None => format!("{p}ok"),
        };
        self.body += &format!("  cf.assert {ok}, \"{failure}\"\n");
        true
    }

    /// Before `+`, `-`, `*` or `<<` on `usize`, where one operand or both are tensors, trap
    /// through `cf.assert` unless every element of the result fits. Each operand comes with its
    /// type and whether it is a tensor. A loop of its own reduces the check of each element to
    /// one bit, so the loop of the operation keeps a body with no side effects.
    fn check_usize_elements(
        &mut self,
        idx: usize,
        op: Opcode,
        (a, ma, ta): (&str, &str, bool),
        (b, mb, tb): (&str, &str, bool),
        rank: usize,
    ) {
        let p = format!("%u{idx}");
        let (x, y) = (format!("{p}x"), format!("{p}y"));
        // A shift takes its count modulo 64, so the check reads that count.
        let (count, mask) = if op == Opcode::Shl {
            mask_shift_count(&format!("{p}s"), &ElementType::USize, &y)
        } else {
            (y.clone(), String::new())
        };
        let Some((check, failure)) = usize_fits(&format!("{p}e"), op, &x, &count, None) else {
            return;
        };
        let dims: Vec<String> = (0..rank).map(|i| format!("d{i}")).collect();
        let whole = format!("affine_map<({0}) -> ({0})>", dims.join(", "));
        let one = format!("affine_map<({}) -> ()>", dims.join(", "));
        let map = |tensor: bool| if tensor { &whole } else { &one };
        let (map_a, map_b) = (map(ta), map(tb));
        let iters = vec!["\"reduction\""; rank].join(", ");
        self.body += &format!(
            "  {p}acc = memref.alloc() : memref<i1>\n  \
             {p}true = arith.constant true\n  \
             memref.store {p}true, {p}acc[] : memref<i1>\n  \
             linalg.generic {{indexing_maps = [{map_a}, {map_b}, {one}], iterator_types = [{iters}]}} \
             ins({a}, {b} : {ma}, {mb}) outs({p}acc : memref<i1>) {{\n  \
             ^bb0({x}: i64, {y}: i64, {p}in: i1):\n\
             {mask}{check}  \
             {p}and = arith.andi {p}in, {p}eok : i1\n  \
             linalg.yield {p}and : i1\n  \
             }}\n  \
             {p}all = memref.load {p}acc[] : memref<i1>\n  \
             memref.dealloc {p}acc : memref<i1>\n  \
             cf.assert {p}all, \"{failure}\"\n"
        );
    }

    /// Elementwise arithmetic over a whole tensor, into a fresh buffer of the result shape:
    /// `linalg.{add,sub,mul,div}` over two operand memrefs of the result's element type, which
    /// is what the oracle emits and what `vx-linalg-to-loops` (or the vectorize pipeline's
    /// affine route) already lowers. A scalar operand (`t * 2.0` on a rank-1 tensor) or a half
    /// operand that widens to f32 needs a `linalg.generic`. A `?` in the result shape is read
    /// off the first tensor operand. With `out`, the result goes into that buffer instead.
    fn elementwise_linalg(
        &mut self,
        idx: usize,
        ins: &HirInstruction,
        elem: &ElementType,
        shape: &[String],
        out: Option<(String, MemrefTy)>,
    ) -> Lowered<()> {
        // Each operand: its name, its MLIR type, its element type, and whether it is a tensor.
        let operand =
            |r: u32| -> Lowered<(String, String, ElementType, bool)> {
                let name = self
                    .names
                    .get(r as usize)
                    .ok_or(crate::emitter_gap!())?
                    .clone();
                if let Some(m) = self.mem_of.get(r as usize).cloned().flatten() {
                    return Ok((name, m.to_string(), m.elem().element(), true));
                }
                let e = self.etypes.get(r as usize).cloned().flatten().ok_or(
                    Decline::TypeNotModelled {
                        what: "an operand of an elementwise op that is not a tensor or a scalar",
                    },
                )?;
                let ty = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
                Ok((name, ty.to_string(), e, false))
            };
        let (a, ma, ea, ta) = operand(ins.operand1.0)?;
        let (b, mb, eb, tb) = operand(ins.operand2.0)?;
        // An operand's memref keeps no sign, so a `u32` operand reads back as `i32`. The sign
        // comes from `elem`, the type of the result.
        let same =
            |e: &ElementType| mlir_scalar(e).is_some() && mlir_scalar(e) == mlir_scalar(elem);
        let whole = ta && tb && same(&ea) && same(&eb);
        let named = whole
            && matches!(
                ins.opcode,
                Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div
            );
        // Integer and bool elements take two operands of one type: two tensors, or a tensor and
        // a number.
        let one_type = same(&ea) && same(&eb);
        if !elem.is_float() && !one_type {
            return Err(Decline::TypeNotModelled {
                what: "an elementwise op on non-float elements",
            });
        }
        let into = out.is_some();
        let (n, memty) = match out {
            Some(out) => out,
            None => {
                let memty = tensor_memref_ty(elem, shape).ok_or(crate::emitter_gap!())?;
                let (sized, sized_ty) = if ta { (&a, &ma) } else { (&b, &mb) };
                let mut sizes: Vec<String> = Vec::new();
                for (k, d) in shape.iter().enumerate() {
                    if d == DYN_DIM {
                        let c = format!("%ewc{idx}_{k}");
                        let s = format!("%ews{idx}_{k}");
                        self.body += &format!("  {c} = arith.constant {k} : index\n");
                        self.body += &format!("  {s} = memref.dim {sized}, {c} : {sized_ty}\n");
                        sizes.push(s);
                    }
                }
                // When this result is what the function returns, `outs` is the caller's buffer
                // and no intermediate is allocated at all -- the elementwise op writes the answer
                // where it is wanted. Otherwise it needs a buffer of its own.
                let n = match self.nrvo_slot(idx, &memty) {
                    Some(slot) => slot,
                    None => {
                        let n = format!("%v{idx}");
                        self.body +=
                            &format!("  {n} = memref.alloc({}) : {memty}\n", sizes.join(", "));
                        n
                    }
                };
                (n, memty)
            }
        };
        if *elem == ElementType::USize {
            self.check_usize_elements(idx, ins.opcode, (&a, &ma, ta), (&b, &mb, tb), shape.len());
        }
        if named {
            let op = element_op_of(ins.opcode, elem)
                .and_then(|o| o.linalg)
                .ok_or(crate::emitter_gap!())?;
            self.body += &format!("  {op} ins({a}, {b} : {ma}, {mb}) outs({n} : {memty})\n");
        } else {
            // The operation on one element, as on two numbers: `%`, the bitwise operators and
            // the shifts have no named `linalg` op.
            let op = arith_op(ins.opcode, elem).ok_or(crate::emitter_gap!())?;
            let et = mlir_scalar(elem).ok_or(crate::emitter_gap!())?;
            let dims: Vec<String> = (0..shape.len()).map(|i| format!("d{i}")).collect();
            let whole = format!("affine_map<({0}) -> ({0})>", dims.join(", "));
            let scalar = format!("affine_map<({}) -> ()>", dims.join(", "));
            let map = |tensor: bool| if tensor { &whole } else { &scalar };
            let iters: Vec<&str> = shape.iter().map(|_| "\"parallel\"").collect();
            self.body += &format!(
                "  linalg.generic {{indexing_maps = [{}, {}, {whole}], iterator_types = [{}]}} \
                 ins({a}, {b} : {ma}, {mb}) outs({n} : {memty}) {{\n",
                map(ta),
                map(tb),
                iters.join(", ")
            );
            let (xa, xb) = (format!("%ewa{idx}"), format!("%ewb{idx}"));
            let (sa, sb) = (
                mlir_scalar(&ea).ok_or(crate::emitter_gap!())?,
                mlir_scalar(&eb).ok_or(crate::emitter_gap!())?,
            );
            self.body += &format!("  ^bb0({xa}: {sa}, {xb}: {sb}, %ewo{idx}: {et}):\n");
            // A half operand widens to the f32 the op computes in, as on the vector path.
            let mut widen = |x: String, e: &ElementType, s: &str| -> Lowered<String> {
                if same(e) {
                    Ok(x)
                } else if e.is_half() && *elem == ElementType::F32 {
                    let w = format!("{x}w");
                    self.body += &format!("    {w} = arith.extf {x} : {s} to {et}\n");
                    Ok(w)
                } else {
                    Err(Decline::TypeNotModelled {
                        what: "an elementwise op on operands of two element types",
                    })
                }
            };
            let xa = widen(xa, &ea, sa)?;
            let mut xb = widen(xb, &eb, sb)?;
            // A shift takes each count modulo the element width, as for one number.
            if matches!(ins.opcode, Opcode::Shl | Opcode::Shr) {
                let (count, ops) = mask_shift_count(&format!("%ew{idx}"), elem, &xb);
                self.body += &ops;
                xb = count;
            }
            let r = format!("%ewr{idx}");
            self.body += &format!("    {r} = {op} {xa}, {xb} : {et}\n");
            self.body += &format!("    linalg.yield {r} : {et}\n  }}\n");
        }
        if !into {
            self.names[idx] = n;
            self.mem_of[idx] = Some(memty);
        }
        Ok(())
    }

    /// `c = a + b` or `c op= b` written into `c`'s buffer (`Opcode::ElementwiseInto`): the
    /// `linalg` op that `elementwise_linalg` emits, with `c` as its `outs`.
    pub(crate) fn op_elementwise_into(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let (dst, op) = crate::bytecode::elementwise_into_parts(ins.imm);
        // A memref keeps no sign, so the element type comes from the type of `c`.
        let (elem, shape) = self
            .reg_type
            .get(dst.0 as usize)
            .copied()
            .flatten()
            .and_then(|gid| self.ctx.tensors.get(&gid))
            .cloned()
            .ok_or(crate::emitter_gap!())?;
        let d = self
            .names
            .get(dst.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let md = self
            .mem_of
            .get(dst.0 as usize)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let op_ins = HirInstruction {
            opcode: op.ok_or(crate::emitter_gap!())?,
            imm: 0,
            ..*ins
        };
        self.elementwise_linalg(idx, &op_ins, &elem, &shape, Some((d, md)))
    }

    // `-t` on a tensor: a new tensor of each element negated. A float uses `arith.negf`, which
    // keeps the sign of zero right (`0 - x` would not); an integer is `0 - x`.
    /// `-t` or `!t` on a tensor: a new tensor of each element negated, or flipped.
    fn op_unary_tensor(&mut self, idx: usize, ins: &HirInstruction, ma: &MemrefTy) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let et = mlir_scalar(&elem).ok_or(crate::emitter_gap!())?;
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let mut sizes = Vec::new();
        for (k, d) in shape.iter().enumerate() {
            if d == DYN_DIM {
                let c = format!("%ngc{idx}_{k}");
                let s = format!("%ngs{idx}_{k}");
                self.body += &format!("  {c} = arith.constant {k} : index\n");
                self.body += &format!("  {s} = memref.dim {a}, {c} : {ma}\n");
                sizes.push(s);
            }
        }
        let n = match self.nrvo_slot(idx, &memty) {
            Some(slot) => slot,
            None => {
                let n = format!("%v{idx}");
                self.body += &format!("  {n} = memref.alloc({}) : {memty}\n", sizes.join(", "));
                n
            }
        };
        let dims: Vec<String> = (0..shape.len()).map(|k| format!("d{k}")).collect();
        let map = format!("affine_map<({0}) -> ({0})>", dims.join(", "));
        let iters = vec!["\"parallel\""; shape.len()].join(", ");
        let body = if ins.opcode == Opcode::Not {
            let ones = if elem == ElementType::Bool { "1" } else { "-1" };
            format!("    %z = arith.constant {ones} : {et}\n    %r = arith.xori %x, %z : {et}\n")
        } else if elem.is_float() {
            format!("    %r = arith.negf %x : {et}\n")
        } else {
            format!("    %z = arith.constant 0 : {et}\n    %r = arith.subi %z, %x : {et}\n")
        };
        self.body += &format!(
            "  linalg.generic {{indexing_maps = [{map}, {map}], iterator_types = [{iters}]}} \
             ins({a} : {ma}) outs({n} : {memty}) {{\n  ^bb0(%x: {et}, %o: {et}):\n{body}    \
             linalg.yield %r : {et}\n  }}\n"
        );
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }

    // Scalar comparison → `i1`; the relation is in `imm`, the operand type comes from the
    // first operand's tracked type (this instruction's own type is `bool`, the result).
    pub(crate) fn op_cmp(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        // A comparison of two raw pointers compares their addresses, as unsigned numbers.
        if self.is_pointer_value(ins.operand1.0 as usize)?
            && self.is_pointer_value(ins.operand2.0 as usize)?
        {
            let pred = match ins.imm {
                0 => "eq",
                1 => "ne",
                2 => "ult",
                3 => "ugt",
                4 => "ule",
                5 => "uge",
                _ => return Err(crate::emitter_gap!()),
            };
            let a = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let b = self
                .names
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}");
            self.body += &format!("  {n} = llvm.icmp \"{pred}\" {a}, {b} : !llvm.ptr\n");
            self.names[idx] = n;
            self.etypes[idx] = Some(ElementType::Bool);
            return Ok(());
        }
        // Two tensors compare element by element, and give a tensor of `i1`.
        if let (Some(Some(ma)), Some(Some(mb))) = (
            self.mem_of.get(ins.operand1.0 as usize).cloned(),
            self.mem_of.get(ins.operand2.0 as usize).cloned(),
        ) {
            return self.op_cmp_tensor(idx, ins, &ma, &mb);
        }
        // Two vectors compare lane by lane, and give a vector of `i1`.
        if let Some(Some(v)) = self.vec_of.get(ins.operand1.0 as usize).cloned() {
            let (op, pred) = cmp_op(ins.imm, v.elem()).ok_or(crate::emitter_gap!())?;
            let a = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let b = self
                .names
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}");
            self.body += &format!("  {n} = {op} {pred}, {a}, {b} : {v}\n");
            self.names[idx] = n;
            self.vec_of[idx] = v.with_elem(&ElementType::Bool);
            return Ok(());
        }
        let e = self.elem_at(ins.operand1.0).ok_or(crate::emitter_gap!())?;
        let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
        let (op, pred) = cmp_op(ins.imm, &e).ok_or(crate::emitter_gap!())?;
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let b = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let n = format!("%v{idx}");
        self.body += &format!("  {n} = {op} {pred}, {a}, {b} : {mt}\n");
        self.names[idx] = n;
        self.etypes[idx] = Some(ElementType::Bool);
        Ok(())
    }

    /// `a < b` on two tensors: a new tensor of `bool`, one for each pair of elements.
    fn op_cmp_tensor(
        &mut self,
        idx: usize,
        ins: &HirInstruction,
        ma: &MemrefTy,
        mb: &MemrefTy,
    ) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (_, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // The sign of the elements, which their memref does not keep, from the type of the
        // instruction that made the first operand.
        let operand = self
            .reg_type
            .get(ins.operand1.0 as usize)
            .copied()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let (elem, _) = self
            .ctx
            .tensors
            .get(&operand)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let (op, pred) = cmp_op(ins.imm, &elem).ok_or(crate::emitter_gap!())?;
        let et = mlir_scalar(&elem).ok_or(crate::emitter_gap!())?;
        let memty = tensor_memref_ty(&ElementType::Bool, &shape).ok_or(crate::emitter_gap!())?;
        let a = self.names[ins.operand1.0 as usize].clone();
        let b = self.names[ins.operand2.0 as usize].clone();
        let mut sizes = Vec::new();
        for (k, d) in shape.iter().enumerate() {
            if d == DYN_DIM {
                let c = format!("%cmc{idx}_{k}");
                let s = format!("%cms{idx}_{k}");
                self.body += &format!("  {c} = arith.constant {k} : index\n");
                self.body += &format!("  {s} = memref.dim {a}, {c} : {ma}\n");
                sizes.push(s);
            }
        }
        let n = match self.nrvo_slot(idx, &memty) {
            Some(slot) => slot,
            None => {
                let n = format!("%v{idx}");
                self.body += &format!("  {n} = memref.alloc({}) : {memty}\n", sizes.join(", "));
                n
            }
        };
        let dims: Vec<String> = (0..shape.len()).map(|k| format!("d{k}")).collect();
        let map = format!("affine_map<({0}) -> ({0})>", dims.join(", "));
        let iters = vec!["\"parallel\""; shape.len()].join(", ");
        self.body += &format!(
            "  linalg.generic {{indexing_maps = [{map}, {map}, {map}], iterator_types = [{iters}]}} \
             ins({a}, {b} : {ma}, {mb}) outs({n} : {memty}) {{\n  \
             ^bb0(%x: {et}, %y: {et}, %o: i1):\n    %r = {op} {pred}, %x, %y : {et}\n    \
             linalg.yield %r : i1\n  }}\n"
        );
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }

    // Arithmetic negation `-x` (#214). `type_idx` is the result (= operand) scalar type. Float
    // → `arith.negf`; integers have no `negi`, so `0 - x` via `arith.subi`.
    pub(crate) fn op_neg(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        if let Some(Some(ma)) = self.mem_of.get(ins.operand1.0 as usize).cloned() {
            return self.op_unary_tensor(idx, ins, &ma);
        }
        if let Some(Some(vecty)) = self.vec_of.get(ins.operand1.0 as usize).cloned() {
            return self.op_vector_unary(idx, ins, &vecty);
        }
        let e = elem_of_gid(
            *self
                .types
                .get(ins.type_idx.0 as usize)
                .ok_or(crate::emitter_gap!())?,
        )
        .ok_or(crate::emitter_gap!())?;
        let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let n = format!("%v{idx}");
        if e.is_float() {
            self.body += &format!("  {n} = arith.negf {a} : {mt}\n");
        } else {
            let z = format!("%z{idx}");
            self.body += &format!("  {z} = arith.constant 0 : {mt}\n");
            self.body += &format!("  {n} = arith.subi {z}, {a} : {mt}\n");
        }
        self.names[idx] = n;
        self.etypes[idx] = Some(e);
        Ok(())
    }

    // Logical / bitwise not `!x` (#214): `x ^ all-ones` (`1` for a bool `i1`, `-1` for ints).
    pub(crate) fn op_not(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        if let Some(Some(ma)) = self.mem_of.get(ins.operand1.0 as usize).cloned() {
            return self.op_unary_tensor(idx, ins, &ma);
        }
        if let Some(Some(vecty)) = self.vec_of.get(ins.operand1.0 as usize).cloned() {
            return self.op_vector_unary(idx, ins, &vecty);
        }
        let e = elem_of_gid(
            *self
                .types
                .get(ins.type_idx.0 as usize)
                .ok_or(crate::emitter_gap!())?,
        )
        .ok_or(crate::emitter_gap!())?;
        let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let ones_val = if matches!(e, ElementType::Bool) {
            "1"
        } else {
            "-1"
        };
        let ones = format!("%ones{idx}");
        let n = format!("%v{idx}");
        self.body += &format!("  {ones} = arith.constant {ones_val} : {mt}\n");
        self.body += &format!("  {n} = arith.xori {a}, {ones} : {mt}\n");
        self.names[idx] = n;
        self.etypes[idx] = Some(e);
        Ok(())
    }

    // Scalar `as` cast (#214): `type_idx` is the *target* type, `operand1` the source value
    // (whose type comes from its tracked `etypes`). The right `arith` conversion is chosen by
    // the source/target kinds + widths; a same-type cast is a no-op that just aliases.
    /// A slice `as`: the source is a vector an elementwise op produced, so the cast is
    /// `arith.truncf` or `arith.extf` over the lanes, to `elem`.
    pub(crate) fn cast_vector(
        &mut self,
        idx: usize,
        ins: &HirInstruction,
        elem: &ElementType,
        src_vec: &VectorTy,
    ) -> Lowered<()> {
        let dst_vec = src_vec.with_elem(elem).ok_or(crate::emitter_gap!())?;
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        if src_vec.elem() == elem {
            self.names[idx] = a;
            self.vec_of[idx] = Some(dst_vec);
            return Ok(());
        }
        let floats = src_vec.elem().is_float() && elem.is_float();
        if !floats || src_vec.elem().bits() == elem.bits() {
            return self.cast_lanes(idx, &a, elem, src_vec, &dst_vec);
        }
        if !src_vec.elem().is_float() || src_vec.elem().is_narrow_float() {
            return Err(Decline::TypeNotModelled {
                what: "a slice cast from an element type other than f16, bf16, f32 or f64",
            });
        }
        let src_bits = src_vec.elem().bits().ok_or(crate::emitter_gap!())?;
        let dst_bits = elem.bits().ok_or(crate::emitter_gap!())?;
        // f16 and bf16 are both 16 bits and neither `truncf` nor `extf` converts between
        // them, so that pair declines rather than emitting a conversion that lies.
        let conv = match dst_bits.cmp(&src_bits) {
            std::cmp::Ordering::Less => "arith.truncf",
            std::cmp::Ordering::Greater => "arith.extf",
            std::cmp::Ordering::Equal => {
                return Err(Decline::TypeNotModelled {
                    what: "a slice cast between two equal-width float types",
                });
            }
        };
        let n = format!("%v{idx}");
        self.body += &format!("  {n} = {conv} {a} : {src_vec} to {dst_vec}\n");
        self.names[idx] = n;
        self.vec_of[idx] = Some(dst_vec);
        Ok(())
    }

    pub(crate) fn op_cast(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        // A pointer cast to a struct's layout (`(*p).field` with `p : *mut S`): the same pointer,
        // which now knows the struct it points to, so a field access through it can address the
        // field. No code is written.
        if self.ctx.aggs.contains_key(&gid) && self.is_pointer_value(ins.operand1.0 as usize)? {
            self.names[idx] = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            self.ptr_of[idx] = true;
            self.agg_of[idx] = Some(gid);
            return Ok(());
        }
        // A slice `as`: the source is a vector an elementwise op produced, so the cast is
        // `arith.truncf`/`arith.extf` over the lanes. This is the spelling that narrows a
        // widened slice back into half storage, which the checker requires be written.
        if let Some(src_vec) = self
            .vec_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
        {
            // `as f16` names an element type. The target GID is that scalar, or a vector of it,
            // and the lane count comes from the operand.
            let elem = elem_of_gid(gid)
                .or_else(|| crate::hir::flatten::vector_of_gid(gid).map(|(e, _)| e))
                .ok_or(crate::emitter_gap!())?;
            return self.cast_vector(idx, ins, &elem, &src_vec);
        }
        // A tensor target: the two memref types differ only in which extents are known, so this
        // is `memref.cast` rather than any arithmetic conversion.
        if let Some((elem, shape)) = self.ctx.tensors.get(&gid).cloned() {
            return self.cast_memref(idx, ins, &elem, &shape);
        }
        let src = self.elem_at(ins.operand1.0).ok_or(crate::emitter_gap!())?;
        // An integer cast to a pointer (`0 as *mut T`): `llvm.inttoptr`, same as the AST path.
        // The flattener admits only integer sources, so `src` has an integer spelling here.
        if gid == ptr_gid() {
            let a = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            let n = format!("%v{idx}");
            self.body += &format!(
                "  {n} = llvm.inttoptr {a} : {} to !llvm.ptr\n",
                mlir_scalar(&src).ok_or(crate::emitter_gap!())?
            );
            self.names[idx] = n;
            self.ptr_of[idx] = true;
            return Ok(());
        }
        let tgt = elem_of_gid(gid).ok_or(crate::emitter_gap!())?;
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        if tgt == ElementType::USize && src != ElementType::USize {
            let ty = mlir_scalar(&src).ok_or(crate::emitter_gap!())?;
            if src.is_signed_int() {
                self.body += &format!(
                    "  %cast{idx}zero = arith.constant 0 : {ty}\n  \
                     %cast{idx}nonnegative = arith.cmpi sge, {a}, %cast{idx}zero : {ty}\n  \
                     cf.assert %cast{idx}nonnegative, \"cast to usize is out of range\"\n"
                );
            }
            if src.int_bits().is_some_and(|bits| bits > 63) {
                let pred = if src.is_signed_int() { "sle" } else { "ule" };
                self.body += &format!(
                    "  %cast{idx}max = arith.constant {} : {ty}\n  \
                     %cast{idx}fits = arith.cmpi {pred}, {a}, %cast{idx}max : {ty}\n  \
                     cf.assert %cast{idx}fits, \"cast to usize is out of range\"\n",
                    i64::MAX
                );
            }
        }
        if src.is_float() && tgt.int_bits().is_some() && tgt != ElementType::Bool {
            return self.cast_float_to_integer(idx, &a, &src, &tgt);
        }
        let op = cast_op(&src, &tgt).ok_or(crate::emitter_gap!())?;
        // Two different float types of one width (`f8e4m3` and `f8e5m2`, `f16` and `bf16`):
        // neither `extf` nor `truncf` converts between them. f32 holds every value of both, so
        // going through it rounds only once.
        let same_width_floats =
            src.is_float() && tgt.is_float() && !op.is_empty() && src.bits() == tgt.bits();
        if same_width_floats {
            let (s, t) = (
                mlir_scalar(&src).ok_or(crate::emitter_gap!())?,
                mlir_scalar(&tgt).ok_or(crate::emitter_gap!())?,
            );
            let n = format!("%v{idx}");
            self.body += &format!("  {n}_f32 = arith.extf {a} : {s} to f32\n");
            self.body += &format!("  {n} = arith.truncf {n}_f32 : f32 to {t}\n");
            self.names[idx] = n;
            self.etypes[idx] = Some(tgt);
            return Ok(());
        }
        if op.is_empty() {
            self.names[idx] = a; // reinterpret (e.g. i32 as u32) -> alias
        } else {
            let n = format!("%v{idx}");
            self.body += &format!(
                "  {n} = {op} {a} : {} to {}\n",
                mlir_scalar(&src).ok_or(crate::emitter_gap!())?,
                mlir_scalar(&tgt).ok_or(crate::emitter_gap!())?
            );
            self.names[idx] = n;
        }
        self.etypes[idx] = Some(tgt);
        Ok(())
    }

    /// `v as T` on a vector, one lane at a time, as one number converts: each lane is taken
    /// out, converted and put back.
    fn cast_lanes(
        &mut self,
        idx: usize,
        a: &str,
        elem: &ElementType,
        src_vec: &VectorTy,
        dst_vec: &VectorTy,
    ) -> Lowered<()> {
        if src_vec.elem().is_narrow_float() || elem.is_narrow_float() {
            return Err(Decline::TypeNotModelled {
                what: "a cast of a vector of fp8 or fp4 lanes",
            });
        }
        // From integer lanes, one conversion of the whole vector, so LLVM makes one instruction.
        // A float saturates on its way to an integer, which takes more than one operation.
        if !src_vec.elem().is_float() && *elem != ElementType::USize {
            let op =
                crate::codegen::flat::cast_op(src_vec.elem(), elem).ok_or(crate::emitter_gap!())?;
            let n = if op.is_empty() {
                a.to_string()
            } else {
                let n = format!("%v{idx}");
                self.body += &format!("  {n} = {op} {a} : {src_vec} to {dst_vec}\n");
                n
            };
            self.names[idx] = n;
            self.vec_of[idx] = Some(dst_vec.clone());
            return Ok(());
        }
        let from = mlir_scalar(src_vec.elem()).ok_or(crate::emitter_gap!())?;
        let to = mlir_scalar(elem).ok_or(crate::emitter_gap!())?;
        let mut result: Option<String> = None;
        for k in 0..src_vec.lanes() {
            let lane = format!("%vcl{idx}_{k}");
            self.body += &format!("  {lane} = vector.extract {a}[{k}] : {from} from {src_vec}\n");
            let p = format!("%vcx{idx}_{k}");
            let c = element_cast_text(&mut self.body, &p, &lane, src_vec.elem(), elem)?;
            let next = format!("%vcv{idx}_{k}");
            self.body += &match &result {
                None => format!("  {next} = vector.broadcast {c} : {to} to {dst_vec}\n"),
                Some(v) => {
                    format!("  {next} = vector.insert {c}, {v} [{k}] : {to} into {dst_vec}\n")
                }
            };
            result = Some(next);
        }
        self.names[idx] = result.ok_or(crate::emitter_gap!())?;
        self.vec_of[idx] = Some(dst_vec.clone());
        Ok(())
    }

    /// `x as T` from a float to an integer type, as `docs/lang/types.md` says. A cast to `usize`
    /// stops the program for NaN and for a value outside 0 to `i64::MAX`. Any other cast saturates:
    /// NaN gives 0, and a value outside `T` gives the nearest end of `T`. `arith.fptosi` alone gives
    /// poison there, which was a different garbage value in each run at -O2.
    fn cast_float_to_integer(
        &mut self,
        idx: usize,
        a: &str,
        src: &ElementType,
        tgt: &ElementType,
    ) -> Lowered<()> {
        let n = format!("%v{idx}");
        float_to_integer_text(&mut self.body, &format!("%cast{idx}"), a, &n, src, tgt)?;
        self.names[idx] = n;
        self.etypes[idx] = Some(tgt.clone());
        Ok(())
    }

    /// Forget a tensor's extents: `memref.cast %a : memref<2x3xf32> to memref<?x?xf32>`. Emitted
    /// where a shaped value reaches a position with `?` extents, which in MLIR is a different type
    /// rather than a subtype. Identical types alias instead of emitting a no-op cast.
    fn cast_memref(
        &mut self,
        idx: usize,
        ins: &HirInstruction,
        elem: &ElementType,
        shape: &[String],
    ) -> Lowered<()> {
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let src_ty = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        // The tensor stays where it is: only its extents change.
        let dst_ty = tensor_memref_ty(elem, shape)
            .ok_or(crate::emitter_gap!())?
            .in_space(src_ty.space());
        self.names[idx] = self.cast_memref_value(&format!("v{idx}"), &a, &src_ty, &dst_ty)?;
        self.mem_of[idx] = Some(dst_ty);
        self.off_grid[idx] = self.off_grid[ins.operand1.0 as usize];
        Ok(())
    }
}
