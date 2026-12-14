# Tensor arithmetic: one rule for each math operation

> **Status: proposed.** Tracked in #4992. Written for contributors who work on the checker,
> the two code generators or `core::num`.

## The problem

Vx has three kinds of numeric values:

- a **scalar**, such as `i64` or `f32`.
- a **vector**, `<N x T>`, which is N lanes of a scalar type in one register.
- a **tensor**, `Tensor<T, [dims]>`, with static extents or `?` extents.

Each operator and each math function works on a different subset of these kinds. The checker
decides one subset, the flat code generator another, and the legacy code generator a third. When
the flat code generator cannot lower an operation, the whole program goes to the legacy one. So a
single integer tensor `+` changes how every other function of the program compiles.

The aim of this note is one rule for each math operation. The language states the rule for one
element once, and vectors and tensors apply it to each element.

## What Vx does today

The table shows which kinds each operation takes. "Legacy" means that the flat code generator
gives up and the legacy one compiles the program.

| Operation | Scalar | Vector | Tensor |
| --- | --- | --- | --- |
| `+ - *` | yes | yes | float elements: yes. Integer elements: legacy |
| `/` | yes, traps on zero | float lanes: yes. Integer lanes: legacy, no trap (#4976) | float: yes. Integer: legacy, signed, no trap (#4979) |
| `%` | yes, traps on zero | refused | refused |
| `& \| ^` | yes | yes | refused (#3599) |
| `<< >>` | yes, count modulo the width | added by #4971 | refused |
| unary `-` | yes | float lanes: yes. Integer lanes: a crash, fixed by #4975 | yes |
| `!` | yes | added by #4971 | refused |
| `== < ...` | yes | gives `<N x bool>` | accepted as one `bool`, then MLIR refuses it (#4977) |
| `as` | yes | refused, with no error code (#4982) | float to float only |
| `@` | quietly multiplies (#4978) | quietly multiplies each lane | rank 2 only |
| scalar operand | | refused: write `splat(x)` | rank 1, f32, f16 and bf16 only |
| `sqrt`, `abs`, `floor` ... | yes, one MLIR op each | f32 and f64 lanes: `sqrt`, `abs`, `min`, `max`, `mul_add` | no |
| `exp`, `sin`, `tanh` ... | yes, Vx ports of LLVM libc | no | no |

Other differences between the kinds:

- A scalar `max` ignores a NaN operand, and a vector `max` returns the NaN (#4981).
- `%` on two rank-0 tensors stops the compiler with a panic (#4980).
- A `usize` scalar traps when a result leaves its range. A lane or element of `usize` wraps (#4984).
- Integer division by zero traps through the MLIR pass `vx-check-integer-division`. The pass
  looks only at scalar operations outside `linalg` regions.
- `std::tensor` has hand-written methods for rank 1 and 2: `sum`, `max`, `sqrt_inplace` and
  others. Each one exists for each float type that someone needed.

## Goals

1. Every operator works on vectors and tensors of the same element type, with the same result for
   each element. `map` applies any scalar function to each element.
1. A check that stops the program for a scalar also stops it for a lane or an element.
1. The two code generators read one table of operations, so they cannot disagree.
1. A contributor writes a new math function once, for the scalar type.

Out of scope: matrix operations other than `@`, autodiff, and GPU kernels. These use the same
element rules, but they have their own designs.

## The proposal

### 1. The scalar rule is the definition

The meaning of `a op b` on vectors or tensors is `a[i] op b[i]` at each position `i`. The scalar
rule decides everything:

- which element types the operator takes, and the error when it refuses one.
- the result element type.
- the shift count modulo the width, the sign of `>>`, `/` and `%`, and NaN behavior.
- the checks that stop the program: a zero divisor, `MIN / -1`, a `usize` result out of range.

So the language documentation describes each operator once, for scalars, and adds one sentence:
"On vectors and tensors, it applies to each element."

### 2. Operand kinds and shapes

| Operands | Rule |
| --- | --- |
| Two vectors | The same lane type and lane count. |
| Two tensors, static extents | The same element type and the same extents. A difference is a compile error. |
| Two tensors, `?` extents | The program checks the extents when it runs, and stops when they differ (#4893). |
| A tensor and a scalar | The scalar applies to each element, on either side. Any rank and any element type. |
| A vector and a scalar | The scalar applies to each lane, on either side. |
| A tensor and a vector | Refused. |
| Two tensors of different shapes | Refused. Broadcast one of them explicitly. |

The element types of the two operands must be the same. A number literal takes its type from
the other operand, as it does today. `as` converts an element type, and it works on each element.

`t op= x` means `t = t op x`, and it writes the result into `t`. So `t += 2.0` is valid when
`t + 2.0` is.

To combine tensors of different shapes, a program broadcasts one of them explicitly.
`b.broadcast([3, 4])` gives a view of `b` with the extents `[3, 4]`. The rules follow NumPy:

- the extents line up from the right, and a missing leading extent counts as 1.
- each extent of `b` is 1 or the same as the target extent.
- an extent of 1 repeats with a stride of 0, so the view copies nothing.
- a function argument, an `mlir!` input, `reshape` and `transpose` need the elements in one
  block of memory. So a broadcast goes there only as a copy, `.clone()` (E4018, #5149).
- a broadcast is read-only, as in NumPy. One write would change each index that shows the same
  element, so a write or a `&mut` borrow of it is an error (E4019, #5200).

The checker checks static extents. The program checks `?` extents when it runs. Then
`a + b.broadcast([3, 4])` adds two operands of the same shape. Vx never broadcasts
implicitly: an implicit broadcast hides a shape error, and it can make a large result from small
operands.

A comparison of two tensors gives a tensor of `bool` with the same extents, as a comparison of
two vectors gives a vector of `bool`. `(a == b).all()` tells whether two tensors are equal. An
`if` on a tensor of `bool` is a type error, and its message suggests `.all()` or `.any()`.

`@` stays an operation on tensors of rank 2. On scalars and vectors it is an error.

### 3. Checks that stop the program

A scalar check comes before the operation: `cf.assert` on the operands, and then the operation.
For vectors and tensors the check stays out of the loop body. MLIR fuses, tiles and vectorizes a
`linalg.generic` freely only when its body has no side effects.

- **Vector:** compute the failing condition for each lane, as a vector of `i1`. Reduce it with
  `vector.reduction <or>`, then `cf.assert` once, before the operation.
- **Tensor:** compute the failing condition for each element in a loop of its own, and reduce
  it to one bit. Then `cf.assert` once, before the operation. A check that reads only the
  divisor, such as "a zero divisor", reads one operand. A `usize` check reads both.

The error message is the scalar message, such as "attempt to divide by zero". It does not name
the lane or element.

### 4. Math functions: `map`

`map` applies a function to each element, as it does in Rust, Haskell and JAX:

<!-- vx-doctest: skip: vectors have no map yet, and f32::sqrt is not a value yet -->

```rust
let e = t.map(|x| x.exp());
let w = v.map(|x| x.exp());
let r = t.map(f32::sqrt);
```

The result has the shape of the receiver and the element type of the function's result. So
`t.map(|x| x > 0.0)` gives a tensor of `bool`. The function is a closure or a named function,
with one parameter of the element type.

Today `map` works on tensors only, and it takes only a closure. The work:

- `map` on vectors, and `map` with a named function (#4988).
- the result takes the function's result type (#5205). Today a closure that returns another type
  crashes the compiler.
- a method of a number type as a function value, as in `t.map(f32::sqrt)` (#5206).

Code generation: a map on a vector calls the function for each lane, and a map on a tensor calls
it from the body of a `linalg.generic`. At `-O2`, LLVM inlines a function that is one operation,
such as `sqrt`, and makes one vector instruction from the calls: `fsqrt.4s` on AArch64. So Vx
needs no rule of its own for such a function (#4989). The libm ports in `core::libm` have
branches, and they stay one call for each lane.

`map` reads one element at a time. A function of two tensors, such as the larger of each pair of
elements, needs a `zip`. This note does not plan it.

### 5. Reductions

`sum`, `product`, `min`, `max`, `any` and `all` reduce a vector or a tensor to one value.
`std::tensor` has them for rank 1 and rank 2 floats. Vectors have `sum`, `any` and `all`. The
plan in #924 and #949 extends them to every rank and every element type that the scalar
operation takes. Each reduction follows the scalar rule of its operator. For example, `max`
ignores a NaN, as the scalar `max` does.

### 6. One table of operations

Five places chose an MLIR operation for an operator:

- the scalar table in `src/codegen/flat.rs`.
- the vector table in `op_binary` of `src/codegen/flat/emit/arith.rs`.
- the `linalg` forms in the same file.
- `get_op_name` in `src/codegen/lower/mod.rs`.
- the `linalg` region of the legacy generator in `src/codegen/lower/expr.rs`.

The legacy generator chose signed division for unsigned vector lanes because one of these
places did not get the sign. Now all five call one function in `src/codegen/element_op.rs`
(#4983):

<!-- vx-doctest: skip: Rust code of the compiler -->

```rust
fn element_op(op: Operator, kind: NumberKind) -> Option<ElementOp>
fn comparison(rel: Relation, kind: NumberKind) -> Comparison
```

`NumberKind` is float, signed or unsigned. `ElementOp` gives the `arith` operation and the named
`linalg` operation. The same function answers for a scalar, a vector lane and a tensor element.
The operation decides the checks of `/` and `%`: the pass `vx-check-integer-division` checks
the divisor of each `arith.divsi`, `arith.divui`, `arith.remsi` and `arith.remui`.

### 7. The rules for a parallel compiler

[`language_rules_for_a_parallel_compiler.md`](../language_rules_for_a_parallel_compiler.md) lists
the rules that keep the checker parallel. The proposal keeps them:

- **One name, one function.** `t.map(f32::exp)` names the one function `f32::exp`. `map`
  declares no new function.
- **A signature is the whole contract.** The checker accepts `t.map(f)` from the signature of
  `f` alone: one parameter of the element type. It reads nothing of the body of `f`.
- **No implicit conversions.** Element types must match, and `as` converts them. A scalar
  operand of a vector or tensor operator is an operand rule. The scalar does not become a vector
  or tensor value. `docs/lang/types.md` says that vectors have no such operand, and it changes
  with the implementation.

## Decisions

These were open questions in the first draft. The maintainer decided the first two on 2026-12-10,
and the others on 2026-12-11. On 2026-12-13 the maintainer replaced decision 3.

1. **A vector takes a scalar operand**, as a tensor does: `v * 2.0` is valid. One rule for both
   kinds is simpler to teach. Rust's portable SIMD needs `splat`, and Vx does not follow it here
   (#5033).
1. **Broadcasting is explicit.** Section 2 gives the rules (#5034). #992 proposed an implicit
   broadcast, as NumPy has. On 2026-12-12 the maintainer chose the form `b.broadcast([3, 4])`,
   which takes the shape as a value as `reshape` does. The parser has no type arguments on a
   method call.
1. **`map` applies a scalar function to each element, and no keyword marks the function.** The
   first draft had a keyword, `elementwise fn`, like `elemental` in Fortran 95. The maintainer
   replaced it with `map`, a known concept of functional programming. Rust, Haskell and JAX use
   `map`. No general-purpose language marks such a function in its definition. Julia had
   vector forms of its math functions in the library, and replaced them with `f.(x)` in 0.6.
1. **No mixed float types.** A rank 1 tensor of `f16` times an `f32` scalar gave `f32`, which
   was an implicit conversion. Only the tests of this rule used it. The checker now refuses it,
   and a program writes `as`: `(h as f32) * s`. The code generators put an `as` of a half tensor
   to `f32` inside the loop of the operation, so the conversion makes no copy of the tensor
   (#5058).
1. **No arithmetic on fp8 and fp4 tensors.** Nothing uses it: qwen-vx keeps fp8 weights as raw
   words, and its GPU kernels decode them. `as` converts these tensors to `f32` or `bf16`
   (#4982), and `@` with a written result type is #1876.

## Plan

Issue #4992 lists the issue of each step.

1. Fix the bugs that the survey for this note found: tensor comparisons, `@` on scalars, `%` on
   rank-0 tensors, NaN in vector `min` and `max`, and integer division on tensors.
1. One table of operations for both code generators.
1. Complete the operators on vectors: `/` and `%` with their checks, `as`, `usize` lanes, and
   scalar operands.
1. Complete the operators on tensors: integer elements in the flat code generator, `%`, the
   bitwise operators, the shifts, `!`, comparisons, `as`, scalar operands of any rank, and the
   explicit broadcast.
1. `map` on vectors, `map` with a named function, and a result of the function's type.
1. Reductions of every rank (#924, #949), and the run-time check of `?` extents (#4893).
1. A chapter on vectors and tensor arithmetic in the book (#481).
