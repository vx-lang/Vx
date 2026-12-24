# Vx Type System

This document outlines the topology-aware type system of the **Vx** programming language. Vx's type system is designed to catch data-movement bugs, misaligned execution targets, and hardware saturation at compile time.

## 1. Core Philosophy: Address Spaces as First-Class Types

In standard languages, a pointer `*mut T` or reference `&T` only encodes the data type, assuming a uniform, flat memory address space.
In Vx, a reference intrinsically encodes both the data type and its physical or logical address space.

### Placement is part of a tensor's type

A tensor's type carries where it lives, in the third argument of `Tensor<..>`:

```rust
// A 4x4 tensor in the NPU's high-bandwidth memory
let a : Tensor<f32, [4, 4], Memory::NPU_HBM> = ...;

// The same placement named by the device instead of the space
let b : Tensor<f32, [4, 4], Topology::NPU[0]> = ...;
```

Either spelling may be written and the compiler derives the other, because a device and a space
are two projections of one fact rather than alternatives: every topology has a default space, and
a space is not anywhere in particular without a device that holds it. `Memory::SMEM` alone is not
a location; *this SM's* SMEM is.

Where the device cannot be told from the space, that is an error rather than a guess — a space
that no topology declares, or one that two do. `docs/memory_algebra.md` §11 has the reasoning and
why the owner is stated rather than inverted out of the topology table.

The derivation happens in name resolution, not in the parser: a declared topology's `memory:` is
program-wide information, and it may arrive from a different file altogether — a `--machine` fleet
file is where topologies are usually declared. Until then each spelling holds a placeholder for
the half it did not state, which is why `Placement` records which half the source wrote.

> [!NOTE]
> **Partly implemented.** The placement field, both spellings in the slot, and the derivation in
> name resolution are built. The *diagnostic* above is not: a space no topology claims currently
> falls back to the like-named device rather than being refused, which is what an undeclared
> `Topology::X` already does.

### A tensor can ask for an alignment

`aligned(N)` after the placement makes the tensor start at a multiple of N bytes, with N a power
of two. TMA's 128-byte swizzle, for example, needs each shared buffer aligned to 1024:

```rust
let stage = unsafe { Tensor<f8e4m3, [128, 128], Memory::SMEM, aligned(1024)>::uninit() };
```

A memory space in the machine file states the least alignment of every tensor in it, as
`alignment: 16 B`. `aligned(N)` may ask for more, not less, and only in a space whose storage the
compiler lays out: one declared with `scope: sm`, `cta` or `thread`. Anything else is E6034.

The alignment is part of the type. A tensor fits where a smaller alignment is asked: a
`&mut Tensor<f32, [16], Memory::SMEM, aligned(1024)>` can be given to a parameter of type
`&mut Tensor<f32, [16], Memory::SMEM>`, and not the other way round. A tensor with no `aligned(N)`
has the alignment of its space.

### A raw pointer can say which memory it points into

A bare `*mut T` or `*const T` points into host memory. A pointer into another memory writes the
place after `in`, as a space or as the device that holds it:

```vx
extern "C" {
  fn vendor_scale(data : *mut f32 in Memory::GPU_HBM, alpha : *const f32, n : i32) -> i32;
}
```

The placement belongs to the pointee: it says where a load through the pointer would read. The
same rules as a tensor's placement apply to the name after `in`, and `*mut f32 in Memory::CPU_DRAM`
is the same type as `*mut f32`. At a C call the pointer is passed as an ordinary pointer, which is
what a library such as cuBLAS takes for a device buffer.

Host code may hold such a pointer and pass it on, but cannot read or write what it points at,
inside `unsafe` or not: the CPU has no way to load from GPU memory. `*p`, `p[i]` and `p.field` are
refused with E6003 wherever the running topology cannot see the pointer's memory, and allowed in a
block running where it can. Passing a pointer where a pointer into a different memory is expected
is E6029, at a call to a C function and to a Vx function alike.

`t.as_ptr()` and `t.as_mut_ptr()` on a tensor give a pointer to its first element in the tensor's
memory: `*const f32` for a host tensor, `*mut f32 in Memory::GPU_HBM` for one moved there. It
lowers to the data address in the tensor's descriptor plus the descriptor's offset, so the pointer
taken from a row view starts at the row. The legacy code generator refuses `as_ptr()` on a view.

### The `Ref<T, Memory>` Type

> [!NOTE]
> **Replaced for tensors** by the placement slot above. `Ref<Tensor<..>, Memory::X>` and
> `Tensor<.., Memory::X>` said the same thing, and the wrapper said it worse: every consumer had
> to peel it, and the AST lowering dropped the space it carried while honouring the same space
> written as a placement. It is gone from the corpus; the type still exists for non-tensor values.

The fundamental data reference type is `Ref<T, Memory>`.

```rust
// A reference to a generic Matrix located in the Host's DRAM
let host_matrix: Ref<Matrix, Memory::CPU_DRAM> = ...;

// A placed tensor is spelled in the tensor's own type, not through this wrapper
let npu_tensor: Tensor<f32, [128, 256], Memory::NPU_HBM> = ...;
```

**Type Checking Rule 1 (Spatial Isolation):**
The compiler strictly prohibits direct operations between types in different memory spaces without explicit data movement.

```rust
// COMPILE ERROR: Cannot add variables in different address spaces
let c = host_matrix + npu_matrix;

// CORRECT: Must explicitly transfer ownership
let npu_matrix_b = transfer(host_matrix, Memory::NPU_HBM);
let c = npu_matrix_b + npu_matrix;
```

## 2. Compile-Time Layouts & Shapes

Vx puts tensor dimensions into the type system with `comptime` const-generics. The `Sema` pass checks the dimensions before the program runs, so a dimension mismatch needs no check at run time.

```rust
// Tensor shapes are encoded directly in the type.
fn batch_norm(input: Tensor<f32, [N, C, H, W]>) -> Tensor<f32, [N, C, H, W]> { ... }

// Dimension assertions are evaluated at compile time
fn matmul(A: Tensor<f32, [M, K]>, B: Tensor<f32, [K, N]>) -> Tensor<f32, [M, N]> {
    comptime {
        assert(A.shape[1] == B.shape[0], "Inner dimensions must match!");
    }
    // ...
}
```

If the dimensions do not match, the compiler refuses the program.

The compiler checks an index in two steps. It refuses an index that it can show to be outside the
shape, such as a constant or the variable of a `for` loop over a constant range (E8003). The
program checks each other index of a tensor in CPU code when it runs, and an index outside the
shape stops the program with an error. `-fno-bounds-checks` turns off the run-time check. A GPU kernel
has no run-time check.

### Views of a tensor

A row `q[i]`, a tensor field `h.t`, a reshape and a broadcast are views: they share the memory of
their tensor. A view borrows the tensor, as `&q` does, until the last use of the view. A reference
into a view, as `&v[1]` with `v = q[1]`, borrows the same elements of `q`, until the last use of
the reference. The chapter on ownership in the book gives the other rules for views.

### Changing a tensor's shape

For `t : Tensor<f32, [2, 2]>` holding `a b / c d`:

| Call | Result | A view of `t`? |
| --- | --- | --- |
| `t.reshape([4])` | `a b c d` | yes |
| `t.reshape([3], PadMode::Trim)` | `a b c` | yes |
| `t.reshape([3, 3], PadMode::Pad)` | `a b c / d 0 0 / 0 0 0` | no, a new tensor |
| `t.pad([3, 3])` | `a b 0 / c d 0 / 0 0 0` | no, a new tensor |

- `reshape` reads the elements in row order. Without a mode, the new shape has the same number
  of elements.
- `PadMode::Trim` keeps the first elements. `PadMode::Pad` keeps them all and adds zeros at the
  end. `PadMode` is declared in `std::tensor`.
- `pad` keeps each element at its index, `big[i][j] == t[i][j]`, and adds zeros at the end of
  every axis. The new shape has the same number of axes, and no axis is smaller.
- A view borrows `t`. A new tensor does not, so `t` can change or move while it lives.
- An index into a reshape or a broadcast borrows all of the view. For `w = m[0].reshape([2, 2])`,
  that is the row `m[0]` only.
- All sizes must be known while compiling. `PadMode::Pad` and `pad` of a tensor placed in a
  memory space are not supported yet.

```rust
import std::tensor;

fn shapes(t : Tensor<f32, [2, 2]>) -> f32 {
  let flat : Tensor<f32, [4]> = t.reshape([4]);
  let first : Tensor<f32, [3]> = t.reshape([3], PadMode::Trim);
  let longer : Tensor<f32, [3, 3]> = t.reshape([3, 3], PadMode::Pad);
  let bigger : Tensor<f32, [3, 3]> = t.pad([3, 3]);
  return flat[0] + first[0] + longer[2][2] + bigger[2][2];
}
```

### Broadcasting a tensor

`t.broadcast(shape)` is a view of `t` with a larger shape, as in NumPy:

- the extents line up from the right, and a missing leading extent counts as 1.
- each extent of `t` is 1, which repeats, or the extent of the new shape.
- a repeated axis has a stride of 0, so the view copies nothing. Like a reshape, it borrows `t`.

The sizes of the new shape must be known while compiling. The checker checks each extent of `t`
that it knows (E3047). The program checks an extent that it knows only when it runs, and stops
if the extent does not fit.

Vx does not broadcast on its own: an operator on two tensors of different shapes is an error.
The program writes the broadcast:

```rust
fn add_to_each_row(m : Tensor<f32, [3, 4]>, row : Tensor<f32, [4]>) -> Tensor<f32, [3, 4]> {
  return m + row.broadcast([3, 4]);
}
```

An operator, an index, `==` and `@` read the view through its strides. A function argument, a
`&Tensor` part of a struct or tuple literal, an `mlir!` input, a tensor that a closure captures,
`reshape` and `transpose` need the elements in one block of memory, so a broadcast cannot go there
(E4018). The program passes a copy, made with `.clone()`:

<!-- vx-doctest: run -->

```rust
fn last(t : &Tensor<f32, [3, 4]>) -> f32 {
  return t[2][3];
}

fn main() -> i32 {
  let mut row = Tensor<f32, [4]>::new();
  row[3] = 5.0;
  let wide = row.broadcast([3, 4]);
  println!("{}", last(&wide.clone()));
  return 0;
}
```

It prints:

```text
5
```

The checker sees a broadcast by its name, and through a `&` variable that points to one, such as
`r` after `let r = &wide`. It does not see a broadcast in a reference that a function returns. The
program checks such a view when it runs, and stops if the view repeats elements.

A broadcast is read-only, as in NumPy. Each element of `t` shows at many indexes of the view, so
one write would change all of them. An assignment to an element or a row of a broadcast, or of a
view made from one, is an error (E4019). So is a `&mut` borrow of it. Write to `t` itself, or to
a copy made with `.clone()`. A new value for the variable, `wide = m`, writes nothing through the
view, so it is fine.

`t += x` and the other compound assignments change the elements of `t` in place, so they are
writes too. On a broadcast they are E4019. A variable that a `let` made a view does not own its
elements, so `v += x` is an error (E4020). Change the tensor that owns them, or give `v` a new
tensor with `v = v + x`.

A view through a shared reference only allows reading, as the reference does. With
`t : &Tensor<..>`, `let mut row = t[2]` is an error (E4006). So are a write to `row`, `&mut t[2]`,
and a call such as `t[2].scale(2.0)` of a method that takes `&mut self`. Read through the view, or
write to a copy made with `.clone()`. A view through a `&mut` reference can write.

## 3. Hardware-Aware Typestates

Vx models the non-deterministic nature of distributed, heterogeneous execution using typestates. Computations and tasks are typed based on their topological binding and availability.

### 3.1 `Verified<T>`: The Agile Compute Type

When you define a computation without specifying an exact physical target, the compiler returns a `Verified<T>`.

```rust
let task: Verified<Tensor> = matmul(A, B);
```

- **Semantics:** The compiler has statically verified that the computation is spatially correct and memory-safe.
- **Routing:** The compiler retains the right to dynamically route this computation to any available hardware that satisfies the cost model (e.g., an available NPU, GPU, or falling back to CPU).

### 3.2 `Pinned<T, Topology>`: The Strict Compute Type

When you require deterministic latency or specific hardware features, you bind a computation to a strict topology.

```rust
let strict_task: Pinned<Tensor, Topology::NPU[0]> = matmul(A, B);
```

- **Semantics:** The computation *must* execute on the specified topology.
- **Routing:** If the target topology is unavailable or saturated, the program cannot proceed unless explicitly handled.
- **Querying placement:** `x.topology()` is `Some(Topology::T)` for a placed value and `None` for an unplaced one. Placement is a fact of the type, so the query is decided at compile time: it appears only as `x.topology() == Some(Topology::T)` or `!= None`, a `comptime` `assert` over it is discharged by the checker (a false one fails the compile, E8002), and any other use is an error (E3026). Nothing at run time holds a placement.

### 3.3 Pinned Cross-Topology Access Rules

A `Pinned<T, TopologyA>` value can only be accessed from topologies that have visibility to `TopologyA`'s default memory space. The compiler enforces this statically from the topology registry (`arch::builtin_descriptors`); the built-in visibility sets are:

| Active Topology | Default space | Directly visible memory spaces |
|---|---|---|
| CPU | CPU_DRAM | CPU_DRAM, NPU_HBM |
| GPU | GPU_HBM | GPU_HBM |
| NPU[i] | NPU_HBM | NPU_HBM |
| ANE | NPU_HBM | NPU_HBM, CPU_DRAM |
| AMX | CPU_DRAM | CPU_DRAM |
| AccCore[i] | Local_SRAM | Local_SRAM |
| CpuAvx512 | CPU_DRAM | CPU_DRAM |
| CpuNeon | CPU_DRAM | CPU_DRAM |

> [!NOTE]
> The table lists *direct* visibility (the `Visible` verdict). Where a space is not directly
> visible but a **transfer path exists**, access is still possible via an explicit
> `transfer(...)` (the `NeedsSeam` verdict); only a space with no path at all is truly
> `Unreachable`. User-defined `Topology` declarations (see [syntax.md](./syntax.md#31-user-defined-topologies))
> contribute their own visibility sets and transfer edges to this matrix.
>
> The built-in GPU is a discrete GPU, so it cannot read host memory. A tensor goes to
> `Memory::GPU_HBM` with `transfer` before code on the GPU uses it. A number or a pointer from
> the host is copied to the GPU, so code on the GPU can use it without a transfer. A machine
> whose GPU can read host memory lists `CPU_DRAM` in its `visible:` set.

**Example — rejected at compile time:**

```rust
fn invalid_cross_access() -> i32 {
    let t : Tensor<f32, []> = 1.0;
    let t_npu = transfer(t, Memory::NPU_HBM);

    spawn on(Topology::GPU) {
        // COMPILE ERROR: GPU cannot access NPU_HBM.
        // Pinned<Tensor, NPU> lives in NPU_HBM, which is
        // not in GPU's visibility set.
        let invalid = t_npu;
    }
    return 0;
}
```

> [!WARNING]
> This check applies to both explicit `Pinned<T, Topology>` types and any variable that was transferred to a topology-specific memory space (e.g., `transfer(t, Memory::NPU_HBM)` pins the data to NPU).

### 3.4 Topology-Polymorphic Types

`Pinned<T, Topology>` can be abstracted over the topology: a function generic with a
`D: Topology` bound takes and returns `Pinned<T, Topology::D>`, and the compiler monomorphizes
it per concrete target at each call site. Moving a value between two topology variables
requires a `where Reachable<S, D>` constraint (discharged against the transfer cost graph), and
the same relation is available as a compile-time `Reachable<A, B>` predicate for `if comptime`
branch pruning. An `M: Memory` bound does the same for the memory of a tensor:
`Tensor<T, [?], Memory::M>` takes a tensor in any memory. See [syntax.md §3.2](./syntax.md#32-topology-polymorphic-functions) for the
surface syntax and [`hardware_monad.md`](./hardware_monad.md) for the categorical model.

### 3.5 When Two Topologies Are the Same Topology

Two topologies are the same when they name the **same device**: same kind, same index *value*.
`Topology::GPU[0]` written in a type annotation is the same topology as the one a
`transfer(x, Memory::GPU_HBM)` produces, and `Topology::GPU[0]` written in two different files
is one device, not two.

That sounds obvious enough not to state, which is why it is stated. Topology identity used to
be structural over the index *expression* — so device 0 was not device 0 whenever the two
literals happened to be built differently, and they routinely were (an inferred literal carries
an element type, a constructed one does not; a written literal carries a source span). The
visible symptom was that no annotation would accept a transferred tensor, so a placed value
could not be passed to a function or stored in a struct field at all (#355).

The index is still what separates devices: `Topology::GPU[0]` and `Topology::GPU[1]` are
different topologies, and so are `Topology::GPU[0]` and `Topology::NPU[0]`. Naming a particular
device is the whole reason the index exists — it is what lets a program say *prefill here,
decode there*.

One limit worth knowing: an index that is not a literal is compared as written, so
`Topology::GPU[i]` and `Topology::GPU[j]` are treated as different devices even when `i` and
`j` hold the same value at run time. Deciding those needs the const-evaluator.

## 4. The Hardware State Monad

> [!WARNING]
> **Experimental / Unimplemented Feature**
> The `HardwareState` tracking and `try_pin` features are currently planned but not yet implemented.

Because physical hardware may be saturated, failed, or unavailable, bridging `Verified<T>` to `Pinned<T, Topology>` is an inherently fallible operation. Vx represents this via the `HardwareState` enum, which acts like a monad.

<!-- vx-doctest: skip -- HardwareState is a planned type; the enum below does not compile yet. -->

```rust
enum HardwareState<T, Topo> {
    // The hardware is available and the computation is successfully pinned.
    Available(Pinned<T, Topo>),

    // The hardware is saturated or unavailable. Returns the original unpinned computation.
    Saturated(Verified<T>),
}
```

**Usage via `try_pin`:**

```rust
let compute_task: Verified<Tensor> = matmul(A, B);
let target: HardwareState<Tensor, Topology::AccCore[0]> = compute_task.try_pin(Topology::AccCore[0]);

match target {
    HardwareState::Available(pinned_task) => {
        // Safe to execute strictly on AccCore[0]
        pinned_task.execute();
    },
    HardwareState::Saturated(agile_task) => {
        // Hardware busy, let the runtime route it anywhere
        agile_task.execute_anywhere();
    }
}
```

## 5. Effect Tracking (Upcoming Feature)

> [!WARNING]
> **Experimental / Unimplemented Feature**
> The `effects(...)` syntax is currently planned but not yet implemented in the parser.

Vx extends the type system with *effect tracking* to trace non-local behavior such as cross-topology data movement, implicit synchronization points, and potentially mutating global hardware states. Effects are checked at compile time to ensure functions do not silently introduce performance bottlenecks.

### The `effects(...)` annotation

Functions that incur significant effects must explicitly document them in their signature using the `effects` keyword. If a function calls another function with an effect, the caller must either propagate the effect in its own signature or handle it explicitly (if possible).

```rust
// This function signature indicates that it performs asynchronous data
// movement to the NPU and has temporal side-effects.
fn pipeline() -> Verified<()>
    effects(DataMovement(Memory::CPU_DRAM -> Memory::NPU_HBM))
{
    // ...
}
```

## 6. Topology-Aware Allocation

A tensor constructor uses the shape and placement in the type. For a fully fixed shape,
`::new()` and `::uninit()` take no arguments. If the shape contains `?`, pass the shape as an argument.

```rust
// Zeroed, in the NPU's memory
let x = Tensor<f32, [8, 8], Memory::NPU_HBM>::new();

// Not initialized -- the caller undertakes to write every element before reading one
let y = unsafe { Tensor<f32, [8, 8], Memory::NPU_HBM>::uninit() };

// Runtime extents, so they stay an argument
let z = Tensor<f32, [?, ?], Memory::NPU_HBM>::new([rows, cols]);

// A shape with a runtime extent gives one extent for each dimension, and a fixed one as the type has it
let w = Tensor<f32, [?, 4], Memory::NPU_HBM>::new([rows, 4]);

// `::fill` takes the shape first and then the value for every element
let f = Tensor<f32, [?, 4], Memory::NPU_HBM>::fill([rows, 4], 1.5);
```

Both allocation kinds are explicit, and neither is the unmarked default. `::uninit()` exists
because zeroing a buffer that is about to be written in full is wasted bandwidth, and in this
domain that is the common case rather than the exception — a decoder that materializes a weight
matrix and fills it immediately would pay for the zeroing on every token. `::new()` is the one to
reach for otherwise: a name that promises a valid value should deliver one, and `uninit` is
greppable when a garbage-value bug is being hunted.

`::uninit()` belongs inside `unsafe`, because the compiler cannot check that every element is
written before it is read. Outside `unsafe` it is refused (E5001). The older spelling,
`Tensor<f32>([8, 8])`, which passes the shape as an argument, starts at zero, as `::new()` does.

A fixed extent must be known at compile time. Write `?` in the type for an extent determined at
run time. Supply its value to the constructor as an integer expression, such as an `if` expression.
The shape argument is a list in brackets with one extent for each dimension. Each fixed extent in
the list must be the extent in the type. Any other shape is an error (E3070).

> [!NOTE]
> The older `Tensor<f32>([8, 8])` spelling is still accepted. It names a constructor rather than
> applying a type, so the element and shape arrive split between the generic argument and the call
> arguments, and there is nowhere in it to write a placement. It is on its way out.

## 7. Type Coercion and Assignability

Vx evaluates type compatibility through a formal `is_assignable` constraint check during the Semantic Analysis phase. It is important to distinguish this from the ownership, move, or copy semantics found in languages like Rust.

In Vx, `is_assignable` is purely a **Type Compatibility Checker**. It determines if a value of a `Source` type can be legally bound to a slot expecting a `Target` type. It does not enforce linear typing or borrow checking (e.g., whether a value is bitwise copied or ownership is moved).

### Assignability Rules

When verifying `let target: TargetType = source_expression;`, the compiler permits the following structural coercions:

1. **Strict Equality:** If the resolved `Target` and `Source` types are identical, the assignment is valid.
1. **Number Literals:** A number literal takes the numeric type its place expects: `let b : f32 = 1.5;` and `let c : u8 = 7;` are valid. A value that already has a type is not converted: an `f64` variable does not fit an `f32`, and an `i32` variable does not fit an `i64`. Write `as` for those (`a as f32`). In an array literal, the first element that is not a number literal sets the element type, so `[1.0, d]` is a `Tensor<f64, [2]>` when `d : f64`, and every other typed element must already have that type.
1. **Scalar to Rank 0 Tensor:** A scalar fits a rank 0 tensor of the same element type: `let t : Tensor<i32, []> = 1;`. It does not fit a tensor with a shape: `let t : Tensor<f32, [4]> = 1.0;` is E3023, and `Tensor<f32, [4]>::fill(1.0)` says it instead.
1. **Borrow to Raw Pointer:** A borrow fits a raw pointer to the same type: `&mut T` fits `*mut T` or `*const T`, and `&T` fits `*const T`. A `&T` does not fit `*mut T`.
1. **Dropping `mut`:** `&mut T` fits `&T`, and `*mut T` fits `*const T`. A raw pointer to `i8` fits a raw pointer to any type, and the other way round, as `void *` does in C.
1. **Never:** A value of type `!`, such as a call to a function that never returns, fits any type.
1. **More aligned to less aligned:** A tensor fits a tensor type that differs only in a smaller
   `aligned(N)`. A tensor with no `aligned(N)` has the `alignment:` of its space.

These are refused, and the compiler says so with E3001:

- **`Pinned<T>` to `T`.** A value on a device does not turn into a plain value. Move it with `transfer(x, Memory::CPU_DRAM)`.
- **`T` to `Verified<T>`.** A `Verified<T>` is built with `Verified(x)`, and fits only another `Verified<U>` whose `U` fits `T`.

If the types pass the `is_assignable` constraint matrix, the Semantic Analyzer accepts the program. Advanced lifecycle validation (like borrow constraints) operates entirely independently of this type-compatibility pass.

### Tensor shapes

A tensor value fits a tensor type when all of these hold:

- **The element type is the same.** There is no numeric coercion between tensors: a
  `Tensor<f32, [4]>` does not fit `Tensor<f64, [4]>`.
- **The rank is the same.** No assignment changes the number of dimensions; use `reshape` for that.
- **Each dimension fits.** A `?` in the target accepts any extent. A number in the target accepts
  only the same number, and does not accept a `?`. So a known extent widens to `?`, but a `?` does
  not narrow back to a known extent.
- **The placement fits.** A type with no `Memory::` accepts a tensor in `CPU_DRAM`, and refuses one
  in any other space.

`Tensor<T, []>` has rank 0: it is a single value, not "any shape". `Tensor<f32>` with no shape at all
does not parse.

```vx
fn main() -> i32 {
  let a = Tensor<f32, [512, 8]>::new();
  let b : Tensor<f32, [512, 8]> = a;  // same type
  let c : Tensor<f32, [?, 8]> = b;    // 512 widens to ?
  let d : Tensor<f32, [?, ?]> = c;    // any extent fits ?
  return 0;
}
```

Each of these is refused with E3001:

| Assignment | Why |
| --- | --- |
| `let x : Tensor<f32, [512, 8]> = c;` with `c : Tensor<f32, [?, 8]>` | `?` does not narrow to `512` |
| `let x : Tensor<f32, [4, 3]> = t;` with `t : Tensor<f32, [4, 4]>` | the extents differ |
| `let x : Tensor<f32, [16]> = t;` with `t : Tensor<f32, [4, 4]>` | the ranks differ |
| `let x : Tensor<f32, []> = t;` with `t : Tensor<f32, [4, 4]>` | rank 0 is not rank 2 |
| `let x : Tensor<f64, [4]> = t;` with `t : Tensor<f32, [4]>` | the element types differ |

### A name for a run-time extent

`?n` in the tensor type of a parameter gives that run-time extent the name `n`. The type is still
`?`, so any extent fits it. In the body and in the contracts of the function, `n` is a `usize` that
nothing changes.

```vx
fn quarter(t : &Tensor<f32, [?n]>) -> usize
requires n % 4 == 0
{
  return n / 4;
}

fn main() -> i32 {
  let t = Tensor<f32, [8]>::fill(1.0);
  println!("{}", quarter(&t));
  return 0;
}
```

- **Each `?n` of a function is one extent.** The compiler refuses a call of `fn dot(a : &Tensor<f32, [?n]>, b : &Tensor<f32, [?n]>)` with the extents 6 and 8 (E3068). When the
  compiler does not know an extent, it does not check it.
- **A call shows the `requires`.** At the call, the prover knows that `n` is the extent of the
  argument (E8006). So the compiler refuses `quarter(&t)` with `t : Tensor<f32, [6]>`.
- **The name is the extent.** No parameter and no variable of the body can have the name `n`, and
  no assignment can change `n` (E3069). A constant or a const parameter with the name `n` gets
  W1039: in the function, `n` is the extent.
- **Only a parameter names an extent.** A `let`, a return type and a struct field cannot name one
  yet ([Vx#3874](https://github.com/vx-lang/Vx/issues/3874)).

## 8. Primitive Types and Arrays

Vx provides a comprehensive set of primitive types:

- **Signed Integers**: `i4`, `i8`, `i16`, `i32`, `i64`, `i128`, `i256`
- **Unsigned Integers**: `u4`, `u8`, `u16`, `u32`, `u64`, `u128`, `u256`
- **Size**: `usize`, which holds 0 up to `i64::MAX`
- **Floating Point**: `f16`, `bf16`, `f32`, `f64`
- **Boolean**: `bool`

### Integer casts

`x as T` converts the integer `x` to the integer type `T`. A value that fits in `T` stays the
same. A value that does not fit wraps at the width of `T`: `300 as u8` is 44.

`usize` is the exception: a cast to it never wraps. A cast of a value outside 0 to `i64::MAX`
stops the program with "cast to usize is out of range". When the compiler knows the value while
it compiles, it also gives warning W1014. A cast from `u8`, `u16` or `u32` always fits, so it has
no run-time check.

In a contract, the prover reads a cast to `usize` as its value only for a value in range. So
`requires (x as usize) < 10` holds only when `x` is in 0..10.

### Float to integer casts

`x as T` converts the float `x` to the integer type `T`, rounded toward zero: `3.9 as u64` is 3,
and `-3.9 as i8` is -3. A value outside `T` gives the nearest end of `T`: `300.0 as u8` is 255,
and `-1.5 as u64` is 0. NaN gives 0. Rust gives the same values.

A cast to `usize` does not saturate. NaN, or a value outside 0 to `i64::MAX`, stops the program
with "cast to usize is out of range", as a cast of an integer does.

### Casts of vectors and tensors

`v as T` on a vector and `t as T` on a tensor convert each element as `as` converts one number, and
keep the shape: `t as f32` on a `Tensor<i32, [4]>` is a `Tensor<f32, [4]>`. The cast names the new
element type, not the vector or tensor type. A cast of each element to `usize` is refused (E3011),
because nothing checks yet that each value fits. Cast to `u64` or `i64` instead.

### A function on each element: `map`

`t.map(f)` on a tensor and `v.map(f)` on a vector call `f` once for each element. The result has
the shape of `t` or `v`, and its element type is the type that `f` returns. `f` is a closure, or
the name of a function with one parameter of the element type:

<!-- vx-doctest: run -->

```rust
import core::num;

fn twice(x : f32) -> f32 {
  return x * 2.0;
}

fn main() -> i32 {
  let t : Tensor<f32, [3]> = [1.0, 4.0, 9.0];
  let roots = t.map(|x| x.sqrt());
  let large = t.map(|x| x > 2.0);
  let v : <4 x f32> = splat(8.0f32);
  let w = v.map(twice);
  println!("{} {} {}", roots[2], large[0], w[3]);
  return 0;
}
```

It prints:

```text
3 false 16
```

A closure parameter with no written type takes the element type. A method of a number type is a
function too, as in Rust: `t.map(f32::sqrt)` needs no closure. `f` returns a number or a
`bool`. The checker refuses a local variable that holds a function: write the name of the
function, or a closure.

### Arrays and Tensors

- **Arrays**: A fixed-size array is a tensor of rank 1. Vx has no `[T; N]` type: write `Tensor<T, [N]>`. An array literal such as `[1, 2, 3]` is a `Tensor<i32, [3]>`.
- **Tensors**: The built-in `Tensor<T, Shape>` type is a first-class construct that the compiler understands, for high-performance algebraic operations. A matrix is a tensor of rank 2. A `T` on either side of an operator on a tensor of any rank applies to each element: `m * 2.0` doubles each element, and `t += 1` adds 1 to each element in place. A number with no written type takes the element type.
- **Vectors**: `<N x T>` is N lanes of a scalar type `T` (`<4 x f32>`): one value, lowered to `vector<NxT>`. Arithmetic between two `<N x T>` values is lane-wise. A `T` on either side of an operator on a `<N x T>` applies to each lane: `v * 2.0` is `v * splat(2.0)`. A vector is loaded and stored through a pointer to the vector type (`*mut <4 x f32>`). There is no implicit conversion between `<N x T>` and `T`: an `f32` is not a `<1 x f32>`, and a `*mut f32` dereferences to one `f32`.

## 9. Linear (Affine) Types vs. Copyable Types

Vx uses a **linear type discipline** for resource-owning types. A linear value must be used exactly once — using it consumes it, and any subsequent use is a compile-time error. This statically prevents double-free, use-after-free, and resource leaks.

A value must not move while a borrow of it is in use (E4007). The value of a `let` holds what its earlier parts borrow while its later parts run. So in `let a = keep(&mut t, consume(t));`, the move of `t` is an error. A later part may still read `t`, as in `let a = keep(&mut t, t.len());`, but may not borrow it `&mut`. A `&mut` that an earlier call returned is in use at once, so `let a = keep(id(&mut t), t.len());` is an error (E4004). A method that takes `&self` or `&mut self` borrows its receiver before its arguments run, so `v[0].add(grow(&mut v))` is an error (E4003).

### Linear Types (consumed on use)

A tensor's shape is part of its type and is never optional: `Tensor<f32, []>` is a scalar,
`Tensor<f32, [2, 3]>` a fixed shape, `Tensor<f32, [?, ?]>` one whose extents are run-time values.
Writing `Tensor<f32>` is a parse error.

The compiler compares the extents that are numbers. The program compares the `?` extents when it
runs. For example, `a @ b` needs as many columns in `a` as rows in `b`. If they differ, the program
stops with `the inner sizes of a matrix product differ: 64 and 2`.

`t.extent(i)` reads the run-time extent of axis `i` as an `i32`, for a literal `i` below the
rank. `t.len()` is `t.extent(0)`: the extent of the outermost axis, so `for i in 0..t.len()`
visits every position `t[i]` accepts. A rank-0 tensor has no `len()`.

| Type | Example |
|------|---------|
| `Tensor<T, Shape>` | `let a : Tensor<f32, []> = 1.0;` |
| `Tensor<T, Shape, Memory>` | `let d = unsafe { Tensor<f32, [4, 4], Memory::NPU_HBM>::uninit() };` |
| `Verified<T>` | `let v : Verified<Tensor<f32, [4, 4]>> = ...;` |
| `Pinned<T, Topology>` | `let p : Pinned<Tensor<f32, [4, 4]>, Topology::NPU[0]> = ...;` |
| `struct` instances | `let cfg = Config { value: 1.0 };` |
| `enum` instances | `let opt = Option::Some(42);` |

```rust
let a : Tensor<f32, []> = 1.0;
let b = a;  // a is consumed here
let c = a;  // Error[E4001]: Use of moved or consumed linear variable: a
```

> **Obsolete.** Earlier drafts described a `Ref<T, Memory>` type for a value resident in a named
> memory space. It was replaced by `Pinned<T, Topology>` and the memory parameter on `Tensor`.
> `Ref` is no longer a type constructor, and writing it is now an error
> (`E3029: no type named 'Ref' is declared`) rather than being silently accepted as a nominal type.

### Copyable Types (reusable freely)

| Type | Example |
|------|---------|
| `i4`, `i8`, `i16`, `i32`, `i64`, `i128`, `i256` | `let x = 42;` |
| `u4`, `u8`, `u16`, `u32`, `u64`, `u128`, `u256` | `let y : u32 = 10;` |
| `f16`, `bf16`, `f32`, `f64` | `let pi = 3.14;` |
| `bool` | `let flag = true;` |

```rust
let x = 42;
let y = x + 1;  // OK: scalars are NOT linear
let z = x + 2;  // OK: x can be used multiple times
```

> [!NOTE]
> The `transfer()` primitive uses **non-destructive copy semantics** at the sema level. It creates a DMA copy in the destination memory space without consuming the source variable. The source remains accessible in its original memory space.

### Borrows that are alive together

While a `&mut` borrow of a place is in use, no other borrow of that place can be. The borrows
that one call passes are in use together, and so are the borrows in one tuple or struct literal.
So `f(&mut x, &x)`, `(&mut x, &x)` and `Pair { a : &mut t, b : &t }` are errors (E4003), and
`(&mut x, &mut x)` is E4004. Two fields do not overlap, so `(&mut p.x, &mut p.y)` is valid. So
are two shared borrows, `(&x, &x)`. The chapter on ownership in the book gives the other borrow
rules.
