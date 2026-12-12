# Vx Language Syntax

This document outlines the core syntax of the **Vx** programming language. Vx uses a C-family, Rust-like syntax but introduces novel constructs for spatial execution and distributed state.

## 1. Basic Structure

Vx programs are structured into modules, functions, and scopes.

```rust
// A basic function. Parameter and return types are mandatory.
fn scale(data : Tensor<f32, [4]>) -> f32 {
    // Variable declaration
    let first = data[0];
    first * 2.0
}

fn main() -> i32 {
    let t : Tensor<f32, [4]> = [ 1.0, 2.0, 3.0, 4.0 ];
    print(scale(t));
    return 0;
}
```

> [!NOTE]
> **Implicit Returns**: Vx supports Rust-style implicit returns. The final expression in a block (such as a function body, `comptime` block, or `unsafe` block) can omit the trailing semicolon, causing the block to evaluate to the value of that expression. This avoids boilerplate `return` statements.

### 1.1 Number Literals

An integer can be written in decimal (`42`), hex (`0x2A`), octal (`0o52`) or binary (`0b101010`).
`_` can separate groups of digits in any of them: `1_000_000`, `0xDEAD_BEEF`, `0b1111_0000`. The
spelling does not change the value or the type. A literal takes the type its context asks for, or
the type its suffix names: `0xFFu8` is the `u8` 255. A prefixed literal is an integer, so it has no
fraction (`0x1.5` is an error) and cannot take a float suffix. It has no exponent either: in
`0x1E-5`, `E` is a hex digit, so the value is `0x1E - 5`.

```rust
fn main() -> i32 {
    let mask : i32 = 0b1111_0000;   // 240
    let page : i32 = 0x1000;        // 4096
    let mode : i32 = 0o755;         // 493
    return mask + page + mode - 4829;
}
```

## 2. Spatial Execution Scopes: `spawn on`

To explicitly route computation to a specific physical topology, Vx uses the `spawn on` block. This overrides the compiler's default cost-model inferred routing.

```rust
fn distributed_matmul(a: Tensor<f32, [M, K]>, b: Tensor<f32, [K, N]>) -> Tensor<f32, [M, N]> {
    comptime {
        assert(a.shape[1] == b.shape[0], "Inner dimensions must match for matmul!");
    }
    // Spawn computation on a specific accelerator core
    spawn on(Topology::AccCore[0]) {
        let result = custom_matmul(a, b);
        // Compute happens entirely on AccCore[0]
        result
    }
}
```

### 2.1 NPU Slice: Spawn Across a Range of Devices

When a range expression is used inside the NPU index brackets, the parser constructs a `Topology::Slice` — representing a logical group of NPU devices. This enables spawning work across multiple NPUs without explicit looping.

```rust
fn parallel_forward_pass() -> i32 {
    // Spawn computation across NPUs 0 through 3
    spawn on(Topology::NPU[0..4]) {
        let chunk : Tensor<f32, []> = 1.0;
        // All four NPUs execute this block
    }
    return 0;
}
```

> [!NOTE]
> `Topology::NPU[0..4]` desugars to `Topology::Slice(NPU(0), 0, 4)` in the AST. The default memory for a Slice is `NPU_HBM`, same as a single NPU device.

### 2.2 Dynamic Topology Index

Topology indices can be runtime expressions, including loop variables. This enables patterns where different loop iterations target different hardware units:

```rust
fn scatter_to_npus() -> i32 {
    for i in 0..4 {
        spawn on(Topology::NPU[i]) {
            let local_data : Tensor<f32, []> = 1.0;
            // Each iteration spawns on a different NPU
        }
    }
    return 0;
}
```

> [!IMPORTANT]
> The topology index expression (e.g., `i` in `NPU[i]`) is evaluated in the **outer** scope, not the spawned scope. The variable `i` belongs to the CPU topology where the `for` loop executes; it is resolved before the context switches to the NPU.

## 3. Topology-Aware Function Signatures

Functions in Vx can explicitly declare the hardware topology they are designed to run on as part of their signature using the `on` keyword. This allows the compiler to enforce correctness at the language level and ensures that functions compiled for specific accelerators (like an NPU or GPU) are only called within valid execution scopes.

```rust
// This function is strictly compiled for and bound to NPU[0]
fn dummy_kernel(x: i32) on Topology::NPU[0] -> i32 {
    return x;
}

fn process() -> i32 {
    // Valid: calling the function from a matching topology scope
    spawn on (Topology::NPU[0]) {
        dummy_kernel(0);
    }
    return 0;
}
```

### 3.1 User-Defined Topologies

The set of topologies is **open**: a program can declare its own with a `Topology` block,
registered at parse time. `memory:` (the topology's default memory space) is required;
`visible:` defaults to just that space when omitted; and each `transfer` clause adds an edge
— with an integer cost and a `relaxed`/`sync` consistency marker (default `sync`) — to the
compiler's transfer cost graph. The memory space may itself be a novel, custom name.

```rust
Topology AcmeTPU {
    memory: Memory::Local_SRAM,
    visible: [Memory::Local_SRAM, Memory::CPU_DRAM],
    transfer Memory::CPU_DRAM -> Memory::Local_SRAM : 40 sync,
}

// A topology backed by an entirely custom memory space.
Topology Island {
    memory: Memory::IslandRAM
}
```

Declared topologies are checked for *coherence* (e.g. the default space must be visible and
reachable from the host); see [`seam_obligations.md`](./seam_obligations.md) and the
[`hardware_monad.md`](./hardware_monad.md) design note.

#### More than one device: `count:`

A machine can have several devices of one kind, such as a node with two GPUs. `count: N` gives a
declared topology N devices. `Topology::X[i]` names device `i`, and `Topology::X[a..b]` names the
devices `a` to `b - 1`, as for the built-in `GPU`.

```rust
Memory CARD_RAM {
    scope: device, capacity: 16 GiB
}

Topology Card {
    count: 2,
    memory: Memory::CARD_RAM,
    transfer Memory::CPU_DRAM -> Memory::CARD_RAM : 25 GB/s,
}

fn main() -> i32 {
    spawn on(Topology::Card[0]) {
        let _prefill = 1;
    }
    spawn on(Topology::Card[1]) {
        let _decode = 2;
    }
    return 0;
}
```

- A topology with no `count:` has one device. `Topology::X` and `Topology::X[0]` both name it.
- When a topology has more than one device, a use must name one. A bare `Topology::Card` is error
  E6025.
- A constant index outside `0..N` is error E6025. An index that is not a constant gets warning
  W1030, as `GPU[i]` does.
- Each device has its own dispatch id. Device 0 keeps the id of the name.
- On a declared GPU (`arch: nvptx64`), only device 0 can run code for now. A `spawn` or an `on`
  clause on a later device is error E6042, because the CUDA runtime gets only device 0.
- Each device has its own copy of the memory of its topology, and the capacity check counts each
  copy on its own. So `Memory::CARD_RAM` alone does not say which copy, and it is error E6025 in a
  type or a `transfer`. Name the device instead: `Tensor<f32, [4], Topology::Card[1]>`, or
  `transfer(x, Topology::Card[1])`, which moves `x` into the memory of `Card[1]`.

### 3.2 Topology-Polymorphic Functions

A function can be generic over a topology with a `D: Topology` bound. Inside the signature
and body the variable is written `Topology::D`, and a `Pinned<T, Topology::D>` result carries
the binding. Monomorphization specializes the function per concrete topology at the call site.

```rust
fn run_on<D: Topology>(x: Pinned<i32, Topology::D>) -> i32 {
    spawn on(Topology::D) {
        let y = x;
    }
    return 0;
}
```

**The caller's topology.** When no argument binds `D`, `on Topology::D` makes the function run
where its caller runs. Host code and a `spawn on(Topology::Device)` region can both call a library
function written this way, and each one gets its own copy.

`on Topology::Any` is short for that form, with a `D` that no parameter names. These two
functions differ only in their names:

```rust
fn add_one<D: Topology>(x: i32) on Topology::D -> i32 {
    return x + 1;
}

fn add_one_any(x: i32) on Topology::Any -> i32 {
    return x + 1;
}
```

`Topology::Any` can follow only `on` in a function signature, and no topology can be called
`Any` (E6016).

**Memory parameters.** A function can also be generic over the memory of a tensor, with an
`M: Memory` bound. Each call binds `M` to the memory of its tensor argument, and two arguments
that name `Memory::M` must be in the same memory. A program with no memory called `M` can still
use the function, because `Memory::M` names the parameter there.

```rust
fn sum_two<M: Memory, D: Topology>(t: &Tensor<i32, [?], Memory::M>) on Topology::D -> i32 {
    return t[0] + t[1];
}
```

**`where Reachable<A, B>` constraints.** When a polymorphic function moves data between two
topology variables it must state that a transfer between them is possible. The
`where Reachable<S, D>` clause is discharged at each call site against the transfer cost graph
— instantiating `S`/`D` with a pair that has no path is a compile error. Multiple constraints
are comma-separated. A side can also be a fixed topology, such as `Reachable<D, Topology::CPU>`.
A bare name that is not a topology parameter of the function is error E6045. A method of an
`impl` block cannot have the clause yet, because a call of a method does not check it (E6045).

```rust
fn move_between<S: Topology, D: Topology>(
    src: Pinned<i32, Topology::S>,
    dst: Pinned<i32, Topology::D>,
) -> i32 where Reachable<S, D> {
    let staged = transfer(src, Memory::CPU_DRAM);
    return 0;
}

fn pipeline<A: Topology, B: Topology, C: Topology>( /* ... */ )
    -> i32 where Reachable<A, B>, Reachable<B, C> { /* ... */ }
```

**`Reachable<A, B>` as a comptime predicate.** The same relation is also a compile-time
boolean: `Reachable<A, B>` evaluates to whether a transfer path exists, where each argument is
a concrete topology (`Topology::CPU`) or a topology variable (`D`). Inside `if comptime`, a
statically-false predicate prunes its branch entirely, so an otherwise-invalid body never has
to type-check.

```rust
fn dispatch<D: Topology>(x: Pinned<i32, Topology::D>) -> i32 {
    if comptime Reachable<Topology::CPU, D> {
        let reachable = 1;   // only compiled when CPU -> D is reachable
    }
    return 0;
}
```

### 3.3 Methods That Apply to Each Element: `elementwise fn`

The keyword `elementwise` before `fn` marks a method of a number that also applies to each element
of a vector or a tensor of that number. On one number it is an ordinary method. On a vector or a
tensor, `t.twice()` runs the method on each element and gives a vector or a tensor of the same
shape. Each other argument is a number, or a vector or a tensor of the same shape, and a number
with no written type takes the type of the parameter. The checker accepts the keyword only on a
method that each element can run on its own (E3076):

- the method belongs to a number type, and takes `self` as that number, not a reference to it.
- each other parameter and the result are numbers.
- the method has no type parameters and is not `unsafe`.
- the body writes nothing but its own local variables, and calls only functions that do the same.

`core::num` marks the math methods that pass these checks, such as `sqrt`, `exp`, `max`,
`floor`, `count_ones` and `rotate_left`, so `t.exp()` works on a tensor of `f32` or `f64`. A
method may call another method of a number, as `max` calls `is_nan`. A call of a method that has
no `elementwise` on a vector or a tensor is refused (E3076).

`elementwise` is a keyword only before `fn`, so a variable can still have the name. The design is
in
[`docs/discussions/tensor_arithmetic.md`](../discussions/tensor_arithmetic.md), section 4.

<!-- vx-doctest: skip: user code can add a method to a number only in an `extern impl` -->

```rust
extern impl f32 {
  pub elementwise fn twice(self : f32) -> f32 {
    return self * 2.0;
  }
}
```

## 4. Logical and Relational Operators

- Compound assignment: `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`. Each
  means the binary operator of the same name applied to the two sides, and obeys that
  operator's rule about operand types -- `t %= u` on two tensors is refused exactly as
  `t % u` is.
- Arithmetic: `+`, `-`, `*`, `/`, `%`, and `@` (matrix multiply)
  - `%` is the remainder, on one number at a time: a shaped tensor or a `bool` operand is
    refused (E3030). For signed integers the sign follows the dividend, as in Rust and C.
    It binds like `*` and `/`.
- Bitwise: `&`, `|`, `^`, on integers and on `bool`. A float or a shaped tensor operand is
  refused (E3030) -- the mirror image of `%`, which takes any number and refuses `bool`.
  Precedence follows Rust: `&` binds tightest, then `^`, then `|`, and all three sit
  between the comparisons and `+`. A prefix `&` is still a borrow; only an infix one is
  this operator.
- Shifts: `<<` and `>>`, on integers only -- not on `bool` and not on a float (E3030).
  `>>` is arithmetic on a signed operand and logical on an unsigned one. They bind
  tighter than `&` and looser than `+`, which is Rust's order.
  - The two brackets must be written with nothing between them. `a > > b` is a syntax
    error, not a shift. This is what lets `>>` keep its other meaning: closing two
    generics at once, as in `Pair<Pair<i32>>`.
  - Both operands have the same type, as for every other binary operator, so the shift
    count is not a separate width.
  - A shift takes its count modulo the operand's bit width, as Rust's release builds, Java
    and C# do. So `1u64 << 65` is 2, `1u8 << 9` is 2, `u64::MAX >> 64` is `u64::MAX`,
    and `-8i64 >> 64` is -8. A negative count of a signed type uses its low bits, so for an
    `i64` the count -1 is 63. A `comptime` block takes the count modulo the width too.
  - A `usize` `<<` stops the program when the result does not fit. The check uses the count
    modulo 64, so `1usize << 64` is 1, and `2usize << 126` stops the program.
  - Two vectors of integers shift lane by lane, and each lane takes its count modulo the lane
    width. `<<` refuses lanes of `usize`, because it does not check them.
  - An integer `/` or `%` stops the program when it divides by zero, or when it divides the
    minimum value of its type by -1.
- Relational Operators: `==`, `!=`, `<`, `>`, `<=`, `>=` (Returns a Boolean evaluation)
- Logical Operators: `&&`, `||`, `!` (Requires Boolean operands)
  - `!` is also the bitwise complement of an integer, as in Rust. On a vector of integers or
    bools it works lane by lane.
- Range: `..` (e.g. `0..4`, and inside a topology index such as `NPU[0..4]`)

## 5. Semantics of Data Movement: `transfer`

Data cannot be implicitly moved across address spaces. Moving data requires the `transfer` primitive, which explicitly tracks ownership and liveness across boundaries.

```rust
fn heterogeneous_pipeline(host_input: Tensor<f32, [1024], Memory::CPU_DRAM>) -> i32 {
    spawn on(Topology::NPU[0]) {
        // Explicitly transfer data from Host DRAM to NPU HBM
        let local_data = transfer(host_input, Memory::NPU_HBM);

        // Execute computation on the local data
        let result = process(local_data);

        // Transfer result back to Host DRAM
        let host_result = transfer(result, Memory::CPU_DRAM);
    }
    return 0;
}
```

### 5.1 Multi-Hop Transfers via NIC

When transferring data across physically distant memory spaces (e.g., from CPU DRAM to a remote HBM across the network), Vx can utilize the NIC (Network Interface Controller). This creates a multi-hop transfer that the compiler's `TransferCostGraph` routes efficiently.

```rust
fn network_transfer_example(host_input: Tensor<f32, [1024], Memory::CPU_DRAM>) {
    // 1. Transfer from local CPU DRAM to the NIC RAM
    let nic_buffer = transfer(host_input, Memory::NIC_RAM);

    // 2. Transfer from NIC RAM over the network to Remote HBM
    let remote_data = transfer(nic_buffer, Memory::Remote_HBM);

    spawn on(Topology::NPU[0]) {
        // ... process remote_data ...
    }
}
```

### 5.2 Three questions that used to share the name `Transfer`

Data movement asks three different questions. Until Vx#353, `Transfer` answered two of them —
the reachability predicate and the implicit-movement trait — while the third went by the
lowercase keyword `transfer`, which read like the same thing and was not. They are now spelled
apart, and `Transfer` means only the third:

| spelling | question | keyed on |
| --- | --- | --- |
| `where Reachable<S, D>` | *may* these two topologies exchange data at all? | a pair of topologies |
| `impl Relocatable for T` | may a value of this type move implicitly across a boundary? | a user type |
| `impl Transfer<Memory::A, Memory::B> for Topology::X` | *how* does this machine move bytes across this edge? | (from space, to space, machine) |

**`Relocatable`** is an opt-in, not a capability. Implementing it says a value of that type is
allowed to be moved for you when it is touched from another topology; the compiler then inserts
the movement and warns (W1024) that it did, because a silent cross-topology copy is exactly the
cost this language exists to make visible. Write `.relocate()` explicitly to silence it.

```rust
trait Relocatable {
    fn relocate(self: MyModel) -> MyModel;
}

impl Relocatable for MyModel {
    fn relocate(self: MyModel) -> MyModel { /* ... */ }
}
```

**`impl Transfer<A, B> for Topology::X`** supplies the *code* for one machine's edge. The `for`
clause is required and is not decoration: an Ampere part fills shared memory with `cp.async`
and a Hopper part drives the same `Memory::L2 -> Memory::SMEM` edge differently, so a lowering
that named only the edge could not express the fleet directory it was written for.

```rust
impl Transfer<Memory::GPU_HBM, Memory::SMEM> for Topology::Dev {
    fn move_tile(src: &Tensor<f32, [2, 2]>, dst: &mut Tensor<f32, [2, 2]>) -> i32 {
        for i in 0..raw::extent(src) {
            raw::store(dst, i, raw::load(src, i));
        }
        raw::barrier();   // the trailing synchronization the contract demands
        return 0;
    }
}
```

Exactly one method, taking exactly two statically-shaped tile parameters in `(src, &mut dst)`
order, whose declared shape must equal the shape at the transfer site. Those restrictions are
current limits rather than the settled design; making a lowering generic over shape is future
work.

The body is ordinary Vx over a small primitive set (`raw::load`, `raw::store`, `raw::barrier`,
`raw::extent`, `raw::lane`, `raw::lanes`, `raw::async_copy`, `raw::async_wait`) that ordinary
code may not use. Every primitive takes a typed tile and an element index, never an address —
that is what keeps "which space did this touch" and "was it in bounds" checkable. What such a
body must guarantee, and what the compiler reads off it rather than trusting, is
[`custom_transfer_contract.md`](../custom_transfer_contract.md).

### A copy that does not wait: `transfer_async`

`transfer_async(x, M)` starts the copy of `x` to `M`, and gives a token, `Token<T>`, where `T` is
the placed tensor. `t.wait()` takes the token and gives the placed tensor. So the program can
start the next copy before it uses the last one:

```rust
let mut inflight = transfer_async(tiles[0], Memory::VMEM);
for i in 1..n {
    let next = transfer_async(tiles[i], Memory::VMEM);   // starts before the wait below
    let cur = inflight.wait();
    compute(cur);
    inflight = next;
}
compute(inflight.wait());
```

- A token is not a tensor, so the program cannot read the data before the wait.
- A token must be waited. A token that its scope drops, or that an assignment replaces, with no
  `.wait()` is E6036. A function that takes a token must wait for it.
- On the CPU the copy is done when it starts, so the wait only gives the tensor. A copy that runs
  while the program works comes with the GPU and TPU lowering (#244).

## 6. Control Flow

Standard Rust-like control flow is supported: `if`, `else`, `match`, `for`, `while`, `loop`, `break`, `continue`.
Loops can be annotated for spatial unrolling.

`while cond { body }` checks `cond`, a `bool`, before every pass, including the first, and takes
`invariant` clauses after the condition as `loop` and `for` do. The parser turns it into
`loop { if cond { body } else { break } }`, as rustc does, so `continue` goes back to the
condition check. Because of that, a type error in the condition is reported against an `if`.

> [!WARNING]
> **Experimental / Unimplemented Feature**
> The `unroll across` syntax is currently planned but not yet implemented in the parser or lowering passes.

```rust
// Unroll this loop across 4 NPUs
unroll across(Topology::NPU[0..4]) { |npu_id|
    spawn on(npu_id) {
        let chunk = transfer(data[npu_id], Memory::NPU_HBM);
        process(chunk);
    }
}
```

## 7. Foreign Function Interface (FFI) & Safety

Vx supports calling external C functions via the `extern` block. By default, all external functions are considered `unsafe` because the compiler cannot statically verify their memory safety across the language boundary. Calling an `unsafe` function requires an `unsafe { ... }` block.

However, many C functions (like simple math functions, standard library I/O, or thoroughly tested user kernels) are inherently safe or have been manually verified by the programmer. Vx allows you to claim responsibility for this safety by annotating the FFI declaration with the `safe` keyword:

```rust
extern {
    // Unsafe by default. Requires `unsafe { ... }` at call sites.
    fn vx_malloc_f32(num_elements: i32) -> *mut f32;

    // Explicitly marked as safe. Can be called freely in pure Vx code!
    safe fn vx_decode_token(tokenizer_ptr: *mut i8, prev_token: i32, token: i32) -> *mut i8;
}
```

**Motivation**: The `safe` keyword delegates the safety assertion to the interface boundary. This prevents the codebase from being littered with repetitive `unsafe` blocks for functions that are already trusted, keeping your application logic clean and robust while maintaining strict boundaries for actual unsafe operations (like pointer arithmetic or arbitrary memory mapping).

## 8. Automatic Differentiation (Autodiff)

Vx provides first-class support for automatic differentiation via the `grad`, `vjp` (Vector-Jacobian Product), and `jvp` (Jacobian-Vector Product) keywords.

```rust
fn loss_function(weights: Tensor<f32, [128, 128]>) -> f32 {
    // ...
}

fn optimize() {
    // Computes the gradient of the loss function with respect to its inputs
    let gradients = grad(loss_function)(current_weights);
}
```

## 9. Formal Verification Contracts

Vx supports formal verification through contract programming. Functions and loops can be annotated with preconditions, postconditions, and invariants to mathematically prove program correctness at compile time.

```rust
// `requires` must hold on entry. `ensures` is proven to hold of the return value.
fn difference(x : i32, y : i32) -> i32
    requires x >= y
    ensures return >= 0
{
    return x - y;
}

// A loop invariant must hold on entry and be preserved by the body. Like
// `requires` and `ensures`, its parentheses are optional.
fn test_loop_increment(N : i32) -> i32
    requires N == 0
    ensures return == 0
{
    for i in 0..10 invariant(N == 0) {
        let x = N;
    }
    return N;
}
```

The prover rejects what it cannot establish. Weakening the postcondition above to `return > 0` is
refused, because `x == y` satisfies the precondition and yields `0`:

```
Error[E8001]: Function 'difference' cannot prove postcondition (ensures)
```

The prover knows the value of a call only from the `ensures` of the callee, and it reads a call in
those clauses too. Two calls with the same arguments give one value when the callee writes only
its own variables and takes only values. So `f(x) - f(x) == 0` is provable for such an `f`. A
function of another package counts only when it says `ensures writes_only()`.

Two limits worth knowing. The prover reasons over linear integer arithmetic, so contracts involving
integer division are typically not provable even when they are true. And `--verify-seams`, which
discharges asynchronous-transfer obligations, is a separate opt-in flag that shells out to `z3`.

## 10. Macros

Vx provides a robust macro system via the `macro_rules` keyword, enabling metaprogramming and code generation at compile time.

```rust
macro_rules! create_tensor {
    ($val:expr) => {
        Tensor::new($val)
    };
}
```

## 11. Tensor & Slice Initializers

A tensor can be constructed from an **initializer list** — a nested array literal — with its shape
inferred from the nesting. This replaces an explicit fill loop:

```rust
// A 2x4 tensor with these values (shape inferred from the [[..],[..]] nesting):
let q = Tensor<f32>([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]);

// Storage of the same shape and nothing in it -- the shape is written in the type:
let z = unsafe { Tensor<f32, [2, 4]>::uninit() };
```

The initializer list is the one construction still written the older way, because it supplies
*contents* rather than a shape and the type-applying constructors take neither. See
[types.md §6](./types.md#6-topology-aware-allocation) for `::new()` and `::uninit()`.

A **slice** (a row of a tensor) can be initialized in place from a flat array
literal:

```rust
let mut o = Tensor<f32>([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]);
o[0] = [1.0, 2.0, 3.0, 4.0];   // writes row 0
```

## 12. Closures

A closure literal `|params| expr` uses the locals it names. What the body does with a local
decides how the closure takes it, as for a task:

- A local that the body changes is borrowed `&mut` until the closure's last use, so the change is
  to the local itself. A change is an assignment, a `&mut` of it, or a call of a `&mut self`
  method.
- A struct that the body only reads is borrowed `&` until the closure's last use.
- A struct that the body moves is moved into the closure.
- A number or another `Copy` value that the body only reads is copied when the closure is
  written.

```rust
let x = 10;
let add = |y: i32| x + y;   // copies x = 10
let r = add(5);             // 15

let mut count = 0;
let tick = || { count += 1; };
tick();
tick();                     // count is 2
```

Until the last use of the closure, the code around it must not use a borrowed local in a way
that the borrow does not allow.

A closure body can also be a block, `|params| { ..; v }`. A `return` in it ends the call of the closure, and the first `return` gives the type that the closure returns. `|params| -> T { .. }` writes that type, and a `?` in the body needs it: `?` passes an `Err` up to the caller of the closure. The block is a plain block, so it does not allow what needs `unsafe`.

A call through the closure's own name is a direct call. A closure can also be cast to its closure type (`add as |i32|->i32`, or `f as ||->i32` for one without parameters): a fat pointer pairing the closure's environment with its code, which a callee taking that type can be handed any closure of that signature.

A closure literal written as an argument needs no `as`. It takes the closure type of its
parameter, as a number literal takes its type from the place that uses it. In a generic function,
`T` in `f : || -> T` comes from the type that the literal returns. The callee cannot keep the
closure, so the literal's borrows end when the call ends:

```rust
fn twice(f : || -> i64) -> i64 { return f() + f(); }

fn main() -> i32 {
  let mut count : i64 = 0;
  let n = twice(|| -> i64 { count += 1; count });   // 1 + 2
  count = 10;                                      // the call ended, so count is free
  return 0;
}
```

**Lifetime.** A closure that uses a variable of the function that made it points into that function's stack frame, exactly as `&local` does. Neither may outlive the function: returning one, on its own or inside a struct, storing it through a reference, or passing it to a call together with a reference the call could store it through, is an error (E4005). Passing it down, to a callee that returns before the frame does, is fine, and so is a closure that uses no variable at all. A function cannot yet return a closure it creates by value (#847); pass the closure in from the caller instead. The same rule applies to a block inside a function: a variable declared outside an `if` or loop body cannot be given a reference to, or a closure that uses, a variable declared inside it.
