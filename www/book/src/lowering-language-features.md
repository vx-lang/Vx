# Lowering language features

Vx omits several features so the compiler can check function bodies in parallel and prove memory
safety statically. When your source language has one of these features, lower it into plain Vx
constructs before printing.

## Control flow without `goto`, labels, or tail calls

Vx has no `goto`, no labelled loops or blocks, no `break` with a value, and no guaranteed tail
calls. A plain `break` or `continue` targets only the innermost loop.

Use three lowering rules:

1. **Self tail recursion becomes a `loop`.** Copy parameters into `let mut` locals. At each tail
   call, compute all new argument expressions first, assign them, and run `continue;`.
1. **Acyclic join points become inline blocks or helper functions.** If one place jumps to a join
   point, inline its body there. If several places jump to it, emit a helper function that takes
   the join point arguments plus every free variable (by `&` when read only, by value when moved).
1. **Mutual tail calls or cyclic control-flow graphs become a state machine.** Find each strongly
   connected component (Tarjan's algorithm) and merge it into one function with an `enum` state
   and a `loop { match state { ... } }`.

This program lowers mutually tail-recursive `is_even` and `is_odd` into one constant-stack loop:

<!-- vx-doctest: run -->

```rust
enum ParityState {
    Even(i64),
    Odd(i64),
}

fn check_parity(start : ParityState) -> bool {
    let mut state : ParityState = start;
    loop {
        match state {
            ParityState::Even(n) => {
                if n == 0i64 {
                    return true;
                }
                state = ParityState::Odd(n - 1i64);
            },
            ParityState::Odd(n) => {
                if n == 0i64 {
                    return false;
                }
                state = ParityState::Even(n - 1i64);
            }
        }
    }
}

fn is_even(n : i64) -> bool {
    return check_parity(ParityState::Even(n));
}

fn main() -> i32 {
    println!("even 100000 = {}, even 100001 = {}", is_even(100000i64), is_even(100001i64));
    return 0i32;
}
```

It prints:

```text
even 100000 = true, even 100001 = false
```

If a tail call sits inside an inner loop, set the outer state variable and break out of the inner
loop instead of running `continue;`.

## Escaping closures and first-class functions

A Vx closure that captures a local variable cannot escape its function, and Vx has no trait
objects (`dyn Fn`). Lower closures with **defunctionalization** (lambda-set specialization):

1. Collect every closure or partial application that has a given concrete function signature, such
   as `i64 -> i64`.
1. Emit one enum `Closure_i64_i64` whose variants name each target function and hold its captured
   values. Avoid naming the enum `Closure1`, which collides with `core::ops::Closure1`.
1. Emit one dispatch function `apply_i64_i64(f : &Closure_i64_i64, x : i64) -> i64`.

<!-- vx-doctest: run -->

```rust
enum FnI64 {
    AddConst(i64),
    MulConst(i64),
}

fn apply_i64(f : &FnI64, x : i64) -> i64 {
    match f {
        FnI64::AddConst(k) => {
            return x + k;
        },
        FnI64::MulConst(k) => {
            return x * k;
        }
    }
}

fn apply_twice(f : &FnI64, x : i64) -> i64 {
    let first : i64 = apply_i64(f, x);
    return apply_i64(f, first);
}

fn main() -> i32 {
    let add5 : FnI64 = FnI64::AddConst(5i64);
    let times3 : FnI64 = FnI64::MulConst(3i64);
    println!("add5 twice = {}, times3 twice = {}",
        apply_twice(&add5, 2i64),
        apply_twice(&times3, 2i64));
    return 0i32;
}
```

It prints:

```text
add5 twice = 12, times3 twice = 18
```

A closure can capture another closure of the same type (for example `compose(f, g)`). Include
closure enums in your recursive-type cycle check so self-referential variants store their
captures inside `Box<T>` or your shared heap type.

## Recursive types, generics, and dynamic values

Every Vx type must have a finite, known size at compile time. Build a dependency graph of all
generated structs, enums, and closure enums, find cycles, and wrap recursive fields in `Box<T>`
(from `std::box`) for unique ownership or a reference-counted `Shared<T>` for shared ownership.

<!-- vx-doctest: run -->

```rust
import std::box;

struct IntNode {
    head : i64,
    tail : IntList,
}

enum IntList {
    Nil,
    Cons(Box<IntNode>),
}

fn sum_list(xs : &IntList) -> i64 {
    match xs {
        IntList::Nil => {
            return 0i64;
        },
        IntList::Cons(node_box) => {
            let node : &IntNode = node_box.get();
            return node.head + sum_list(&node.tail);
        }
    }
}

fn main() -> i32 {
    let a : IntList = IntList::Cons(Box<IntNode>::new(IntNode { head : 30i64, tail : IntList::Nil }));
    let b : IntList = IntList::Cons(Box<IntNode>::new(IntNode { head : 12i64, tail : a }));
    println!("list sum = {}", sum_list(&b));
    return 0i32;
}
```

It prints:

```text
list sum = 42
```

For polymorphism, pick between two strategies:

- **Emit Vx generics** when your language uses closed, statically checked parametric polymorphism
  and does not need closure enums with existential captures.
- **Monomorphize in your frontend** (as `vxlc` does) when you emit closure enums or specialize
  type classes. Give each specialized copy a deterministic mangled name. For dynamic types,
  heterogeneous collections, or polymorphic recursion past a depth limit, emit a closed
  `enum DynVal` whose variants list every erased type your program uses. Because `DynVal` is a
  normal Vx enum, it requires zero `unsafe` casts.

## Memory management and early drops

Vx drops values at the end of their enclosing block, not right after their last use.

- **Acyclic values.** Emit plain structs and enums. They live on the stack with zero allocation.
- **Shared values.** Use `std::sync::Arc<T>` when atomic reference counting is enough. If your
  language optimizes unique buffers in place (like Lean's copy-on-write and `reset`/`reuse`), put
  a small reference-counted `Shared<T>` cell in `<lang>_trusted`, as `vxlc` does. Do not name a
  generated type `Token`, which is the name of a built-in type.
- **Early release.** If your code checks whether a reference count is 1 before mutating in place,
  insert explicit `drop(x);` calls right after the last use of `x`. Waiting until the
  end of the block keeps the reference count above 1 too long.

## Module globals, constants, and I/O rights

Vx has no `static` items. A `const` holds only numbers, `bool`, or tables of number literals.

1. **Pure numeric constants** become Vx `const` items.
1. **Heap constants and module state** become fields of a generated `struct Globals`. Pass
   `globals : &Globals` to every function that can reach a global (found by a call-graph walk).
   If a constant must initialize lazily on first use, wrap the field in `Mutex<Option<T>>` so
   multiple tasks can share `&Globals` safely.
1. **Operating-system rights** come from `fn main(root : Root, args : Vec<String>) -> i32`
   (`import std::root;`). Pack the rights your runtime needs (`files`, `env`, `network`,
   `processes`, `stdin`, `stdout`, `stderr`) into a context struct `IoCtx` and pass `io : &IoCtx`.
   Wrap `Stdin`, `Stdout`, and `Stderr` in `Mutex` because their read and write methods take
   `&mut`, while shared multi-task code passes `&IoCtx`. `println!`, `spawn`, and the clock need
   no right from `Root`.

## Unscoped tasks and concurrency

In Vx, `spawn` must appear inside a `tasks` block (`E3056`), and a task handle cannot be stored
in a struct or returned from a function (`E3057`). See [Tasks and channels](tasks.md).

If your source language allows tasks that outlive the function that starts them, use the spawner
pattern from `vxlc`:

1. Open one top-level `tasks` block in `main`.
1. Run a spawner task inside that block. The spawner loops over a channel receiving closure-enum
   requests and calls `spawn` for each request.
1. Run the user program as another task in the same `tasks` block, passing it the sender end of
   the spawner channel.
1. Store each task's result in a shared cell (a `Mutex` with a status flag and condition wake) so
   callers can read the result multiple times.

Prefer spawning one Vx task per source-language task over a fixed-size worker pool. A fixed pool
deadlocks if every worker blocks waiting on a child task that is still queued. With
`VX_TASK_RUNTIME=shared`, Vx schedules many tasks across a small set of OS threads automatically.
