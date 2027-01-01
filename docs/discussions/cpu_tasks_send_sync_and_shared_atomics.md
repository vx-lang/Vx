# Scoped tasks, Send and Sync, and shared atomics on the CPU

Status: agreed. Issues: #1860, #1861, #1862. Tracking: #1870. Memory model: C0 to C7 in
`borrow_check_sequence_points_for_calls.md`.

These three designs depend on each other. A task needs a rule for what it may take (#1861), and
two tasks can share an atomic only through a type that a shared reference can write through
(#1862). So this note gives all three, and the decisions they need are at the end.

## 1. Scoped tasks (#1860)

<!-- vx-doctest: skip (proposed syntax) -->

```vx
let total = tasks {
  let left = spawn { sum(&a, 0, n / 2) };
  let right = spawn { sum(&a, n / 2, n) };
  left.join() + right.join()
};
```

**T1. Syntax.** `tasks { .. }` is a block expression. `spawn { .. }`, without `on`, starts a task.
It is valid only in a `tasks` block, also inside an `if` or a loop of that block. It is not valid
in a function or closure that the block calls. Outside a `tasks` block it is a compile error.

**T2. The result.** `spawn { e }` has the type `Task<T>`, where `T` is the type of `e`.
`h.join()` takes `h` by value, waits for the task, and returns its `T`. The end of the `tasks` block
joins each task that the program did not join, and drops its result. A task that can fail does
not lose its error this way (F3 in `waiting_tasks_channels_and_task_errors.md`). For a task whose
`e` has the type `Result<T, E>`, `join()` returns the `T`, and a failure leaves the block instead
(F1 and F3a there): the block owns each error.

**T3. The join comes from the program structure.** When a `tasks` block ends, every task that it
started is finished. A `Task<T>` cannot leave its `tasks` block: the program may not return it,
store it in a variable declared outside the block, or give it to a call that could store it. This
is the rule that closures already have (E4005).

**T4. Fork and join.** The fork is the `spawn`. It evaluates the captured values by E1 and is a
release (C2). The join is `join()`, or the end of the `tasks` block. It is an acquire. Between
the fork and the join, the task and the code after the `spawn` run at the same time.

**T5. Borrows.** The checker checks a task body as a block. Each access of the task lasts from the
fork to the join (C3). So:

- two tasks may both read a local, or both hold `&a`.
- a task that writes a local, or holds `&mut` to it, excludes every other access to it until the
  join. That includes the code of the `tasks` block after the `spawn`. A task that uses a `&mut`
  local, or a struct or a tuple that holds a `&mut`, can write through it, so it writes the local.
  A task that calls a closure that can write what it captures writes the closure (S4).
- a task in a loop is a new part on each pass. A `&mut` that it takes conflicts with the task of
  the next pass, so it is an error. A value that each pass moves into its own task is valid.
- a task may move a value of the function into itself. The function cannot use it again.
- a task that uses a reference, or a value that holds one, also borrows what it points at until
  the join: `t` after `let r = &mut t;`.
- the value of a task can hold a reference, as in `spawn { view(&t) }`. Then the value of
  `join()`, and of a `tasks` block that ends with it, borrows `t`, as the value of a call does.
- an element atomic on a tensor, such as `atomic_fetch_add_i32(&t, ..)`, is a write that does not
  conflict with another atomic. A task that uses `t` only in atomic operations, directly or
  through a function with `ensures atomic(t)`, excludes every plain access to `t` until the join.
  A function that changes a `&` tensor with an atomic says `ensures atomic(t)`, because a task
  sees only the signature of a call.
- a task copies a `Copy` value that it only reads, at the fork (T4). Then the copy needs `Send`,
  and the variable may end before the task does. So this is valid:
  `for i in 0..n { spawn { work(i) }; }`. A copied reference keeps what it points at borrowed
  until the join. The code around the task must not write the variable until the join (K4 in
  `waiting_tasks_channels_and_task_errors.md`).

**T6. A panic in a task stops the program**, as `panic` does today. Vx does not unwind, so
`join()` never reports a panic. A task that can fail returns a `Result`, and its failure is the
failure of the block (F1).

**T7. What runs a task.** The language promises that a task finishes, not that it runs at the same
time as another task. One valid run is: each task runs to its end at its `spawn` (C1, serial
elision). So a task must not wait for another task except through `join()`, a channel or a
`lock`. Once channels exist, that run is no longer valid, and each task needs its own thread or a
stack switch (W6). A spin loop on an atomic that another task sets may never end. This is a hang, not undefined behavior. The runtime
of #1863 can start with one OS thread for each task, and change to a pool later, with no change
to the language.

**T8. `spawn on`.** Outside a `tasks` block, `spawn on(T) { .. }` keeps its meaning: one task
on `T`, joined at once (C1). In a `tasks` block, `spawn on(T) { .. }` is a task on `T`, and
`join()` returns its `Pinned` value. Then `spawn` means "start work", and `on` says where.

## 2. Which values a task may take (#1861)

Two models exist. Swift checks regions: a value that goes to a task is not used again by the
sender (SE-0414). Swift needs it because a Swift class is a shared reference. Vx has no type like
that: a value that is not `Copy` moves, and the borrow checker already stops the sender from
using it. So Vx needs the rest of Rust's rule, not regions.

**S1. Meaning.** A `Send` value may move into a task. A `Sync` value may be used through `&T` by
two tasks at once.

**S2. The compiler derives both from the fields.** A number and a `bool` are `Send` and
`Sync`. A struct, enum, tuple or array is `Send` when every field is `Send`, and `Sync` when every
field is `Sync`. A raw pointer `*const T` or `*mut T` is neither.

**S3. A type with a raw pointer says so itself.** `Vec`, `Box`, `String` and `HashMap` hold raw
pointers. Each one opts in, with a new item form:

<!-- vx-doctest: skip (proposed syntax) -->

```vx
unsafe impl<T : Send> Send for Vec<T> {}
unsafe impl<T : Sync> Sync for Vec<T> {}
```

`unsafe` says that the compiler cannot check the claim. Vx needs no opt-out (`impl !Send`): a type
that must not cross tasks holds a raw pointer, and does not opt in.

**S4. Closures.** A closure is `Send` when every value that it captures is `Send`. A closure can
write what it captures when its body changes a captured local, or when a captured value holds a
`&mut`. A call of such a closure borrows it as mutable, and such a closure is not `Sync`. Any other
closure is `Sync` when every value that it captures is `Sync`. The body that writes the closure
knows its captures, so this is a local fact. A closure type in a signature
(`|i32| -> i32`) is neither `Send` nor `Sync`, because the signature does not say what it
captures. This keeps the rule that a signature is the whole contract.

**S5. What `spawn` checks.** Each value that the task moves into itself is `Send`. Each local that
the task reads through a shared borrow is `Sync`. Each local that the task writes, or borrows
`&mut`, is `Send`.

**S6. Data races.** Safe code has no data races, because of A1, C3 and S5. A data race in `unsafe`
code is undefined behavior (C7). This is the only case in which a race has no meaning.

## 3. A type that a shared reference can write through (#1862)

**U1. `SharedCell<T>`** in `core::cell`. The compiler knows it by name, as it knows `Copy`.

<!-- vx-doctest: skip (proposed syntax) -->

```vx
struct SharedCell<T> { v : T }
impl<T> SharedCell<T> {
  fn new(v : T) -> SharedCell<T> { .. }
  fn get(self : &SharedCell<T>) -> *mut T { .. }   // the only way to write through `&`
  fn get_mut(self : &mut SharedCell<T>) -> &mut T { .. }
}
```

**U2. Why the compiler must know it.** The flat generator marks each `&T` parameter
`llvm.readonly` (`src/codegen/flat.rs`). An atomic store through `&Self` would then break the
optimizer's assumptions. A `&T` whose `T` contains a `SharedCell`, in a field at any depth, does
not get `llvm.readonly`. Whether a type contains one is a layout fact, and the freeze knows it.

**U3.** A write through the pointer from `get` needs `unsafe`. A safe type wraps it.
`SharedCell<T>` is `Send` when `T` is, and it is not `Sync`.

**U4. Atomics.** Each atomic holds its value in a `SharedCell`, and each method that writes takes
`self : &Self`. Each atomic opts in to `Sync`:

<!-- vx-doctest: skip (proposed syntax) -->

```vx
struct AtomicI32 { v : SharedCell<i32> }
unsafe impl Sync for AtomicI32 {}
```

`get_mut` keeps `&mut self`. So a plain access to an atomic is exclusive, and safe code has no race
between an atomic access and a plain one.

U1 to U4 do not need threads. They can come first, and the atomic tests still run on one thread.

## The parallel compiler

`docs/language_rules_for_a_parallel_compiler.md`:

| Rule | This design |
| --- | --- |
| A signature is the whole contract | No signature gets a fact from a body. An erased closure type is not `Send` (S4). Vx has no `async fn` or `-> impl Trait`, which leak `Send` in Rust. |
| Every layout is known at the freeze | `Send`, `Sync` and "contains a `SharedCell`" come from the fields and from top-level `unsafe impl` items. |
| A generic closes at its definition | `T : Send` is a bound like any other. `Task<T>` is a generic instantiation, the allowed exception. |
| A body declares nothing global | `tasks` and `spawn` are expressions. `unsafe impl` is valid only at the top level. |

## Decisions

We chose these on 2026-10-18.

1. **Syntax.** `tasks { spawn { .. } }`. A library function cannot do it: Rust's
   `thread::scope` needs lifetimes to tie a task to its scope, and Vx has none. `scope` and
   `parallel` were the other spellings.
1. **What runs a task.** The promise of T7: a task finishes, and nothing more. The runtime starts
   with one OS thread for each task. A promise of one thread for each task would make spin loops
   between tasks valid, but a pool could then never replace the threads.
1. **`Send` and `Sync`.** Rust's rule, derived from fields (S2), with `unsafe impl` to opt in, not
   Swift's regions.
1. **The cell's name.** `SharedCell`, not Rust's `UnsafeCell`. The name says what the type is
   for: a value that a shared reference can write.

## For the Lean model (#1867)

The fork is `spawn`, a release. The join is `join()` or the end of the `tasks` block, an acquire.
The parent runs between the fork and the join. A task returns one value.

`formal/memory_model/lean/VxMemoryModel/Tasks.lean` (#1881) models this order. It proves that the
code before a `spawn` happens before every access of the task, and that every access of the task
happens before the code after its join. It does not model captured values (E1), nested tasks, a
`spawn` in a loop, or the joins at the end of a `tasks` block. It takes the program after the
compiler adds those joins.

## The work, in order

1. `SharedCell`, the `llvm.readonly` change, and atomics that write through `&Self` (U1 to U4).
1. `Send` and `Sync` derived from fields, and `unsafe impl` (S1 to S5).
1. `tasks` and `spawn`, parsed and borrow checked (T1 to T5). The first lowering runs each task at
   its `spawn`, which T7 allows. So programs and tests can come before threads.
1. OS threads (#1863), and the Lean fork and join (#1867).

The first version of step 3 has these limits. Each one gives a compile error, and none is
unsound:

- The only use of a task handle is `h.join()`. A handle cannot go into an array or a struct.
- A task cannot join another task.
- A join ends the borrows of its task only when it always runs after the `spawn`, in the same
  block. Any other join leaves them until the end of the `tasks` block.
- `spawn on(T)` in a `tasks` block (T8) keeps its old meaning.

A closure does not follow K4 yet (#1941).

Step 4 runs each task on an OS thread of its own (#1863). The flat code generator does it. The
AST code generator still runs each task at its `spawn`, which T7 allows. A program that the flat
code generator cannot take falls back to the AST code generator, so its tasks run one after
another.

- The `spawn` copies into the task's environment each scalar and struct local that the task
  only loads (T4). The task gets a pointer to the other locals, which the borrow rules keep valid
  until the join.
- A move at the top of a task body happens at the `spawn`, so the owner's drop needs no flag.
- Each use of the result of a task waits for the task. `join()` and the end of the block are such
  uses.
- While a task runs, each thread writes what it prints one line at a time, so the lines of two
  tasks do not mix.

Tasks that wait, channels and errors from tasks are in `waiting_tasks_channels_and_task_errors.md`.
